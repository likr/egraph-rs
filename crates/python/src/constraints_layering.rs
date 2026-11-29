//! Separation constraint, 1D/2D overlap projection, and directed layering bindings.

use egraph::{core as egraph_core, layout as egraph_layout};
use egraph_core::NodeExtents2d;
use egraph_layout::{
    ConstraintProjector, SeparationConstraint, assign_layers as layout_assign_layers,
    cycle_edges as layout_cycle_edges,
    generate_layered_constraints as layout_generate_layered_constraints,
    project_clustered_rectangle_no_overlap_2d as layout_project_clustered_rectangle_no_overlap_2d,
    project_rectangle_no_overlap_2d as layout_project_rectangle_no_overlap_2d,
    remove_cycles as layout_remove_cycles,
};
use numpy::ndarray::Array2;
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

use crate::array_extract::extract_f64_1d;
use crate::csr_graph::PyGraph;
use crate::enums::{LayoutAxisArg, PyLayeringMethod};
use crate::errors::{dimension_mismatch_err, invalid_input_err, non_finite_value_err};
use crate::ffi_convert::{
    ScalarDtype, StrictF64, StrictUsize, core_error_to_py, extract_u32_1d,
    is_non_sequence_container,
};
use crate::layout_buffers::{Layout2dInner, PyLayout2d};
use crate::solver_common::{
    SolverLayout, extract_solver_layout, vec_f64_to_f32_checked, write_back_solver_layout,
};

/// One-dimensional separation constraint `coord[left] + gap <= coord[right]` for 2D layouts.
#[pyclass(name = "SeparationConstraint", module = "egraph._core", from_py_object)]
#[derive(Clone, Debug)]
pub struct PySeparationConstraint {
    inner: SeparationConstraint<f64>,
}

impl PySeparationConstraint {
    pub(crate) fn from_inner(inner: SeparationConstraint<f64>) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PySeparationConstraint {
    /// Construct a separation constraint enforcing `coord[left] + gap <= coord[right]`.
    #[new]
    #[pyo3(signature = (left, right, gap), text_signature = "(left, right, gap)")]
    fn new(left: StrictUsize, right: StrictUsize, gap: StrictF64) -> PyResult<Self> {
        let left_u32 = u32::try_from(left.0)
            .map_err(|_| invalid_input_err(format!("left index {} exceeds u32", left.0)))?;
        let right_u32 = u32::try_from(right.0)
            .map_err(|_| invalid_input_err(format!("right index {} exceeds u32", right.0)))?;
        let inner =
            SeparationConstraint::new(left_u32, right_u32, gap.0).map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    /// Left (preceding) variable index.
    #[getter]
    fn left(&self) -> u32 {
        self.inner.left()
    }

    /// Right (following) variable index.
    #[getter]
    fn right(&self) -> u32 {
        self.inner.right()
    }

    /// Minimum required separation distance `gap`.
    #[getter]
    fn gap(&self) -> f64 {
        self.inner.gap()
    }

    /// Return a concise string representation of the `SeparationConstraint`.
    fn __repr__(&self) -> String {
        format!(
            "SeparationConstraint(left={}, right={}, gap={})",
            self.inner.left(),
            self.inner.right(),
            self.inner.gap()
        )
    }
}

fn extract_separation_constraints(
    constraints: &Bound<'_, PyAny>,
) -> PyResult<Vec<SeparationConstraint<f64>>> {
    if is_non_sequence_container(constraints) {
        return Err(PyTypeError::new_err(
            "constraints must be a sequence or iterable of SeparationConstraint",
        ));
    }
    let iter = constraints.try_iter().map_err(|_| {
        PyTypeError::new_err("constraints must be a sequence or iterable of SeparationConstraint")
    })?;
    let mut out = Vec::new();
    for item_res in iter {
        let item = item_res?;
        let c = item.extract::<PySeparationConstraint>().map_err(|_| {
            PyTypeError::new_err("constraints entries must be SeparationConstraint instances")
        })?;
        out.push(c.inner);
    }
    Ok(out)
}

fn constraints_to_f32(
    constraints: &[SeparationConstraint<f64>],
) -> PyResult<Vec<SeparationConstraint<f32>>> {
    let mut out = Vec::with_capacity(constraints.len());
    for c in constraints {
        let gap = c.gap();
        if !gap.is_finite() {
            return Err(non_finite_value_err(
                "non-finite value in SeparationConstraint.gap",
            ));
        }
        let g32 = gap as f32;
        if !g32.is_finite() {
            return Err(non_finite_value_err(format!(
                "SeparationConstraint.gap {gap} overflows float32"
            )));
        }
        out.push(SeparationConstraint::new(c.left(), c.right(), g32).map_err(core_error_to_py)?);
    }
    Ok(out)
}

/// Project 1D coordinates `coords` onto `constraints` in place, minimizing quadratic displacement.
///
/// Requires a writable, C-contiguous 1D `float64` or `float32` NumPy array; raises `TypeError`
/// for Python sequences, non-contiguous views, unsupported dtypes, or read-only arrays.
/// Releases the Python GIL during projection.
#[pyfunction]
#[pyo3(
    signature = (
        coords,
        constraints,
        *,
        violation_tol = StrictF64(ConstraintProjector::<f64>::new(0).violation_tol()),
        split_lm_tol = StrictF64(ConstraintProjector::<f64>::new(0).split_lm_tol())
    ),
    text_signature = "(coords, constraints, *, violation_tol=1e-9, split_lm_tol=1e-9)"
)]
fn project_1d(
    py: Python<'_>,
    coords: &Bound<'_, PyAny>,
    constraints: &Bound<'_, PyAny>,
    violation_tol: StrictF64,
    split_lm_tol: StrictF64,
) -> PyResult<()> {
    let c64 = extract_separation_constraints(constraints)?;
    let untyped = coords.cast::<PyUntypedArray>().map_err(|_| {
        PyTypeError::new_err(
            "coords must be a writable contiguous float64 or float32 NumPy 1D array",
        )
    })?;
    if untyped.ndim() != 1 {
        return Err(dimension_mismatch_err(format!(
            "coords must be a 1D array, got {}D",
            untyped.ndim()
        )));
    }
    if !untyped.is_c_contiguous() {
        return Err(PyTypeError::new_err(
            "coords must be a writable contiguous float64 or float32 NumPy 1D array",
        ));
    }

    if let Ok(arr) = coords.cast::<PyArray1<f64>>() {
        let mut vec: Vec<f64> = {
            let rw = arr.try_readwrite().map_err(|_| {
                PyTypeError::new_err(
                    "coords must be a writable contiguous float64 or float32 NumPy 1D array",
                )
            })?;
            rw.as_array().iter().copied().collect()
        };
        let n = vec.len();
        let mut proj = ConstraintProjector::<f64>::new(n)
            .with_violation_tol(violation_tol.0)
            .with_split_lm_tol(split_lm_tol.0);
        proj.validate().map_err(core_error_to_py)?;
        py.detach(|| proj.project_1d(&mut vec, &c64))
            .map_err(core_error_to_py)?;
        let mut rw = arr.try_readwrite().map_err(|_| {
            PyTypeError::new_err(
                "coords must be a writable contiguous float64 or float32 NumPy 1D array",
            )
        })?;
        for (dst, &src) in rw.as_array_mut().iter_mut().zip(vec.iter()) {
            *dst = src;
        }
        return Ok(());
    }
    if let Ok(arr) = coords.cast::<PyArray1<f32>>() {
        let c32 = constraints_to_f32(&c64)?;
        let mut vec: Vec<f32> = {
            let rw = arr.try_readwrite().map_err(|_| {
                PyTypeError::new_err(
                    "coords must be a writable contiguous float64 or float32 NumPy 1D array",
                )
            })?;
            rw.as_array().iter().copied().collect()
        };
        let n = vec.len();
        let mut proj = ConstraintProjector::<f32>::new(n)
            .with_violation_tol(violation_tol.0)
            .with_split_lm_tol(split_lm_tol.0);
        proj.validate().map_err(core_error_to_py)?;
        py.detach(|| proj.project_1d(&mut vec, &c32))
            .map_err(core_error_to_py)?;
        let mut rw = arr.try_readwrite().map_err(|_| {
            PyTypeError::new_err(
                "coords must be a writable contiguous float64 or float32 NumPy 1D array",
            )
        })?;
        for (dst, &src) in rw.as_array_mut().iter_mut().zip(vec.iter()) {
            *dst = src;
        }
        return Ok(());
    }

    Err(PyTypeError::new_err(
        "coords must be a writable contiguous float64 or float32 NumPy 1D array",
    ))
}

/// Project one axis (`LayoutAxis.X` / `0` or `LayoutAxis.Y` / `1`) of a `Layout2d` onto `constraints` in place.
///
/// Releases the Python GIL during projection.
#[pyfunction]
#[pyo3(
    signature = (
        layout,
        axis,
        constraints,
        *,
        violation_tol = StrictF64(ConstraintProjector::<f64>::new(0).violation_tol()),
        split_lm_tol = StrictF64(ConstraintProjector::<f64>::new(0).split_lm_tol())
    ),
    text_signature = "(layout, axis, constraints, *, violation_tol=1e-9, split_lm_tol=1e-9)"
)]
fn project_layout_axis(
    py: Python<'_>,
    layout: &Bound<'_, PyLayout2d>,
    axis: LayoutAxisArg,
    constraints: &Bound<'_, PyAny>,
    violation_tol: StrictF64,
    split_lm_tol: StrictF64,
) -> PyResult<()> {
    let c64 = extract_separation_constraints(constraints)?;
    let target_dtype = match layout.try_borrow()?.inner() {
        Layout2dInner::F64(_) => ScalarDtype::F64,
        Layout2dInner::F32(_) => ScalarDtype::F32,
    };
    let mut soa = extract_solver_layout(layout, target_dtype)?;
    let axis_val = axis.0;
    match &mut soa {
        SolverLayout::F64(l64) => {
            let n = l64.len();
            let mut proj = ConstraintProjector::<f64>::new(n)
                .with_violation_tol(violation_tol.0)
                .with_split_lm_tol(split_lm_tol.0);
            proj.validate().map_err(core_error_to_py)?;
            py.detach(|| proj.project_layout_axis(l64, axis_val, &c64))
                .map_err(core_error_to_py)?;
        }
        SolverLayout::F32(l32) => {
            let c32 = constraints_to_f32(&c64)?;
            let n = l32.len();
            let mut proj = ConstraintProjector::<f32>::new(n)
                .with_violation_tol(violation_tol.0)
                .with_split_lm_tol(split_lm_tol.0);
            proj.validate().map_err(core_error_to_py)?;
            py.detach(|| proj.project_layout_axis(l32, axis_val, &c32))
                .map_err(core_error_to_py)?;
        }
    }
    write_back_solver_layout(layout, &soa)
}

/// Generate hierarchical separation constraints for directed edges spanning `layers[u] < layers[v]`.
///
/// Releases the Python GIL during constraint generation.
#[pyfunction]
#[pyo3(
    signature = (graph, layers, min_layer_distance = StrictF64(1.0)),
    text_signature = "(graph, layers, min_layer_distance=1.0)"
)]
fn generate_layered_constraints(
    py: Python<'_>,
    graph: &PyGraph,
    layers: &Bound<'_, PyAny>,
    min_layer_distance: StrictF64,
) -> PyResult<Vec<PySeparationConstraint>> {
    if !min_layer_distance.0.is_finite() {
        return Err(non_finite_value_err("min_layer_distance must be finite"));
    }
    let layers_vec = extract_u32_1d(layers, "layers")?;
    let g = graph.inner();
    let dist = min_layer_distance.0;
    let raw = py
        .detach(|| layout_generate_layered_constraints(&*g, &layers_vec, dist))
        .map_err(core_error_to_py)?;
    Ok(raw
        .into_iter()
        .map(PySeparationConstraint::from_inner)
        .collect())
}

/// Project 2D rectangle positions in `layout` in place to remove all axis-aligned overlaps.
///
/// Releases the Python GIL during computation.
#[pyfunction]
#[pyo3(
    signature = (layout, half_widths, half_heights),
    text_signature = "(layout, half_widths, half_heights)"
)]
fn project_rectangle_no_overlap_2d(
    py: Python<'_>,
    layout: &Bound<'_, PyLayout2d>,
    half_widths: &Bound<'_, PyAny>,
    half_heights: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let hw_f64 = extract_f64_1d(half_widths, "half_widths")?;
    let hh_f64 = extract_f64_1d(half_heights, "half_heights")?;
    let target_dtype = match layout.try_borrow()?.inner() {
        Layout2dInner::F64(_) => ScalarDtype::F64,
        Layout2dInner::F32(_) => ScalarDtype::F32,
    };
    let mut soa = extract_solver_layout(layout, target_dtype)?;
    match &mut soa {
        SolverLayout::F64(l64) => py
            .detach(|| {
                let ext = NodeExtents2d::new(&hw_f64, &hh_f64)?;
                layout_project_rectangle_no_overlap_2d(l64, ext)
            })
            .map_err(core_error_to_py)?,
        SolverLayout::F32(l32) => {
            let hw_f32 = vec_f64_to_f32_checked(&hw_f64, "half_widths")?;
            let hh_f32 = vec_f64_to_f32_checked(&hh_f64, "half_heights")?;
            py.detach(|| {
                let ext = NodeExtents2d::new(&hw_f32, &hh_f32)?;
                layout_project_rectangle_no_overlap_2d(l32, ext)
            })
            .map_err(core_error_to_py)?;
        }
    }
    write_back_solver_layout(layout, &soa)
}

/// Remove overlaps between axis-aligned cluster bounding boxes in `layout` in place via VPSC
/// while rigidly translating each cluster's intra-cluster coordinates.
///
/// Note: This rigid AABB VPSC post-processing pass is distinct from Dwyer et al. (2006)
/// iterative constrained stress minimization (`IPSep-CoLa`). Releases the Python GIL during
/// computation.
#[pyfunction]
#[pyo3(
    signature = (layout, labels, half_widths, half_heights),
    text_signature = "(layout, labels, half_widths, half_heights)"
)]
fn project_clustered_rectangle_no_overlap_2d(
    py: Python<'_>,
    layout: &Bound<'_, PyLayout2d>,
    labels: &Bound<'_, PyAny>,
    half_widths: &Bound<'_, PyAny>,
    half_heights: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let cids = extract_u32_1d(labels, "labels")?;
    let hw_f64 = extract_f64_1d(half_widths, "half_widths")?;
    let hh_f64 = extract_f64_1d(half_heights, "half_heights")?;
    let target_dtype = match layout.try_borrow()?.inner() {
        Layout2dInner::F64(_) => ScalarDtype::F64,
        Layout2dInner::F32(_) => ScalarDtype::F32,
    };
    let mut soa = extract_solver_layout(layout, target_dtype)?;
    match &mut soa {
        SolverLayout::F64(l64) => py
            .detach(|| {
                let ext = NodeExtents2d::new(&hw_f64, &hh_f64)?;
                layout_project_clustered_rectangle_no_overlap_2d(l64, &cids, ext)
            })
            .map_err(core_error_to_py)?,
        SolverLayout::F32(l32) => {
            let hw_f32 = vec_f64_to_f32_checked(&hw_f64, "half_widths")?;
            let hh_f32 = vec_f64_to_f32_checked(&hh_f64, "half_heights")?;
            py.detach(|| {
                let ext = NodeExtents2d::new(&hw_f32, &hh_f32)?;
                layout_project_clustered_rectangle_no_overlap_2d(l32, &cids, ext)
            })
            .map_err(core_error_to_py)?;
        }
    }
    write_back_solver_layout(layout, &soa)
}

/// Identify back-edges `(u, v)` whose reversal eliminates all directed cycles in a `Graph`.
///
/// Returns a `uint32` NumPy array of shape `(M, 2)` and releases the Python GIL.
#[pyfunction]
#[pyo3(signature = (graph), text_signature = "(graph)")]
fn cycle_edges<'py>(py: Python<'py>, graph: &PyGraph) -> PyResult<Bound<'py, PyArray2<u32>>> {
    let g = graph.inner();
    let pairs = py
        .detach(|| layout_cycle_edges(&*g))
        .map_err(core_error_to_py)?;
    let m = pairs.len();
    let mut flat = Vec::with_capacity(m * 2);
    for (u, v) in pairs {
        flat.push(u);
        flat.push(v);
    }
    let arr = Array2::from_shape_vec((m, 2), flat).map_err(|e| invalid_input_err(e.to_string()))?;
    Ok(PyArray2::from_owned_array(py, arr))
}

/// Return a directed acyclic `Graph` by reversing cycle-closing back-edges.
///
/// Releases the Python GIL during computation.
#[pyfunction]
#[pyo3(signature = (graph), text_signature = "(graph)")]
fn remove_cycles(py: Python<'_>, graph: &PyGraph) -> PyResult<PyGraph> {
    let g = graph.inner();
    let dag = py
        .detach(|| layout_remove_cycles(&*g))
        .map_err(core_error_to_py)?;
    PyGraph::from_unit_graph(dag).map_err(core_error_to_py)
}

/// Assign hierarchical layer indices (`0, 1, ...`) to all vertices of a directed `Graph`.
///
/// Supports `LayeringMethod.LongestPath` (default) and `LayeringMethod.NetworkSimplex`.
/// Returns a `uint32` NumPy array of length `graph.num_nodes` and releases the GIL.
#[pyfunction]
#[pyo3(
    signature = (graph, *, method = None),
    text_signature = "(graph, *, method=None)"
)]
fn assign_layers<'py>(
    py: Python<'py>,
    graph: &PyGraph,
    method: Option<PyLayeringMethod>,
) -> PyResult<Bound<'py, PyArray1<u32>>> {
    let parsed_method = method.unwrap_or(PyLayeringMethod::LongestPath).to_core();
    let g = graph.inner();
    let layers = py
        .detach(|| layout_assign_layers(&*g, parsed_method))
        .map_err(core_error_to_py)?;
    Ok(PyArray1::from_vec(py, layers))
}

/// Register separation constraint, overlap projection, and layering bindings on `egraph._core`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySeparationConstraint>()?;
    m.add_function(wrap_pyfunction!(project_1d, m)?)?;
    m.add_function(wrap_pyfunction!(project_layout_axis, m)?)?;
    m.add_function(wrap_pyfunction!(generate_layered_constraints, m)?)?;
    m.add_function(wrap_pyfunction!(project_rectangle_no_overlap_2d, m)?)?;
    m.add_function(wrap_pyfunction!(
        project_clustered_rectangle_no_overlap_2d,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(cycle_edges, m)?)?;
    m.add_function(wrap_pyfunction!(remove_cycles, m)?)?;
    m.add_function(wrap_pyfunction!(assign_layers, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::enums::PyLayeringMethod;
    use egraph::layout::LayeringMethod;

    #[test]
    fn test_layering_method_enum_mapping() {
        assert_eq!(
            PyLayeringMethod::LongestPath.to_core(),
            LayeringMethod::LongestPath
        );
        assert_eq!(
            PyLayeringMethod::NetworkSimplex.to_core(),
            LayeringMethod::NetworkSimplex
        );
        assert_eq!(
            PyLayeringMethod::from_core(LayeringMethod::LongestPath),
            PyLayeringMethod::LongestPath
        );
    }
}

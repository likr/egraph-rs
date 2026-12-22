//! Quadrilateral Simmelian backbone extraction and layout (`BackboneSolver`) bindings.

use egraph::layout as egraph_layout;
use egraph_layout::{
    BackboneConfig, BackboneResult, BackboneSolver,
    extract_quadrilateral_backbone as layout_extract_quadrilateral_backbone,
};
use numpy::PyArray1;
use pyo3::exceptions::PyKeyError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::csr_graph::PyGraph;
use crate::enums::{PyBackboneLayoutMode, PyDtype, PySimmelianBackbonePolicy, PySolverStatus};
use crate::ffi_convert::{
    ScalarDtype, StrictF64, StrictU64, StrictUsize, core_error_to_py, pairs_to_u32_array2,
};
use crate::layout_buffers::PyLayout2d;
use crate::solver_common::{
    DualIterativeSolver, SolverAction, execute_solver_action, execute_validate_target,
    format_optional_usize, impl_dual_solver,
};

impl_dual_solver!(BackboneInner, BackboneSolver);

/// Frozen quadrilateral Simmelian backbone extraction output.
#[pyclass(name = "BackboneResult", module = "egraph._core", frozen)]
pub struct PyBackboneResult {
    inner: BackboneResult,
}

impl PyBackboneResult {
    fn dict_impl(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("umst_edges", self.umst_edges(py)?)?;
        dict.set_item("backbone_edges", self.backbone_edges(py)?)?;
        dict.set_item("simmelian_weights", self.simmelian_weights(py))?;
        dict.set_item("edge_weights", self.edge_weights(py))?;
        dict.set_item("backbone_csr", self.backbone_csr())?;
        Ok(dict.unbind())
    }
}

#[pymethods]
impl PyBackboneResult {
    /// Canonical undirected edges `(u, v)` (`u < v`) in the Union of Maximum Spanning Trees.
    #[getter]
    fn umst_edges(&self, py: Python<'_>) -> PyResult<Py<numpy::PyArray2<u32>>> {
        Ok(pairs_to_u32_array2(py, self.inner.umst_edges.clone())?.unbind())
    }

    /// Canonical undirected edges `(u, v)` (`u < v`) in `E_UMST | E_threshold`.
    #[getter]
    fn backbone_edges(&self, py: Python<'_>) -> PyResult<Py<numpy::PyArray2<u32>>> {
        Ok(pairs_to_u32_array2(py, self.inner.backbone_edges.clone())?.unbind())
    }

    /// Simmelian prefix-Jaccard weights aligned with canonical undirected simple edges.
    #[getter]
    fn simmelian_weights(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.simmelian_weights).unbind()
    }

    /// Assigned layout edge weights aligned with `simmelian_weights`.
    #[getter]
    fn edge_weights(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.edge_weights).unbind()
    }

    /// Undirected CSR representation of the active backbone graph.
    #[getter]
    fn backbone_csr(&self) -> PyGraph {
        PyGraph::from_graph(self.inner.backbone_csr.clone())
    }

    /// Return field values as a plain Python dictionary.
    #[pyo3(signature = (), text_signature = "($self)")]
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        self.dict_impl(py)
    }

    /// Return the result field names.
    #[pyo3(signature = (), text_signature = "($self)")]
    fn keys(&self) -> Vec<&'static str> {
        vec![
            "umst_edges",
            "backbone_edges",
            "simmelian_weights",
            "edge_weights",
            "backbone_csr",
        ]
    }

    fn __contains__(&self, key: &str) -> bool {
        matches!(
            key,
            "umst_edges" | "backbone_edges" | "simmelian_weights" | "edge_weights" | "backbone_csr"
        )
    }

    fn __getitem__(&self, py: Python<'_>, key: &str) -> PyResult<Py<PyAny>> {
        match key {
            "umst_edges" => Ok(self.umst_edges(py)?.into_any()),
            "backbone_edges" => Ok(self.backbone_edges(py)?.into_any()),
            "simmelian_weights" => Ok(self.simmelian_weights(py).into_any()),
            "edge_weights" => Ok(self.edge_weights(py).into_any()),
            "backbone_csr" => Ok(Py::new(py, self.backbone_csr())?.into_any()),
            _ => Err(PyKeyError::new_err(format!(
                "unknown BackboneResult key {key:?}"
            ))),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "BackboneResult(umst_edges={}, backbone_edges={}, num_nodes={})",
            self.inner.umst_edges.len(),
            self.inner.backbone_edges.len(),
            self.inner.backbone_csr.num_nodes()
        )
    }
}

/// Extract the Quadrilateral Simmelian Backbone (Nocaj, Ortmann, & Brandes, 2015) from `graph`.
///
/// Returns a frozen `BackboneResult` (`umst_edges`, `backbone_edges`, `simmelian_weights`,
/// `edge_weights`, and `backbone_csr`). Releases the Python GIL during computation.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(
    signature = (
        graph,
        *,
        retain_ratio = StrictF64(BackboneConfig::default().retain_ratio),
        umst_weight_scale = StrictF64(BackboneConfig::default().umst_weight_scale),
        non_backbone_weight_scale = StrictF64(BackboneConfig::default().non_backbone_weight_scale),
        use_weights = BackboneConfig::default().use_weights,
        weight_tie_eps = StrictF64(BackboneConfig::default().weight_tie_eps),
        simmelian_policy = None,
    ),
    text_signature = "(graph, *, retain_ratio=0.2, umst_weight_scale=1.0, non_backbone_weight_scale=0.0, use_weights=True, weight_tie_eps=1e-12, simmelian_policy=None)"
)]
fn extract_quadrilateral_backbone(
    py: Python<'_>,
    graph: &PyGraph,
    retain_ratio: StrictF64,
    umst_weight_scale: StrictF64,
    non_backbone_weight_scale: StrictF64,
    use_weights: bool,
    weight_tie_eps: StrictF64,
    simmelian_policy: Option<PySimmelianBackbonePolicy>,
) -> PyResult<PyBackboneResult> {
    let policy = simmelian_policy
        .unwrap_or(PySimmelianBackbonePolicy::OneHopPrefixJaccard)
        .to_core();
    let cfg = BackboneConfig::new()
        .with_retain_ratio(retain_ratio.0)
        .with_umst_weight_scale(umst_weight_scale.0)
        .with_non_backbone_weight_scale(non_backbone_weight_scale.0)
        .with_use_weights(use_weights)
        .with_weight_tie_eps(weight_tie_eps.0)
        .with_simmelian_policy(policy);
    cfg.validate().map_err(core_error_to_py)?;
    let g = graph.inner();
    let res = py
        .detach(|| layout_extract_quadrilateral_backbone(&*g, &cfg))
        .map_err(core_error_to_py)?;
    Ok(PyBackboneResult { inner: res })
}

/// Cooperative Quadrilateral Simmelian Backbone layout solver (Nocaj et al., 2015).
///
/// Extracts the Simmelian backbone and optimizes node coordinates using `BackboneLayoutMode.StressMajorization`
/// or `BackboneLayoutMode.Sgd` in either `Dtype.Float64` or `Dtype.Float32` precision while releasing the Python GIL.
#[pyclass(name = "BackboneSolver", module = "egraph._core")]
pub struct PyBackboneSolver {
    inner: BackboneInner,
}

#[pymethods]
impl PyBackboneSolver {
    /// Construct a `BackboneSolver` by extracting the quadrilateral backbone from `graph`.
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (
            graph,
            *,
            retain_ratio = StrictF64(BackboneConfig::default().retain_ratio),
            umst_weight_scale = StrictF64(BackboneConfig::default().umst_weight_scale),
            non_backbone_weight_scale = StrictF64(BackboneConfig::default().non_backbone_weight_scale),
            use_weights = BackboneConfig::default().use_weights,
            weight_tie_eps = StrictF64(BackboneConfig::default().weight_tie_eps),
            simmelian_policy = None,
            layout_mode = None,
            iterations = StrictUsize(BackboneConfig::default().iterations),
            seed = StrictU64(BackboneConfig::default().seed),
            dtype = None
        ),
        text_signature = "(graph, *, retain_ratio=0.2, umst_weight_scale=1.0, non_backbone_weight_scale=0.0, use_weights=True, weight_tie_eps=1e-12, simmelian_policy=None, layout_mode=None, iterations=100, seed=42, dtype=None)"
    )]
    fn new(
        py: Python<'_>,
        graph: &PyGraph,
        retain_ratio: StrictF64,
        umst_weight_scale: StrictF64,
        non_backbone_weight_scale: StrictF64,
        use_weights: bool,
        weight_tie_eps: StrictF64,
        simmelian_policy: Option<PySimmelianBackbonePolicy>,
        layout_mode: Option<PyBackboneLayoutMode>,
        iterations: StrictUsize,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let policy = simmelian_policy
            .unwrap_or(PySimmelianBackbonePolicy::OneHopPrefixJaccard)
            .to_core();
        let mode = layout_mode
            .unwrap_or(PyBackboneLayoutMode::StressMajorization)
            .to_core();
        let dtype = dtype.unwrap_or(ScalarDtype::F64);
        let cfg = BackboneConfig::new()
            .with_retain_ratio(retain_ratio.0)
            .with_umst_weight_scale(umst_weight_scale.0)
            .with_non_backbone_weight_scale(non_backbone_weight_scale.0)
            .with_use_weights(use_weights)
            .with_weight_tie_eps(weight_tie_eps.0)
            .with_simmelian_policy(policy)
            .with_layout_mode(mode)
            .with_iterations(iterations.0)
            .with_seed(seed.0);
        cfg.validate().map_err(core_error_to_py)?;
        let g = graph.inner();
        let inner = py
            .detach(|| match dtype {
                ScalarDtype::F64 => BackboneSolver::<f64>::new(&*g, cfg).map(BackboneInner::F64),
                ScalarDtype::F32 => BackboneSolver::<f32>::new(&*g, cfg).map(BackboneInner::F32),
            })
            .map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    /// Validate that `layout` matches this solver's expected node count and finite-coordinate invariant.
    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn validate_target(&self, py: Python<'_>, layout: &Bound<'_, PyLayout2d>) -> PyResult<()> {
        execute_validate_target(&self.inner, py, layout)
    }

    /// Execute one backbone layout iteration in place on `layout` while releasing the GIL.
    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn step(&mut self, py: Python<'_>, layout: &Bound<'_, PyLayout2d>) -> PyResult<PySolverStatus> {
        execute_solver_action(&mut self.inner, py, layout, SolverAction::Step)
    }

    /// Execute up to `steps` backbone layout iterations in place on `layout` while releasing the GIL.
    #[pyo3(signature = (layout, steps), text_signature = "($self, layout, steps)")]
    fn run_steps(
        &mut self,
        py: Python<'_>,
        layout: &Bound<'_, PyLayout2d>,
        steps: StrictUsize,
    ) -> PyResult<PySolverStatus> {
        execute_solver_action(&mut self.inner, py, layout, SolverAction::RunSteps(steps.0))
    }

    /// Run backbone layout optimization to completion in place on `layout` while releasing the GIL.
    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn run(&mut self, py: Python<'_>, layout: &Bound<'_, PyLayout2d>) -> PyResult<PySolverStatus> {
        execute_solver_action(&mut self.inner, py, layout, SolverAction::Run)
    }

    /// Return the extracted quadrilateral Simmelian backbone result.
    #[pyo3(signature = (), text_signature = "($self)")]
    fn backbone_result(&self) -> PyBackboneResult {
        let res = match &self.inner {
            BackboneInner::F64(s) => s.backbone_result().clone(),
            BackboneInner::F32(s) => s.backbone_result().clone(),
        };
        PyBackboneResult { inner: res }
    }

    /// Current solver status (`SolverStatus`).
    #[getter]
    fn status(&self) -> PySolverStatus {
        PySolverStatus::from_core(self.inner.solver_status())
    }

    /// Number of iterations executed so far.
    #[getter]
    fn iteration(&self) -> usize {
        self.inner.solver_iteration()
    }

    /// Configured maximum number of layout iterations.
    #[getter]
    fn total_iterations(&self) -> Option<usize> {
        self.inner.solver_total_iterations()
    }

    /// Whether the solver has reached `Converged`, `Completed`, or `Failed`.
    #[getter]
    fn is_finished(&self) -> bool {
        self.inner.solver_status().is_finished()
    }

    /// Expected number of vertices in `Layout2d`.
    #[getter]
    fn num_nodes(&self) -> usize {
        match &self.inner {
            BackboneInner::F64(s) => s.num_nodes(),
            BackboneInner::F32(s) => s.num_nodes(),
        }
    }

    /// Solver scalar precision (`Dtype.Float64` or `Dtype.Float32`).
    #[getter]
    fn dtype(&self) -> PyDtype {
        self.inner.dtype().to_py()
    }

    /// Return a concise string representation of the `BackboneSolver`.
    fn __repr__(&self) -> String {
        format!(
            "BackboneSolver(num_nodes={}, status={}, iteration={}/{}, dtype={})",
            self.num_nodes(),
            self.status().repr_str(),
            self.iteration(),
            format_optional_usize(self.total_iterations()),
            self.dtype().repr_str()
        )
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBackboneResult>()?;
    m.add_class::<PyBackboneSolver>()?;
    m.add_function(wrap_pyfunction!(extract_quadrilateral_backbone, m)?)?;
    Ok(())
}

//! Compound-graph hierarchy, node bounds, and cluster-parent augmentation bindings for `CoSE` / `fCoSE`.

use egraph::core::Scalar;
use egraph::layout::{
    CompoundHierarchy, CompoundNodeBounds, CompoundRect,
    augment_graph_with_cluster_parents as layout_augment_graph_with_cluster_parents,
};
use numpy::{PyReadonlyArray1, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::{PyKeyError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict};

use crate::csr_graph::PyGraph;
use crate::errors::{
    core_error_to_py, dimension_mismatch_err, invalid_input_err, non_finite_value_err,
};
use crate::ffi_convert::{
    extract_optional_weights_1d, extract_u32_1d, extract_u32_item, is_bool_like,
    is_non_sequence_container,
};

pub(crate) fn f64_to_f32_checked(value: f64, ctx: &str) -> PyResult<f32> {
    if !value.is_finite() {
        return Err(non_finite_value_err(format!("non-finite value in {ctx}")));
    }
    let out = value as f32;
    if !out.is_finite() {
        return Err(non_finite_value_err(format!(
            "{ctx} value {value} overflows float32"
        )));
    }
    Ok(out)
}

pub(crate) fn validate_non_negative_f64(value: f64, ctx: &str) -> PyResult<f64> {
    if !value.is_finite() {
        return Err(non_finite_value_err(format!("non-finite value in {ctx}")));
    }
    if value < 0.0 {
        return Err(invalid_input_err(format!(
            "{ctx} must be >= 0, got {value}"
        )));
    }
    Ok(value)
}

/// Frozen axis-aligned bounding rectangle of a simple or compound vertex in `CoSE` / `fCoSE`.
#[pyclass(name = "CompoundRect", module = "egraph._core", frozen, from_py_object)]
#[derive(Clone, Debug)]
pub struct PyCompoundRect {
    center_x: f64,
    center_y: f64,
    width: f64,
    height: f64,
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
}

impl PyCompoundRect {
    pub(crate) fn from_core<S: Scalar>(rect: &CompoundRect<S>) -> Self {
        Self {
            center_x: rect.center_x().to_f64(),
            center_y: rect.center_y().to_f64(),
            width: rect.width().to_f64(),
            height: rect.height().to_f64(),
            min_x: rect.min_x().to_f64(),
            max_x: rect.max_x().to_f64(),
            min_y: rect.min_y().to_f64(),
            max_y: rect.max_y().to_f64(),
        }
    }
}

#[pymethods]
impl PyCompoundRect {
    #[getter]
    fn center_x(&self) -> f64 {
        self.center_x
    }

    #[getter]
    fn center_y(&self) -> f64 {
        self.center_y
    }

    #[getter]
    fn width(&self) -> f64 {
        self.width
    }

    #[getter]
    fn height(&self) -> f64 {
        self.height
    }

    #[getter]
    fn min_x(&self) -> f64 {
        self.min_x
    }

    #[getter]
    fn max_x(&self) -> f64 {
        self.max_x
    }

    #[getter]
    fn min_y(&self) -> f64 {
        self.min_y
    }

    #[getter]
    fn max_y(&self) -> f64 {
        self.max_y
    }

    /// Return rectangle bounds as a plain dictionary.
    #[pyo3(signature = (), text_signature = "($self)")]
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("center_x", self.center_x)?;
        dict.set_item("center_y", self.center_y)?;
        dict.set_item("width", self.width)?;
        dict.set_item("height", self.height)?;
        dict.set_item("min_x", self.min_x)?;
        dict.set_item("max_x", self.max_x)?;
        dict.set_item("min_y", self.min_y)?;
        dict.set_item("max_y", self.max_y)?;
        Ok(dict.unbind())
    }

    /// Return the dictionary key names of this `CompoundRect`.
    #[pyo3(signature = (), text_signature = "($self)")]
    fn keys(&self) -> Vec<&'static str> {
        vec![
            "center_x", "center_y", "width", "height", "min_x", "max_x", "min_y", "max_y",
        ]
    }

    fn __contains__(&self, key: &str) -> bool {
        matches!(
            key,
            "center_x" | "center_y" | "width" | "height" | "min_x" | "max_x" | "min_y" | "max_y"
        )
    }

    fn __getitem__(&self, py: Python<'_>, key: &str) -> PyResult<Py<PyAny>> {
        match key {
            "center_x" => Ok(self.center_x.into_pyobject(py)?.into_any().unbind()),
            "center_y" => Ok(self.center_y.into_pyobject(py)?.into_any().unbind()),
            "width" => Ok(self.width.into_pyobject(py)?.into_any().unbind()),
            "height" => Ok(self.height.into_pyobject(py)?.into_any().unbind()),
            "min_x" => Ok(self.min_x.into_pyobject(py)?.into_any().unbind()),
            "max_x" => Ok(self.max_x.into_pyobject(py)?.into_any().unbind()),
            "min_y" => Ok(self.min_y.into_pyobject(py)?.into_any().unbind()),
            "max_y" => Ok(self.max_y.into_pyobject(py)?.into_any().unbind()),
            _ => Err(PyKeyError::new_err(format!(
                "unknown CompoundRect key {key:?}"
            ))),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "CompoundRect(center=({}, {}), size=({}, {}))",
            self.center_x, self.center_y, self.width, self.height
        )
    }
}

pub(crate) fn rects_to_py<S: Scalar>(rects: &[CompoundRect<S>]) -> Vec<PyCompoundRect> {
    rects.iter().map(PyCompoundRect::from_core).collect()
}

/// Validated arbitrary-depth compound-graph inclusion hierarchy over `0..num_nodes`.
#[pyclass(name = "CompoundHierarchy", module = "egraph._core", from_py_object)]
#[derive(Clone, Debug)]
pub struct PyCompoundHierarchy {
    inner: CompoundHierarchy,
}

impl PyCompoundHierarchy {
    pub(crate) fn inner(&self) -> &CompoundHierarchy {
        &self.inner
    }
}

#[pymethods]
impl PyCompoundHierarchy {
    /// Construct and validate a `CompoundHierarchy` for `graph`.
    #[new]
    #[pyo3(
        signature = (graph, *, parents = None, compound_flags = None),
        text_signature = "(graph, *, parents=None, compound_flags=None)"
    )]
    fn new(
        graph: &PyGraph,
        parents: Option<&Bound<'_, PyAny>>,
        compound_flags: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let inner = extract_compound_hierarchy(graph, parents, compound_flags)?;
        Ok(Self { inner })
    }

    /// Total number of vertices (simple and compound) covered by this hierarchy.
    #[getter]
    fn num_nodes(&self) -> usize {
        self.inner.num_nodes()
    }

    /// Parent index per vertex (`None` for root-level vertices).
    #[pyo3(signature = (), text_signature = "($self)")]
    fn parents(&self) -> Vec<Option<u32>> {
        self.inner.parents().to_vec()
    }

    /// Boolean compound flag per vertex.
    #[pyo3(signature = (), text_signature = "($self)")]
    fn is_compound_flags(&self) -> Vec<bool> {
        self.inner.is_compound_flags().to_vec()
    }

    /// Direct children of `owner` (`None` returns root-level vertices).
    #[pyo3(signature = (owner = None), text_signature = "($self, owner=None)")]
    fn children(&self, owner: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<u32>> {
        let owner_u32 = match owner {
            Some(obj) if !obj.is_none() => Some(extract_u32_item(obj, "owner")?),
            _ => None,
        };
        Ok(self.inner.children(owner_u32).to_vec())
    }

    /// Return `True` if `node` is a compound vertex (`False` if simple or out of bounds).
    #[pyo3(signature = (node), text_signature = "($self, node)")]
    fn is_compound(&self, node: &Bound<'_, PyAny>) -> PyResult<bool> {
        let idx = extract_u32_item(node, "node")?;
        Ok(self.inner.is_compound(idx))
    }

    /// Nesting depth of `node` (`0` for root-level vertices).
    #[pyo3(signature = (node), text_signature = "($self, node)")]
    fn depth(&self, node: &Bound<'_, PyAny>) -> PyResult<u32> {
        let idx = extract_u32_item(node, "node")?;
        Ok(self.inner.depth(idx))
    }

    fn __len__(&self) -> usize {
        self.inner.num_nodes()
    }

    fn __repr__(&self) -> String {
        let num_compounds = self
            .inner
            .is_compound_flags()
            .iter()
            .filter(|&&c| c)
            .count();
        format!(
            "CompoundHierarchy(num_nodes={}, num_compounds={})",
            self.inner.num_nodes(),
            num_compounds
        )
    }
}

/// Append one root-level compound parent vertex per distinct cluster ID in `cluster_ids`.
///
/// Returns `(augmented_graph, parents)` where vertices `0..n` retain the original graph topology
/// with `parents[i] = n + canonical_cluster_id`, and appended compound vertices have `None`.
#[pyfunction]
#[pyo3(signature = (graph, cluster_ids), text_signature = "(graph, cluster_ids)")]
fn augment_graph_with_cluster_parents(
    py: Python<'_>,
    graph: &PyGraph,
    cluster_ids: &Bound<'_, PyAny>,
) -> PyResult<(PyGraph, Vec<Option<u32>>)> {
    let cids = extract_u32_1d(cluster_ids, "cluster_ids")?;
    let g = graph.inner();
    let (out_graph, parents) = py
        .detach(|| layout_augment_graph_with_cluster_parents(&*g, &cids))
        .map_err(core_error_to_py)?;
    Ok((PyGraph::from_graph(out_graph), parents))
}

fn extract_optional_parent_slice(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Option<u32>>> {
    if let Ok(untyped) = obj.cast::<PyUntypedArray>() {
        if untyped.ndim() != 1 {
            return Err(dimension_mismatch_err(format!(
                "parents must be a 1D array, got {}D",
                untyped.ndim()
            )));
        }
        let dtype_kind = untyped
            .dtype()
            .getattr("kind")
            .and_then(|k| k.extract::<String>())
            .unwrap_or_default();
        if dtype_kind == "b" {
            return Err(PyTypeError::new_err(
                "parents entries must be integers or None, not bool",
            ));
        }
        if dtype_kind == "i" || dtype_kind == "u" {
            return Ok(extract_u32_1d(obj, "parents")?
                .into_iter()
                .map(Some)
                .collect());
        }
        if dtype_kind != "O" {
            return Err(PyTypeError::new_err(
                "parents must be a 1D integer array or sequence of int | None",
            ));
        }
    }

    if is_non_sequence_container(obj) {
        return Err(PyTypeError::new_err(
            "parents must be a sequence of int | None",
        ));
    }
    let iter = obj
        .try_iter()
        .map_err(|_| PyTypeError::new_err("parents must be a sequence of int | None"))?;
    let mut out = Vec::new();
    for item_res in iter {
        let item = item_res?;
        if item.is_none() {
            out.push(None);
        } else {
            out.push(Some(extract_u32_item(&item, "parents")?));
        }
    }
    Ok(out)
}

fn extract_bool_1d(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<bool>> {
    if let Ok(untyped) = obj.cast::<PyUntypedArray>() {
        if untyped.ndim() != 1 {
            return Err(dimension_mismatch_err(format!(
                "{name} must be a 1D array, got {}D",
                untyped.ndim()
            )));
        }
        if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, bool>>() {
            return Ok(match arr.as_slice() {
                Ok(slice) => slice.to_vec(),
                Err(_) => arr.as_array().iter().copied().collect(),
            });
        }
        return Err(PyTypeError::new_err(format!(
            "{name} must be a 1D boolean NumPy array"
        )));
    }

    if is_non_sequence_container(obj) {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a sequence of bool"
        )));
    }
    let iter = obj
        .try_iter()
        .map_err(|_| PyTypeError::new_err(format!("{name} must be a sequence of bool")))?;
    let mut out = Vec::new();
    for item_res in iter {
        let item = item_res?;
        if !item.is_instance_of::<PyBool>() && !is_bool_like(&item) {
            return Err(PyTypeError::new_err(format!("{name} entries must be bool")));
        }
        out.push(item.extract::<bool>()?);
    }
    Ok(out)
}

pub(crate) fn extract_compound_hierarchy(
    graph: &PyGraph,
    parents: Option<&Bound<'_, PyAny>>,
    compound_flags: Option<&Bound<'_, PyAny>>,
) -> PyResult<CompoundHierarchy> {
    let g = graph.inner();
    match (parents, compound_flags) {
        (Some(p_obj), flags_opt) if !p_obj.is_none() => {
            if let Ok(h) = p_obj.extract::<PyRef<'_, PyCompoundHierarchy>>() {
                if flags_opt.is_some_and(|f| !f.is_none()) {
                    return Err(invalid_input_err(
                        "cannot specify compound_flags when parents is already a CompoundHierarchy",
                    ));
                }
                return Ok(h.inner().clone());
            }
            let p_vec = extract_optional_parent_slice(p_obj)?;
            match flags_opt {
                Some(f_obj) if !f_obj.is_none() => {
                    let f_vec = extract_bool_1d(f_obj, "compound_flags")?;
                    CompoundHierarchy::with_compound_flags(&*g, &p_vec, &f_vec)
                        .map_err(core_error_to_py)
                }
                _ => CompoundHierarchy::new(&*g, &p_vec).map_err(core_error_to_py),
            }
        }
        (_, Some(f_obj)) if !f_obj.is_none() => {
            let f_vec = extract_bool_1d(f_obj, "compound_flags")?;
            let p_vec = vec![None; g.num_nodes()];
            CompoundHierarchy::with_compound_flags(&*g, &p_vec, &f_vec).map_err(core_error_to_py)
        }
        _ => Ok(CompoundHierarchy::flat(&*g)),
    }
}

pub(crate) fn extract_node_bounds_f64(
    num_nodes: usize,
    widths: Option<&Bound<'_, PyAny>>,
    heights: Option<&Bound<'_, PyAny>>,
    default_width: f64,
    default_height: f64,
    padding: f64,
) -> PyResult<CompoundNodeBounds<f64>> {
    let w_opt = extract_optional_weights_1d(widths, "widths")?;
    let h_opt = extract_optional_weights_1d(heights, "heights")?;
    let mut bounds = match (w_opt, h_opt) {
        (Some(w), Some(h)) => {
            CompoundNodeBounds::from_dimensions(&w, &h).map_err(core_error_to_py)?
        }
        (Some(w), None) => {
            let h = vec![default_height; num_nodes];
            CompoundNodeBounds::from_dimensions(&w, &h).map_err(core_error_to_py)?
        }
        (None, Some(h)) => {
            let w = vec![default_width; num_nodes];
            CompoundNodeBounds::from_dimensions(&w, &h).map_err(core_error_to_py)?
        }
        (None, None) => CompoundNodeBounds::uniform(num_nodes, default_width, default_height)
            .map_err(core_error_to_py)?,
    };
    bounds.set_padding(padding).map_err(core_error_to_py)?;
    bounds.validate().map_err(core_error_to_py)?;
    Ok(bounds)
}

pub(crate) fn bounds_f64_to_f32_checked(
    bounds: &CompoundNodeBounds<f64>,
) -> PyResult<CompoundNodeBounds<f32>> {
    let mut widths = Vec::with_capacity(bounds.num_nodes());
    let mut heights = Vec::with_capacity(bounds.num_nodes());
    for &w in bounds.widths() {
        widths.push(f64_to_f32_checked(w, "widths")?);
    }
    for &h in bounds.heights() {
        heights.push(f64_to_f32_checked(h, "heights")?);
    }
    let pad = f64_to_f32_checked(bounds.padding(), "padding")?;
    let mut out =
        CompoundNodeBounds::from_dimensions(&widths, &heights).map_err(core_error_to_py)?;
    out.set_padding(pad).map_err(core_error_to_py)?;
    out.validate().map_err(core_error_to_py)?;
    Ok(out)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCompoundRect>()?;
    m.add_class::<PyCompoundHierarchy>()?;
    m.add_function(wrap_pyfunction!(augment_graph_with_cluster_parents, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::CompoundNodeBounds;

    fn validate_padding_pure(padding: f64) -> Result<(), String> {
        if !padding.is_finite() {
            return Err("non-finite padding".to_string());
        }
        if padding < 0.0 {
            return Err("negative padding".to_string());
        }
        Ok(())
    }

    #[test]
    fn test_compound_bounds_pure_validation() {
        assert!(validate_padding_pure(10.0).is_ok());
        assert!(validate_padding_pure(-1.0).is_err());
        assert!(validate_padding_pure(f64::NAN).is_err());
        let b = CompoundNodeBounds::uniform(3, 30.0, 20.0).expect("valid uniform bounds");
        assert_eq!(b.num_nodes(), 3);
    }
}

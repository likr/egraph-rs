//! Simple-node placement constraints (`FcoseConstraints`) for `fCoSE`.

use egraph::layout::FcoseConstraints;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

use crate::errors::{core_error_to_py, invalid_input_err};
use crate::ffi_convert::{extract_u32_item, is_bool_like, is_non_sequence_container};

use super::compound::{PyCompoundHierarchy, f64_to_f32_checked};

fn extract_strict_f64_item(item: &Bound<'_, PyAny>, ctx: &str) -> PyResult<f64> {
    if is_bool_like(item) {
        return Err(PyTypeError::new_err(format!(
            "{ctx} coordinates/gaps must be numeric, not bool"
        )));
    }
    item.extract::<f64>()
        .map_err(|_| PyTypeError::new_err(format!("{ctx} coordinates/gaps must be numeric")))
}

fn extract_fixed_list(obj: &Bound<'_, PyAny>) -> PyResult<Vec<(u32, f64, f64)>> {
    if is_non_sequence_container(obj) {
        return Err(PyTypeError::new_err(
            "fixed must be a sequence of (node, x, y) tuples",
        ));
    }
    let iter = obj
        .try_iter()
        .map_err(|_| PyTypeError::new_err("fixed must be a sequence of (node, x, y) tuples"))?;
    let mut out = Vec::new();
    for entry_res in iter {
        let entry = entry_res?;
        let items: Vec<Bound<'_, PyAny>> = entry
            .try_iter()
            .map_err(|_| PyTypeError::new_err("fixed entries must be (node, x, y) sequences"))?
            .collect::<PyResult<Vec<_>>>()?;
        if items.len() != 3 {
            return Err(invalid_input_err(format!(
                "fixed entries must have 3 elements (node, x, y), got {}",
                items.len()
            )));
        }
        let node = extract_u32_item(&items[0], "fixed.node")?;
        let x = extract_strict_f64_item(&items[1], "fixed.x")?;
        let y = extract_strict_f64_item(&items[2], "fixed.y")?;
        out.push((node, x, y));
    }
    Ok(out)
}

fn extract_alignment_groups(obj: &Bound<'_, PyAny>, ctx: &str) -> PyResult<Vec<Vec<u32>>> {
    if is_non_sequence_container(obj) {
        return Err(PyTypeError::new_err(format!(
            "{ctx} must be a sequence of node index sequences"
        )));
    }
    let iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err(format!("{ctx} must be a sequence of node index sequences"))
    })?;
    let mut out = Vec::new();
    for group_res in iter {
        let group = group_res?;
        if is_non_sequence_container(&group) {
            return Err(PyTypeError::new_err(format!(
                "{ctx} group must be a sequence of node indices"
            )));
        }
        let g_iter = group.try_iter().map_err(|_| {
            PyTypeError::new_err(format!("{ctx} group must be a sequence of node indices"))
        })?;
        let mut nodes = Vec::new();
        for item_res in g_iter {
            let item = item_res?;
            nodes.push(extract_u32_item(&item, ctx)?);
        }
        out.push(nodes);
    }
    Ok(out)
}

fn extract_relative_list(obj: &Bound<'_, PyAny>, ctx: &str) -> PyResult<Vec<(u32, u32, f64)>> {
    if is_non_sequence_container(obj) {
        return Err(PyTypeError::new_err(format!(
            "{ctx} must be a sequence of (u, v, gap) tuples"
        )));
    }
    let iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err(format!("{ctx} must be a sequence of (u, v, gap) tuples"))
    })?;
    let mut out = Vec::new();
    for entry_res in iter {
        let entry = entry_res?;
        let items: Vec<Bound<'_, PyAny>> = entry
            .try_iter()
            .map_err(|_| {
                PyTypeError::new_err(format!("{ctx} entries must be (u, v, gap) sequences"))
            })?
            .collect::<PyResult<Vec<_>>>()?;
        if items.len() != 3 {
            return Err(invalid_input_err(format!(
                "{ctx} entries must have 3 elements (u, v, gap), got {}",
                items.len()
            )));
        }
        let u = extract_u32_item(&items[0], ctx)?;
        let v = extract_u32_item(&items[1], ctx)?;
        let gap = extract_strict_f64_item(&items[2], ctx)?;
        out.push((u, v, gap));
    }
    Ok(out)
}

/// Simple-node placement constraints $C = C^f \cup C^a \cup C^r$ for `fCoSE`.
#[pyclass(name = "FcoseConstraints", module = "egraph._core", from_py_object)]
#[derive(Clone, Debug, Default)]
pub struct PyFcoseConstraints {
    inner: FcoseConstraints<f64>,
}

impl PyFcoseConstraints {
    pub(crate) fn inner(&self) -> &FcoseConstraints<f64> {
        &self.inner
    }

    pub(crate) fn to_core_f32(&self) -> PyResult<FcoseConstraints<f32>> {
        let mut fixed = Vec::with_capacity(self.inner.fixed().len());
        for &(u, x, y) in self.inner.fixed() {
            fixed.push((
                u,
                f64_to_f32_checked(x, "fixed.x")?,
                f64_to_f32_checked(y, "fixed.y")?,
            ));
        }
        let mut rel_h = Vec::with_capacity(self.inner.relative_horizontal().len());
        for &(u, v, gap) in self.inner.relative_horizontal() {
            rel_h.push((u, v, f64_to_f32_checked(gap, "relative_horizontal.gap")?));
        }
        let mut rel_v = Vec::with_capacity(self.inner.relative_vertical().len());
        for &(u, v, gap) in self.inner.relative_vertical() {
            rel_v.push((u, v, f64_to_f32_checked(gap, "relative_vertical.gap")?));
        }
        Ok(FcoseConstraints::new()
            .with_fixed(&fixed)
            .with_horizontal_alignments(self.inner.horizontal_alignments())
            .with_vertical_alignments(self.inner.vertical_alignments())
            .with_relative_horizontal(&rel_h)
            .with_relative_vertical(&rel_v))
    }
}

#[pymethods]
impl PyFcoseConstraints {
    /// Construct an `FcoseConstraints` specification from fixed, alignment, and relative constraints.
    #[new]
    #[pyo3(
        signature = (
            *,
            fixed = None,
            horizontal_alignments = None,
            vertical_alignments = None,
            relative_horizontal = None,
            relative_vertical = None
        ),
        text_signature = "(*, fixed=None, horizontal_alignments=None, vertical_alignments=None, relative_horizontal=None, relative_vertical=None)"
    )]
    fn new(
        fixed: Option<&Bound<'_, PyAny>>,
        horizontal_alignments: Option<&Bound<'_, PyAny>>,
        vertical_alignments: Option<&Bound<'_, PyAny>>,
        relative_horizontal: Option<&Bound<'_, PyAny>>,
        relative_vertical: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut c = FcoseConstraints::new();
        if let Some(obj) = fixed
            && !obj.is_none()
        {
            c = c.with_fixed(&extract_fixed_list(obj)?);
        }
        if let Some(obj) = horizontal_alignments
            && !obj.is_none()
        {
            c = c.with_horizontal_alignments(&extract_alignment_groups(
                obj,
                "horizontal_alignments",
            )?);
        }
        if let Some(obj) = vertical_alignments
            && !obj.is_none()
        {
            c = c.with_vertical_alignments(&extract_alignment_groups(obj, "vertical_alignments")?);
        }
        if let Some(obj) = relative_horizontal
            && !obj.is_none()
        {
            c = c.with_relative_horizontal(&extract_relative_list(obj, "relative_horizontal")?);
        }
        if let Some(obj) = relative_vertical
            && !obj.is_none()
        {
            c = c.with_relative_vertical(&extract_relative_list(obj, "relative_vertical")?);
        }
        Ok(Self { inner: c })
    }

    #[getter]
    fn fixed(&self) -> Vec<(u32, f64, f64)> {
        self.inner.fixed().to_vec()
    }

    #[getter]
    fn horizontal_alignments(&self) -> Vec<Vec<u32>> {
        self.inner.horizontal_alignments().to_vec()
    }

    #[getter]
    fn vertical_alignments(&self) -> Vec<Vec<u32>> {
        self.inner.vertical_alignments().to_vec()
    }

    #[getter]
    fn relative_horizontal(&self) -> Vec<(u32, u32, f64)> {
        self.inner.relative_horizontal().to_vec()
    }

    #[getter]
    fn relative_vertical(&self) -> Vec<(u32, u32, f64)> {
        self.inner.relative_vertical().to_vec()
    }

    /// Return `True` if no constraints of any kind are registered.
    #[pyo3(signature = (), text_signature = "($self)")]
    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Validate all constraints against `hierarchy` (checking bounds, compound targets, and DAG feasibility).
    #[pyo3(signature = (hierarchy), text_signature = "($self, hierarchy)")]
    fn validate(&self, hierarchy: &PyCompoundHierarchy) -> PyResult<()> {
        self.inner
            .validate(hierarchy.inner())
            .map_err(core_error_to_py)
    }

    fn __repr__(&self) -> String {
        format!(
            "FcoseConstraints(fixed={}, h_align={}, v_align={}, rel_h={}, rel_v={})",
            self.inner.fixed().len(),
            self.inner.horizontal_alignments().len(),
            self.inner.vertical_alignments().len(),
            self.inner.relative_horizontal().len(),
            self.inner.relative_vertical().len()
        )
    }
}

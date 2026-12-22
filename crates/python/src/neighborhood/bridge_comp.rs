//! Tarjan bridge detection and escape-gated bridge affinity/tether compensation bindings.

use egraph::neighborhood::{self as nb, BridgeCompConfig, BridgeCompReport, TarjanBridge};
use numpy::PyArray1;
use pyo3::prelude::*;

use super::types::PySparseProbabilities;
use crate::csr_graph::PyGraph;
use crate::ffi_convert::{StrictF64, core_error_to_py};

/// Canonical undirected Tarjan cut-edge (bridge) with its smaller separated component size.
#[pyclass(name = "TarjanBridge", module = "egraph._core", frozen, from_py_object)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PyTarjanBridge {
    inner: TarjanBridge,
}

#[pymethods]
impl PyTarjanBridge {
    #[getter]
    fn u(&self) -> u32 {
        self.inner.u
    }

    #[getter]
    fn v(&self) -> u32 {
        self.inner.v
    }

    #[getter]
    fn small_side(&self) -> usize {
        self.inner.small_side
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        format!(
            "TarjanBridge(u={}, v={}, small_side={})",
            self.inner.u, self.inner.v, self.inner.small_side
        )
    }
}

/// Configuration for escape-number-gated Tarjan bridge affinity compensation.
#[pyclass(
    name = "BridgeCompConfig",
    module = "egraph._core",
    frozen,
    from_py_object
)]
#[derive(Debug, Clone, PartialEq)]
pub struct PyBridgeCompConfig {
    pub(crate) inner: BridgeCompConfig,
}

#[pymethods]
impl PyBridgeCompConfig {
    #[new]
    #[pyo3(
        signature = (
            *,
            b_target = StrictF64(BridgeCompConfig::default().b_target),
            max_mult = StrictF64(BridgeCompConfig::default().max_mult),
            r_eff_min = None,
        ),
        text_signature = "(*, b_target=0.5, max_mult=12.0, r_eff_min=None)"
    )]
    fn new(
        b_target: StrictF64,
        max_mult: StrictF64,
        r_eff_min: Option<StrictF64>,
    ) -> PyResult<Self> {
        let inner = BridgeCompConfig::new()
            .with_b_target(b_target.0)
            .with_max_mult(max_mult.0)
            .with_r_eff_min(r_eff_min.map(|v| v.0));
        inner.validate().map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    #[getter]
    fn b_target(&self) -> f64 {
        self.inner.b_target
    }

    #[getter]
    fn max_mult(&self) -> f64 {
        self.inner.max_mult
    }

    #[getter]
    fn r_eff_min(&self) -> Option<f64> {
        self.inner.r_eff_min
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        format!(
            "BridgeCompConfig(b_target={}, max_mult={}, r_eff_min={:?})",
            self.inner.b_target, self.inner.max_mult, self.inner.r_eff_min
        )
    }
}

/// Summary report emitted by `apply_escape_gated_bridge_compensation`.
#[pyclass(
    name = "BridgeCompReport",
    module = "egraph._core",
    frozen,
    from_py_object
)]
#[derive(Debug, Clone, PartialEq)]
pub struct PyBridgeCompReport {
    inner: BridgeCompReport,
}

#[pymethods]
impl PyBridgeCompReport {
    #[getter]
    fn total_bridges(&self) -> usize {
        self.inner.total_bridges
    }

    #[getter]
    fn boosted_bridges(&self) -> usize {
        self.inner.boosted_bridges
    }

    #[getter]
    fn max_applied_mult(&self) -> f64 {
        self.inner.max_applied_mult
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        format!(
            "BridgeCompReport(total_bridges={}, boosted_bridges={}, max_applied_mult={:.4})",
            self.inner.total_bridges, self.inner.boosted_bridges, self.inner.max_applied_mult
        )
    }
}

/// Find all undirected Tarjan cut-edges (bridges) in `graph` via an iterative $O(V + E)$ DFS.
#[pyfunction]
#[pyo3(signature = (graph), text_signature = "(graph)")]
fn find_tarjan_bridges(py: Python<'_>, graph: &PyGraph) -> Vec<PyTarjanBridge> {
    let g = graph.inner();
    let bridges = py.detach(|| nb::find_tarjan_bridges(&*g));
    bridges
        .into_iter()
        .map(|inner| PyTarjanBridge { inner })
        .collect()
}

/// Apply escape-number-gated bridge compensation to `probs` in-place and renormalize total sum.
#[pyfunction]
#[pyo3(
    signature = (probs, graph, *, b_target = StrictF64(0.5), max_mult = StrictF64(12.0)),
    text_signature = "(probs, graph, *, b_target=0.5, max_mult=12.0)"
)]
fn apply_escape_gated_bridge_compensation(
    py: Python<'_>,
    probs: &mut PySparseProbabilities,
    graph: &PyGraph,
    b_target: StrictF64,
    max_mult: StrictF64,
) -> PyResult<PyBridgeCompReport> {
    let g = graph.inner();
    let p_mut = probs.inner_mut();
    let report = py
        .detach(|| nb::apply_escape_gated_bridge_compensation(p_mut, &*g, b_target.0, max_mult.0))
        .map_err(core_error_to_py)?;
    Ok(PyBridgeCompReport { inner: report })
}

/// Apply escape-gated bridge compensation using an explicit `BridgeCompConfig`
/// (including optional `r_eff_min` effective-resistance gating).
#[pyfunction]
#[pyo3(
    signature = (probs, graph, config = None),
    text_signature = "(probs, graph, config=None)"
)]
fn apply_escape_gated_bridge_compensation_with_config(
    py: Python<'_>,
    probs: &mut PySparseProbabilities,
    graph: &PyGraph,
    config: Option<&PyBridgeCompConfig>,
) -> PyResult<PyBridgeCompReport> {
    let cfg = config.map(|c| c.inner).unwrap_or_default();
    cfg.validate().map_err(core_error_to_py)?;
    let g = graph.inner();
    let p_mut = probs.inner_mut();
    let report = py
        .detach(|| nb::apply_escape_gated_bridge_compensation_with_config(p_mut, &*g, &cfg))
        .map_err(core_error_to_py)?;
    Ok(PyBridgeCompReport { inner: report })
}

/// Build escape-number-gated bridge tether weights aligned with `probs.indices()`.
#[pyfunction]
#[pyo3(
    signature = (probs, graph, *, b_thresh = StrictF64(1.0), max_w = StrictF64(1.0)),
    text_signature = "(probs, graph, *, b_thresh=1.0, max_w=1.0)"
)]
fn build_escape_tether_weights<'py>(
    py: Python<'py>,
    probs: &PySparseProbabilities,
    graph: &PyGraph,
    b_thresh: StrictF64,
    max_w: StrictF64,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let g = graph.inner();
    let p = probs.inner();
    let weights = py
        .detach(|| nb::build_escape_tether_weights(p, &*g, b_thresh.0, max_w.0))
        .map_err(core_error_to_py)?;
    Ok(PyArray1::from_vec(py, weights))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTarjanBridge>()?;
    m.add_class::<PyBridgeCompConfig>()?;
    m.add_class::<PyBridgeCompReport>()?;
    m.add_function(wrap_pyfunction!(find_tarjan_bridges, m)?)?;
    m.add_function(wrap_pyfunction!(apply_escape_gated_bridge_compensation, m)?)?;
    m.add_function(wrap_pyfunction!(
        apply_escape_gated_bridge_compensation_with_config,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(build_escape_tether_weights, m)?)?;
    Ok(())
}

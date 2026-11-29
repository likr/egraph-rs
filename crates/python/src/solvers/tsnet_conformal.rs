//! Conformal `TsNetSolver` helpers: `FieldRepulsionKernel`, `MetricAnchorWeighting`,
//! `UnifiedMetricAnchor`, and `extract_1hop_tether_weights`.

use egraph::layout::{
    FieldRepulsionKernel, MetricAnchorWeighting, UnifiedMetricAnchor,
    extract_1hop_tether_weights as core_extract_1hop_tether_weights,
};
use numpy::PyArray1;
use pyo3::prelude::*;

use crate::array_extract::extract_f64_2d;
use crate::csr_graph::PyCsrGraph;
use crate::errors::core_error_to_py;
use crate::ffi_convert::{StrictF64, StrictUsize, extract_u32_1d};
use crate::neighborhood::PySparseProbabilities;
use crate::pivot_distance_extract::{
    PivotDistanceMatrix, extract_hop_distances, extract_pivot_distances_1d_or_2d,
};

/// Radial KL repulsion kernel family for `TsNetSolver`.
#[pyclass(
    name = "FieldRepulsionKernel",
    module = "egraph._core",
    frozen,
    from_py_object
)]
#[derive(Debug, Clone, PartialEq)]
pub struct PyFieldRepulsionKernel {
    pub(super) inner: FieldRepulsionKernel,
}

#[pymethods]
impl PyFieldRepulsionKernel {
    /// Classic Student-t Cauchy kernel `(1 + r^2)^(-1)`.
    #[staticmethod]
    #[pyo3(text_signature = "()")]
    fn cauchy() -> Self {
        Self {
            inner: FieldRepulsionKernel::Cauchy,
        }
    }

    /// Generalized Box-Cox gamma-tail Cauchy kernel `(1 + r^2)^(-gamma)` with `gamma in (0.25, 6.0]`.
    #[staticmethod]
    #[pyo3(signature = (gamma), text_signature = "(gamma)")]
    fn generalized_cauchy(gamma: StrictF64) -> PyResult<Self> {
        let inner = FieldRepulsionKernel::GeneralizedCauchy { gamma: gamma.0 };
        inner.validate().map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    /// Rational screened Cauchy kernel `(1 + r^2)^(-1) * (1 + r^2 / ell^2)^(-1)`.
    #[staticmethod]
    #[pyo3(
        signature = (screen_frac, min_screen = StrictF64(2.0)),
        text_signature = "(screen_frac, min_screen=2.0)"
    )]
    fn screened_cauchy(screen_frac: StrictF64, min_screen: StrictF64) -> PyResult<Self> {
        let inner = FieldRepulsionKernel::ScreenedCauchy {
            screen_frac: screen_frac.0,
            min_screen: min_screen.0,
        };
        inner.validate().map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            FieldRepulsionKernel::Cauchy => "cauchy",
            FieldRepulsionKernel::GeneralizedCauchy { .. } => "generalized_cauchy",
            FieldRepulsionKernel::ScreenedCauchy { .. } => "screened_cauchy",
            _ => "unknown",
        }
    }

    #[getter]
    fn gamma(&self) -> Option<f64> {
        match self.inner {
            FieldRepulsionKernel::GeneralizedCauchy { gamma } => Some(gamma),
            _ => None,
        }
    }

    #[getter]
    fn screen_frac(&self) -> Option<f64> {
        match self.inner {
            FieldRepulsionKernel::ScreenedCauchy { screen_frac, .. } => Some(screen_frac),
            _ => None,
        }
    }

    #[getter]
    fn min_screen(&self) -> Option<f64> {
        match self.inner {
            FieldRepulsionKernel::ScreenedCauchy { min_screen, .. } => Some(min_screen),
            _ => None,
        }
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        match self.inner {
            FieldRepulsionKernel::Cauchy => "FieldRepulsionKernel.cauchy()".to_owned(),
            FieldRepulsionKernel::GeneralizedCauchy { gamma } => {
                format!("FieldRepulsionKernel.generalized_cauchy({gamma})")
            }
            FieldRepulsionKernel::ScreenedCauchy {
                screen_frac,
                min_screen,
            } => format!(
                "FieldRepulsionKernel.screened_cauchy({screen_frac}, min_screen={min_screen})"
            ),
            _ => "FieldRepulsionKernel(<unknown>)".to_owned(),
        }
    }
}

/// Distance weighting rule for `UnifiedMetricAnchor`.
#[pyclass(
    name = "MetricAnchorWeighting",
    module = "egraph._core",
    frozen,
    from_py_object
)]
#[derive(Debug, Clone, PartialEq)]
pub struct PyMetricAnchorWeighting {
    pub(super) inner: MetricAnchorWeighting,
}

#[pymethods]
impl PyMetricAnchorWeighting {
    /// Symmetric inverse-square distance weighting `w(d) = 1 / d^2`.
    #[staticmethod]
    #[pyo3(text_signature = "()")]
    fn balanced_inv_d2() -> Self {
        Self {
            inner: MetricAnchorWeighting::BalancedInvD2,
        }
    }

    /// Pure inverse-power distance weighting `w(d) = 1 / d^power` (`power > 0`).
    #[staticmethod]
    #[pyo3(signature = (power), text_signature = "(power)")]
    fn inverse_power(power: StrictF64) -> PyResult<Self> {
        let inner = MetricAnchorWeighting::InversePower { power: power.0 };
        inner.validate().map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    /// Smoothly distance-gated long-range metric weighting with fixed `d_gate >= 0` and `power > 0`.
    #[staticmethod]
    #[pyo3(signature = (d_gate, power), text_signature = "(d_gate, power)")]
    fn long_range_gated(d_gate: StrictF64, power: StrictF64) -> PyResult<Self> {
        let inner = MetricAnchorWeighting::LongRangeGated {
            d_gate: d_gate.0,
            power: power.0,
        };
        inner.validate().map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    /// Scale-adaptive distance-gated weighting with `d_gate = max(median_frac * median(D_{>0}), 1)`.
    #[staticmethod]
    #[pyo3(signature = (median_frac, power), text_signature = "(median_frac, power)")]
    fn relative_long_range_gated(median_frac: StrictF64, power: StrictF64) -> PyResult<Self> {
        let inner = MetricAnchorWeighting::RelativeLongRangeGated {
            median_frac: median_frac.0,
            power: power.0,
        };
        inner.validate().map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            MetricAnchorWeighting::BalancedInvD2 => "balanced_inv_d2",
            MetricAnchorWeighting::InversePower { .. } => "inverse_power",
            MetricAnchorWeighting::LongRangeGated { .. } => "long_range_gated",
            MetricAnchorWeighting::RelativeLongRangeGated { .. } => "relative_long_range_gated",
            _ => "unknown",
        }
    }

    #[getter]
    fn power(&self) -> Option<f64> {
        match self.inner {
            MetricAnchorWeighting::InversePower { power }
            | MetricAnchorWeighting::LongRangeGated { power, .. }
            | MetricAnchorWeighting::RelativeLongRangeGated { power, .. } => Some(power),
            _ => None,
        }
    }

    #[getter]
    fn d_gate(&self) -> Option<f64> {
        match self.inner {
            MetricAnchorWeighting::LongRangeGated { d_gate, .. } => Some(d_gate),
            _ => None,
        }
    }

    #[getter]
    fn median_frac(&self) -> Option<f64> {
        match self.inner {
            MetricAnchorWeighting::RelativeLongRangeGated { median_frac, .. } => Some(median_frac),
            _ => None,
        }
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        match self.inner {
            MetricAnchorWeighting::BalancedInvD2 => {
                "MetricAnchorWeighting.balanced_inv_d2()".to_owned()
            }
            MetricAnchorWeighting::InversePower { power } => {
                format!("MetricAnchorWeighting.inverse_power({power})")
            }
            MetricAnchorWeighting::LongRangeGated { d_gate, power } => {
                format!("MetricAnchorWeighting.long_range_gated({d_gate}, {power})")
            }
            MetricAnchorWeighting::RelativeLongRangeGated { median_frac, power } => {
                format!("MetricAnchorWeighting.relative_long_range_gated({median_frac}, {power})")
            }
            _ => "MetricAnchorWeighting(<unknown>)".to_owned(),
        }
    }
}

/// Persistent scale-aligned global metric skeleton anchor for conformal `TsNetSolver`.
#[pyclass(
    name = "UnifiedMetricAnchor",
    module = "egraph._core",
    frozen,
    from_py_object
)]
#[derive(Debug, Clone)]
pub struct PyUnifiedMetricAnchor {
    pub(super) inner: UnifiedMetricAnchor,
}

#[pymethods]
impl PyUnifiedMetricAnchor {
    /// Build a `UnifiedMetricAnchor` from integer hop-distance pivot rows (`uint32`/`uint16`/`uint8`).
    #[staticmethod]
    #[pyo3(
        signature = (num_nodes, pivots, pivot_distances, *, num_anchor_pivots = None, weighting = None, soft_eps = StrictF64(1e-4)),
        text_signature = "(num_nodes, pivots, pivot_distances, *, num_anchor_pivots=None, weighting=None, soft_eps=1e-4)"
    )]
    fn from_hop_pivots(
        py: Python<'_>,
        num_nodes: StrictUsize,
        pivots: &Bound<'_, PyAny>,
        pivot_distances: &Bound<'_, PyAny>,
        num_anchor_pivots: Option<StrictUsize>,
        weighting: Option<&PyMetricAnchorWeighting>,
        soft_eps: StrictF64,
    ) -> PyResult<Self> {
        let piv_vec = extract_u32_1d(pivots, "pivots")?;
        let dist_mat = extract_hop_distances(pivot_distances, num_nodes.0, "pivot_distances")?;
        let h = num_anchor_pivots.map(|v| v.0).unwrap_or(piv_vec.len());
        let w = weighting.map(|x| x.inner).unwrap_or_default();
        let n = num_nodes.0;
        let eps = soft_eps.0;
        let inner = py
            .detach(|| match &dist_mat {
                PivotDistanceMatrix::U32(d) => {
                    UnifiedMetricAnchor::from_hop_pivots(n, &piv_vec, d, h, w, eps)
                }
                PivotDistanceMatrix::U16(d) => {
                    UnifiedMetricAnchor::from_hop_pivots_u16(n, &piv_vec, d, h, w, eps)
                }
                PivotDistanceMatrix::U8(d) => {
                    UnifiedMetricAnchor::from_hop_pivots_u8(n, &piv_vec, d, h, w, eps)
                }
                PivotDistanceMatrix::F64(_) => unreachable!(),
            })
            .map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    /// Build a `UnifiedMetricAnchor` from floating-point shortest-path pivot distances (`+inf` unreachable).
    #[staticmethod]
    #[pyo3(
        signature = (num_nodes, pivots, pivot_distances, *, num_anchor_pivots = None, weighting = None, soft_eps = StrictF64(1e-4)),
        text_signature = "(num_nodes, pivots, pivot_distances, *, num_anchor_pivots=None, weighting=None, soft_eps=1e-4)"
    )]
    fn from_f64_pivots(
        py: Python<'_>,
        num_nodes: StrictUsize,
        pivots: &Bound<'_, PyAny>,
        pivot_distances: &Bound<'_, PyAny>,
        num_anchor_pivots: Option<StrictUsize>,
        weighting: Option<&PyMetricAnchorWeighting>,
        soft_eps: StrictF64,
    ) -> PyResult<Self> {
        let piv_vec = extract_u32_1d(pivots, "pivots")?;
        let dist_mat =
            extract_pivot_distances_1d_or_2d(pivot_distances, 0, num_nodes.0, "pivot_distances")?;
        let dist_f64: Vec<f64> = match dist_mat {
            PivotDistanceMatrix::F64(v) => v,
            PivotDistanceMatrix::U32(v) => v
                .into_iter()
                .map(|d| {
                    if d == u32::MAX {
                        f64::INFINITY
                    } else {
                        f64::from(d)
                    }
                })
                .collect(),
            PivotDistanceMatrix::U16(v) => v
                .into_iter()
                .map(|d| {
                    if d == u16::MAX {
                        f64::INFINITY
                    } else {
                        f64::from(d)
                    }
                })
                .collect(),
            PivotDistanceMatrix::U8(v) => v
                .into_iter()
                .map(|d| {
                    if d == u8::MAX {
                        f64::INFINITY
                    } else {
                        f64::from(d)
                    }
                })
                .collect(),
        };
        let h = num_anchor_pivots.map(|v| v.0).unwrap_or(piv_vec.len());
        let w = weighting.map(|x| x.inner).unwrap_or_default();
        let n = num_nodes.0;
        let eps = soft_eps.0;
        let inner = py
            .detach(|| UnifiedMetricAnchor::from_f64_pivots(n, &piv_vec, &dist_f64, h, w, eps))
            .map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    /// Build a `UnifiedMetricAnchor` from a 2D `(num_nodes, dim)` continuous embedding array.
    #[staticmethod]
    #[pyo3(
        signature = (embedding, pivots, *, num_anchor_pivots = None, min_dist = StrictF64(1e-4), power = StrictF64(2.0), soft_eps = StrictF64(1e-4)),
        text_signature = "(embedding, pivots, *, num_anchor_pivots=None, min_dist=1e-4, power=2.0, soft_eps=1e-4)"
    )]
    fn from_embedding_pivots(
        py: Python<'_>,
        embedding: &Bound<'_, PyAny>,
        pivots: &Bound<'_, PyAny>,
        num_anchor_pivots: Option<StrictUsize>,
        min_dist: StrictF64,
        power: StrictF64,
        soft_eps: StrictF64,
    ) -> PyResult<Self> {
        let (flat, n, dim) = extract_f64_2d(embedding, "embedding")?;
        let piv_vec = extract_u32_1d(pivots, "pivots")?;
        let h = num_anchor_pivots.map(|v| v.0).unwrap_or(piv_vec.len());
        let inner = py
            .detach(|| {
                UnifiedMetricAnchor::from_embedding_pivots(
                    n, dim, &flat, &piv_vec, h, min_dist.0, power.0, soft_eps.0,
                )
            })
            .map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    #[getter]
    fn num_nodes(&self) -> usize {
        self.inner.num_nodes()
    }

    #[getter]
    fn pivots<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        PyArray1::from_slice(py, self.inner.pivots())
    }

    #[getter]
    fn pivot_distances<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        PyArray1::from_slice(py, self.inner.pivot_distances())
    }

    #[getter]
    fn weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        PyArray1::from_slice(py, self.inner.weights())
    }

    #[getter]
    fn soft_eps(&self) -> f64 {
        self.inner.soft_eps()
    }

    #[getter]
    fn scale_alpha(&self) -> f64 {
        self.inner.scale_alpha()
    }

    #[getter]
    fn sum_wd2(&self) -> f64 {
        self.inner.sum_wd2()
    }

    #[getter]
    fn active_fraction(&self) -> f64 {
        self.inner.active_fraction()
    }

    fn __repr__(&self) -> String {
        format!(
            "UnifiedMetricAnchor(num_nodes={}, num_pivots={}, active_fraction={:.4})",
            self.inner.num_nodes(),
            self.inner.pivots().len(),
            self.inner.active_fraction()
        )
    }
}

/// Compute continuous degree-normalized 1-hop slack-tether weights aligned with `probs.indices()`.
#[pyfunction]
#[pyo3(
    signature = (graph, probs, *, degree_exponent = StrictF64(0.0)),
    text_signature = "(graph, probs, *, degree_exponent=0.0)"
)]
pub fn extract_1hop_tether_weights<'py>(
    py: Python<'py>,
    graph: &PyCsrGraph,
    probs: &PySparseProbabilities,
    degree_exponent: StrictF64,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let g = graph.inner();
    let p = probs.inner();
    let exp = degree_exponent.0;
    let weights = py
        .detach(|| core_extract_1hop_tether_weights(&*g, p, exp))
        .map_err(core_error_to_py)?;
    Ok(PyArray1::from_vec(py, weights))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyFieldRepulsionKernel>()?;
    m.add_class::<PyMetricAnchorWeighting>()?;
    m.add_class::<PyUnifiedMetricAnchor>()?;
    m.add_function(wrap_pyfunction!(extract_1hop_tether_weights, m)?)?;
    Ok(())
}

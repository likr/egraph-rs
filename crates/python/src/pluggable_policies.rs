//! Explicit pluggable policy classes for `egraph._core`.
//!
//! Each class corresponds 1-to-1 with a Rust core policy enum, validating inputs fail-fast
//! on construction with zero runtime auto-tuning or silent fallback.

use egraph::layout::TwoHopRefinerStrategy;
use egraph::linalg::LayoutNormalization;
use egraph::neighborhood::{Hop2Budget, OneHopWeightingMode, RerankSearchMode};
use pyo3::prelude::*;

pub(crate) use crate::pluggable_fft_policies::{
    PyIbFftGridPolicy, PyKernelCompensationPolicy, PyKernelSofteningPolicy,
};

use crate::errors::core_error_to_py;
use crate::ffi_convert::{StrictF64, StrictUsize};

/// Explicit per-vertex 2-hop probability mass budget policy for `TsNetSolver`.
#[pyclass(name = "Hop2Budget", module = "egraph._core", frozen, from_py_object)]
#[derive(Debug, Clone, PartialEq)]
pub struct PyHop2Budget {
    pub(crate) inner: Hop2Budget,
}

#[pymethods]
impl PyHop2Budget {
    /// Leave 2-hop mass uncapped (`Hop2Budget::Uncapped`).
    #[staticmethod]
    #[pyo3(text_signature = "()")]
    fn uncapped() -> Self {
        Self {
            inner: Hop2Budget::Uncapped,
        }
    }

    /// Cap per-vertex 2-hop probability mass at `alpha` in `[0.0, 1.0)` (`Hop2Budget::Capped`).
    #[staticmethod]
    #[pyo3(signature = (alpha), text_signature = "(alpha)")]
    fn capped(alpha: StrictF64) -> PyResult<Self> {
        let inner = Hop2Budget::Capped { alpha: alpha.0 };
        inner.validate().map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    /// Fix per-vertex 2-hop probability mass to exactly `alpha` in `[0.0, 1.0)` (`Hop2Budget::Pure`).
    #[staticmethod]
    #[pyo3(signature = (alpha), text_signature = "(alpha)")]
    fn pure(alpha: StrictF64) -> PyResult<Self> {
        let inner = Hop2Budget::Pure { alpha: alpha.0 };
        inner.validate().map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            Hop2Budget::Uncapped => "uncapped",
            Hop2Budget::Capped { .. } => "capped",
            Hop2Budget::Pure { .. } => "pure",
            _ => "unknown",
        }
    }

    #[getter]
    fn alpha(&self) -> Option<f64> {
        match self.inner {
            Hop2Budget::Capped { alpha } | Hop2Budget::Pure { alpha } => Some(alpha),
            _ => None,
        }
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        match self.inner {
            Hop2Budget::Uncapped => "Hop2Budget.uncapped()".to_owned(),
            Hop2Budget::Capped { alpha } => format!("Hop2Budget.capped({alpha})"),
            Hop2Budget::Pure { alpha } => format!("Hop2Budget.pure({alpha})"),
            _ => "Hop2Budget(<unknown>)".to_owned(),
        }
    }
}

/// Explicit 1-hop edge weighting policy for row-normalized 1+2-hop affinities.
#[pyclass(
    name = "OneHopWeightingMode",
    module = "egraph._core",
    frozen,
    from_py_object
)]
#[derive(Debug, Clone, PartialEq)]
pub struct PyOneHopWeightingMode {
    pub(crate) inner: OneHopWeightingMode,
}

#[pymethods]
impl PyOneHopWeightingMode {
    /// Uniform 1-hop edge weights (`1.0`).
    #[staticmethod]
    #[pyo3(text_signature = "()")]
    fn uniform() -> Self {
        Self {
            inner: OneHopWeightingMode::Uniform,
        }
    }

    /// Symmetric endpoint degree-normalized weights `(deg(u) * deg(v))^(-exp)`.
    #[staticmethod]
    #[pyo3(signature = (exp = StrictF64(0.5)), text_signature = "(exp=0.5)")]
    fn endpoint_sym_norm(exp: StrictF64) -> PyResult<Self> {
        let inner = OneHopWeightingMode::EndpointSymNorm { exp: exp.0 };
        inner.validate().map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            OneHopWeightingMode::Uniform => "uniform",
            OneHopWeightingMode::EndpointSymNorm { .. } => "endpoint_sym_norm",
            _ => "unknown",
        }
    }

    #[getter]
    fn exp(&self) -> Option<f64> {
        match self.inner {
            OneHopWeightingMode::EndpointSymNorm { exp } => Some(exp),
            _ => None,
        }
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        match self.inner {
            OneHopWeightingMode::Uniform => "OneHopWeightingMode.uniform()".to_owned(),
            OneHopWeightingMode::EndpointSymNorm { exp } => {
                format!("OneHopWeightingMode.endpoint_sym_norm({exp})")
            }
            _ => "OneHopWeightingMode(<unknown>)".to_owned(),
        }
    }
}

/// Explicit 2-hop topological neighborhood strategy for `SpatialIntruderRefiner`.
#[pyclass(
    name = "TwoHopRefinerStrategy",
    module = "egraph._core",
    frozen,
    from_py_object
)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PyTwoHopRefinerStrategy {
    pub(crate) inner: TwoHopRefinerStrategy,
}

#[pymethods]
impl PyTwoHopRefinerStrategy {
    /// Materialize the exact non-hub 2-hop CSR excluding bridge vertices with degree strictly above `non_hub_degree_threshold`.
    #[staticmethod]
    #[pyo3(
        signature = (non_hub_degree_threshold = Some(StrictUsize(64))),
        text_signature = "(non_hub_degree_threshold=64)"
    )]
    fn exact_non_hub_csr(non_hub_degree_threshold: Option<StrictUsize>) -> PyResult<Self> {
        let inner = TwoHopRefinerStrategy::ExactNonHubCsr {
            non_hub_degree_threshold: non_hub_degree_threshold.map(|v| v.0),
        };
        inner.validate().map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    /// Sample up to `max_2hop_per_node` 2-hop pairs per vertex without materializing a full 2-hop CSR.
    #[staticmethod]
    #[pyo3(
        signature = (max_2hop_per_node = StrictUsize(32), *, non_hub_degree_threshold = Some(StrictUsize(64))),
        text_signature = "(max_2hop_per_node=32, *, non_hub_degree_threshold=64)"
    )]
    fn sampled_capped(
        max_2hop_per_node: StrictUsize,
        non_hub_degree_threshold: Option<StrictUsize>,
    ) -> PyResult<Self> {
        let inner = TwoHopRefinerStrategy::SampledCapped {
            max_2hop_per_node: max_2hop_per_node.0,
            non_hub_degree_threshold: non_hub_degree_threshold.map(|v| v.0),
        };
        inner.validate().map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    /// Disable 2-hop extraction and masking (treat only 1-hop edges as topological neighbors).
    #[staticmethod]
    #[pyo3(text_signature = "()")]
    fn one_hop_only() -> Self {
        Self {
            inner: TwoHopRefinerStrategy::OneHopOnly,
        }
    }

    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            TwoHopRefinerStrategy::ExactNonHubCsr { .. } => "exact_non_hub_csr",
            TwoHopRefinerStrategy::SampledCapped { .. } => "sampled_capped",
            TwoHopRefinerStrategy::OneHopOnly => "one_hop_only",
            _ => "unknown",
        }
    }

    #[getter]
    fn max_2hop_per_node(&self) -> Option<usize> {
        match self.inner {
            TwoHopRefinerStrategy::SampledCapped {
                max_2hop_per_node, ..
            } => Some(max_2hop_per_node),
            _ => None,
        }
    }

    #[getter]
    fn non_hub_degree_threshold(&self) -> Option<usize> {
        match self.inner {
            TwoHopRefinerStrategy::ExactNonHubCsr {
                non_hub_degree_threshold,
            }
            | TwoHopRefinerStrategy::SampledCapped {
                non_hub_degree_threshold,
                ..
            } => non_hub_degree_threshold,
            _ => None,
        }
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        match self.inner {
            TwoHopRefinerStrategy::ExactNonHubCsr {
                non_hub_degree_threshold,
            } => format!(
                "TwoHopRefinerStrategy.exact_non_hub_csr(non_hub_degree_threshold={non_hub_degree_threshold:?})"
            ),
            TwoHopRefinerStrategy::SampledCapped {
                max_2hop_per_node,
                non_hub_degree_threshold,
            } => format!(
                "TwoHopRefinerStrategy.sampled_capped({max_2hop_per_node}, non_hub_degree_threshold={non_hub_degree_threshold:?})"
            ),
            TwoHopRefinerStrategy::OneHopOnly => "TwoHopRefinerStrategy.one_hop_only()".to_owned(),
            _ => "TwoHopRefinerStrategy(<unknown>)".to_owned(),
        }
    }
}

/// Explicit nearest-neighbor candidate search mode for spectral coordinate reranking.
#[pyclass(
    name = "RerankSearchMode",
    module = "egraph._core",
    frozen,
    from_py_object
)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PyRerankSearchMode {
    pub(crate) inner: RerankSearchMode,
}

#[pymethods]
impl PyRerankSearchMode {
    /// Exact full-dimensional Euclidean scan over all vertices.
    #[staticmethod]
    #[pyo3(text_signature = "()")]
    fn exact() -> Self {
        Self {
            inner: RerankSearchMode::Exact,
        }
    }

    /// Two-stage coarse `StaticKdTree` over leading `coarse_dim` coordinates + exact reranking of `rerank_factor * k` candidates.
    #[staticmethod]
    #[pyo3(
        signature = (coarse_dim = StrictUsize(10), rerank_factor = StrictUsize(16)),
        text_signature = "(coarse_dim=10, rerank_factor=16)"
    )]
    fn kdtree(coarse_dim: StrictUsize, rerank_factor: StrictUsize) -> PyResult<Self> {
        let inner = RerankSearchMode::KdTree {
            coarse_dim: coarse_dim.0,
            rerank_factor: rerank_factor.0,
        };
        inner.validate().map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            RerankSearchMode::Exact => "exact",
            RerankSearchMode::KdTree { .. } => "kdtree",
            _ => "unknown",
        }
    }

    #[getter]
    fn coarse_dim(&self) -> Option<usize> {
        match self.inner {
            RerankSearchMode::KdTree { coarse_dim, .. } => Some(coarse_dim),
            _ => None,
        }
    }

    #[getter]
    fn rerank_factor(&self) -> Option<usize> {
        match self.inner {
            RerankSearchMode::KdTree { rerank_factor, .. } => Some(rerank_factor),
            _ => None,
        }
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        match self.inner {
            RerankSearchMode::Exact => "RerankSearchMode.exact()".to_owned(),
            RerankSearchMode::KdTree {
                coarse_dim,
                rerank_factor,
            } => format!(
                "RerankSearchMode.kdtree(coarse_dim={coarse_dim}, rerank_factor={rerank_factor})"
            ),
            _ => "RerankSearchMode(<unknown>)".to_owned(),
        }
    }
}

/// Explicit 2D coordinate normalization strategy (`LayoutNormalization`).
#[pyclass(
    name = "LayoutNormalization",
    module = "egraph._core",
    frozen,
    from_py_object
)]
#[derive(Debug, Clone, PartialEq)]
pub struct PyLayoutNormalization {
    pub(crate) inner: LayoutNormalization,
}

#[pymethods]
impl PyLayoutNormalization {
    /// Leave coordinates untouched (`LayoutNormalization::None`).
    #[staticmethod]
    #[pyo3(text_signature = "()")]
    fn none() -> Self {
        Self {
            inner: LayoutNormalization::None,
        }
    }

    /// Center and isotropically scale so RMS coordinate std equals `target_std`.
    #[staticmethod]
    #[pyo3(signature = (target_std = StrictF64(1.0)), text_signature = "(target_std=1.0)")]
    fn isotropic_std(target_std: StrictF64) -> PyResult<Self> {
        let inner = LayoutNormalization::IsotropicStd {
            target_std: target_std.0,
        };
        inner.validate().map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    /// Robust radial quantile centering and isotropic scaling.
    #[staticmethod]
    #[pyo3(
        signature = (quantile = StrictF64(0.95), target_std = StrictF64(1.0)),
        text_signature = "(quantile=0.95, target_std=1.0)"
    )]
    fn robust_quantile(quantile: StrictF64, target_std: StrictF64) -> PyResult<Self> {
        let inner = LayoutNormalization::RobustQuantile {
            quantile: quantile.0,
            target_std: target_std.0,
        };
        inner.validate().map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    /// Per-axis robust quantile centering and scaling (whitening extreme axis aspect ratios).
    #[staticmethod]
    #[pyo3(
        signature = (quantile = StrictF64(0.95), target_std = StrictF64(1.0)),
        text_signature = "(quantile=0.95, target_std=1.0)"
    )]
    fn per_axis_robust_quantile(quantile: StrictF64, target_std: StrictF64) -> PyResult<Self> {
        let inner = LayoutNormalization::PerAxisRobustQuantile {
            quantile: quantile.0,
            target_std: target_std.0,
        };
        inner.validate().map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            LayoutNormalization::None => "none",
            LayoutNormalization::IsotropicStd { .. } => "isotropic_std",
            LayoutNormalization::RobustQuantile { .. } => "robust_quantile",
            LayoutNormalization::PerAxisRobustQuantile { .. } => "per_axis_robust_quantile",
            _ => "unknown",
        }
    }

    #[getter]
    fn target_std(&self) -> Option<f64> {
        match self.inner {
            LayoutNormalization::IsotropicStd { target_std }
            | LayoutNormalization::RobustQuantile { target_std, .. }
            | LayoutNormalization::PerAxisRobustQuantile { target_std, .. } => Some(target_std),
            _ => None,
        }
    }

    #[getter]
    fn quantile(&self) -> Option<f64> {
        match self.inner {
            LayoutNormalization::RobustQuantile { quantile, .. }
            | LayoutNormalization::PerAxisRobustQuantile { quantile, .. } => Some(quantile),
            _ => None,
        }
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        match self.inner {
            LayoutNormalization::None => "LayoutNormalization.none()".to_owned(),
            LayoutNormalization::IsotropicStd { target_std } => {
                format!("LayoutNormalization.isotropic_std({target_std})")
            }
            LayoutNormalization::RobustQuantile {
                quantile,
                target_std,
            } => format!(
                "LayoutNormalization.robust_quantile(quantile={quantile}, target_std={target_std})"
            ),
            LayoutNormalization::PerAxisRobustQuantile {
                quantile,
                target_std,
            } => format!(
                "LayoutNormalization.per_axis_robust_quantile(quantile={quantile}, target_std={target_std})"
            ),
            _ => "LayoutNormalization(<unknown>)".to_owned(),
        }
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyHop2Budget>()?;
    m.add_class::<PyOneHopWeightingMode>()?;
    m.add_class::<PyTwoHopRefinerStrategy>()?;
    m.add_class::<PyRerankSearchMode>()?;
    m.add_class::<PyLayoutNormalization>()?;
    crate::pluggable_fft_policies::register(m)?;
    Ok(())
}

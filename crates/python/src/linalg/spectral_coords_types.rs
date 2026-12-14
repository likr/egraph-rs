//! Filter, configuration, and report classes for `SpectralCoords`.

use egraph::linalg::{SpectralCoordsConfig, SpectralCoordsReport, SpectralFilter};
use numpy::PyArray1;
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::PyKeyError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::errors::core_error_to_py;
use crate::ffi_convert::{StrictF64, StrictUsize};

const REPORT_KEYS: [&str; 7] = [
    "num_nodes",
    "requested_modes",
    "used_modes",
    "lambdas_used",
    "filter_weights",
    "raw_one_hop_median",
    "applied_scale",
];

/// Spectral eigenvalue weighting filter applied to smallest nontrivial eigenpairs of `L_sym`.
#[pyclass(
    name = "SpectralFilter",
    module = "egraph._core",
    frozen,
    from_py_object
)]
#[derive(Debug, Clone, PartialEq)]
pub struct PySpectralFilter {
    pub(super) inner: SpectralFilter,
}

#[pymethods]
impl PySpectralFilter {
    /// Koren (2005) generalized eigenvectors: `w_k = 1.0`.
    #[staticmethod]
    #[pyo3(text_signature = "()")]
    fn koren() -> Self {
        Self {
            inner: SpectralFilter::Koren,
        }
    }

    /// Truncated effective resistance (RDMDS): `w_k = lambda_k^(-1/2)`.
    #[staticmethod]
    #[pyo3(text_signature = "()")]
    fn resistance() -> Self {
        Self {
            inner: SpectralFilter::Resistance,
        }
    }

    /// Fractional regularized biharmonic (BFSR): `w_k = (lambda_k^alpha + c_tau * lambda_1)^(-1/2)`.
    #[staticmethod]
    #[pyo3(signature = (alpha, c_tau), text_signature = "(alpha, c_tau)")]
    fn biharmonic_fractional(alpha: StrictF64, c_tau: StrictF64) -> PyResult<Self> {
        let inner = SpectralFilter::BiharmonicFractional {
            alpha: alpha.0,
            c_tau: c_tau.0,
        };
        inner.validate().map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    /// Discrete-time normalized Laplacian heat/diffusion map: `w_k = exp(-time * lambda_k)`.
    #[staticmethod]
    #[pyo3(signature = (time), text_signature = "(time)")]
    fn diffusion_map(time: StrictF64) -> PyResult<Self> {
        let inner = SpectralFilter::DiffusionMap { time: time.0 };
        inner.validate().map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    /// Variant tag (`"koren"`, `"resistance"`, `"biharmonic_fractional"`, `"diffusion_map"`).
    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            SpectralFilter::Koren => "koren",
            SpectralFilter::Resistance => "resistance",
            SpectralFilter::BiharmonicFractional { .. } => "biharmonic_fractional",
            SpectralFilter::DiffusionMap { .. } => "diffusion_map",
            _ => "unknown",
        }
    }

    /// Fractional exponent `alpha` for `biharmonic_fractional` filters, else `None`.
    #[getter]
    fn alpha(&self) -> Option<f64> {
        match self.inner {
            SpectralFilter::BiharmonicFractional { alpha, .. } => Some(alpha),
            _ => None,
        }
    }

    /// Regularization constant `c_tau` for `biharmonic_fractional` filters, else `None`.
    #[getter]
    fn c_tau(&self) -> Option<f64> {
        match self.inner {
            SpectralFilter::BiharmonicFractional { c_tau, .. } => Some(c_tau),
            _ => None,
        }
    }

    /// Diffusion time `time` for `diffusion_map` filters, else `None`.
    #[getter]
    fn time(&self) -> Option<f64> {
        match self.inner {
            SpectralFilter::DiffusionMap { time } => Some(time),
            _ => None,
        }
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        match self.inner {
            SpectralFilter::Koren => "SpectralFilter.koren()".to_owned(),
            SpectralFilter::Resistance => "SpectralFilter.resistance()".to_owned(),
            SpectralFilter::BiharmonicFractional { alpha, c_tau } => {
                format!("SpectralFilter.biharmonic_fractional(alpha={alpha}, c_tau={c_tau})")
            }
            SpectralFilter::DiffusionMap { time } => {
                format!("SpectralFilter.diffusion_map({time})")
            }
            _ => "SpectralFilter(<unknown>)".to_owned(),
        }
    }
}

/// Configuration for `SpectralCoords.from_eigenpairs`.
#[pyclass(name = "SpectralCoordsConfig", module = "egraph._core", from_py_object)]
#[derive(Debug, Clone, PartialEq)]
pub struct PySpectralCoordsConfig {
    pub(super) inner: SpectralCoordsConfig,
}

#[pymethods]
impl PySpectralCoordsConfig {
    /// Construct and validate a `SpectralCoordsConfig`.
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (
            num_modes = StrictUsize(SpectralCoordsConfig::default().num_modes),
            filter = None,
            zero_tol = StrictF64(SpectralCoordsConfig::default().zero_tol),
            eps = StrictF64(SpectralCoordsConfig::default().eps),
            apply_deg_inv_sqrt = SpectralCoordsConfig::default().apply_deg_inv_sqrt,
            include_trivial_mode = SpectralCoordsConfig::default().include_trivial_mode,
            scale_one_hop_median = SpectralCoordsConfig::default().scale_one_hop_median,
        ),
        text_signature = "(num_modes=8, filter=None, zero_tol=1e-8, eps=1e-9, apply_deg_inv_sqrt=True, include_trivial_mode=False, scale_one_hop_median=False)"
    )]
    fn new(
        num_modes: StrictUsize,
        filter: Option<&PySpectralFilter>,
        zero_tol: StrictF64,
        eps: StrictF64,
        apply_deg_inv_sqrt: bool,
        include_trivial_mode: bool,
        scale_one_hop_median: bool,
    ) -> PyResult<Self> {
        let mut inner = SpectralCoordsConfig::new()
            .with_num_modes(num_modes.0)
            .with_zero_tol(zero_tol.0)
            .with_eps(eps.0)
            .with_apply_deg_inv_sqrt(apply_deg_inv_sqrt)
            .with_include_trivial_mode(include_trivial_mode)
            .with_scale_one_hop_median(scale_one_hop_median);
        if let Some(f) = filter {
            inner = inner.with_filter(f.inner.clone());
        }
        inner.validate().map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    /// Maximum number of spectral modes to retain.
    #[getter]
    fn num_modes(&self) -> usize {
        self.inner.num_modes
    }

    #[setter]
    fn set_num_modes(&mut self, value: StrictUsize) -> PyResult<()> {
        let candidate = self.inner.clone().with_num_modes(value.0);
        candidate.validate().map_err(core_error_to_py)?;
        self.inner = candidate;
        Ok(())
    }

    /// Return a copy with updated `num_modes`.
    #[pyo3(signature = (num_modes), text_signature = "($self, num_modes)")]
    fn with_num_modes(&self, num_modes: StrictUsize) -> PyResult<Self> {
        let candidate = self.inner.clone().with_num_modes(num_modes.0);
        candidate.validate().map_err(core_error_to_py)?;
        Ok(Self { inner: candidate })
    }

    /// Spectral eigenvalue weighting filter.
    #[getter]
    fn filter(&self) -> PySpectralFilter {
        PySpectralFilter {
            inner: self.inner.filter.clone(),
        }
    }

    #[setter]
    fn set_filter(&mut self, value: &PySpectralFilter) -> PyResult<()> {
        let candidate = self.inner.clone().with_filter(value.inner.clone());
        candidate.validate().map_err(core_error_to_py)?;
        self.inner = candidate;
        Ok(())
    }

    /// Return a copy with updated `filter`.
    #[pyo3(signature = (filter), text_signature = "($self, filter)")]
    fn with_filter(&self, filter: &PySpectralFilter) -> PyResult<Self> {
        let candidate = self.inner.clone().with_filter(filter.inner.clone());
        candidate.validate().map_err(core_error_to_py)?;
        Ok(Self { inner: candidate })
    }

    /// Threshold below which eigenvalues are skipped as zero/trivial modes.
    #[getter]
    fn zero_tol(&self) -> f64 {
        self.inner.zero_tol
    }

    #[setter]
    fn set_zero_tol(&mut self, value: StrictF64) -> PyResult<()> {
        let candidate = self.inner.clone().with_zero_tol(value.0);
        candidate.validate().map_err(core_error_to_py)?;
        self.inner = candidate;
        Ok(())
    }

    /// Return a copy with updated `zero_tol`.
    #[pyo3(signature = (zero_tol), text_signature = "($self, zero_tol)")]
    fn with_zero_tol(&self, zero_tol: StrictF64) -> PyResult<Self> {
        let candidate = self.inner.clone().with_zero_tol(zero_tol.0);
        candidate.validate().map_err(core_error_to_py)?;
        Ok(Self { inner: candidate })
    }

    /// Positive eigenvalue floor for inverse-power filters.
    #[getter]
    fn eps(&self) -> f64 {
        self.inner.eps
    }

    #[setter]
    fn set_eps(&mut self, value: StrictF64) -> PyResult<()> {
        let candidate = self.inner.clone().with_eps(value.0);
        candidate.validate().map_err(core_error_to_py)?;
        self.inner = candidate;
        Ok(())
    }

    /// Return a copy with updated `eps`.
    #[pyo3(signature = (eps), text_signature = "($self, eps)")]
    fn with_eps(&self, eps: StrictF64) -> PyResult<Self> {
        let candidate = self.inner.clone().with_eps(eps.0);
        candidate.validate().map_err(core_error_to_py)?;
        Ok(Self { inner: candidate })
    }

    /// Whether `D^(-1/2)` degree normalization is applied to eigenvectors.
    #[getter]
    fn apply_deg_inv_sqrt(&self) -> bool {
        self.inner.apply_deg_inv_sqrt
    }

    #[setter]
    fn set_apply_deg_inv_sqrt(&mut self, value: bool) {
        self.inner.apply_deg_inv_sqrt = value;
    }

    /// Return a copy with updated `apply_deg_inv_sqrt`.
    #[pyo3(signature = (apply_deg_inv_sqrt), text_signature = "($self, apply_deg_inv_sqrt)")]
    fn with_apply_deg_inv_sqrt(&self, apply_deg_inv_sqrt: bool) -> Self {
        Self {
            inner: self
                .inner
                .clone()
                .with_apply_deg_inv_sqrt(apply_deg_inv_sqrt),
        }
    }

    /// Whether modes with `lambda_k <= zero_tol` are retained.
    #[getter]
    fn include_trivial_mode(&self) -> bool {
        self.inner.include_trivial_mode
    }

    #[setter]
    fn set_include_trivial_mode(&mut self, value: bool) {
        self.inner.include_trivial_mode = value;
    }

    /// Return a copy with updated `include_trivial_mode`.
    #[pyo3(signature = (include_trivial_mode), text_signature = "($self, include_trivial_mode)")]
    fn with_include_trivial_mode(&self, include_trivial_mode: bool) -> Self {
        Self {
            inner: self
                .inner
                .clone()
                .with_include_trivial_mode(include_trivial_mode),
        }
    }

    /// Whether coordinates are rescaled so the median 1-hop edge length equals `1.0`.
    #[getter]
    fn scale_one_hop_median(&self) -> bool {
        self.inner.scale_one_hop_median
    }

    #[setter]
    fn set_scale_one_hop_median(&mut self, value: bool) {
        self.inner.scale_one_hop_median = value;
    }

    /// Return a copy with updated `scale_one_hop_median`.
    #[pyo3(signature = (scale_one_hop_median), text_signature = "($self, scale_one_hop_median)")]
    fn with_scale_one_hop_median(&self, scale_one_hop_median: bool) -> Self {
        Self {
            inner: self
                .inner
                .clone()
                .with_scale_one_hop_median(scale_one_hop_median),
        }
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        format!(
            "SpectralCoordsConfig(num_modes={}, filter={}, zero_tol={:.3e}, eps={:.3e}, apply_deg_inv_sqrt={}, include_trivial_mode={}, scale_one_hop_median={})",
            self.inner.num_modes,
            PySpectralFilter {
                inner: self.inner.filter.clone()
            }
            .__repr__(),
            self.inner.zero_tol,
            self.inner.eps,
            self.inner.apply_deg_inv_sqrt,
            self.inner.include_trivial_mode,
            self.inner.scale_one_hop_median,
        )
    }
}

/// Summary diagnostics produced when constructing `SpectralCoords`.
#[pyclass(
    name = "SpectralCoordsReport",
    module = "egraph._core",
    frozen,
    from_py_object
)]
#[derive(Debug, Clone)]
pub struct PySpectralCoordsReport {
    pub(super) inner: SpectralCoordsReport,
}

impl PySpectralCoordsReport {
    fn lookup(&self, py: Python<'_>, key: &str) -> PyResult<Option<Py<PyAny>>> {
        match key {
            "num_nodes" => Ok(Some(self.inner.num_nodes.into_py_any(py)?)),
            "requested_modes" => Ok(Some(self.inner.requested_modes.into_py_any(py)?)),
            "used_modes" => Ok(Some(self.inner.used_modes.into_py_any(py)?)),
            "lambdas_used" => Ok(Some(self.lambdas_used(py).into_any().unbind())),
            "filter_weights" => Ok(Some(self.filter_weights(py).into_any().unbind())),
            "raw_one_hop_median" => Ok(Some(self.inner.raw_one_hop_median.into_py_any(py)?)),
            "applied_scale" => Ok(Some(self.inner.applied_scale.into_py_any(py)?)),
            _ => Ok(None),
        }
    }
}

#[pymethods]
impl PySpectralCoordsReport {
    /// Number of graph vertices.
    #[getter]
    fn num_nodes(&self) -> usize {
        self.inner.num_nodes
    }

    /// Number of spectral modes requested via configuration.
    #[getter]
    fn requested_modes(&self) -> usize {
        self.inner.requested_modes
    }

    /// Number of spectral modes actually retained in `coords`.
    #[getter]
    fn used_modes(&self) -> usize {
        self.inner.used_modes
    }

    /// Eigenvalues corresponding to the retained modes.
    #[getter]
    fn lambdas_used<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.lambdas_used)
    }

    /// Filter weights applied to the retained modes.
    #[getter]
    fn filter_weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.filter_weights)
    }

    /// Pre-scaling median 1-hop Euclidean length when `scale_one_hop_median` is enabled.
    #[getter]
    fn raw_one_hop_median(&self) -> Option<f64> {
        self.inner.raw_one_hop_median
    }

    /// Multiplicative coordinate scale factor applied (`1.0` when unscaled).
    #[getter]
    fn applied_scale(&self) -> f64 {
        self.inner.applied_scale
    }

    /// Return all report fields as a Python dictionary.
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        for k in REPORT_KEYS {
            if let Some(v) = self.lookup(py, k)? {
                d.set_item(k, v)?;
            }
        }
        Ok(d.unbind())
    }

    /// Return ordered field keys for dictionary compatibility.
    fn keys(&self) -> Vec<&'static str> {
        REPORT_KEYS.to_vec()
    }

    fn __getitem__(&self, py: Python<'_>, key: &str) -> PyResult<Py<PyAny>> {
        self.lookup(py, key)?
            .ok_or_else(|| PyKeyError::new_err(key.to_owned()))
    }

    fn __contains__(&self, key: &str) -> bool {
        REPORT_KEYS.contains(&key)
    }

    fn __repr__(&self) -> String {
        format!(
            "SpectralCoordsReport(num_nodes={}, requested_modes={}, used_modes={}, applied_scale={:.6})",
            self.inner.num_nodes,
            self.inner.requested_modes,
            self.inner.used_modes,
            self.inner.applied_scale,
        )
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySpectralFilter>()?;
    m.add_class::<PySpectralCoordsConfig>()?;
    m.add_class::<PySpectralCoordsReport>()?;
    Ok(())
}

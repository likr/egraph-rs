//! Frozen telemetry and stage configuration classes shared by tsNET and t-FDP bindings.

use egraph::layout::{FieldFftStats, TsNetStage};
use egraph::spatial::{FitFieldStats, IbFftConfig, InterpolationOrder};
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::PyKeyError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::errors::core_error_to_py;
use crate::ffi_convert::{StrictF64, StrictUsize};
use crate::pluggable_policies::PyHop2Budget;

/// Telemetry counters from the most recent interpolation-based FFT field evaluation.
#[pyclass(
    name = "FitFieldStats",
    module = "egraph._core",
    frozen,
    from_py_object
)]
#[derive(Debug, Clone)]
pub struct PyFitFieldStats {
    pub(crate) particle_forward_ffts: u64,
    pub(crate) kernel_forward_ffts: u64,
    pub(crate) inverse_ffts: u64,
    pub(crate) total_fft_2d_calls: u64,
    pub(crate) kernel_cache_hits: u64,
}

impl PyFitFieldStats {
    pub(crate) fn from_fit(st: &FitFieldStats) -> Self {
        Self {
            particle_forward_ffts: st.particle_forward_ffts,
            kernel_forward_ffts: st.kernel_forward_ffts,
            inverse_ffts: st.inverse_ffts,
            total_fft_2d_calls: st.total_fft_2d_calls,
            kernel_cache_hits: st.kernel_cache_hits,
        }
    }
}

#[pymethods]
impl PyFitFieldStats {
    #[getter]
    fn particle_forward_ffts(&self) -> u64 {
        self.particle_forward_ffts
    }

    #[getter]
    fn kernel_forward_ffts(&self) -> u64 {
        self.kernel_forward_ffts
    }

    #[getter]
    fn inverse_ffts(&self) -> u64 {
        self.inverse_ffts
    }

    #[getter]
    fn total_fft_2d_calls(&self) -> u64 {
        self.total_fft_2d_calls
    }

    #[getter]
    fn kernel_cache_hits(&self) -> u64 {
        self.kernel_cache_hits
    }

    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item("particle_forward_ffts", self.particle_forward_ffts)?;
        d.set_item("kernel_forward_ffts", self.kernel_forward_ffts)?;
        d.set_item("inverse_ffts", self.inverse_ffts)?;
        d.set_item("total_fft_2d_calls", self.total_fft_2d_calls)?;
        d.set_item("kernel_cache_hits", self.kernel_cache_hits)?;
        Ok(d.unbind())
    }

    fn keys(&self) -> Vec<&'static str> {
        vec![
            "particle_forward_ffts",
            "kernel_forward_ffts",
            "inverse_ffts",
            "total_fft_2d_calls",
            "kernel_cache_hits",
        ]
    }

    fn __getitem__(&self, py: Python<'_>, key: &str) -> PyResult<Py<PyAny>> {
        match key {
            "particle_forward_ffts" => self.particle_forward_ffts.into_py_any(py),
            "kernel_forward_ffts" => self.kernel_forward_ffts.into_py_any(py),
            "inverse_ffts" => self.inverse_ffts.into_py_any(py),
            "total_fft_2d_calls" => self.total_fft_2d_calls.into_py_any(py),
            "kernel_cache_hits" => self.kernel_cache_hits.into_py_any(py),
            _ => Err(PyKeyError::new_err(key.to_owned())),
        }
    }

    fn __contains__(&self, key: &str) -> bool {
        matches!(
            key,
            "particle_forward_ffts"
                | "kernel_forward_ffts"
                | "inverse_ffts"
                | "total_fft_2d_calls"
                | "kernel_cache_hits"
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "FitFieldStats(particle_forward_ffts={}, kernel_forward_ffts={}, inverse_ffts={}, total_fft_2d_calls={}, kernel_cache_hits={})",
            self.particle_forward_ffts,
            self.kernel_forward_ffts,
            self.inverse_ffts,
            self.total_fft_2d_calls,
            self.kernel_cache_hits
        )
    }
}

/// Optimization stage parameters for `TsNetSolver.from_probabilities_with_stages`.
#[pyclass(name = "TsNetStage", module = "egraph._core", from_py_object)]
#[derive(Clone, Debug)]
pub struct PyTsNetStage {
    pub(super) inner: TsNetStage,
}

#[pymethods]
impl PyTsNetStage {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (iterations, *, exaggeration = StrictF64(1.0), lambda_kl = StrictF64(1.0), lambda_c = StrictF64(0.0), lambda_r = StrictF64(0.0), lambda_metric = StrictF64(0.0), coercive_1hop = StrictF64(0.0), spring_1hop = StrictF64(0.0), spring_deadzone = StrictF64(0.0), learning_rate = None, momentum = None, use_coarse_2hop = false, w2 = None, hop2_budget = None),
        text_signature = "(iterations, *, exaggeration=1.0, lambda_kl=1.0, lambda_c=0.0, lambda_r=0.0, lambda_metric=0.0, coercive_1hop=0.0, spring_1hop=0.0, spring_deadzone=0.0, learning_rate=None, momentum=None, use_coarse_2hop=False, w2=None, hop2_budget=None)"
    )]
    fn new(
        iterations: StrictUsize,
        exaggeration: StrictF64,
        lambda_kl: StrictF64,
        lambda_c: StrictF64,
        lambda_r: StrictF64,
        lambda_metric: StrictF64,
        coercive_1hop: StrictF64,
        spring_1hop: StrictF64,
        spring_deadzone: StrictF64,
        learning_rate: Option<StrictF64>,
        momentum: Option<StrictF64>,
        use_coarse_2hop: bool,
        w2: Option<StrictF64>,
        hop2_budget: Option<PyHop2Budget>,
    ) -> PyResult<Self> {
        let inner = TsNetStage::new()
            .with_iterations(iterations.0)
            .with_exaggeration(exaggeration.0)
            .with_lambda_kl(lambda_kl.0)
            .with_lambda_c(lambda_c.0)
            .with_lambda_r(lambda_r.0)
            .with_lambda_metric(lambda_metric.0)
            .with_coercive_1hop(coercive_1hop.0)
            .with_spring_1hop(spring_1hop.0)
            .with_spring_deadzone(spring_deadzone.0)
            .with_learning_rate(learning_rate.map(|v| v.0))
            .with_momentum(momentum.map(|v| v.0))
            .with_coarse_2hop(use_coarse_2hop)
            .with_w2(w2.map(|v| v.0))
            .with_hop2_budget(hop2_budget.map(|b| b.inner));
        inner.validate().map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    #[getter]
    fn iterations(&self) -> usize {
        self.inner.iterations
    }

    #[getter]
    fn exaggeration(&self) -> f64 {
        self.inner.exaggeration
    }

    #[getter]
    fn lambda_kl(&self) -> f64 {
        self.inner.lambda_kl
    }

    #[getter]
    fn lambda_c(&self) -> f64 {
        self.inner.lambda_c
    }

    #[getter]
    fn lambda_r(&self) -> f64 {
        self.inner.lambda_r
    }

    #[getter]
    fn lambda_metric(&self) -> f64 {
        self.inner.lambda_metric
    }

    #[getter]
    fn coercive_1hop(&self) -> f64 {
        self.inner.coercive_1hop
    }

    #[getter]
    fn spring_1hop(&self) -> f64 {
        self.inner.spring_1hop
    }

    #[getter]
    fn spring_deadzone(&self) -> f64 {
        self.inner.spring_deadzone
    }

    #[getter]
    fn learning_rate(&self) -> Option<f64> {
        self.inner.learning_rate
    }

    #[getter]
    fn momentum(&self) -> Option<f64> {
        self.inner.momentum
    }

    #[getter]
    fn use_coarse_2hop(&self) -> bool {
        self.inner.use_coarse_2hop
    }

    #[getter]
    fn w2(&self) -> Option<f64> {
        self.inner.w2
    }

    #[getter]
    fn hop2_budget(&self) -> Option<PyHop2Budget> {
        self.inner.hop2_budget.map(|inner| PyHop2Budget { inner })
    }

    fn __repr__(&self) -> String {
        format!(
            "TsNetStage(iterations={}, exaggeration={}, lambda_kl={}, lambda_c={}, lambda_r={}, lambda_metric={}, coercive_1hop={}, spring_1hop={}, spring_deadzone={}, momentum={:?}, use_coarse_2hop={})",
            self.inner.iterations,
            self.inner.exaggeration,
            self.inner.lambda_kl,
            self.inner.lambda_c,
            self.inner.lambda_r,
            self.inner.lambda_metric,
            self.inner.coercive_1hop,
            self.inner.spring_1hop,
            self.inner.spring_deadzone,
            self.inner.momentum,
            self.inner.use_coarse_2hop
        )
    }
}

/// Telemetry counters from an interpolation-based FFT field evaluation (`TFdpSolver` / `IbUmapSolver`).
#[pyclass(
    name = "FieldFftStats",
    module = "egraph._core",
    frozen,
    from_py_object
)]
#[derive(Debug, Clone)]
pub struct PyFieldFftStats {
    pub(super) particle_forward_ffts: u64,
    pub(super) kernel_forward_ffts: u64,
    pub(super) inverse_ffts: u64,
    pub(super) total_fft_2d_calls: u64,
    pub(super) nx: usize,
    pub(super) ny: usize,
}

impl PyFieldFftStats {
    pub(super) fn from_core(st: &FieldFftStats) -> Self {
        Self {
            particle_forward_ffts: st.particle_forward_ffts,
            kernel_forward_ffts: st.kernel_forward_ffts,
            inverse_ffts: st.inverse_ffts,
            total_fft_2d_calls: st.total_fft_2d_calls,
            nx: st.nx,
            ny: st.ny,
        }
    }
}

#[pymethods]
impl PyFieldFftStats {
    #[getter]
    fn particle_forward_ffts(&self) -> u64 {
        self.particle_forward_ffts
    }
    #[getter]
    fn kernel_forward_ffts(&self) -> u64 {
        self.kernel_forward_ffts
    }
    #[getter]
    fn inverse_ffts(&self) -> u64 {
        self.inverse_ffts
    }
    #[getter]
    fn total_fft_2d_calls(&self) -> u64 {
        self.total_fft_2d_calls
    }
    #[getter]
    fn nx(&self) -> usize {
        self.nx
    }
    #[getter]
    fn ny(&self) -> usize {
        self.ny
    }

    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item("particle_forward_ffts", self.particle_forward_ffts)?;
        d.set_item("kernel_forward_ffts", self.kernel_forward_ffts)?;
        d.set_item("inverse_ffts", self.inverse_ffts)?;
        d.set_item("total_fft_2d_calls", self.total_fft_2d_calls)?;
        d.set_item("nx", self.nx)?;
        d.set_item("ny", self.ny)?;
        Ok(d.unbind())
    }

    fn keys(&self) -> Vec<&'static str> {
        vec![
            "particle_forward_ffts",
            "kernel_forward_ffts",
            "inverse_ffts",
            "total_fft_2d_calls",
            "nx",
            "ny",
        ]
    }

    fn __getitem__(&self, py: Python<'_>, key: &str) -> PyResult<Py<PyAny>> {
        match key {
            "particle_forward_ffts" => self.particle_forward_ffts.into_py_any(py),
            "kernel_forward_ffts" => self.kernel_forward_ffts.into_py_any(py),
            "inverse_ffts" => self.inverse_ffts.into_py_any(py),
            "total_fft_2d_calls" => self.total_fft_2d_calls.into_py_any(py),
            "nx" => self.nx.into_py_any(py),
            "ny" => self.ny.into_py_any(py),
            _ => Err(PyKeyError::new_err(key.to_owned())),
        }
    }

    fn __contains__(&self, key: &str) -> bool {
        matches!(
            key,
            "particle_forward_ffts"
                | "kernel_forward_ffts"
                | "inverse_ffts"
                | "total_fft_2d_calls"
                | "nx"
                | "ny"
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "FieldFftStats(total_fft_2d_calls={}, nx={}, ny={})",
            self.total_fft_2d_calls, self.nx, self.ny
        )
    }
}

pub(super) fn build_ibfft_config(
    interpolation_order: usize,
    intervals: usize,
    min_grid_dim: usize,
    max_grid_dim: usize,
) -> PyResult<IbFftConfig> {
    let order = InterpolationOrder::from_order(interpolation_order).map_err(core_error_to_py)?;
    let cfg = IbFftConfig::default()
        .with_order(order)
        .with_span_scaled_grid(intervals, min_grid_dim, max_grid_dim);
    cfg.validate().map_err(core_error_to_py)?;
    Ok(cfg)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTsNetStage>()?;
    m.add_class::<PyFitFieldStats>()?;
    m.add_class::<PyFieldFftStats>()?;
    Ok(())
}

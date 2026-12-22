//! Opt-in exaggeration schedule (`ExaggerationSchedulePolicy`), release damping
//! (`ExaggerationReleasePolicy`), and spectral critical-exaggeration helpers for `TsNetSolver`.

use egraph::layout::{
    ExaggerationReleasePolicy, ExaggerationSchedulePolicy,
    compute_critical_exaggeration as core_compute_critical_exaggeration,
    critically_damped_release_step as core_critically_damped_release_step,
};
use pyo3::prelude::*;

use crate::csr_graph::PyGraph;
use crate::errors::{core_error_to_py, invalid_input_err};
use crate::ffi_convert::StrictF64;
use crate::neighborhood::PySparseProbabilities;

/// Explicit early-exaggeration schedule policy for `TsNetSolver`.
#[pyclass(
    name = "ExaggerationSchedulePolicy",
    module = "egraph._core",
    frozen,
    from_py_object
)]
#[derive(Debug, Clone, PartialEq)]
pub struct PyExaggerationSchedulePolicy {
    pub(crate) inner: ExaggerationSchedulePolicy,
}

#[pymethods]
impl PyExaggerationSchedulePolicy {
    /// Use explicit `TsNetStage.exaggeration` multipliers verbatim (`default`).
    #[staticmethod]
    #[pyo3(text_signature = "()")]
    fn fixed_stages() -> Self {
        Self {
            inner: ExaggerationSchedulePolicy::FixedStages,
        }
    }

    /// Set early exaggeration to `(1 - margin) * alpha_crit(G)` below spectral collapse.
    #[staticmethod]
    #[pyo3(signature = (margin = StrictF64(0.1)), text_signature = "(margin=0.1)")]
    fn spectral_below_critical(margin: StrictF64) -> PyResult<Self> {
        let inner = ExaggerationSchedulePolicy::SpectralBelowCritical { margin: margin.0 };
        inner.validate().map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            ExaggerationSchedulePolicy::FixedStages => "fixed_stages",
            ExaggerationSchedulePolicy::SpectralBelowCritical { .. } => "spectral_below_critical",
            _ => "unknown",
        }
    }

    #[getter]
    fn margin(&self) -> Option<f64> {
        match self.inner {
            ExaggerationSchedulePolicy::SpectralBelowCritical { margin } => Some(margin),
            _ => None,
        }
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        match self.inner {
            ExaggerationSchedulePolicy::FixedStages => {
                "ExaggerationSchedulePolicy.fixed_stages()".to_owned()
            }
            ExaggerationSchedulePolicy::SpectralBelowCritical { margin } => {
                format!("ExaggerationSchedulePolicy.spectral_below_critical(margin={margin})")
            }
            _ => "ExaggerationSchedulePolicy(<unknown>)".to_owned(),
        }
    }
}

/// Explicit stage-transition exaggeration release damping policy for `TsNetSolver`.
#[pyclass(
    name = "ExaggerationReleasePolicy",
    module = "egraph._core",
    frozen,
    from_py_object
)]
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct PyExaggerationReleasePolicy {
    pub(crate) inner: ExaggerationReleasePolicy,
}

#[pymethods]
impl PyExaggerationReleasePolicy {
    /// Standard discontinuous or cosine-annealed stage exaggeration schedule (`default`).
    #[staticmethod]
    #[pyo3(text_signature = "()")]
    fn standard() -> Self {
        Self {
            inner: ExaggerationReleasePolicy::Standard,
        }
    }

    /// Critically damped (`zeta = 1`) zero-recoil release filter over stage transitions.
    #[staticmethod]
    #[pyo3(text_signature = "()")]
    fn critically_damped_zeta_one() -> Self {
        Self {
            inner: ExaggerationReleasePolicy::CriticallyDampedZetaOne,
        }
    }

    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            ExaggerationReleasePolicy::Standard => "standard",
            ExaggerationReleasePolicy::CriticallyDampedZetaOne => "critically_damped_zeta_one",
            _ => "unknown",
        }
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        match self.inner {
            ExaggerationReleasePolicy::Standard => {
                "ExaggerationReleasePolicy.standard()".to_owned()
            }
            ExaggerationReleasePolicy::CriticallyDampedZetaOne => {
                "ExaggerationReleasePolicy.critically_damped_zeta_one()".to_owned()
            }
            _ => "ExaggerationReleasePolicy(<unknown>)".to_owned(),
        }
    }
}

/// Compute the spectral collapse critical exaggeration threshold `1 / ((N - 1) * lambda_2(L_P))`.
#[pyfunction]
#[pyo3(signature = (graph, probs), text_signature = "(graph, probs)")]
fn compute_critical_exaggeration(
    py: Python<'_>,
    graph: &PyGraph,
    probs: &PySparseProbabilities,
) -> PyResult<f64> {
    let g = graph.inner();
    let p = probs.inner();
    py.detach(|| core_compute_critical_exaggeration(&*g, p))
        .map_err(core_error_to_py)
}

/// Advance one step of the critically damped (`zeta = 1`) release filter, returning `(x_next, v_next)`.
#[pyfunction]
#[pyo3(
    signature = (x, v, x_target, omega0, dt),
    text_signature = "(x, v, x_target, omega0, dt)"
)]
fn critically_damped_release_step(
    x: StrictF64,
    v: StrictF64,
    x_target: StrictF64,
    omega0: StrictF64,
    dt: StrictF64,
) -> PyResult<(f64, f64)> {
    if !x.0.is_finite()
        || !v.0.is_finite()
        || !x_target.0.is_finite()
        || !omega0.0.is_finite()
        || !dt.0.is_finite()
    {
        return Err(invalid_input_err(
            "critically_damped_release_step arguments must be finite",
        ));
    }
    if omega0.0 < 0.0 || dt.0 < 0.0 {
        return Err(invalid_input_err(
            "critically_damped_release_step omega0 and dt must be >= 0.0",
        ));
    }
    Ok(core_critically_damped_release_step(
        x.0, v.0, x_target.0, omega0.0, dt.0,
    ))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyExaggerationSchedulePolicy>()?;
    m.add_class::<PyExaggerationReleasePolicy>()?;
    m.add_function(wrap_pyfunction!(compute_critical_exaggeration, m)?)?;
    m.add_function(wrap_pyfunction!(critically_damped_release_step, m)?)?;
    Ok(())
}

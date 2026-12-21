//! Secant-Laplacian preconditioned ARN (`FieldAccelPolicy`), scale-normalized polish
//! (`ScaleNormalizedPolishConfig`), and `EVR2`-gated BSM / $\gamma$ helpers.

use egraph::layout::{
    Evr2GatedBsmSchedule, FieldAccelPolicy, ScaleNormalizedPolishConfig,
    evr2_gamma_target as core_evr2_gamma_target,
    evr2_gated_bsm_schedule_with_params as core_evr2_gated_bsm_schedule_with_params,
};
use pyo3::prelude::*;

use crate::errors::core_error_to_py;
use crate::ffi_convert::{StrictF64, StrictUsize};

use super::tsnet_conformal::PyMetricAnchorWeighting;

/// Opt-in optimization acceleration policy for `TsNetSolver`.
#[pyclass(
    name = "FieldAccelPolicy",
    module = "egraph._core",
    frozen,
    from_py_object
)]
#[derive(Debug, Clone, PartialEq)]
pub struct PyFieldAccelPolicy {
    pub(super) inner: FieldAccelPolicy,
}

#[pymethods]
impl PyFieldAccelPolicy {
    /// Legacy heavy-ball momentum with optional Jacobi preconditioning.
    #[staticmethod]
    #[pyo3(text_signature = "()")]
    fn legacy_jacobs() -> Self {
        Self {
            inner: FieldAccelPolicy::LegacyJacobs,
        }
    }

    /// Cluster-Safe Bounded-Spectrum Chebyshev + Velocity-Gradient Adaptive-Restart Nesterov (`CSafe-BCheb-ARN`).
    #[staticmethod]
    #[pyo3(
        signature = (*, k_cheb = StrictUsize(5), lambda0 = StrictF64(0.04), virial_init = true),
        text_signature = "(*, k_cheb=5, lambda0=0.04, virial_init=True)"
    )]
    fn csafe_bcheb5_arn(
        k_cheb: StrictUsize,
        lambda0: StrictF64,
        virial_init: bool,
    ) -> PyResult<Self> {
        let inner = FieldAccelPolicy::CSafeBChebArn {
            k_cheb: k_cheb.0,
            lambda0: lambda0.0,
            virial_init,
        };
        inner.validate().map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    /// Cluster-Safe Jacobi-PCG + Velocity-Gradient Adaptive-Restart Nesterov (`CSafe-PCG-ARN`).
    #[staticmethod]
    #[pyo3(
        signature = (*, k_cg = StrictUsize(5), virial_init = true),
        text_signature = "(*, k_cg=5, virial_init=True)"
    )]
    fn csafe_pcg_arn(k_cg: StrictUsize, virial_init: bool) -> PyResult<Self> {
        let inner = FieldAccelPolicy::CSafePcgArn {
            k_cg: k_cg.0,
            virial_init,
        };
        inner.validate().map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            FieldAccelPolicy::LegacyJacobs => "legacy_jacobs",
            FieldAccelPolicy::CSafeBChebArn { .. } => "csafe_bcheb_arn",
            FieldAccelPolicy::CSafePcgArn { .. } => "csafe_pcg_arn",
            _ => "unknown",
        }
    }

    #[getter]
    fn k_cheb(&self) -> Option<usize> {
        match self.inner {
            FieldAccelPolicy::CSafeBChebArn { k_cheb, .. } => Some(k_cheb),
            _ => None,
        }
    }

    #[getter]
    fn k_cg(&self) -> Option<usize> {
        match self.inner {
            FieldAccelPolicy::CSafePcgArn { k_cg, .. } => Some(k_cg),
            _ => None,
        }
    }

    #[getter]
    fn lambda0(&self) -> Option<f64> {
        match self.inner {
            FieldAccelPolicy::CSafeBChebArn { lambda0, .. } => Some(lambda0),
            _ => None,
        }
    }

    #[getter]
    fn virial_init(&self) -> bool {
        match self.inner {
            FieldAccelPolicy::LegacyJacobs => false,
            FieldAccelPolicy::CSafeBChebArn { virial_init, .. }
            | FieldAccelPolicy::CSafePcgArn { virial_init, .. } => virial_init,
            _ => false,
        }
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        match self.inner {
            FieldAccelPolicy::LegacyJacobs => "FieldAccelPolicy.legacy_jacobs()".to_owned(),
            FieldAccelPolicy::CSafeBChebArn {
                k_cheb,
                lambda0,
                virial_init,
            } => format!(
                "FieldAccelPolicy.csafe_bcheb5_arn(k_cheb={k_cheb}, lambda0={lambda0}, virial_init={virial_init})"
            ),
            FieldAccelPolicy::CSafePcgArn { k_cg, virial_init } => {
                format!("FieldAccelPolicy.csafe_pcg_arn(k_cg={k_cg}, virial_init={virial_init})")
            }
            _ => "FieldAccelPolicy(<unknown>)".to_owned(),
        }
    }
}

/// Scale-Normalized `(b, gamma)` Variational Late-Stage Polish configuration.
#[pyclass(
    name = "ScaleNormalizedPolishConfig",
    module = "egraph._core",
    frozen,
    from_py_object
)]
#[derive(Debug, Clone, PartialEq)]
pub struct PyScaleNormalizedPolishConfig {
    pub(super) inner: ScaleNormalizedPolishConfig,
}

#[pymethods]
impl PyScaleNormalizedPolishConfig {
    #[new]
    #[pyo3(
        signature = (
            *,
            attr_b = StrictF64(ScaleNormalizedPolishConfig::default().attr_b),
            gamma_end = StrictF64(ScaleNormalizedPolishConfig::default().gamma_end),
            polish_frac = StrictF64(ScaleNormalizedPolishConfig::default().polish_frac),
        ),
        text_signature = "(*, attr_b=1.5, gamma_end=1.5, polish_frac=0.15)"
    )]
    fn new(attr_b: StrictF64, gamma_end: StrictF64, polish_frac: StrictF64) -> PyResult<Self> {
        let inner = ScaleNormalizedPolishConfig::new()
            .with_attr_b(attr_b.0)
            .with_gamma_end(gamma_end.0)
            .with_polish_frac(polish_frac.0);
        inner.validate().map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    #[getter]
    fn attr_b(&self) -> f64 {
        self.inner.attr_b
    }

    #[getter]
    fn gamma_end(&self) -> f64 {
        self.inner.gamma_end
    }

    #[getter]
    fn polish_frac(&self) -> f64 {
        self.inner.polish_frac
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        format!(
            "ScaleNormalizedPolishConfig(attr_b={}, gamma_end={}, polish_frac={})",
            self.inner.attr_b, self.inner.gamma_end, self.inner.polish_frac
        )
    }
}

/// Caller-side `EVR2`-gated `RelativeLongRangeGated` Soft-BSM schedule.
#[pyclass(
    name = "Evr2GatedBsmSchedule",
    module = "egraph._core",
    frozen,
    from_py_object
)]
#[derive(Debug, Clone, PartialEq)]
pub struct PyEvr2GatedBsmSchedule {
    inner: Evr2GatedBsmSchedule,
}

#[pymethods]
impl PyEvr2GatedBsmSchedule {
    #[getter]
    fn gate(&self) -> f64 {
        self.inner.gate
    }

    #[getter]
    fn lambda_s1(&self) -> f64 {
        self.inner.lambda_s1
    }

    #[getter]
    fn lambda_s2(&self) -> f64 {
        self.inner.lambda_s2
    }

    #[getter]
    fn lambda_s3(&self) -> f64 {
        self.inner.lambda_s3
    }

    #[getter]
    fn weighting(&self) -> PyMetricAnchorWeighting {
        PyMetricAnchorWeighting {
            inner: self.inner.weighting,
        }
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        format!(
            "Evr2GatedBsmSchedule(gate={:.4}, lambda_s1={:.4}, lambda_s2={:.4}, lambda_s3={:.4})",
            self.inner.gate, self.inner.lambda_s1, self.inner.lambda_s2, self.inner.lambda_s3
        )
    }
}

/// Compute the caller-side `EVR2`-gated `RelativeLongRangeGated` Soft-BSM schedule.
#[pyfunction]
#[pyo3(
    signature = (
        evr2_ghost_free,
        *,
        low_evr2 = StrictF64(0.30),
        span_evr2 = StrictF64(0.45),
        max_lambdas = (StrictF64(0.25), StrictF64(0.12), StrictF64(0.06)),
        median_frac = StrictF64(0.4),
        power = StrictF64(1.0),
    ),
    text_signature = "(evr2_ghost_free, *, low_evr2=0.30, span_evr2=0.45, max_lambdas=(0.25, 0.12, 0.06), median_frac=0.4, power=1.0)"
)]
fn evr2_gated_bsm_schedule(
    evr2_ghost_free: StrictF64,
    low_evr2: StrictF64,
    span_evr2: StrictF64,
    max_lambdas: (StrictF64, StrictF64, StrictF64),
    median_frac: StrictF64,
    power: StrictF64,
) -> PyResult<PyEvr2GatedBsmSchedule> {
    let inner = core_evr2_gated_bsm_schedule_with_params(
        evr2_ghost_free.0,
        low_evr2.0,
        span_evr2.0,
        [max_lambdas.0.0, max_lambdas.1.0, max_lambdas.2.0],
        median_frac.0,
        power.0,
    )
    .map_err(core_error_to_py)?;
    Ok(PyEvr2GatedBsmSchedule { inner })
}

/// Compute the caller-side `EVR2`-gated late-stage repulsion tail exponent `gamma_end`.
#[pyfunction]
#[pyo3(signature = (evr2_ghost_free), text_signature = "(evr2_ghost_free)")]
fn evr2_gamma_target(evr2_ghost_free: StrictF64) -> PyResult<f64> {
    core_evr2_gamma_target(evr2_ghost_free.0).map_err(core_error_to_py)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyFieldAccelPolicy>()?;
    m.add_class::<PyScaleNormalizedPolishConfig>()?;
    m.add_class::<PyEvr2GatedBsmSchedule>()?;
    m.add_function(wrap_pyfunction!(evr2_gated_bsm_schedule, m)?)?;
    m.add_function(wrap_pyfunction!(evr2_gamma_target, m)?)?;
    Ok(())
}

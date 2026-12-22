//! Opt-in pair sparsification policy (`StressSparsificationPolicy`) for `StressMajorizationSolver`.

use egraph::layout::{StressMajorizationConfig, StressSparsificationPolicy};
use pyo3::prelude::*;

use crate::errors::core_error_to_py;
use crate::ffi_convert::{StrictF64, StrictU64};

/// Opt-in pair sparsification policy for `StressMajorizationSolver`.
#[pyclass(
    name = "StressSparsificationPolicy",
    module = "egraph._core",
    frozen,
    from_py_object
)]
#[derive(Debug, Clone, PartialEq)]
pub struct PyStressSparsificationPolicy {
    pub(crate) inner: StressSparsificationPolicy,
}

fn validate_sparsification_policy(policy: StressSparsificationPolicy) -> PyResult<()> {
    StressMajorizationConfig::new()
        .with_sparsification(policy)
        .validate()
        .map_err(core_error_to_py)
}

#[pymethods]
impl PyStressSparsificationPolicy {
    /// Exact all-pairs stress majorization with zero sparsification (`default`).
    #[staticmethod]
    #[pyo3(text_signature = "()")]
    fn none() -> Self {
        Self {
            inner: StressSparsificationPolicy::None,
        }
    }

    /// Effective-resistance spectral sparsification with `epsilon` in `(0.0, 1.0)`.
    #[staticmethod]
    #[pyo3(
        signature = (epsilon = StrictF64(0.2), *, seed = StrictU64(42)),
        text_signature = "(epsilon=0.2, *, seed=42)"
    )]
    fn pure_resistance(epsilon: StrictF64, seed: StrictU64) -> PyResult<Self> {
        let inner = StressSparsificationPolicy::PureResistance {
            epsilon: epsilon.0,
            seed: seed.0,
        };
        validate_sparsification_policy(inner)?;
        Ok(Self { inner })
    }

    /// Crofton-Coarea Dual-Leverage sparsification with `epsilon` in `(0.0, 1.0)`.
    #[staticmethod]
    #[pyo3(
        signature = (epsilon = StrictF64(0.2), *, seed = StrictU64(42)),
        text_signature = "(epsilon=0.2, *, seed=42)"
    )]
    fn dual_leverage(epsilon: StrictF64, seed: StrictU64) -> PyResult<Self> {
        let inner = StressSparsificationPolicy::DualLeverage {
            epsilon: epsilon.0,
            seed: seed.0,
        };
        validate_sparsification_policy(inner)?;
        Ok(Self { inner })
    }

    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            StressSparsificationPolicy::None => "none",
            StressSparsificationPolicy::PureResistance { .. } => "pure_resistance",
            StressSparsificationPolicy::DualLeverage { .. } => "dual_leverage",
            _ => "unknown",
        }
    }

    #[getter]
    fn epsilon(&self) -> Option<f64> {
        match self.inner {
            StressSparsificationPolicy::PureResistance { epsilon, .. }
            | StressSparsificationPolicy::DualLeverage { epsilon, .. } => Some(epsilon),
            _ => None,
        }
    }

    #[getter]
    fn seed(&self) -> Option<u64> {
        match self.inner {
            StressSparsificationPolicy::PureResistance { seed, .. }
            | StressSparsificationPolicy::DualLeverage { seed, .. } => Some(seed),
            _ => None,
        }
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        match self.inner {
            StressSparsificationPolicy::None => "StressSparsificationPolicy.none()".to_owned(),
            StressSparsificationPolicy::PureResistance { epsilon, seed } => format!(
                "StressSparsificationPolicy.pure_resistance(epsilon={epsilon}, seed={seed})"
            ),
            StressSparsificationPolicy::DualLeverage { epsilon, seed } => {
                format!("StressSparsificationPolicy.dual_leverage(epsilon={epsilon}, seed={seed})")
            }
            _ => "StressSparsificationPolicy(<unknown>)".to_owned(),
        }
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyStressSparsificationPolicy>()?;
    Ok(())
}

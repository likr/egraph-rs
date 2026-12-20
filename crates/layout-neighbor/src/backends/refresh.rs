use egraph_core::{CoreError, CoreResult};

/// Full-field repulsion refresh policy for FFT-backed [`TsNetSolver`](crate::TsNetSolver) backends
/// ([`FitFft`](crate::FitFft) and [`LinearFft`](crate::LinearFft)).
///
/// [`AdaptiveForceDrift`](Self::AdaptiveForceDrift) is a **heuristic a posteriori feedback
/// controller** (not a hard error certificate): it refreshes the full FFT field whenever step count,
/// stage boundaries, or kernel/entropy configuration require it, and otherwise adjusts the refresh
/// skip stride from the measured relative $L_2$ drift between consecutive refreshes.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum RepulsionRefreshPolicy {
    /// Evaluates the full FFT repulsion field on every optimization step (legacy default).
    #[default]
    EveryStep,
    /// Heuristic a posteriori adaptive refresh controller reusing either the previous field
    /// (`extrapolate_linear = false`) or norm-clamped linear extrapolation
    /// (`extrapolate_linear = true`) between full FFT evaluations.
    AdaptiveForceDrift {
        /// Target relative $L_2$ drift threshold `||F_new - F_pred||_2 / (||F_new||_2 + 1e-12)`
        /// (`> 0.0`, finite).
        drift_tol: f64,
        /// Maximum consecutive skipped steps between refreshes (`>= 1`).
        max_skip: usize,
        /// When `true`, predicts skipped steps via `2 * F_prev - F_prev2` clamped per vertex to
        /// `FieldRepulsionKernel::max_normalized_repulsion_norm`; when `false`, reuses `F_prev`.
        extrapolate_linear: bool,
    },
}

impl RepulsionRefreshPolicy {
    /// Validates refresh policy parameters upfront with fail-fast errors.
    pub fn validate(&self) -> CoreResult<()> {
        match *self {
            Self::EveryStep => Ok(()),
            Self::AdaptiveForceDrift {
                drift_tol,
                max_skip,
                ..
            } => {
                if !drift_tol.is_finite() || drift_tol <= 0.0 {
                    return Err(CoreError::invalid_input(format!(
                        "RepulsionRefreshPolicy::AdaptiveForceDrift drift_tol must be finite and > 0.0, got {drift_tol}"
                    )));
                }
                if max_skip == 0 {
                    return Err(CoreError::invalid_input(
                        "RepulsionRefreshPolicy::AdaptiveForceDrift max_skip must be >= 1",
                    ));
                }
                Ok(())
            }
        }
    }
}

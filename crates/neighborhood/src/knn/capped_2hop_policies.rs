//! Explicit probe-budget and early-stopping policies for capped 2-hop random-walk extraction.

use egraph_core::{CoreError, CoreResult};

/// Explicit exact-first probe budget policy for [`super::TwoHopSamplingMode::TwoStepRandomWalk`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ExactFirstProbePolicy {
    /// Runs exact enumeration when `pot <= cap`, and otherwise performs a single-pass exact-first
    /// probe (skipping immediately when the pigeonhole lower bound exceeds `cap`). Preserves exact
    /// output on all rows with `|H2(u)| <= cap`, though worst-case CSR probes may exceed
    /// `O(|E| + cap * N)` on dense clique neighborhoods.
    #[default]
    Unbounded,
    /// Runs exact enumeration strictly when `pot <= cap`, switching immediately to bounded random
    /// walks otherwise.
    PotentialOnly,
    /// Label-invariant exact gate enforcing strict worst-case `O(|E| + max(kappa, 4) * cap * N)`
    /// complexity: runs exact enumeration iff `pot + |U_i| <= kappa * cap` (counting back-edge
    /// `v == u` CSR reads accurately) and switches immediately to random walks otherwise.
    PotentialGated {
        /// Multiplier `kappa >= 1` applied to `max_2hop_per_node`.
        kappa: usize,
    },
}

impl ExactFirstProbePolicy {
    /// Validates policy parameters fail-fast (`kappa >= 1`).
    pub fn validate(self) -> CoreResult<()> {
        match self {
            Self::Unbounded | Self::PotentialOnly => Ok(()),
            Self::PotentialGated { kappa } => {
                if kappa == 0 {
                    return Err(CoreError::invalid_input(
                        "ExactFirstProbePolicy::PotentialGated kappa must be >= 1",
                    ));
                }
                Ok(())
            }
        }
    }
}

/// Optional distribution-free early-stopping policy for the bounded random-walk branch.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum TwoHopEarlyStopPolicy {
    /// Runs up to `4 * max_2hop_per_node` trials until `max_2hop_per_node` distinct pairs are
    /// collected (default).
    #[default]
    None,
    /// Stops early after `L_rep = ceil(ln(cap / delta) / (-ln(1 - epsilon)))` consecutive
    /// non-triangle duplicate 2-hop draws, guaranteeing conditional unseen 2-hop mass `<= epsilon`
    /// with failure probability `<= delta` independently of triangle density.
    ConsecutiveRepeatMiss {
        /// Target upper bound on conditional unseen 2-hop probability mass in `(0.0, 1.0)`.
        epsilon: f64,
        /// Maximum early-stopping failure probability in `(0.0, 1.0)`.
        delta: f64,
    },
}

impl TwoHopEarlyStopPolicy {
    /// Validates policy parameters fail-fast (`epsilon` and `delta` finite and in `(0.0, 1.0)`).
    pub fn validate(self) -> CoreResult<()> {
        match self {
            Self::None => Ok(()),
            Self::ConsecutiveRepeatMiss { epsilon, delta } => {
                if !epsilon.is_finite() {
                    return Err(CoreError::non_finite(
                        "TwoHopEarlyStopPolicy::ConsecutiveRepeatMiss::epsilon",
                    ));
                }
                if !delta.is_finite() {
                    return Err(CoreError::non_finite(
                        "TwoHopEarlyStopPolicy::ConsecutiveRepeatMiss::delta",
                    ));
                }
                if !(epsilon > 0.0 && epsilon < 1.0) {
                    return Err(CoreError::invalid_input(format!(
                        "TwoHopEarlyStopPolicy::ConsecutiveRepeatMiss epsilon must be in (0.0, 1.0), got {epsilon}"
                    )));
                }
                if !(delta > 0.0 && delta < 1.0) {
                    return Err(CoreError::invalid_input(format!(
                        "TwoHopEarlyStopPolicy::ConsecutiveRepeatMiss delta must be in (0.0, 1.0), got {delta}"
                    )));
                }
                Ok(())
            }
        }
    }

    /// Computes the consecutive non-triangle repeat limit `L_rep` for candidate cap `cap`.
    #[inline]
    pub fn repeat_miss_limit(self, cap: usize) -> Option<usize> {
        match self {
            Self::None => None,
            Self::ConsecutiveRepeatMiss { epsilon, delta } => {
                if cap == 0 {
                    return Some(0);
                }
                let numer = ((cap as f64) / delta).ln();
                let denom = -(-epsilon).ln_1p();
                if !(numer.is_finite() && denom.is_finite() && denom > 0.0) {
                    return None;
                }
                let raw = (numer / denom).ceil().max(1.0);
                if raw >= (usize::MAX as f64) {
                    Some(usize::MAX)
                } else {
                    Some(raw as usize)
                }
            }
        }
    }

    /// Returns `true` when this policy can terminate the random-walk loop before `max_draws`.
    #[inline]
    pub(super) const fn is_active(self) -> bool {
        matches!(self, Self::ConsecutiveRepeatMiss { .. })
    }
}

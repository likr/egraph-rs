//! Weighting rules ([`MetricAnchorWeighting`]) for [`UnifiedMetricAnchor`](super::UnifiedMetricAnchor).

use egraph_core::{CoreError, CoreResult};

/// Internal helper trait for unsigned integer hop-distance slices (`u32`, `u16`, `u8`)
/// where `Self::MAX` denotes unreachable pairs.
pub(super) trait HopAnchorDist: Copy + Ord {
    const UNREACHABLE: Self;
    const ZERO: Self;
    fn to_f64(self) -> f64;
}

impl HopAnchorDist for u32 {
    const UNREACHABLE: Self = u32::MAX;
    const ZERO: Self = 0;

    #[inline]
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
}

impl HopAnchorDist for u16 {
    const UNREACHABLE: Self = u16::MAX;
    const ZERO: Self = 0;

    #[inline]
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
}

impl HopAnchorDist for u8 {
    const UNREACHABLE: Self = u8::MAX;
    const ZERO: Self = 0;

    #[inline]
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
}

/// Weighting rule for building a scale-aligned persistent global metric skeleton in
/// [`UnifiedMetricAnchor`](super::UnifiedMetricAnchor).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum MetricAnchorWeighting {
    /// Symmetric inverse-square distance $w(d) = 1 / d^2$ (default).
    #[default]
    BalancedInvD2,
    /// Pure inverse-power distance $w(d) = 1 / d^p$ (`power > 0`; e.g., `1.0` emphasizes long paths).
    InversePower {
        /// Positive inverse-distance exponent $p > 0$.
        power: f64,
    },
    /// Smoothly distance-gated long-range metric weight with fixed threshold `d_gate >= 0`:
    /// $w(d) = \frac{\max(0, d - d_{\mathrm{gate}})^2}{(\max(0, d - d_{\mathrm{gate}})^2 + \max(d_{\mathrm{gate}}, 1)^2) \cdot d^p}$.
    LongRangeGated {
        /// Minimum distance threshold $d_{\mathrm{gate}} \ge 0$ below which weights vanish.
        d_gate: f64,
        /// Positive inverse-distance exponent $p > 0$.
        power: f64,
    },
    /// Scale-adaptive distance-gated long-range metric weight setting
    /// $d_{\mathrm{gate}} = \max(\mathrm{median\_frac} \cdot \mathrm{median}(D_{>0}), 1)$
    /// directly from positive pivot distances.
    RelativeLongRangeGated {
        /// Non-negative fraction of the median positive pivot distance.
        median_frac: f64,
        /// Positive inverse-distance exponent $p > 0$.
        power: f64,
    },
}

impl MetricAnchorWeighting {
    /// Validates weighting parameters.
    pub fn validate(self) -> CoreResult<()> {
        match self {
            Self::BalancedInvD2 => Ok(()),
            Self::InversePower { power } => {
                if !power.is_finite() || power <= 0.0 {
                    return Err(CoreError::invalid_input(format!(
                        "MetricAnchorWeighting::InversePower power must be finite and > 0.0, got {power}"
                    )));
                }
                Ok(())
            }
            Self::LongRangeGated { d_gate, power } => {
                if !d_gate.is_finite() || d_gate < 0.0 {
                    return Err(CoreError::invalid_input(format!(
                        "MetricAnchorWeighting::LongRangeGated d_gate must be finite and >= 0.0, got {d_gate}"
                    )));
                }
                if !power.is_finite() || power <= 0.0 {
                    return Err(CoreError::invalid_input(format!(
                        "MetricAnchorWeighting::LongRangeGated power must be finite and > 0.0, got {power}"
                    )));
                }
                Ok(())
            }
            Self::RelativeLongRangeGated { median_frac, power } => {
                if !median_frac.is_finite() || median_frac < 0.0 {
                    return Err(CoreError::invalid_input(format!(
                        "MetricAnchorWeighting::RelativeLongRangeGated median_frac must be finite and >= 0.0, got {median_frac}"
                    )));
                }
                if !power.is_finite() || power <= 0.0 {
                    return Err(CoreError::invalid_input(format!(
                        "MetricAnchorWeighting::RelativeLongRangeGated power must be finite and > 0.0, got {power}"
                    )));
                }
                Ok(())
            }
        }
    }

    pub(super) fn resolve_for_hop_dists<D: HopAnchorDist>(self, piv_dists: &[D]) -> Self {
        match self {
            Self::RelativeLongRangeGated { median_frac, power } => {
                let step = (piv_dists.len() / 65_536).max(1);
                let mut sample: Vec<D> = piv_dists
                    .iter()
                    .step_by(step)
                    .copied()
                    .filter(|&d| d > D::ZERO && d != D::UNREACHABLE)
                    .collect();
                let d_med = if sample.is_empty() {
                    1.0
                } else {
                    let mid = sample.len() / 2;
                    let (_, med, _) = sample.select_nth_unstable(mid);
                    med.to_f64().max(1.0)
                };
                Self::LongRangeGated {
                    d_gate: (median_frac.max(0.0) * d_med).max(1.0),
                    power,
                }
            }
            other => other,
        }
    }

    /// Resolves scale-adaptive variants (`RelativeLongRangeGated`) against positive entries of
    /// `u32` integer hop pivot distances (`u32::MAX` ignored).
    pub fn resolve_for_dists_u32(self, piv_dists: &[u32]) -> Self {
        self.resolve_for_hop_dists(piv_dists)
    }

    /// Resolves scale-adaptive variants (`RelativeLongRangeGated`) against positive entries of
    /// `u16` integer hop pivot distances (`u16::MAX` ignored).
    pub fn resolve_for_dists_u16(self, piv_dists: &[u16]) -> Self {
        self.resolve_for_hop_dists(piv_dists)
    }

    /// Resolves scale-adaptive variants (`RelativeLongRangeGated`) against positive entries of
    /// `u8` integer hop pivot distances (`u8::MAX` ignored).
    pub fn resolve_for_dists_u8(self, piv_dists: &[u8]) -> Self {
        self.resolve_for_hop_dists(piv_dists)
    }

    /// Resolves scale-adaptive variants (`RelativeLongRangeGated`) against finite positive entries
    /// of floating-point pivot distances.
    pub fn resolve_for_dists_f64(self, piv_dists: &[f64]) -> Self {
        match self {
            Self::RelativeLongRangeGated { median_frac, power } => {
                let step = (piv_dists.len() / 65_536).max(1);
                let mut sample: Vec<f64> = piv_dists
                    .iter()
                    .step_by(step)
                    .copied()
                    .filter(|&d| d.is_finite() && d > 0.0)
                    .collect();
                let d_med = if sample.is_empty() {
                    1.0
                } else {
                    let mid = sample.len() / 2;
                    let (_, med, _) = sample.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
                    (*med).max(1.0)
                };
                Self::LongRangeGated {
                    d_gate: (median_frac.max(0.0) * d_med).max(1.0),
                    power,
                }
            }
            other => other,
        }
    }

    /// Evaluates the raw (unnormalized) anchor weight at positive distance `df > 0`.
    #[inline]
    pub fn eval_weight(self, df: f64) -> f64 {
        match self {
            Self::BalancedInvD2 => 1.0 / (df * df),
            Self::InversePower { power } => 1.0 / df.powf(power),
            Self::LongRangeGated { d_gate, power } => {
                let excess = (df - d_gate).max(0.0);
                if excess <= 0.0 {
                    0.0
                } else {
                    let g2 = d_gate.max(1.0);
                    let gate = (excess * excess) / (excess * excess + g2 * g2);
                    gate / df.powf(power)
                }
            }
            Self::RelativeLongRangeGated { power, .. } => 1.0 / df.powf(power),
        }
    }
}

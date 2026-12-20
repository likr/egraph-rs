//! Bilinear kernel compensation policies evaluated once at kernel FFT build time.
//!
//! All variants preserve zero extra per-iteration FFT/convolution FLOPs and require
//! [`InterpolationOrder::Bilinear`] with [`FieldRepulsionKernel::Cauchy`].

use std::f64::consts::TAU;

use egraph_core::{CoreError, CoreResult};

use crate::fft::Complex64;
use crate::fft_r2c::Complex32;
use crate::ibfft::{IbFftGridSpec, InterpolationOrder};

use super::types::FieldRepulsionKernel;

/// Explicit influence-function compensation policy applied when building `FitField2d` KL kernels.
///
/// Only [`Self::None`] is compatible with [`InterpolationOrder::Cubic`] or non-`Cauchy` repulsion
/// kernels; incompatible combinations fail fast with [`CoreError::InvalidInput`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum KernelCompensationPolicy {
    /// Raw grid-sampled kernel values (exact legacy behavior).
    #[default]
    None,
    /// Analytical curvature compensation `G = (1 - alpha * (hx^2 d_xx + hy^2 d_yy) / 6) K`
    /// using the sharp anisotropic positivity threshold `alpha_crit(gamma, hx, hy, softening_sq)`
    /// with `alpha = (scale * alpha_crit).min(1.0)` so `G >= 0` across all grid nodes.
    CurvatureCompensated {
        /// Fraction of the sharp anisotropic positivity threshold in `(0.0, 1.0]`.
        scale: f64,
    },
    /// Bessel-free separable Hockney-Eastwood frequency multiplier
    /// `1.0 + blend * (M_HE(kx, ky) - 1.0)` applied directly to the packed kernel FFT.
    HockneyEastwoodSeparable {
        /// Blend factor toward the separable multiplier in `[0.0, 1.0]` (`0.0` matches raw).
        blend: f64,
    },
}

impl KernelCompensationPolicy {
    /// Validates policy parameter ranges fail-fast.
    pub fn validate(&self) -> CoreResult<()> {
        match *self {
            Self::None => Ok(()),
            Self::CurvatureCompensated { scale } => {
                if !scale.is_finite() || scale <= 0.0 || scale > 1.0 {
                    return Err(CoreError::invalid_input(format!(
                        "CurvatureCompensated scale must be finite and in (0.0, 1.0], got {scale}"
                    )));
                }
                Ok(())
            }
            Self::HockneyEastwoodSeparable { blend } => {
                if !blend.is_finite() || !(0.0..=1.0).contains(&blend) {
                    return Err(CoreError::invalid_input(format!(
                        "HockneyEastwoodSeparable blend must be finite and in [0.0, 1.0], got {blend}"
                    )));
                }
                Ok(())
            }
        }
    }

    /// Validates compatibility against interpolation order and radial repulsion kernel family.
    pub fn validate_compatibility(
        &self,
        order: InterpolationOrder,
        repulsion_kernel: FieldRepulsionKernel,
    ) -> CoreResult<()> {
        self.validate()?;
        if matches!(self, Self::None) {
            return Ok(());
        }
        if order != InterpolationOrder::Bilinear {
            return Err(CoreError::invalid_input(format!(
                "kernel compensation policy {self:?} requires InterpolationOrder::Bilinear, got {order:?}"
            )));
        }
        if !matches!(repulsion_kernel, FieldRepulsionKernel::Cauchy) {
            return Err(CoreError::invalid_input(format!(
                "kernel compensation policy {self:?} requires FieldRepulsionKernel::Cauchy, got {repulsion_kernel:?}"
            )));
        }
        Ok(())
    }

    /// Opt-in check verifying that `CurvatureCompensated` keeps `G_1(0) >= G_2(0)` (so the
    /// virial ratio `V_Q(1) = 1 - Z_2 / Z` stays nonnegative) at grid spacing `h_max` and
    /// squared softening `softening_sq`.
    pub fn validate_positive_virial(&self, h_max: f64, softening_sq: f64) -> CoreResult<()> {
        if matches!(self, Self::CurvatureCompensated { .. }) {
            return validate_curvature_compensation_for_virial(h_max, softening_sq);
        }
        Ok(())
    }
}

/// Computes the exact piecewise minimum squared softening `s_min^2 = a_min(h) - 1.0` required for
/// isotropic [`KernelCompensationPolicy::CurvatureCompensated`] to preserve `G_1(r) >= G_2(r)`
/// globally (so `V_Q(1) = 1 - Z_2 / Z >= 0` for `EulerPade` virial scaling).
///
/// Branches at `h_clip = 3 * sqrt(2 / 5)` (where `alpha_2` clips below `1`) and
/// `h_zero = 3 / sqrt(2)` (where `2 * alpha_2 <= alpha_1` at `a = 1`).
/// Returns `f64::NAN` if `h` is non-finite or negative.
#[inline]
pub fn min_softening_sq_for_curvature_compensation(h: f64) -> f64 {
    if !h.is_finite() || h < 0.0 {
        return f64::NAN;
    }
    if h == 0.0 {
        return 0.0;
    }
    let h2 = h * h;
    // Exact breakpoints: (3 * sqrt(2 / 5))^2 = 18 / 5 = 3.6, (3 / sqrt(2))^2 = 9 / 2 = 4.5.
    let a_min = if h2 <= 3.6 {
        let h4 = h2 * h2;
        0.5 - h2 / 3.0 + (4.0 * h4 + 36.0 * h2 + 9.0).sqrt() / 6.0
    } else if h2 < 4.5 {
        4.0 - (2.0 / 3.0) * h2
    } else {
        1.0
    };
    (a_min - 1.0).max(0.0)
}

/// Opt-in fail-fast validator ensuring `softening_sq >= min_softening_sq_for_curvature_compensation(h_max)`
/// when combining [`KernelCompensationPolicy::CurvatureCompensated`] with virial estimators that
/// require `V_Q(1) > 0` (such as `EulerPade`).
pub fn validate_curvature_compensation_for_virial(h_max: f64, softening_sq: f64) -> CoreResult<()> {
    if !h_max.is_finite() {
        return Err(CoreError::non_finite(
            "validate_curvature_compensation_for_virial::h_max",
        ));
    }
    if h_max < 0.0 {
        return Err(CoreError::invalid_input(format!(
            "h_max must be >= 0.0, got {h_max}"
        )));
    }
    if !softening_sq.is_finite() {
        return Err(CoreError::non_finite(
            "validate_curvature_compensation_for_virial::softening_sq",
        ));
    }
    if softening_sq < 0.0 {
        return Err(CoreError::invalid_input(format!(
            "softening_sq must be >= 0.0, got {softening_sq}"
        )));
    }
    let min_s2 = min_softening_sq_for_curvature_compensation(h_max);
    if softening_sq + 1e-15 < min_s2 {
        return Err(CoreError::invalid_input(format!(
            "CurvatureCompensated softening_sq={softening_sq:.6} (a={:.6}) < required min_softening_sq={min_s2:.6} (a_min={:.6}) at h_max={h_max:.6} to preserve G_1 >= G_2 and V_Q(1) >= 0",
            1.0 + softening_sq,
            1.0 + min_s2,
        )));
    }
    Ok(())
}

/// Computes the sharp anisotropic positivity threshold `alpha_crit` for
/// `G_gamma(x, y) = (1 - alpha * (hx^2 d_xx + hy^2 d_yy) / 6) (a + x^2 + y^2)^(-gamma)`
/// where `a = 1.0 + softening_sq`.
///
/// The quadratic along the larger-spacing axis attains its unique positivity boundary at
/// `alpha_crit = 24 * (gamma + 1) * a * h_max^2 / (gamma * ((2*gamma + 1)*h_max^2 - h_min^2)^2)`.
#[inline]
pub(super) fn alpha_crit_anisotropic(gamma: f64, hx: f64, hy: f64, softening_sq: f64) -> f64 {
    let a = 1.0 + softening_sq;
    let hx2 = hx * hx;
    let hy2 = hy * hy;
    let (hmax2, hmin2) = if hx2 >= hy2 { (hx2, hy2) } else { (hy2, hx2) };
    let denom_inner = (2.0 * gamma + 1.0) * hmax2 - hmin2;
    let denom = gamma * denom_inner * denom_inner;
    if denom <= 0.0 || !denom.is_finite() {
        return 1.0;
    }
    let numer = 24.0 * (gamma + 1.0) * a * hmax2;
    let crit = numer / denom;
    if crit.is_finite() && crit >= 0.0 {
        crit
    } else {
        1.0
    }
}

/// Computes effective damped axis weights `(alpha * hx^2, alpha * hy^2)` for `gamma` and `scale`.
#[inline]
pub(super) fn compensated_axis_weights(
    gamma: f64,
    hx: f64,
    hy: f64,
    softening_sq: f64,
    scale: f64,
) -> (f64, f64) {
    let alpha = (scale * alpha_crit_anisotropic(gamma, hx, hy, softening_sq)).min(1.0);
    (alpha * hx * hx, alpha * hy * hy)
}

/// Evaluates the curvature-compensated generalized Cauchy kernel at `(dx^2, dy^2)`.
#[inline]
pub(super) fn eval_curvature_compensated(
    r2: f64,
    dx_sq: f64,
    dy_sq: f64,
    gamma: f64,
    a: f64,
    alpha_hx2: f64,
    alpha_hy2: f64,
) -> f64 {
    let ar = a + r2;
    let bracket = ar * ar + (gamma / 3.0) * (alpha_hx2 + alpha_hy2) * ar
        - (2.0 * gamma * (gamma + 1.0) / 3.0) * (alpha_hx2 * dx_sq + alpha_hy2 * dy_sq);
    let base = if (gamma - 1.0).abs() < 1e-12 {
        let inv = 1.0 / ar;
        inv * inv * inv
    } else if (gamma - 2.0).abs() < 1e-12 {
        let inv = 1.0 / ar;
        let inv2 = inv * inv;
        inv2 * inv2
    } else {
        ar.powf(-gamma - 2.0)
    };
    base * bracket
}

/// Evaluates the 1D separable Hockney-Eastwood bilinear multiplier
/// `M_HE(theta) = (sin(theta/2) / (theta/2))^4 / ((2 + cos(theta)) / 3)^2`.
#[inline]
pub(super) fn m_he_1d(theta: f64) -> f64 {
    let t = theta.abs();
    if t < 1e-4 {
        let t2 = t * t;
        let t4 = t2 * t2;
        let t6 = t4 * t2;
        return 1.0 + t2 / 6.0 + t4 / 80.0 - t6 / 10_080.0;
    }
    let half = 0.5 * t;
    let sinc = half.sin() / half;
    let s2 = sinc * sinc;
    let s4 = s2 * s2;
    let sigma = (2.0 + t.cos()) / 3.0;
    s4 / (sigma * sigma)
}

#[inline]
fn build_m_he_axis(n: usize) -> Vec<f64> {
    let half = n / 2;
    let scale = TAU / (n as f64);
    (0..n)
        .map(|k| {
            let signed = if k <= half {
                k as f64
            } else {
                k as f64 - n as f64
            };
            m_he_1d(signed * scale)
        })
        .collect()
}

/// Populates raw `stencil_len x stencil_len` nonnegative `(K_1, K_2)` tables for self-term subtraction.
pub(super) fn build_raw_k1_k2_nonneg(
    spec: &IbFftGridSpec,
    kernel: FieldRepulsionKernel,
    screen_inv_sq: f64,
) -> ([[f64; 4]; 4], [[f64; 4]; 4]) {
    let stencil_len = spec.order.stencil_len();
    let mut k1_nonneg = [[0.0_f64; 4]; 4];
    let mut k2_nonneg = [[0.0_f64; 4]; 4];
    for du in 0..stencil_len {
        let dx = du as f64 * spec.hx;
        let dx_sq = dx * dx;
        for dv in 0..stencil_len {
            let dy = dv as f64 * spec.hy;
            let (k1, k2) = kernel.eval_k1_k2(dx_sq + dy * dy, spec.softening_sq, screen_inv_sq);
            k1_nonneg[du][dv] = k1;
            k2_nonneg[du][dv] = k2;
        }
    }
    (k1_nonneg, k2_nonneg)
}

/// Populates the `2x2` nonnegative `(G_1, G_2)` tables for `CurvatureCompensated` Cauchy kernels.
pub(super) fn build_compensated_k1_k2_nonneg(
    spec: &IbFftGridSpec,
    scale: f64,
) -> ([[f64; 4]; 4], [[f64; 4]; 4]) {
    let a = 1.0 + spec.softening_sq;
    let (hx2_1, hy2_1) = compensated_axis_weights(1.0, spec.hx, spec.hy, spec.softening_sq, scale);
    let (hx2_2, hy2_2) = compensated_axis_weights(2.0, spec.hx, spec.hy, spec.softening_sq, scale);
    let mut g1_nonneg = [[0.0_f64; 4]; 4];
    let mut g2_nonneg = [[0.0_f64; 4]; 4];
    for du in 0..2 {
        let dx = du as f64 * spec.hx;
        let dx_sq = dx * dx;
        for dv in 0..2 {
            let dy = dv as f64 * spec.hy;
            let dy_sq = dy * dy;
            let r2 = dx_sq + dy_sq;
            g1_nonneg[du][dv] = eval_curvature_compensated(r2, dx_sq, dy_sq, 1.0, a, hx2_1, hy2_1);
            g2_nonneg[du][dv] = eval_curvature_compensated(r2, dx_sq, dy_sq, 2.0, a, hx2_2, hy2_2);
        }
    }
    (g1_nonneg, g2_nonneg)
}

/// Applies the blended separable Hockney-Eastwood multiplier to an `f64` real-even packed
/// kernel spectrum `FFT(K_1) + i * FFT(K_2)` and returns the exact spatial `2x2` origin values
/// `(G_1[du][dv], G_2[du][dv])` via D2-even inverse DFT without extra 2D FFT allocations.
pub(super) fn apply_he_separable_f64(
    buf: &mut [Complex64],
    pad_nx: usize,
    pad_ny: usize,
    blend: f64,
) -> ([[f64; 4]; 4], [[f64; 4]; 4]) {
    let mx = build_m_he_axis(pad_nx);
    let my = build_m_he_axis(pad_ny);
    let cos_x: Vec<f64> = (0..pad_nx)
        .map(|kx| (TAU * (kx as f64) / (pad_nx as f64)).cos())
        .collect();
    let cos_y: Vec<f64> = (0..pad_ny)
        .map(|ky| (TAU * (ky as f64) / (pad_ny as f64)).cos())
        .collect();

    let mut g1_acc = [[0.0_f64; 2]; 2];
    let mut g2_acc = [[0.0_f64; 2]; 2];

    for ky in 0..pad_ny {
        let my_k = my[ky];
        let cy = cos_y[ky];
        let row = ky * pad_nx;
        let (mut r1_0, mut r1_1) = (0.0_f64, 0.0_f64);
        let (mut r2_0, mut r2_1) = (0.0_f64, 0.0_f64);
        for kx in 0..pad_nx {
            let mult = 1.0 + blend * (mx[kx] * my_k - 1.0);
            let slot = &mut buf[row + kx];
            slot.re *= mult;
            slot.im *= mult;
            let cx = cos_x[kx];
            r1_0 += slot.re;
            r1_1 += slot.re * cx;
            r2_0 += slot.im;
            r2_1 += slot.im * cx;
        }
        g1_acc[0][0] += r1_0;
        g1_acc[1][0] += r1_1;
        g1_acc[0][1] += r1_0 * cy;
        g1_acc[1][1] += r1_1 * cy;
        g2_acc[0][0] += r2_0;
        g2_acc[1][0] += r2_1;
        g2_acc[0][1] += r2_0 * cy;
        g2_acc[1][1] += r2_1 * cy;
    }

    let inv_area = 1.0 / ((pad_nx * pad_ny) as f64);
    let mut g1_nonneg = [[0.0_f64; 4]; 4];
    let mut g2_nonneg = [[0.0_f64; 4]; 4];
    for du in 0..2 {
        for dv in 0..2 {
            g1_nonneg[du][dv] = g1_acc[du][dv] * inv_area;
            g2_nonneg[du][dv] = g2_acc[du][dv] * inv_area;
        }
    }
    (g1_nonneg, g2_nonneg)
}

/// Applies the blended separable Hockney-Eastwood multiplier to an `f32` real-even packed
/// kernel spectrum `FFT(K_1) + i * FFT(K_2)` and returns the exact spatial `2x2` origin values
/// `(G_1[du][dv], G_2[du][dv])` in `f64` precision.
pub(super) fn apply_he_separable_f32(
    buf: &mut [Complex32],
    pad_nx: usize,
    pad_ny: usize,
    blend: f64,
) -> ([[f64; 4]; 4], [[f64; 4]; 4]) {
    let mx = build_m_he_axis(pad_nx);
    let my = build_m_he_axis(pad_ny);
    let cos_x: Vec<f64> = (0..pad_nx)
        .map(|kx| (TAU * (kx as f64) / (pad_nx as f64)).cos())
        .collect();
    let cos_y: Vec<f64> = (0..pad_ny)
        .map(|ky| (TAU * (ky as f64) / (pad_ny as f64)).cos())
        .collect();

    let mut g1_acc = [[0.0_f64; 2]; 2];
    let mut g2_acc = [[0.0_f64; 2]; 2];

    for ky in 0..pad_ny {
        let my_k = my[ky];
        let cy = cos_y[ky];
        let row = ky * pad_nx;
        let (mut r1_0, mut r1_1) = (0.0_f64, 0.0_f64);
        let (mut r2_0, mut r2_1) = (0.0_f64, 0.0_f64);
        for kx in 0..pad_nx {
            let mult = 1.0 + blend * (mx[kx] * my_k - 1.0);
            let slot = &mut buf[row + kx];
            let re = f64::from(slot.re) * mult;
            let im = f64::from(slot.im) * mult;
            slot.re = re as f32;
            slot.im = im as f32;
            let cx = cos_x[kx];
            r1_0 += re;
            r1_1 += re * cx;
            r2_0 += im;
            r2_1 += im * cx;
        }
        g1_acc[0][0] += r1_0;
        g1_acc[1][0] += r1_1;
        g1_acc[0][1] += r1_0 * cy;
        g1_acc[1][1] += r1_1 * cy;
        g2_acc[0][0] += r2_0;
        g2_acc[1][0] += r2_1;
        g2_acc[0][1] += r2_0 * cy;
        g2_acc[1][1] += r2_1 * cy;
    }

    let inv_area = 1.0 / ((pad_nx * pad_ny) as f64);
    let mut g1_nonneg = [[0.0_f64; 4]; 4];
    let mut g2_nonneg = [[0.0_f64; 4]; 4];
    for du in 0..2 {
        for dv in 0..2 {
            g1_nonneg[du][dv] = g1_acc[du][dv] * inv_area;
            g2_nonneg[du][dv] = g2_acc[du][dv] * inv_area;
        }
    }
    (g1_nonneg, g2_nonneg)
}

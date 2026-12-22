use egraph_core::{CoreError, CoreResult, Layout2d, Scalar};

#[path = "virial_jump_dispersion.rs"]
mod virial_jump_dispersion;

use super::space::{TsNetAffinityBacking, TsNetCore};
use super::stage::TsNetStage;
use super::step2d::TsNet2dWorkspace;
use virial_jump_dispersion::solve_two_point_dispersion_scale;

/// Optional 0-FFT analytical stage-transition scale jump policy executed upon entering a
/// subsequent [`TsNetStage`] with positive quadratic compression (`lambda_c > 0.0`).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum VirialScaleJumpPolicy {
    /// Disables analytical stage-transition scale jumps (legacy default).
    #[default]
    None,
    /// Solves the 1D Euler-Pade virial balance equation
    /// $\lambda_{\mathrm{KL}}(\alpha V_P(s) - \widehat{V}_Q(s)) + \tfrac{1}{2}\lambda_c s^2 R^2 = 0$
    /// in $O(|E| + N)$ time with zero additional FFT evaluations, using
    /// $\widehat{V}_Q(s) = 1 - (1 + \kappa_Q s^2)^{-1}$ and $\kappa_Q = V_Q(1)/(1 - V_Q(1))$.
    ///
    /// Fails fast if the backend does not expose a finite `last_virial_q` strictly inside
    /// `(1e-9, 1.0 - 1e-9)` or if `stage.lambda_c == 0.0`.
    EulerPade {
        /// Symmetric multiplicative scale cap (`> 1.0`, finite): constrains `s` to
        /// `[1.0 / max_scale_factor, max_scale_factor]`.
        max_scale_factor: f64,
        /// When `true`, zeros vertex velocities after jumping; when `false`, scales velocities by
        /// the applied scale factor `s`.
        reset_velocity: bool,
    },
    /// Two-point dispersion-corrected virial balance model reproducing multimodal negative virial
    /// elasticity $\frac{d V_Q}{d \ln s^2} = V_Q(1 - V_Q) - 2\operatorname{Var}_{q_s}(Y)$ via two
    /// calibrated distance modes without extra FFT calls.
    TwoPointDispersionCorrected {
        /// Symmetric multiplicative scale cap (`> 1.0`, finite).
        max_scale_factor: f64,
        /// When `true`, zeros vertex velocities after jumping; when `false`, scales velocities by
        /// the applied scale factor `s`.
        reset_velocity: bool,
    },
}

impl VirialScaleJumpPolicy {
    /// Validates scale-jump policy parameters upfront with fail-fast errors.
    pub fn validate(&self) -> CoreResult<()> {
        match *self {
            Self::None => Ok(()),
            Self::EulerPade {
                max_scale_factor, ..
            }
            | Self::TwoPointDispersionCorrected {
                max_scale_factor, ..
            } => {
                if !max_scale_factor.is_finite() || max_scale_factor <= 1.0 {
                    return Err(CoreError::invalid_input(format!(
                        "VirialScaleJumpPolicy max_scale_factor must be finite and > 1.0, got {max_scale_factor}"
                    )));
                }
                Ok(())
            }
        }
    }
}

const VQ_MIN_OPEN_BOUND: f64 = 1e-9;
const VQ_MAX_OPEN_BOUND: f64 = 1.0 - 1e-9;
const BISECTION_STEPS: usize = 32;

fn compute_attraction_virial_scaled<S: Scalar>(
    core: &TsNetCore,
    stage: &TsNetStage,
    xs: &[S],
    ys: &[S],
    scale_sq: f64,
) -> f64 {
    let mut vp = 0.0_f64;
    match &core.affinity {
        TsNetAffinityBacking::WeightedCsr {
            indptr,
            indices,
            p_vals,
        } => {
            let n = xs.len();
            for i in 0..n {
                let xi = xs[i].to_f64();
                let yi = ys[i].to_f64();
                let start = indptr[i] as usize;
                let end = indptr[i + 1] as usize;
                for pos in start..end {
                    let j = indices[pos] as usize;
                    if j == i {
                        continue;
                    }
                    let dx = xi - xs[j].to_f64();
                    let dy = yi - ys[j].to_f64();
                    let sr2 = scale_sq * (dx * dx + dy * dy);
                    vp += p_vals[pos] * (sr2 / (1.0 + sr2));
                }
            }
        }
        TsNetAffinityBacking::Factorized12Hop(aff) => {
            let deg_scale = aff.deg_scale();
            let has_deg = !deg_scale.is_empty();
            let r1 = &core.active_row_scale_1hop;
            for (&u, &v) in aff.u1().iter().zip(aff.v1().iter()) {
                let ui = u as usize;
                let vi = v as usize;
                let dx = xs[ui].to_f64() - xs[vi].to_f64();
                let dy = ys[ui].to_f64() - ys[vi].to_f64();
                let sr2 = scale_sq * (dx * dx + dy * dy);
                let mut p_uv = r1[ui] + r1[vi];
                if has_deg {
                    p_uv *= deg_scale[ui] * deg_scale[vi];
                }
                vp += 2.0 * p_uv * (sr2 / (1.0 + sr2));
            }
            let eff_w2 = core.active_w2;
            if eff_w2 > 0.0 {
                let (u2, v2, w2h) = if core.active_use_coarse
                    && let Some(split) = aff.coarse_2hop_len()
                {
                    (
                        &aff.u2()[..split],
                        &aff.v2()[..split],
                        aff.weights_2hop().map(|w| &w[..split]),
                    )
                } else {
                    (aff.u2(), aff.v2(), aff.weights_2hop())
                };
                let r2 = &core.active_row_scale_2hop;
                if !u2.is_empty() {
                    if let Some(w2h) = w2h {
                        for ((&u, &v), &w) in u2.iter().zip(v2.iter()).zip(w2h.iter()) {
                            let ui = u as usize;
                            let vi = v as usize;
                            let dx = xs[ui].to_f64() - xs[vi].to_f64();
                            let dy = ys[ui].to_f64() - ys[vi].to_f64();
                            let sr2 = scale_sq * (dx * dx + dy * dy);
                            let mut p_uv = (w as f64) * (r2[ui] + r2[vi]);
                            if has_deg {
                                p_uv *= deg_scale[ui] * deg_scale[vi];
                            }
                            vp += 2.0 * p_uv * (sr2 / (1.0 + sr2));
                        }
                    } else {
                        for (&u, &v) in u2.iter().zip(v2.iter()) {
                            let ui = u as usize;
                            let vi = v as usize;
                            let dx = xs[ui].to_f64() - xs[vi].to_f64();
                            let dy = ys[ui].to_f64() - ys[vi].to_f64();
                            let sr2 = scale_sq * (dx * dx + dy * dy);
                            let mut p_uv = r2[ui] + r2[vi];
                            if has_deg {
                                p_uv *= deg_scale[ui] * deg_scale[vi];
                            }
                            vp += 2.0 * p_uv * (sr2 / (1.0 + sr2));
                        }
                    }
                }
            }
            for &(e_idx, mult) in aff.bridge_boosts() {
                let e = e_idx as usize;
                let ui = aff.u1()[e] as usize;
                let vi = aff.v1()[e] as usize;
                let dx = xs[ui].to_f64() - xs[vi].to_f64();
                let dy = ys[ui].to_f64() - ys[vi].to_f64();
                let sr2 = scale_sq * (dx * dx + dy * dy);
                let mut p_uv = r1[ui] + r1[vi];
                if has_deg {
                    p_uv *= deg_scale[ui] * deg_scale[vi];
                }
                vp += 2.0 * (mult - 1.0) * p_uv * (sr2 / (1.0 + sr2));
            }
        }
    }
    let _ = stage;
    vp
}

fn solve_euler_pade_scale<S: Scalar>(
    core: &TsNetCore,
    stage: &TsNetStage,
    xs: &[S],
    ys: &[S],
    rms_sq: f64,
    vq1: f64,
    max_scale_factor: f64,
) -> CoreResult<f64> {
    if !vq1.is_finite() || vq1 <= VQ_MIN_OPEN_BOUND || vq1 >= VQ_MAX_OPEN_BOUND {
        return Err(CoreError::numerical_breakdown(format!(
            "VirialScaleJumpPolicy::EulerPade requires finite last_virial_q in ({VQ_MIN_OPEN_BOUND}, {VQ_MAX_OPEN_BOUND}), got {vq1}"
        )));
    }
    if stage.lambda_c <= 0.0 || !stage.lambda_c.is_finite() {
        return Err(CoreError::invalid_input(format!(
            "VirialScaleJumpPolicy::EulerPade requires stage.lambda_c > 0.0, got {}",
            stage.lambda_c
        )));
    }
    if !rms_sq.is_finite() || rms_sq <= 1e-24 {
        return Err(CoreError::numerical_breakdown(format!(
            "VirialScaleJumpPolicy::EulerPade requires non-degenerate layout radius (R^2 > 1e-24), got {rms_sq}"
        )));
    }

    let n_f64 = (core.num_nodes.max(2)) as f64;
    let ent_coeff = 0.5 * ((n_f64 - 1.0) / n_f64) * stage.lambda_r;
    let s_max_exact = ((2.0 * stage.lambda_kl + ent_coeff) / (stage.lambda_c * rms_sq)).sqrt();
    let s_lo = 1.0 / max_scale_factor;
    let s_hi = max_scale_factor.min(s_max_exact.max(s_lo));

    let kappa_q = vq1 / (1.0 - vq1);
    let eval_f = |s: f64| -> f64 {
        let s2 = s * s;
        let vp = compute_attraction_virial_scaled(core, stage, xs, ys, s2);
        let vq_hat = 1.0 - 1.0 / (1.0 + kappa_q * s2);
        stage.lambda_kl * (stage.exaggeration * vp - vq_hat) + 0.5 * stage.lambda_c * s2 * rms_sq
    };

    let f_lo = eval_f(s_lo);
    if !f_lo.is_finite() {
        return Err(CoreError::numerical_breakdown(
            "VirialScaleJumpPolicy::EulerPade non-finite residual at lower bracket",
        ));
    }
    if f_lo >= 0.0 || s_hi <= s_lo {
        return Ok(s_lo);
    }
    let f_hi = eval_f(s_hi);
    if !f_hi.is_finite() {
        return Err(CoreError::numerical_breakdown(
            "VirialScaleJumpPolicy::EulerPade non-finite residual at upper bracket",
        ));
    }
    if f_hi <= 0.0 {
        return Ok(s_hi);
    }

    let mut lo = s_lo;
    let mut hi = s_hi;
    for _ in 0..BISECTION_STEPS {
        let mid = 0.5 * (lo + hi);
        if mid == lo || mid == hi {
            break;
        }
        let fm = eval_f(mid);
        if !fm.is_finite() {
            return Err(CoreError::numerical_breakdown(
                "VirialScaleJumpPolicy::EulerPade non-finite residual during bisection",
            ));
        }
        if fm < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

/// Bridge subtree equilibrium separation under generalized $\gamma$-Cauchy KL repulsion (T39.2):
/// $r_{\mathrm{eq}} = \sqrt{\max\left(0, \left[\frac{k(n - k)}{Z \alpha_e p_{uv}}\right]^{1/\gamma} - 1\right)}$.
#[allow(dead_code)]
#[inline]
pub fn bridge_subtree_breaking_distance(
    k: f64,
    n: f64,
    z: f64,
    alpha_e: f64,
    p_uv: f64,
    gamma: f64,
) -> f64 {
    if k <= 0.0 || n <= k || z <= 0.0 || alpha_e <= 0.0 || p_uv <= 0.0 || gamma <= 0.0 {
        return 0.0;
    }
    let ratio = (k * (n - k)) / (z * alpha_e * p_uv);
    (ratio.powf(1.0 / gamma) - 1.0).max(0.0).sqrt()
}

/// Applies [`VirialScaleJumpPolicy`] on a 2D stage transition if enabled on `stage`.
///
/// Returns `Ok(Some(scale_factor))` when a jump was applied, or `Ok(None)` when the policy is
/// [`VirialScaleJumpPolicy::None`].
pub(super) fn apply_virial_scale_jump_2d<S: Scalar>(
    layout: &mut Layout2d<S>,
    core: &TsNetCore,
    ws: &mut TsNet2dWorkspace,
    stage: &TsNetStage,
    last_vq1: Option<f64>,
    lr_vel_scale: f64,
) -> CoreResult<Option<f64>> {
    let (is_two_point, max_scale_factor, reset_velocity) = match stage.virial_scale_jump {
        VirialScaleJumpPolicy::None => return Ok(None),
        VirialScaleJumpPolicy::EulerPade {
            max_scale_factor,
            reset_velocity,
        } => (false, max_scale_factor, reset_velocity),
        VirialScaleJumpPolicy::TwoPointDispersionCorrected {
            max_scale_factor,
            reset_velocity,
        } => (true, max_scale_factor, reset_velocity),
    };
    let n = layout.len();
    if n < 2 {
        return Ok(None);
    }
    let vq1 = last_vq1.ok_or_else(|| {
        CoreError::numerical_breakdown(
            "VirialScaleJumpPolicy::EulerPade requires a repulsion backend exposing last_virial_q",
        )
    })?;

    let (mean_x, mean_y, rms_sq) = {
        let xs = layout.x();
        let ys = layout.y();
        let mut mx = 0.0_f64;
        let mut my = 0.0_f64;
        for i in 0..n {
            mx += xs[i].to_f64();
            my += ys[i].to_f64();
        }
        let inv_n = 1.0 / (n as f64);
        mx *= inv_n;
        my *= inv_n;
        let mut r2_sum = 0.0_f64;
        for i in 0..n {
            let cx = xs[i].to_f64() - mx;
            let cy = ys[i].to_f64() - my;
            r2_sum += cx * cx + cy * cy;
        }
        (mx, my, r2_sum * inv_n)
    };

    let s_jump = {
        let xs = layout.x();
        let ys = layout.y();
        if is_two_point {
            solve_two_point_dispersion_scale(core, stage, xs, ys, rms_sq, vq1, max_scale_factor)?
        } else {
            solve_euler_pade_scale(core, stage, xs, ys, rms_sq, vq1, max_scale_factor)?
        }
    };
    if !s_jump.is_finite() || s_jump <= 0.0 {
        return Err(CoreError::numerical_breakdown(format!(
            "VirialScaleJumpPolicy::EulerPade produced invalid scale factor {s_jump}"
        )));
    }

    let (xs_mut, ys_mut) = layout.xy_mut();
    for i in 0..n {
        let nx = S::from_f64((xs_mut[i].to_f64() - mean_x) * s_jump);
        let ny = S::from_f64((ys_mut[i].to_f64() - mean_y) * s_jump);
        if !nx.is_finite() || !ny.is_finite() {
            return Err(CoreError::numerical_breakdown(
                "VirialScaleJumpPolicy::EulerPade produced non-finite coordinates",
            ));
        }
        xs_mut[i] = nx;
        ys_mut[i] = ny;
    }

    if reset_velocity {
        ws.vel_x.fill(0.0);
        ws.vel_y.fill(0.0);
    } else {
        let vs = s_jump * lr_vel_scale;
        for v in &mut ws.vel_x {
            *v *= vs;
        }
        for v in &mut ws.vel_y {
            *v *= vs;
        }
    }
    Ok(Some(s_jump))
}

#[cfg(test)]
#[path = "virial_jump_tests.rs"]
mod tests;

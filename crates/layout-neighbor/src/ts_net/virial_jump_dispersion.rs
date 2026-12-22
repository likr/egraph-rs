use egraph_core::{CoreError, CoreResult, Scalar};

use super::super::space::TsNetCore;
use super::super::stage::TsNetStage;
use super::{
    BISECTION_STEPS, VQ_MAX_OPEN_BOUND, VQ_MIN_OPEN_BOUND, compute_attraction_virial_scaled,
};

/// Evaluates the exact two-point Cauchy ($\gamma=1$) dispersion-corrected virial
/// $\widehat{V}_Q^{(2)}(s) = 1 - \frac{w_1 y_1(s)^2 + w_2 y_2(s)^2}{w_1 y_1(s) + w_2 y_2(s)}$
/// where $y_k(s) = (1 + u_k s^2)^{-1}$.
#[inline]
pub(super) fn eval_two_point_vq(s2: f64, w1: f64, u1: f64, w2: f64, u2: f64) -> f64 {
    let y1 = 1.0 / (1.0 + u1 * s2);
    let y2 = 1.0 / (1.0 + u2 * s2);
    let num = w1 * y1 * y1 + w2 * y2 * y2;
    let den = (w1 * y1 + w2 * y2).max(1e-30);
    (1.0 - num / den).clamp(0.0, 1.0)
}

pub(super) fn find_closest_tau(f1: f64, u1: f64, f2: f64, u2: f64, target_vq: f64) -> f64 {
    if (eval_two_point_vq(1.0, f1, u1, f2, u2) - target_vq).abs() <= 1e-12 {
        return 1.0;
    }
    let n_grid = 48usize;
    let log_lo = (-4.0_f64 * std::f64::consts::LN_10).min(-9.0);
    let log_hi = (4.0_f64 * std::f64::consts::LN_10).max(9.0);
    let mut best: Option<(f64, f64, f64)> = None;
    let mut prev_t = log_lo.exp();
    let mut prev_f = eval_two_point_vq(1.0, f1, prev_t * u1, f2, prev_t * u2) - target_vq;
    if prev_f.abs() <= 1e-14 {
        return prev_t;
    }
    for g in 1..=n_grid {
        let t = (log_lo + (log_hi - log_lo) * (g as f64) / (n_grid as f64)).exp();
        let f = eval_two_point_vq(1.0, f1, t * u1, f2, t * u2) - target_vq;
        if f.abs() <= 1e-14 {
            return t;
        }
        if (prev_f < 0.0 && f > 0.0) || (prev_f > 0.0 && f < 0.0) {
            let dist = (prev_t * t).sqrt().ln().abs();
            if best.is_none_or(|b| dist < b.2) {
                best = Some((prev_t, t, dist));
            }
        }
        prev_t = t;
        prev_f = f;
    }
    let Some((mut lo, mut hi, _)) = best else {
        return 1.0;
    };
    let mut f_lo = eval_two_point_vq(1.0, f1, lo * u1, f2, lo * u2) - target_vq;
    for _ in 0..28 {
        let mid = (lo * hi).sqrt();
        if mid == lo || mid == hi {
            break;
        }
        let fm = eval_two_point_vq(1.0, f1, mid * u1, f2, mid * u2) - target_vq;
        if fm.abs() <= 1e-14 {
            return mid;
        }
        if (fm < 0.0) == (f_lo < 0.0) {
            lo = mid;
            f_lo = fm;
        } else {
            hi = mid;
        }
    }
    (lo * hi).sqrt()
}

/// Calibrates two-cluster distances `(w1, u1, w2, u2)` from deterministic $O(N)$ sampled pairs so
/// `eval_two_point_vq(1.0, w1, u1, w2, u2) == vq1`, then finds the virial balance root nearest `1.0`.
pub(super) fn solve_two_point_dispersion_scale<S: Scalar>(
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
            "VirialScaleJumpPolicy::TwoPointDispersionCorrected requires finite last_virial_q in ({VQ_MIN_OPEN_BOUND}, {VQ_MAX_OPEN_BOUND}), got {vq1}"
        )));
    }
    if stage.lambda_c <= 0.0 || !stage.lambda_c.is_finite() {
        return Err(CoreError::invalid_input(format!(
            "VirialScaleJumpPolicy::TwoPointDispersionCorrected requires stage.lambda_c > 0.0, got {}",
            stage.lambda_c
        )));
    }
    if !rms_sq.is_finite() || rms_sq <= 1e-24 {
        return Err(CoreError::numerical_breakdown(
            "VirialScaleJumpPolicy::TwoPointDispersionCorrected requires R^2 > 1e-24",
        ));
    }

    let n = core.num_nodes.max(2);
    let sample_cap = 2048usize;
    let mut r2_samples = Vec::with_capacity(sample_cap);
    let stride = if n > 2 {
        let mut s = (n / 3).max(1);
        while s > 1 {
            let (mut a, mut b) = (s, n);
            while b != 0 {
                let r = a % b;
                a = b;
                b = r;
            }
            if a == 1 {
                break;
            }
            s -= 1;
        }
        s.max(1)
    } else {
        1
    };
    let step_i = (n / 512).max(1);
    for i in (0..n).step_by(step_i) {
        let xi = xs[i].to_f64();
        let yi = ys[i].to_f64();
        for k in 1..=4usize {
            let j = (i + k * stride) % n;
            if j == i {
                continue;
            }
            let dx = xi - xs[j].to_f64();
            let dy = yi - ys[j].to_f64();
            let r2 = dx * dx + dy * dy;
            if r2.is_finite() && r2 > 0.0 {
                r2_samples.push(r2);
                if r2_samples.len() >= sample_cap {
                    break;
                }
            }
        }
        if r2_samples.len() >= sample_cap {
            break;
        }
    }

    let kappa_q = vq1 / (1.0 - vq1);
    let (w1, u1, w2, u2) = if r2_samples.len() >= 4 {
        let q_mean: f64 =
            r2_samples.iter().map(|&r2| 1.0 / (1.0 + r2)).sum::<f64>() / (r2_samples.len() as f64);
        let (mut c1, mut c2, mut r2_1, mut r2_2) = (0usize, 0usize, 0.0_f64, 0.0_f64);
        for &r2 in &r2_samples {
            if 1.0 / (1.0 + r2) >= q_mean {
                c1 += 1;
                r2_1 += r2;
            } else {
                c2 += 1;
                r2_2 += r2;
            }
        }
        if c1 > 0 && c2 > 0 {
            let f1 = (c1 as f64) / (r2_samples.len() as f64);
            let f2 = 1.0 - f1;
            let raw_u1 = (r2_1 / (c1 as f64)).max(1e-12);
            let raw_u2 = (r2_2 / (c2 as f64)).max(raw_u1 * 1.0001);
            // Negative elasticity can make VQ(1; tau) non-monotone in tau; bracket closest to tau=1.
            let tau = find_closest_tau(f1, raw_u1, f2, raw_u2, vq1);
            (f1, tau * raw_u1, f2, tau * raw_u2)
        } else {
            (0.5, kappa_q, 0.5, kappa_q)
        }
    } else {
        (0.5, kappa_q, 0.5, kappa_q)
    };

    let n_f64 = n as f64;
    let ent_coeff = 0.5 * ((n_f64 - 1.0) / n_f64) * stage.lambda_r;
    let s_max_exact = ((2.0 * stage.lambda_kl + ent_coeff) / (stage.lambda_c * rms_sq)).sqrt();
    let s_lo = 1.0 / max_scale_factor;
    let s_hi = max_scale_factor.min(s_max_exact.max(s_lo));
    if s_hi <= s_lo {
        return Ok(s_lo);
    }

    let eval_f = |s: f64| -> f64 {
        let s2 = s * s;
        let vp = compute_attraction_virial_scaled(core, stage, xs, ys, s2);
        let vq_hat = eval_two_point_vq(s2, w1, u1, w2, u2);
        stage.lambda_kl * (stage.exaggeration * vp - vq_hat) + 0.5 * stage.lambda_c * s2 * rms_sq
    };

    // Negative virial elasticity can create multiple roots; pick the bracket closest to s = 1.0.
    let grid_n = 32usize;
    let log_lo = s_lo.ln();
    let log_hi = s_hi.ln();
    let mut best_bracket: Option<(f64, f64, f64)> = None;
    let mut prev_s = s_lo;
    let mut prev_f = eval_f(prev_s);
    for g in 1..=grid_n {
        let s = (log_lo + (log_hi - log_lo) * (g as f64) / (grid_n as f64)).exp();
        let f = eval_f(s);
        if prev_f.is_finite()
            && f.is_finite()
            && ((prev_f <= 0.0 && f >= 0.0) || (prev_f >= 0.0 && f <= 0.0))
        {
            let mid = 0.5 * (prev_s + s);
            let dist = mid.ln().abs();
            if best_bracket.is_none_or(|b| dist < b.2) {
                best_bracket = Some((prev_s, s, dist));
            }
        }
        prev_s = s;
        prev_f = f;
    }

    if let Some((mut lo, mut hi, _)) = best_bracket {
        let mut f_lo = eval_f(lo);
        if f_lo.abs() <= 1e-14 {
            return Ok(lo);
        }
        for _ in 0..BISECTION_STEPS {
            let mid = 0.5 * (lo + hi);
            if mid == lo || mid == hi {
                break;
            }
            let fm = eval_f(mid);
            if fm.abs() <= 1e-14 {
                return Ok(mid);
            }
            if (fm < 0.0) == (f_lo < 0.0) {
                lo = mid;
                f_lo = fm;
            } else {
                hi = mid;
            }
        }
        return Ok(0.5 * (lo + hi));
    }

    let f_lo = eval_f(s_lo);
    let f_hi = eval_f(s_hi);
    if f_lo.abs() <= f_hi.abs() {
        Ok(s_lo)
    } else {
        Ok(s_hi)
    }
}

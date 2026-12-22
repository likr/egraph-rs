use egraph_core::{CoreError, CoreResult, Layout3d, LayoutStorage, Scalar};

use super::step2d::deterministic_hash_unit_dir;
use super::target::GuMapCore;

pub(super) fn validate_basic_3d<S: Scalar>(
    core: &GuMapCore,
    target: &Layout3d<S>,
) -> CoreResult<()> {
    if target.len() != core.num_nodes {
        return Err(CoreError::dimension_mismatch(
            core.num_nodes,
            target.len(),
            "GuMapSolver::validate_target",
        ));
    }
    LayoutStorage::validate_finite(target)
}

pub(super) fn step_3d<S: Scalar>(core: &mut GuMapCore, layout: &mut Layout3d<S>) -> CoreResult<()> {
    let n = core.num_nodes;
    let (xs, ys, zs) = layout.xyz_mut();

    if core.epoch == 0
        && xs.iter().all(|&v| v == S::ZERO)
        && ys.iter().all(|&v| v == S::ZERO)
        && zs.iter().all(|&v| v == S::ZERO)
    {
        for idx in 0..n {
            xs[idx] = S::from_f64(core.rng.next_f64() * 20.0 - 10.0);
            ys[idx] = S::from_f64(core.rng.next_f64() * 20.0 - 10.0);
            zs[idx] = S::from_f64(core.rng.next_f64() * 20.0 - 10.0);
        }
    }

    let alpha = S::from_f64(
        core.config.learning_rate * (1.0 - (core.epoch as f64) / (core.config.iterations as f64)),
    );
    let a_s = S::from_f64(core.a);
    let b_s = S::from_f64(core.b);
    let two_s = S::from_f64(2.0);
    let half_s = S::from_f64(0.5);
    let two_b_s = S::from_f64(2.0 * core.b);
    let two_ab_s = S::from_f64(2.0 * core.a * core.b);
    let four_s = S::from_f64(core.config.grad_clamp);
    let eps_sq_s = S::from_f64(core.config.min_dist_sq_clamp);
    let rep_eps_s = S::from_f64(core.config.repulsive_dist_sq_eps);
    let eps_norm_s = S::from_f64(1e-12);
    let zero_push_scale_s = S::from_f64(1e-4);

    let neg_rate = core.config.negative_sample_rate;
    let m = core.edge_src.len();

    for idx in 0..m {
        let p_edge = core.edge_weight[idx] as f64;
        if p_edge <= 0.0 || (p_edge < 1.0 && core.rng.next_f64() > p_edge) {
            continue;
        }

        let i = core.edge_src[idx] as usize;
        let j = core.edge_tgt[idx] as usize;

        let dx = xs[i] - xs[j];
        let dy = ys[i] - ys[j];
        let dz = zs[i] - zs[j];
        let d2 = (dx * dx + dy * dy + dz * dz).max(eps_sq_s);
        let d_2b = d2.powf(b_s);
        let d_pow = d_2b / d2;
        let attr_mag = two_ab_s * d_pow / (S::ONE + a_s * d_2b);
        let prox_step = if attr_mag.is_finite() {
            let step = alpha * attr_mag;
            step / (S::ONE + two_s * step)
        } else {
            half_s
        };
        if prox_step.is_finite() {
            let delta_x = -prox_step * dx;
            let delta_y = -prox_step * dy;
            let delta_z = -prox_step * dz;
            let new_ix = xs[i] + delta_x;
            let new_iy = ys[i] + delta_y;
            let new_iz = zs[i] + delta_z;
            let new_jx = xs[j] - delta_x;
            let new_jy = ys[j] - delta_y;
            let new_jz = zs[j] - delta_z;
            if new_ix.is_finite() {
                xs[i] = new_ix;
            }
            if new_iy.is_finite() {
                ys[i] = new_iy;
            }
            if new_iz.is_finite() {
                zs[i] = new_iz;
            }
            if new_jx.is_finite() {
                xs[j] = new_jx;
            }
            if new_jy.is_finite() {
                ys[j] = new_jy;
            }
            if new_jz.is_finite() {
                zs[j] = new_jz;
            }
        }

        for neg_idx in 0..neg_rate {
            let k = core.rng.gen_range_usize(n);
            if k == i {
                continue;
            }
            let r_dx = xs[i] - xs[k];
            let r_dy = ys[i] - ys[k];
            let r_dz = zs[i] - zs[k];
            let r_d2_raw = r_dx * r_dx + r_dy * r_dy + r_dz * r_dz;
            let r_norm = r_d2_raw.sqrt();
            let (r_delta_x, r_delta_y, r_delta_z) = if r_norm > eps_norm_s && r_norm.is_finite() {
                let r_d2 = r_d2_raw.max(eps_sq_s);
                let r_d_2b = r_d2.powf(b_s);
                let denom = (r_d2_raw + rep_eps_s) * (S::ONE + a_s * r_d_2b);
                let rep_coeff = if denom > S::ZERO && denom.is_finite() {
                    let raw_rep = two_b_s / denom;
                    let rep_mag = if raw_rep.is_finite() {
                        (raw_rep * r_norm).min(four_s)
                    } else {
                        four_s
                    };
                    rep_mag / r_norm
                } else {
                    S::ZERO
                };
                let rep_step = alpha * rep_coeff;
                (rep_step * r_dx, rep_step * r_dy, rep_step * r_dz)
            } else {
                let mut e_hat = [0.0_f64; 3];
                deterministic_hash_unit_dir(
                    core.config.seed,
                    core.epoch,
                    idx,
                    neg_idx,
                    i,
                    k,
                    &mut e_hat,
                );
                let rep_mag = (two_b_s / rep_eps_s * zero_push_scale_s).min(four_s);
                let rep_step = alpha * rep_mag;
                (
                    rep_step * S::from_f64(e_hat[0]),
                    rep_step * S::from_f64(e_hat[1]),
                    rep_step * S::from_f64(e_hat[2]),
                )
            };
            let new_ix = xs[i] + r_delta_x;
            let new_iy = ys[i] + r_delta_y;
            let new_iz = zs[i] + r_delta_z;
            if new_ix.is_finite() {
                xs[i] = new_ix;
            }
            if new_iy.is_finite() {
                ys[i] = new_iy;
            }
            if new_iz.is_finite() {
                zs[i] = new_iz;
            }
            if core.config.symmetric_negative {
                let new_kx = xs[k] - r_delta_x;
                let new_ky = ys[k] - r_delta_y;
                let new_kz = zs[k] - r_delta_z;
                if new_kx.is_finite() {
                    xs[k] = new_kx;
                }
                if new_ky.is_finite() {
                    ys[k] = new_ky;
                }
                if new_kz.is_finite() {
                    zs[k] = new_kz;
                }
            }
        }
    }

    Ok(())
}

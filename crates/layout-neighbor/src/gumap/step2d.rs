use egraph_core::{CoreError, CoreResult, Layout2d, LayoutStorage, Scalar};

use super::target::GuMapCore;

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

pub(super) fn deterministic_hash_unit_dir(
    seed: u64,
    epoch: usize,
    edge_idx: usize,
    neg_idx: usize,
    i: usize,
    k: usize,
    out: &mut [f64],
) {
    let base = splitmix64(seed)
        ^ splitmix64((epoch as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ splitmix64((edge_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        ^ splitmix64((neg_idx as u64).wrapping_mul(0x94D0_49BB_1331_11EB))
        ^ splitmix64(((i as u64) << 32) | (k as u64));
    let mut sum_sq = 0.0_f64;
    for (d, slot) in out.iter_mut().enumerate() {
        let h = splitmix64(base ^ (d as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93));
        let u = ((h >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0;
        *slot = u;
        sum_sq += u * u;
    }
    let norm = sum_sq.sqrt();
    if norm > 1e-12 && norm.is_finite() {
        let inv = 1.0 / norm;
        for slot in out.iter_mut() {
            *slot *= inv;
        }
    } else if !out.is_empty() {
        out.fill(0.0);
        out[0] = 1.0;
    }
}

pub(super) fn validate_basic_2d<S: Scalar>(
    core: &GuMapCore,
    target: &Layout2d<S>,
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

pub(super) fn step_2d<S: Scalar>(core: &mut GuMapCore, layout: &mut Layout2d<S>) -> CoreResult<()> {
    let n = core.num_nodes;
    let (xs, ys) = layout.xy_mut();

    if core.epoch == 0 && xs.iter().all(|&v| v == S::ZERO) && ys.iter().all(|&v| v == S::ZERO) {
        for idx in 0..n {
            xs[idx] = S::from_f64(core.rng.next_f64() * 20.0 - 10.0);
            ys[idx] = S::from_f64(core.rng.next_f64() * 20.0 - 10.0);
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
        let d2 = (dx * dx + dy * dy).max(eps_sq_s);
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
            let new_ix = xs[i] + delta_x;
            let new_iy = ys[i] + delta_y;
            let new_jx = xs[j] - delta_x;
            let new_jy = ys[j] - delta_y;
            if new_ix.is_finite() {
                xs[i] = new_ix;
            }
            if new_iy.is_finite() {
                ys[i] = new_iy;
            }
            if new_jx.is_finite() {
                xs[j] = new_jx;
            }
            if new_jy.is_finite() {
                ys[j] = new_jy;
            }
        }

        for neg_idx in 0..neg_rate {
            let k = core.rng.gen_range_usize(n);
            if k == i {
                continue;
            }
            let r_dx = xs[i] - xs[k];
            let r_dy = ys[i] - ys[k];
            let r_d2_raw = r_dx * r_dx + r_dy * r_dy;
            let r_norm = r_d2_raw.sqrt();
            let (r_delta_x, r_delta_y) = if r_norm > eps_norm_s && r_norm.is_finite() {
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
                (rep_step * r_dx, rep_step * r_dy)
            } else {
                let mut e_hat = [0.0_f64; 2];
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
                )
            };
            let new_ix = xs[i] + r_delta_x;
            let new_iy = ys[i] + r_delta_y;
            if new_ix.is_finite() {
                xs[i] = new_ix;
            }
            if new_iy.is_finite() {
                ys[i] = new_iy;
            }
            if core.config.symmetric_negative {
                let new_kx = xs[k] - r_delta_x;
                let new_ky = ys[k] - r_delta_y;
                if new_kx.is_finite() {
                    xs[k] = new_kx;
                }
                if new_ky.is_finite() {
                    ys[k] = new_ky;
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use egraph_core::{Graph, IterativeSolver, Layout2d};

    use crate::gumap::{GuMapConfig, GuMapSolver};
    use egraph_neighborhood::SparseProbabilities;

    #[test]
    fn test_gumap_vector_norm_repulsion_clamp_at_small_radius() {
        // Two non-adjacent vertices placed at r = 1e-4 should experience vector-norm
        // repulsion ~ 1.79 (not 4e-4 from scalar clamping).
        let probs =
            SparseProbabilities::from_csr(3, vec![0, 1, 2, 2], vec![1, 0], vec![1.0, 1.0]).unwrap();
        let cfg = GuMapConfig::new()
            .with_iterations(1)
            .with_negative_sample_rate(20)
            .with_symmetric_negative(false)
            .with_seed(42);
        let mut solver = GuMapSolver::<Layout2d<f64>>::from_fuzzy_set(probs, cfg).unwrap();
        // Place vertex 0 and vertex 2 at r = 1e-4 apart along x.
        let mut layout = Layout2d::from_xy(vec![0.0, 5.0, -1e-4], vec![0.0, 0.0, 0.0]).unwrap();
        solver.step(&mut layout).unwrap();
        // Vertex 0 is pushed strongly away from vertex 2 (>> 4e-4).
        assert!(
            layout.x()[0] > 0.5,
            "expected strong vector-norm repulsion from r=1e-4 collision, got x0={}",
            layout.x()[0]
        );
    }

    #[test]
    fn test_gumap_non_inverting_1d_near_attraction() {
        // Single edge at short distance r = 0.2 should contract strictly without flipping sign.
        let g = Graph::<f64>::from_edges(2, &[(0, 1)], None, false, false).unwrap();
        let cfg = GuMapConfig::new()
            .with_iterations(1)
            .with_negative_sample_rate(0)
            .with_learning_rate(1.0)
            .with_seed(42);
        let mut solver = GuMapSolver::<Layout2d<f64>>::new(&g, cfg).unwrap();
        let mut layout = Layout2d::from_xy(vec![-0.1, 0.1], vec![0.0, 0.0]).unwrap();
        solver.step(&mut layout).unwrap();
        assert!(
            layout.x()[0] < layout.x()[1],
            "expected non-inverting contraction (x0 < x1), got x0={}, x1={}",
            layout.x()[0],
            layout.x()[1]
        );
        let r_new = layout.x()[1] - layout.x()[0];
        assert!(
            r_new > 0.0 && r_new < 0.2,
            "expected 0 < r_new < 0.2, got {r_new}"
        );
    }
}

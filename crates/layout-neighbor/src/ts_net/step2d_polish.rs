//! Late-stage scale-normalized $(b, \gamma)$ variational polish step for 2D
//! [`TsNetSolver`](super::TsNetSolver).

use egraph_core::{CoreResult, ForceBufferMut, Layout2d, LayoutStorage, Scalar};
use egraph_spatial_fft::FieldRepulsionKernel;

use super::arn_state::LaplacianMajorizerScratch;
use super::repulsion::TsNetRepulsion;
use super::scale_polish::{
    RECOMMENDED_GRID_COMP_COEFF, ScaleNormalizedPolishConfig, c_rep_curvature_bound,
    scale_normalized_attr_factor,
};
use super::secant_precond::det_sum_slice_f64_seq;
use super::secant_vtile::{SecantVTileCache, should_use_secant_vtile};
use super::space::{TsNetAffinityBacking, TsNetCore};
use super::step2d::{TsNet2dWorkspace, validate_finite_slice};

pub(super) fn compute_active_row_sums(core: &TsNetCore) -> Vec<f64> {
    let n = core.num_nodes;
    let mut row_sums = vec![0.0_f64; n];
    match &core.affinity {
        TsNetAffinityBacking::WeightedCsr {
            indptr,
            indices,
            p_vals,
        } => {
            for i in 0..n {
                let s = indptr[i] as usize;
                let e = indptr[i + 1] as usize;
                let mut acc = 0.0_f64;
                for pos in s..e {
                    if indices[pos] as usize != i {
                        acc += p_vals[pos];
                    }
                }
                row_sums[i] = acc;
            }
        }
        TsNetAffinityBacking::Factorized12Hop(aff) => {
            let deg_scale = aff.deg_scale();
            let has_deg = !deg_scale.is_empty();
            let r1 = &core.active_row_scale_1hop;
            for (&u, &v) in aff.u1().iter().zip(aff.v1().iter()) {
                let ui = u as usize;
                let vi = v as usize;
                let mut p_uv = r1[ui] + r1[vi];
                if has_deg {
                    p_uv *= deg_scale[ui] * deg_scale[vi];
                }
                row_sums[ui] += p_uv;
                row_sums[vi] += p_uv;
            }
            if core.active_w2 > 0.0 {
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
                let r2s = &core.active_row_scale_2hop;
                for (e, (&u, &v)) in u2.iter().zip(v2.iter()).enumerate() {
                    let ui = u as usize;
                    let vi = v as usize;
                    let mut p_uv = r2s[ui] + r2s[vi];
                    if has_deg {
                        p_uv *= deg_scale[ui] * deg_scale[vi];
                    }
                    if let Some(w2h) = w2h {
                        p_uv *= w2h[e] as f64;
                    }
                    row_sums[ui] += p_uv;
                    row_sums[vi] += p_uv;
                }
            }
            for &(e_idx, mult) in aff.bridge_boosts() {
                let e = e_idx as usize;
                let ui = aff.u1()[e] as usize;
                let vi = aff.v1()[e] as usize;
                let mut p_uv = r1[ui] + r1[vi];
                if has_deg {
                    p_uv *= deg_scale[ui] * deg_scale[vi];
                }
                let delta = (mult - 1.0) * p_uv;
                row_sums[ui] += delta;
                row_sums[vi] += delta;
            }
        }
    }
    row_sums
}

pub(super) fn assemble_polish_attraction<S: Scalar>(
    core: &TsNetCore,
    xs: &[S],
    ys: &[S],
    attr_b: f64,
    vtile_cache: &mut Option<SecantVTileCache>,
    attr_x: &mut [f64],
    attr_y: &mut [f64],
) {
    let n = core.num_nodes;
    match &core.affinity {
        TsNetAffinityBacking::WeightedCsr {
            indptr,
            indices,
            p_vals,
        } => {
            for i in 0..n {
                let xi = xs[i].to_f64();
                let yi = ys[i].to_f64();
                let s = indptr[i] as usize;
                let e = indptr[i + 1] as usize;
                let mut ax = 0.0_f64;
                let mut ay = 0.0_f64;
                for pos in s..e {
                    let j = indices[pos] as usize;
                    if j == i {
                        continue;
                    }
                    let dx = xi - xs[j].to_f64();
                    let dy = yi - ys[j].to_f64();
                    let r2 = dx * dx + dy * dy;
                    let q = scale_normalized_attr_factor(r2, attr_b);
                    let mult = p_vals[pos] * q;
                    ax += mult * dx;
                    ay += mult * dy;
                }
                attr_x[i] = ax;
                attr_y[i] = ay;
            }
        }
        TsNetAffinityBacking::Factorized12Hop(aff) => {
            let deg_scale = aff.deg_scale();
            let has_deg = !deg_scale.is_empty();
            let r1 = &core.active_row_scale_1hop;
            let u1 = aff.u1();
            let v1 = aff.v1();
            let (active_u2, active_v2, active_w2h) = if core.active_w2 <= 0.0 {
                (&[][..], &[][..], None)
            } else if core.active_use_coarse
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
            let twohop_shard = core
                .config
                .twohop_shard_policy
                .active_shard(core.stage_idx, core.stage_iter);

            if should_use_secant_vtile(aff, active_u2.len(), twohop_shard) {
                let cache = vtile_cache.get_or_insert_with(SecantVTileCache::default);
                cache.sync(
                    n,
                    u1,
                    v1,
                    active_u2,
                    active_v2,
                    twohop_shard.map(|(k, ordering, _)| (k, ordering)),
                );
                cache.assemble_polish_2d(
                    r1,
                    &core.active_row_scale_2hop,
                    core.active_w2,
                    twohop_shard,
                    xs,
                    ys,
                    attr_b,
                    attr_x,
                    attr_y,
                );
            } else {
                attr_x[..n].fill(0.0);
                attr_y[..n].fill(0.0);
                for (&u, &v) in u1.iter().zip(v1.iter()) {
                    let ui = u as usize;
                    let vi = v as usize;
                    let dx = xs[ui].to_f64() - xs[vi].to_f64();
                    let dy = ys[ui].to_f64() - ys[vi].to_f64();
                    let r2 = dx * dx + dy * dy;
                    let q = scale_normalized_attr_factor(r2, attr_b);
                    let mut p_uv = r1[ui] + r1[vi];
                    if has_deg {
                        p_uv *= deg_scale[ui] * deg_scale[vi];
                    }
                    let mult = p_uv * q;
                    let fx = mult * dx;
                    let fy = mult * dy;
                    attr_x[ui] += fx;
                    attr_y[ui] += fy;
                    attr_x[vi] -= fx;
                    attr_y[vi] -= fy;
                }
                if core.active_w2 > 0.0 && !active_u2.is_empty() {
                    let r2s = &core.active_row_scale_2hop;
                    for (e, (&u, &v)) in active_u2.iter().zip(active_v2.iter()).enumerate() {
                        let ui = u as usize;
                        let vi = v as usize;
                        let dx = xs[ui].to_f64() - xs[vi].to_f64();
                        let dy = ys[ui].to_f64() - ys[vi].to_f64();
                        let r2 = dx * dx + dy * dy;
                        let q = scale_normalized_attr_factor(r2, attr_b);
                        let mut p_uv = r2s[ui] + r2s[vi];
                        if has_deg {
                            p_uv *= deg_scale[ui] * deg_scale[vi];
                        }
                        if let Some(w2h) = active_w2h {
                            p_uv *= w2h[e] as f64;
                        }
                        let mult = p_uv * q;
                        let fx = mult * dx;
                        let fy = mult * dy;
                        attr_x[ui] += fx;
                        attr_y[ui] += fy;
                        attr_x[vi] -= fx;
                        attr_y[vi] -= fy;
                    }
                }
            }

            for &(e_idx, mult) in aff.bridge_boosts() {
                let e = e_idx as usize;
                let ui = u1[e] as usize;
                let vi = v1[e] as usize;
                let dx = xs[ui].to_f64() - xs[vi].to_f64();
                let dy = ys[ui].to_f64() - ys[vi].to_f64();
                let r2 = dx * dx + dy * dy;
                let q = scale_normalized_attr_factor(r2, attr_b);
                let mut p_uv = r1[ui] + r1[vi];
                if has_deg {
                    p_uv *= deg_scale[ui] * deg_scale[vi];
                }
                let delta = (mult - 1.0) * p_uv * q;
                let fx = delta * dx;
                let fy = delta * dy;
                attr_x[ui] += fx;
                attr_y[ui] += fy;
                attr_x[vi] -= fx;
                attr_y[vi] -= fy;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn step_2d_polish<S: Scalar, R: TsNetRepulsion<Layout2d<S>>>(
    layout: &mut Layout2d<S>,
    core: &TsNetCore,
    ws: &mut TsNet2dWorkspace,
    backend: &R,
    backend_state: &mut R::State,
    polish_cfg: ScaleNormalizedPolishConfig,
    polish_start: usize,
    polish_steps: usize,
) -> CoreResult<()> {
    let n = core.num_nodes;
    let nf = n as f64;
    if !ws.polish_started {
        ws.polish_started = true;
        ws.vel_x.fill(0.0);
        ws.vel_y.fill(0.0);
        backend.on_polish_enter(backend_state, polish_cfg.gamma_end)?;
        ws.polish_row_sums = compute_active_row_sums(core);
    } else if ws.polish_row_sums.len() != n {
        ws.polish_row_sums = compute_active_row_sums(core);
    }

    let p_step = core.iteration - polish_start;
    let frac = (p_step as f64) / (polish_steps.saturating_sub(1).max(1) as f64);
    let (b_t, gamma_t, lr_mult) = polish_cfg.ramp_at(frac);
    let s_lr = core.active_stage_lr * lr_mult;
    let kernel = if (gamma_t - 1.0).abs() <= 1e-12 {
        FieldRepulsionKernel::Cauchy
    } else {
        FieldRepulsionKernel::GeneralizedCauchy { gamma: gamma_t }
    };

    if ws.attr_x.len() != n {
        ws.attr_x.resize(n, 0.0);
        ws.attr_y.resize(n, 0.0);
    }
    if ws.rep_x.len() != n {
        ws.rep_x.resize(n, 0.0);
        ws.rep_y.resize(n, 0.0);
    }
    if ws.next_x.len() != n {
        ws.next_x.resize(n, 0.0);
        ws.next_y.resize(n, 0.0);
    }

    let sc = ws
        .lap_scratch
        .get_or_insert_with(LaplacianMajorizerScratch::default);
    assemble_polish_attraction(
        core,
        layout.x(),
        layout.y(),
        b_t,
        &mut sc.vtile_cache,
        &mut ws.attr_x,
        &mut ws.attr_y,
    );
    validate_finite_slice(&ws.attr_x, "TsNetSolver(2d)::polish_attr_x")?;
    validate_finite_slice(&ws.attr_y, "TsNetSolver(2d)::polish_attr_y")?;

    backend.evaluate_repulsion(
        backend_state,
        layout,
        kernel,
        core.config.entropy_kernel,
        core.config.epsilon_r,
        false,
        ForceBufferMut::Soa2d {
            x: &mut ws.rep_x,
            y: &mut ws.rep_y,
        },
        ForceBufferMut::Soa2d {
            x: &mut ws.ent_x,
            y: &mut ws.ent_y,
        },
    )?;
    validate_finite_slice(&ws.rep_x, "TsNetSolver(2d)::polish_rep_x")?;
    validate_finite_slice(&ws.rep_y, "TsNetSolver(2d)::polish_rep_y")?;

    let inv_gamma = 1.0 / gamma_t;
    let use_pq = gamma_t > 1.01;
    let h_max = backend.last_grid_h_max(backend_state).unwrap_or(1.0);
    let c_rep = c_rep_curvature_bound(kernel, 0.0);
    let rep_coeff =
        (c_rep / 8.0) * (1.0 + RECOMMENDED_GRID_COMP_COEFF * gamma_t * h_max * h_max) * inv_gamma;
    let phi_1_opt = backend.last_phi_1(backend_state);
    let total_z_opt = backend.last_total_z(backend_state);
    let inv_z = total_z_opt.map(|z| 1.0 / z.max(1e-12));

    {
        let xs = layout.x();
        let ys = layout.y();
        for i in 0..n {
            let gx = 4.0 * (ws.attr_x[i] - inv_gamma * ws.rep_x[i]);
            let gy = 4.0 * (ws.attr_y[i] - inv_gamma * ws.rep_y[i]);
            let lr_i = if use_pq {
                let p_i = ws.polish_row_sums[i];
                let q_i = match (phi_1_opt, inv_z) {
                    (Some(phi_1), Some(iz)) if phi_1.len() == n => phi_1[i] * iz,
                    _ => 1.0 / nf,
                };
                let d_ii = (nf * (p_i + rep_coeff * q_i)).max(1.0);
                s_lr / d_ii
            } else {
                s_lr
            };
            let vx = (0.5 * ws.vel_x[i] - lr_i * gx).clamp(-1e4, 1e4);
            let vy = (0.5 * ws.vel_y[i] - lr_i * gy).clamp(-1e4, 1e4);
            ws.vel_x[i] = vx;
            ws.vel_y[i] = vy;
            let xi = xs[i].to_f64();
            let yi = ys[i].to_f64();
            let nx = xi + vx;
            let ny = yi + vy;
            ws.next_x[i] = if nx.is_finite() { nx } else { xi };
            ws.next_y[i] = if ny.is_finite() { ny } else { yi };
        }
    }

    let mx = det_sum_slice_f64_seq(&ws.next_x) / nf;
    let my = det_sum_slice_f64_seq(&ws.next_y) / nf;
    let (xm, ym) = layout.xy_mut();
    for i in 0..n {
        let cx = S::from_f64(ws.next_x[i] - mx);
        let cy = S::from_f64(ws.next_y[i] - my);
        if cx.is_finite() {
            xm[i] = cx;
        }
        if cy.is_finite() {
            ym[i] = cy;
        }
    }
    LayoutStorage::validate_finite(layout)?;
    Ok(())
}

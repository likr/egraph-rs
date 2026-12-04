use egraph_core::{CoreError, CoreResult, Layout3d, LayoutStorage, Scalar};

use super::config::TsNetStage;
use super::repulsion::{
    TsNetAttractionGraph, TsNetCore, TsNetForceLayout, TsNetRepulsion, TsNetSpaceKind,
    TsNetUpdateParams, TsNetWorkspace,
};

#[derive(Debug, Clone)]
pub(super) struct TsNet3dWorkspace {
    attr: Vec<f64>,
    vel: Vec<f64>,
    gains: Vec<f64>,
    rep: Vec<f64>,
    ent: Vec<f64>,
    met: Vec<f64>,
}

impl TsNet3dWorkspace {
    pub(super) fn new(num_nodes: usize, any_entropy: bool) -> Self {
        let ent_len = if any_entropy { num_nodes * 3 } else { 0 };
        Self {
            attr: vec![0.0; num_nodes * 3],
            vel: vec![0.0; num_nodes * 3],
            gains: vec![1.0; num_nodes * 3],
            rep: vec![0.0; num_nodes * 3],
            ent: vec![0.0; ent_len],
            met: Vec::new(),
        }
    }
}

pub(super) fn validate_3d<S: Scalar>(core: &TsNetCore, layout: &Layout3d<S>) -> CoreResult<()> {
    if layout.len() != core.num_nodes {
        return Err(CoreError::dimension_mismatch(
            core.num_nodes,
            layout.len(),
            "TsNetSolver::validate_target",
        ));
    }
    LayoutStorage::validate_finite(layout)
}

fn compute_attractions_3d<S: Scalar>(
    core: &TsNetCore,
    ws: &mut TsNet3dWorkspace,
    layout: &Layout3d<S>,
    stage: &TsNetStage,
) {
    let n = core.num_nodes;
    let exag = stage.exaggeration;
    let attr_gamma = core.config.repulsion_kernel.attr_gamma();
    let coer = stage.coercive_1hop;
    let spring = stage.spring_1hop;
    let dz = stage.spring_deadzone;
    let tether = if coer > 0.0 || spring > 0.0 {
        core.edge_tether.as_deref()
    } else {
        None
    };

    let xs = layout.x();
    let ys = layout.y();
    let zs = layout.z();

    match core.attraction_graph(stage) {
        TsNetAttractionGraph::SymmetricWeightedCsr {
            indptr,
            indices,
            p_vals,
        } => {
            for i in 0..n {
                let xi = xs[i].to_f64();
                let yi = ys[i].to_f64();
                let zi = zs[i].to_f64();
                let start = indptr[i] as usize;
                let end = indptr[i + 1] as usize;
                let mut ax = 0.0_f64;
                let mut ay = 0.0_f64;
                let mut az = 0.0_f64;
                for pos in start..end {
                    let j = indices[pos] as usize;
                    if j == i {
                        continue;
                    }
                    let dx = xi - xs[j].to_f64();
                    let dy = yi - ys[j].to_f64();
                    let dz_v = zi - zs[j].to_f64();
                    let dist_sq = dx * dx + dy * dy + dz_v * dz_v;
                    let tw = tether.map_or(0.0, |t| t[pos] as f64);
                    let mult = TsNetCore::attraction_edge_mult(
                        p_vals[pos],
                        exag,
                        attr_gamma,
                        dist_sq,
                        tw,
                        coer,
                        spring,
                        dz,
                    );
                    ax += mult * dx;
                    ay += mult * dy;
                    az += mult * dz_v;
                }
                ws.attr[3 * i] = ax;
                ws.attr[3 * i + 1] = ay;
                ws.attr[3 * i + 2] = az;
            }
        }
        TsNetAttractionGraph::UndirectedFactorized12Hop {
            u1,
            v1,
            u2,
            v2,
            w2,
            row_scale,
            deg_scale,
            ..
        } => {
            ws.attr.fill(0.0);
            let exag_gamma = exag * attr_gamma;
            let has_deg = !deg_scale.is_empty();
            let mut accum = |us: &[u32], vs: &[u32], scale: f64| {
                for (&u, &v) in us.iter().zip(vs.iter()) {
                    let ui = u as usize;
                    let vi = v as usize;
                    let dx = xs[ui].to_f64() - xs[vi].to_f64();
                    let dy = ys[ui].to_f64() - ys[vi].to_f64();
                    let dz_v = zs[ui].to_f64() - zs[vi].to_f64();
                    let s = if has_deg {
                        deg_scale[ui] * deg_scale[vi]
                    } else {
                        1.0
                    };
                    let p = scale * s * (row_scale[ui] + row_scale[vi]);
                    let mult = (p * exag_gamma) / (1.0 + dx * dx + dy * dy + dz_v * dz_v);
                    let fx = mult * dx;
                    let fy = mult * dy;
                    let fz = mult * dz_v;
                    ws.attr[3 * ui] += fx;
                    ws.attr[3 * ui + 1] += fy;
                    ws.attr[3 * ui + 2] += fz;
                    ws.attr[3 * vi] -= fx;
                    ws.attr[3 * vi + 1] -= fy;
                    ws.attr[3 * vi + 2] -= fz;
                }
            };
            accum(u1, v1, 1.0);
            if w2 > 0.0 && !u2.is_empty() {
                accum(u2, v2, w2);
            }
        }
    }
}

pub(super) fn step_3d<S: Scalar, B: TsNetRepulsion<Layout3d<S>>>(
    layout: &mut Layout3d<S>,
    core: &mut TsNetCore,
    workspace: &mut TsNetWorkspace,
    backend: &B,
    backend_state: &mut B::State,
) -> CoreResult<()> {
    let TsNetSpaceKind::Euclidean3d(ws) = &mut workspace.0 else {
        return Err(CoreError::numerical_breakdown(
            "TsNet3dWorkspace variant mismatch",
        ));
    };

    let stage = core.config.stages[core.stage_idx].clone();
    let compute_entropy = stage.lambda_r > 0.0;
    let use_met = stage.lambda_metric > 0.0 && core.metric_anchor.is_some();

    if !core.stage_entered {
        let stage_lr = core.config.compute_stage_lr(&stage, core.num_nodes);
        if stage_lr < core.prev_stage_lr {
            let vel_scale = stage_lr / core.prev_stage_lr;
            for v in &mut ws.vel {
                *v *= vel_scale;
            }
        }
        core.prev_stage_lr = stage_lr;
        core.active_stage_lr = stage_lr;
        backend.on_stage_enter_with_kernels(
            backend_state,
            core.config.epsilon_r,
            compute_entropy,
            core.config.entropy_kernel,
            core.config.kernel_cache_tolerance,
        )?;
        if let Some(ref mut anc) = core.metric_anchor
            && stage.lambda_metric > 0.0
        {
            anc.update_scale_alpha_3d(layout.x(), layout.y(), layout.z());
        }
        core.stage_entered = true;
    } else if use_met {
        let alpha_interval = core.config.alpha_update_interval.max(1);
        if core.iteration.is_multiple_of(alpha_interval)
            && let Some(ref mut anc) = core.metric_anchor
        {
            anc.update_scale_alpha_3d(layout.x(), layout.y(), layout.z());
        }
    }

    let attr_params = core.attraction_params(&stage);
    if let Some(res) =
        backend.try_compute_attraction(backend_state, layout, &attr_params, &mut ws.attr)
    {
        res?;
        if ws.attr.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::non_finite(
                "TsNetRepulsion::try_compute_attraction::attr_forces",
            ));
        }
    } else {
        compute_attractions_3d(core, ws, layout, &stage);
    }

    let eff_ek = core
        .config
        .entropy_kernel
        .unwrap_or_else(|| backend.default_entropy_kernel_for_state(backend_state));
    backend.compute_repulsion_with_kernels(
        backend_state,
        layout,
        core.config.repulsion_kernel,
        eff_ek,
        core.config.epsilon_r,
        compute_entropy,
        &mut ws.rep,
        &mut ws.ent,
    )?;

    let n = core.num_nodes;
    if use_met {
        if ws.met.len() != n * 3 {
            ws.met.resize(n * 3, 0.0);
        }
        if let Some(ref anc) = core.metric_anchor {
            let met_params = TsNetCore::metric_anchor_params(anc, true);
            if let Some(res) =
                backend.try_compute_metric_anchor(backend_state, layout, &met_params, &mut ws.met)
            {
                res?;
                if ws.met.iter().any(|v| !v.is_finite()) {
                    return Err(CoreError::non_finite(
                        "TsNetRepulsion::try_compute_metric_anchor::met_forces",
                    ));
                }
            } else {
                anc.accumulate_forces_3d(layout.x(), layout.y(), layout.z(), &mut ws.met);
            }
        }
    }

    let effective_lr = core.effective_step_lr(&stage);
    let momentum = stage.momentum.unwrap_or(core.config.momentum);
    let use_jacobi = core.config.jacobi_precondition;
    let adaptive_gains = core.config.adaptive_gains;
    let ent_slice = if compute_entropy {
        ws.ent.as_slice()
    } else {
        &[]
    };
    let update_params = TsNetUpdateParams {
        attr_forces: &ws.attr,
        rep_forces: &ws.rep,
        ent_forces: ent_slice,
        forces: TsNetForceLayout::Interleaved {
            attr_forces: &ws.attr,
            rep_forces: &ws.rep,
            ent_forces: ent_slice,
        },
        metric_forces: use_met.then_some(ws.met.as_slice()),
        inv_jacobi: &core.inv_jacobi,
        jacobi_precondition: use_jacobi,
        compute_entropy,
        lambda_kl: stage.lambda_kl,
        lambda_c: stage.lambda_c,
        lambda_r: stage.lambda_r,
        lambda_metric: stage.lambda_metric,
        effective_lr,
        momentum,
        adaptive_gains,
        max_step_norm: core.config.max_step_norm,
    };

    if let Some(res) = backend.try_apply_update_with_gains(
        backend_state,
        layout,
        &mut ws.vel,
        &mut ws.gains,
        &update_params,
    ) {
        res?;
        LayoutStorage::validate_finite(layout)?;
        if ws.vel.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::non_finite(
                "TsNetRepulsion::try_apply_update::vel",
            ));
        }
        if ws.gains.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::non_finite(
                "TsNetRepulsion::try_apply_update_with_gains::gains",
            ));
        }
        return Ok(());
    }

    let n_f64 = n as f64;
    let n_sq_f64 = n_f64 * n_f64;
    let lambda_sum =
        (stage.lambda_kl + stage.lambda_c + stage.lambda_r).max(core.config.min_lambda_sum);

    let mut mean_x = 0.0_f64;
    let mut mean_y = 0.0_f64;
    let mut mean_z = 0.0_f64;
    {
        let xs = layout.x();
        let ys = layout.y();
        let zs = layout.z();
        for i in 0..n {
            let xi = xs[i].to_f64();
            let yi = ys[i].to_f64();
            let zi = zs[i].to_f64();

            let grad_kl_x = 4.0 * (ws.attr[3 * i] - ws.rep[3 * i]);
            let grad_kl_y = 4.0 * (ws.attr[3 * i + 1] - ws.rep[3 * i + 1]);
            let grad_kl_z = 4.0 * (ws.attr[3 * i + 2] - ws.rep[3 * i + 2]);

            let grad_c_x = xi / n_f64;
            let grad_c_y = yi / n_f64;
            let grad_c_z = zi / n_f64;

            let (grad_r_x, grad_r_y, grad_r_z) = if compute_entropy {
                (
                    -ws.ent[3 * i] / n_sq_f64,
                    -ws.ent[3 * i + 1] / n_sq_f64,
                    -ws.ent[3 * i + 2] / n_sq_f64,
                )
            } else {
                (0.0, 0.0, 0.0)
            };

            let mut raw_gx = (stage.lambda_kl * grad_kl_x
                + stage.lambda_c * grad_c_x
                + stage.lambda_r * grad_r_x)
                / lambda_sum;
            let mut raw_gy = (stage.lambda_kl * grad_kl_y
                + stage.lambda_c * grad_c_y
                + stage.lambda_r * grad_r_y)
                / lambda_sum;
            let mut raw_gz = (stage.lambda_kl * grad_kl_z
                + stage.lambda_c * grad_c_z
                + stage.lambda_r * grad_r_z)
                / lambda_sum;
            if use_met {
                raw_gx += stage.lambda_metric * (4.0 * ws.met[3 * i]);
                raw_gy += stage.lambda_metric * (4.0 * ws.met[3 * i + 1]);
                raw_gz += stage.lambda_metric * (4.0 * ws.met[3 * i + 2]);
            }
            let gx = if raw_gx.is_finite() { raw_gx } else { 0.0 };
            let gy = if raw_gy.is_finite() { raw_gy } else { 0.0 };
            let gz = if raw_gz.is_finite() { raw_gz } else { 0.0 };

            let lr_i = if use_jacobi {
                effective_lr * core.inv_jacobi[i]
            } else {
                effective_lr
            };
            let (mut vx, mut vy, mut vz) = if adaptive_gains {
                let g_x = TsNetCore::jacobs_gain_step(gx, ws.vel[3 * i], ws.gains[3 * i]);
                let g_y = TsNetCore::jacobs_gain_step(gy, ws.vel[3 * i + 1], ws.gains[3 * i + 1]);
                let g_z = TsNetCore::jacobs_gain_step(gz, ws.vel[3 * i + 2], ws.gains[3 * i + 2]);
                ws.gains[3 * i] = g_x;
                ws.gains[3 * i + 1] = g_y;
                ws.gains[3 * i + 2] = g_z;
                (
                    momentum * ws.vel[3 * i] - lr_i * g_x * gx,
                    momentum * ws.vel[3 * i + 1] - lr_i * g_y * gy,
                    momentum * ws.vel[3 * i + 2] - lr_i * g_z * gz,
                )
            } else {
                (
                    momentum * ws.vel[3 * i] - lr_i * gx,
                    momentum * ws.vel[3 * i + 1] - lr_i * gy,
                    momentum * ws.vel[3 * i + 2] - lr_i * gz,
                )
            };
            if !vx.is_finite() {
                vx = 0.0;
            }
            if !vy.is_finite() {
                vy = 0.0;
            }
            if !vz.is_finite() {
                vz = 0.0;
            }
            if let Some(cap) = core.config.max_step_norm {
                let norm = vx.hypot(vy).hypot(vz);
                if norm > cap {
                    let scale = cap / norm;
                    vx *= scale;
                    vy *= scale;
                    vz *= scale;
                }
            }
            ws.vel[3 * i] = vx;
            ws.vel[3 * i + 1] = vy;
            ws.vel[3 * i + 2] = vz;

            let cand_x = xi + vx;
            let cand_y = yi + vy;
            let cand_z = zi + vz;
            let new_x = if cand_x.is_finite() { cand_x } else { xi };
            let new_y = if cand_y.is_finite() { cand_y } else { yi };
            let new_z = if cand_z.is_finite() { cand_z } else { zi };

            ws.attr[3 * i] = new_x;
            ws.attr[3 * i + 1] = new_y;
            ws.attr[3 * i + 2] = new_z;
            mean_x += new_x;
            mean_y += new_y;
            mean_z += new_z;
        }
    }

    mean_x /= n_f64;
    mean_y /= n_f64;
    mean_z /= n_f64;
    let shift_x = if mean_x.is_finite() { mean_x } else { 0.0 };
    let shift_y = if mean_y.is_finite() { mean_y } else { 0.0 };
    let shift_z = if mean_z.is_finite() { mean_z } else { 0.0 };

    let (xs_mut, ys_mut, zs_mut) = layout.xyz_mut();
    for i in 0..n {
        let cx = S::from_f64(ws.attr[3 * i] - shift_x);
        let cy = S::from_f64(ws.attr[3 * i + 1] - shift_y);
        let cz = S::from_f64(ws.attr[3 * i + 2] - shift_z);
        if cx.is_finite() {
            xs_mut[i] = cx;
        }
        if cy.is_finite() {
            ys_mut[i] = cy;
        }
        if cz.is_finite() {
            zs_mut[i] = cz;
        }
    }
    Ok(())
}

use egraph_core::{CoreError, CoreResult, Layout2d, LayoutStorage, Scalar};

use super::config::TsNetStage;
use super::repulsion::{
    TsNetCore, TsNetRepulsion, TsNetSpaceKind, TsNetUpdateParams, TsNetWorkspace,
};

#[derive(Debug, Clone)]
pub(super) struct TsNet2dWorkspace {
    pub(super) attr: Vec<f64>,
    pub(super) vel: Vec<f64>,
    pub(super) rep: Vec<f64>,
    pub(super) ent: Vec<f64>,
    pub(super) met: Vec<f64>,
}

impl TsNet2dWorkspace {
    pub(super) fn new(num_nodes: usize, any_entropy: bool) -> Self {
        let ent_len = if any_entropy { num_nodes * 2 } else { 0 };
        Self {
            attr: vec![0.0; num_nodes * 2],
            vel: vec![0.0; num_nodes * 2],
            rep: vec![0.0; num_nodes * 2],
            ent: vec![0.0; ent_len],
            met: Vec::new(),
        }
    }
}

pub(super) fn validate_2d<S: Scalar>(core: &TsNetCore, layout: &Layout2d<S>) -> CoreResult<()> {
    if layout.len() != core.num_nodes {
        return Err(CoreError::dimension_mismatch(
            core.num_nodes,
            layout.len(),
            "TsNetSolver::validate_target",
        ));
    }
    LayoutStorage::validate_finite(layout)
}

fn compute_attractions_2d<S: Scalar>(
    core: &TsNetCore,
    ws: &mut TsNet2dWorkspace,
    xs: &[S],
    ys: &[S],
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

    for i in 0..n {
        let xi = xs[i].to_f64();
        let yi = ys[i].to_f64();
        let start = core.indptr[i] as usize;
        let end = core.indptr[i + 1] as usize;
        let mut ax = 0.0_f64;
        let mut ay = 0.0_f64;
        for pos in start..end {
            let j = core.indices[pos] as usize;
            if j == i {
                continue;
            }
            let dx = xi - xs[j].to_f64();
            let dy = yi - ys[j].to_f64();
            let dist_sq = dx * dx + dy * dy;
            let tw = tether.map_or(0.0, |t| t[pos] as f64);
            let mult = TsNetCore::attraction_edge_mult(
                core.p_vals[pos],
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
        }
        ws.attr[2 * i] = ax;
        ws.attr[2 * i + 1] = ay;
    }
}

pub(super) fn step_2d<S: Scalar, B: TsNetRepulsion<Layout2d<S>>>(
    layout: &mut Layout2d<S>,
    core: &mut TsNetCore,
    workspace: &mut TsNetWorkspace,
    backend: &B,
    backend_state: &mut B::State,
) -> CoreResult<()> {
    let TsNetSpaceKind::Euclidean2d(ws) = &mut workspace.0 else {
        return Err(CoreError::numerical_breakdown(
            "TsNet2dWorkspace variant mismatch",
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
        backend.on_stage_enter(backend_state, core.config.epsilon_r, compute_entropy)?;
        if let Some(ref mut anc) = core.metric_anchor
            && stage.lambda_metric > 0.0
        {
            anc.update_scale_alpha_2d(layout.x(), layout.y());
        }
        core.stage_entered = true;
    } else if use_met {
        let alpha_interval = core.config.alpha_update_interval.max(1);
        if core.iteration.is_multiple_of(alpha_interval)
            && let Some(ref mut anc) = core.metric_anchor
        {
            anc.update_scale_alpha_2d(layout.x(), layout.y());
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
        compute_attractions_2d(core, ws, layout.x(), layout.y(), &stage);
    }

    backend.compute_repulsion_with_kernel(
        backend_state,
        layout,
        core.config.repulsion_kernel,
        core.config.epsilon_r,
        compute_entropy,
        &mut ws.rep,
        &mut ws.ent,
    )?;

    let n = core.num_nodes;
    if use_met {
        if ws.met.len() != n * 2 {
            ws.met.resize(n * 2, 0.0);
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
                anc.accumulate_forces_2d(layout.x(), layout.y(), &mut ws.met);
            }
        }
    }

    let effective_lr = core.effective_step_lr(&stage);
    let momentum = core.config.momentum;
    let use_jacobi = core.config.jacobi_precondition;
    let update_params = TsNetUpdateParams {
        attr_forces: &ws.attr,
        rep_forces: &ws.rep,
        ent_forces: &ws.ent,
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
        max_step_norm: core.config.max_step_norm,
    };

    if let Some(res) = backend.try_apply_update(backend_state, layout, &mut ws.vel, &update_params)
    {
        res?;
        LayoutStorage::validate_finite(layout)?;
        if ws.vel.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::non_finite(
                "TsNetRepulsion::try_apply_update::vel",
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
    {
        let xs = layout.x();
        let ys = layout.y();
        for i in 0..n {
            let xi = xs[i].to_f64();
            let yi = ys[i].to_f64();

            let grad_kl_x = 4.0 * (ws.attr[2 * i] - ws.rep[2 * i]);
            let grad_kl_y = 4.0 * (ws.attr[2 * i + 1] - ws.rep[2 * i + 1]);

            let grad_c_x = xi / n_f64;
            let grad_c_y = yi / n_f64;

            let (grad_r_x, grad_r_y) = if compute_entropy {
                (-ws.ent[2 * i] / n_sq_f64, -ws.ent[2 * i + 1] / n_sq_f64)
            } else {
                (0.0, 0.0)
            };

            let mut raw_gx = (stage.lambda_kl * grad_kl_x
                + stage.lambda_c * grad_c_x
                + stage.lambda_r * grad_r_x)
                / lambda_sum;
            let mut raw_gy = (stage.lambda_kl * grad_kl_y
                + stage.lambda_c * grad_c_y
                + stage.lambda_r * grad_r_y)
                / lambda_sum;
            if use_met {
                raw_gx += stage.lambda_metric * (4.0 * ws.met[2 * i]);
                raw_gy += stage.lambda_metric * (4.0 * ws.met[2 * i + 1]);
            }
            let gx = if raw_gx.is_finite() { raw_gx } else { 0.0 };
            let gy = if raw_gy.is_finite() { raw_gy } else { 0.0 };

            let lr_i = if use_jacobi {
                effective_lr * core.inv_jacobi[i]
            } else {
                effective_lr
            };
            let mut vx = momentum * ws.vel[2 * i] - lr_i * gx;
            let mut vy = momentum * ws.vel[2 * i + 1] - lr_i * gy;
            if !vx.is_finite() {
                vx = 0.0;
            }
            if !vy.is_finite() {
                vy = 0.0;
            }
            if let Some(cap) = core.config.max_step_norm {
                let norm = vx.hypot(vy);
                if norm > cap {
                    let scale = cap / norm;
                    vx *= scale;
                    vy *= scale;
                }
            }
            ws.vel[2 * i] = vx;
            ws.vel[2 * i + 1] = vy;

            let cand_x = xi + vx;
            let cand_y = yi + vy;
            let new_x = if cand_x.is_finite() { cand_x } else { xi };
            let new_y = if cand_y.is_finite() { cand_y } else { yi };

            // Reuse `attr` as temporary `f64` coordinate buffer before recentering.
            ws.attr[2 * i] = new_x;
            ws.attr[2 * i + 1] = new_y;
            mean_x += new_x;
            mean_y += new_y;
        }
    }

    mean_x /= n_f64;
    mean_y /= n_f64;
    let shift_x = if mean_x.is_finite() { mean_x } else { 0.0 };
    let shift_y = if mean_y.is_finite() { mean_y } else { 0.0 };

    let (xs_mut, ys_mut) = layout.xy_mut();
    for i in 0..n {
        let cx = S::from_f64(ws.attr[2 * i] - shift_x);
        let cy = S::from_f64(ws.attr[2 * i + 1] - shift_y);
        if cx.is_finite() {
            xs_mut[i] = cx;
        }
        if cy.is_finite() {
            ys_mut[i] = cy;
        }
    }

    Ok(())
}

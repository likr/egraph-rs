use egraph_core::{
    CoreError, CoreResult, LayoutStorage, ManifoldKind, ManifoldLayout2d, RiemannianLayout, Scalar,
};

use crate::manifold_utils::{clamp_manifold_tangent_step, guard_spherical_boundary};

use super::config::TsNetStage;
use super::manifold_center::CompressionCenter;
use super::repulsion::{
    TsNetAttractionGraph, TsNetCore, TsNetForceLayout, TsNetRepulsion, TsNetSpaceKind,
    TsNetUpdateParams, TsNetWorkspace,
};

/// Geodesic tangent-space scratch buffers for [`TsNetSolver`](super::TsNetSolver) on [`ManifoldLayout2d`].
#[derive(Debug, Clone)]
pub(super) struct TsNetManifoldWorkspace {
    pub(super) locked_kind: Option<ManifoldKind>,
    pub(super) attr: Vec<f64>,
    pub(super) vel: Vec<f64>,
    pub(super) gains: Vec<f64>,
    pub(super) rep: Vec<f64>,
    pub(super) ent: Vec<f64>,
    pub(super) met: Vec<f64>,
    pub(super) log_buf: [f64; 2],
}

impl TsNetManifoldWorkspace {
    pub(super) fn new(num_nodes: usize, any_entropy: bool) -> Self {
        let ent_len = if any_entropy { num_nodes * 2 } else { 0 };
        Self {
            locked_kind: None,
            attr: vec![0.0; num_nodes * 2],
            vel: vec![0.0; num_nodes * 2],
            gains: vec![1.0; num_nodes * 2],
            rep: vec![0.0; num_nodes * 2],
            ent: vec![0.0; ent_len],
            met: Vec::new(),
            log_buf: [0.0; 2],
        }
    }
}

pub(super) fn validate_manifold<S: Scalar>(
    core: &TsNetCore,
    workspace: &TsNetWorkspace,
    layout: &ManifoldLayout2d<S>,
) -> CoreResult<()> {
    if layout.len() != core.num_nodes {
        return Err(CoreError::dimension_mismatch(
            core.num_nodes,
            layout.len(),
            "TsNetSolver::validate_target",
        ));
    }
    if let TsNetSpaceKind::Manifold2d(ws) = &workspace.0
        && let Some(prev) = ws.locked_kind
        && prev != layout.kind()
    {
        return Err(CoreError::invalid_input(
            "TsNetSolver::validate_target: cannot switch ManifoldKind on stateful solver",
        ));
    }
    LayoutStorage::validate_finite(layout)
}

fn compute_attractions_manifold<S: Scalar>(
    core: &TsNetCore,
    ws: &mut TsNetManifoldWorkspace,
    layout: &ManifoldLayout2d<S>,
    stage: &TsNetStage,
) -> CoreResult<()> {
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

    match core.attraction_graph(stage) {
        TsNetAttractionGraph::SymmetricWeightedCsr {
            indptr,
            indices,
            p_vals,
        } => {
            for i in 0..n {
                let start = indptr[i] as usize;
                let end = indptr[i + 1] as usize;
                let mut ax = 0.0_f64;
                let mut ay = 0.0_f64;
                for pos in start..end {
                    let j = indices[pos] as usize;
                    if j == i {
                        continue;
                    }
                    let (tx_s, ty_s) = layout.tangent_delta(i, j)?;
                    let dx = -tx_s.to_f64();
                    let dy = -ty_s.to_f64();
                    let dist_sq = dx * dx + dy * dy;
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
                }
                ws.attr[2 * i] = ax;
                ws.attr[2 * i + 1] = ay;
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
            let mut accum = |us: &[u32], vs: &[u32], scale: f64| -> CoreResult<()> {
                for (&u, &v) in us.iter().zip(vs.iter()) {
                    let ui = u as usize;
                    let vi = v as usize;
                    let s = if has_deg {
                        deg_scale[ui] * deg_scale[vi]
                    } else {
                        1.0
                    };
                    let p = scale * s * (row_scale[ui] + row_scale[vi]);
                    let (tx_u, ty_u) = layout.tangent_delta(ui, vi)?;
                    let dx_u = -tx_u.to_f64();
                    let dy_u = -ty_u.to_f64();
                    let mult_u = (p * exag_gamma) / (1.0 + dx_u * dx_u + dy_u * dy_u);
                    ws.attr[2 * ui] += mult_u * dx_u;
                    ws.attr[2 * ui + 1] += mult_u * dy_u;

                    let (tx_v, ty_v) = layout.tangent_delta(vi, ui)?;
                    let dx_v = -tx_v.to_f64();
                    let dy_v = -ty_v.to_f64();
                    let mult_v = (p * exag_gamma) / (1.0 + dx_v * dx_v + dy_v * dy_v);
                    ws.attr[2 * vi] += mult_v * dx_v;
                    ws.attr[2 * vi + 1] += mult_v * dy_v;
                }
                Ok(())
            };
            accum(u1, v1, 1.0)?;
            if w2 > 0.0 && !u2.is_empty() {
                accum(u2, v2, w2)?;
            }
        }
    }
    Ok(())
}

pub(super) fn step_manifold<S: Scalar, B: TsNetRepulsion<ManifoldLayout2d<S>>>(
    layout: &mut ManifoldLayout2d<S>,
    core: &mut TsNetCore,
    workspace: &mut TsNetWorkspace,
    backend: &B,
    backend_state: &mut B::State,
) -> CoreResult<()> {
    let TsNetSpaceKind::Manifold2d(ws) = &mut workspace.0 else {
        return Err(CoreError::numerical_breakdown(
            "TsNetManifoldWorkspace variant mismatch",
        ));
    };

    if ws.locked_kind.is_none() {
        ws.locked_kind = Some(layout.kind());
    }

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
            anc.update_scale_alpha_riemannian(layout);
        }
        core.stage_entered = true;
    } else if use_met {
        let alpha_interval = core.config.alpha_update_interval.max(1);
        if core.iteration.is_multiple_of(alpha_interval)
            && let Some(ref mut anc) = core.metric_anchor
        {
            anc.update_scale_alpha_riemannian(layout);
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
        compute_attractions_manifold(core, ws, layout, &stage)?;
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
        if ws.met.len() != n * 2 {
            ws.met.resize(n * 2, 0.0);
        }
        if let Some(ref anc) = core.metric_anchor {
            let met_params = TsNetCore::metric_anchor_params(anc, false);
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
                anc.accumulate_forces_riemannian(layout, 2, &mut ws.met, &mut ws.log_buf, false)?;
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

    let n_sq_f64 = (n as f64) * (n as f64);
    let lambda_sum =
        (stage.lambda_kl + stage.lambda_c + stage.lambda_r).max(core.config.min_lambda_sum);
    let center = if stage.lambda_c > 0.0 {
        CompressionCenter::compute(layout)
    } else {
        CompressionCenter::None
    };

    for i in 0..n {
        let grad_kl_x = 4.0 * (ws.attr[2 * i] - ws.rep[2 * i]);
        let grad_kl_y = 4.0 * (ws.attr[2 * i + 1] - ws.rep[2 * i + 1]);
        let (grad_c_x, grad_c_y) = if stage.lambda_c > 0.0 {
            center.gradient_at(layout, i)
        } else {
            (0.0, 0.0)
        };
        let (grad_r_x, grad_r_y) = if compute_entropy {
            (-ws.ent[2 * i] / n_sq_f64, -ws.ent[2 * i + 1] / n_sq_f64)
        } else {
            (0.0, 0.0)
        };

        let mut raw_gx =
            (stage.lambda_kl * grad_kl_x + stage.lambda_c * grad_c_x + stage.lambda_r * grad_r_x)
                / lambda_sum;
        let mut raw_gy =
            (stage.lambda_kl * grad_kl_y + stage.lambda_c * grad_c_y + stage.lambda_r * grad_r_y)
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
        let (raw_vx, raw_vy) = if adaptive_gains {
            let g_x = TsNetCore::jacobs_gain_step(gx, ws.vel[2 * i], ws.gains[2 * i]);
            let g_y = TsNetCore::jacobs_gain_step(gy, ws.vel[2 * i + 1], ws.gains[2 * i + 1]);
            ws.gains[2 * i] = g_x;
            ws.gains[2 * i + 1] = g_y;
            (
                momentum * ws.vel[2 * i] - lr_i * g_x * gx,
                momentum * ws.vel[2 * i + 1] - lr_i * g_y * gy,
            )
        } else {
            (
                momentum * ws.vel[2 * i] - lr_i * gx,
                momentum * ws.vel[2 * i + 1] - lr_i * gy,
            )
        };
        let (mut cvx, mut cvy) = clamp_manifold_tangent_step(layout, raw_vx, raw_vy);
        if let Some(cap) = core.config.max_step_norm {
            let norm = cvx.hypot(cvy);
            if norm > cap {
                let scale = cap / norm;
                cvx *= scale;
                cvy *= scale;
            }
        }
        ws.vel[2 * i] = cvx;
        ws.vel[2 * i + 1] = cvy;
    }

    for i in 0..n {
        let vx = ws.vel[2 * i];
        let vy = ws.vel[2 * i + 1];
        if vx != 0.0 || vy != 0.0 {
            let delta = [vx, vy];
            let mut vel = [vx, vy];
            layout.exp_map_and_transport(i, &delta, &mut vel)?;
            guard_spherical_boundary(layout, i)?;
            ws.vel[2 * i] = if vel[0].is_finite() { vel[0] } else { 0.0 };
            ws.vel[2 * i + 1] = if vel[1].is_finite() { vel[1] } else { 0.0 };
        }
    }

    Ok(())
}

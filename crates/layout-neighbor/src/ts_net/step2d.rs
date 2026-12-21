use egraph_core::{
    CoreError, CoreResult, ForceBufferMut, ForceBufferRef, Layout2d, LayoutStorage, Scalar,
};

use super::arn_state::{ArnLookaheadState, LaplacianMajorizerScratch};
use super::repulsion::{
    TsNetCore, TsNetRepulsion, TsNetSpaceKind, TsNetStepKernels, TsNetUpdateParams, TsNetWorkspace,
};
use super::stage_affinities::sync_stage_affinities_2d;
use super::step2d_polish::step_2d_polish;
use super::step2d_precond::step_2d_preconditioned_arn;
use super::virial_jump::apply_virial_scale_jump_2d;

#[derive(Debug, Clone)]
pub(super) struct TsNet2dWorkspace {
    pub(super) attr_x: Vec<f64>,
    pub(super) attr_y: Vec<f64>,
    pub(super) vel_x: Vec<f64>,
    pub(super) vel_y: Vec<f64>,
    pub(super) gains_x: Vec<f64>,
    pub(super) gains_y: Vec<f64>,
    pub(super) rep_x: Vec<f64>,
    pub(super) rep_y: Vec<f64>,
    pub(super) ent_x: Vec<f64>,
    pub(super) ent_y: Vec<f64>,
    pub(super) met_x: Vec<f64>,
    pub(super) met_y: Vec<f64>,
    pub(super) perm_cache: Option<(Vec<u32>, Vec<u32>)>,
    pub(super) lap_scratch: Option<LaplacianMajorizerScratch>,
    pub(super) arn_state: Option<ArnLookaheadState>,
    pub(super) polish_started: bool,
    pub(super) polish_row_sums: Vec<f64>,
    pub(super) prev_stage_exag: f64,
    pub(super) precond_x: Vec<f64>,
    pub(super) precond_y: Vec<f64>,
    pub(super) next_x: Vec<f64>,
    pub(super) next_y: Vec<f64>,
}

impl TsNet2dWorkspace {
    pub(super) fn new(num_nodes: usize, any_entropy: bool) -> Self {
        let ent_len = if any_entropy { num_nodes } else { 0 };
        Self {
            attr_x: vec![0.0; num_nodes],
            attr_y: vec![0.0; num_nodes],
            vel_x: vec![0.0; num_nodes],
            vel_y: vec![0.0; num_nodes],
            gains_x: vec![1.0; num_nodes],
            gains_y: vec![1.0; num_nodes],
            rep_x: vec![0.0; num_nodes],
            rep_y: vec![0.0; num_nodes],
            ent_x: vec![0.0; ent_len],
            ent_y: vec![0.0; ent_len],
            met_x: Vec::new(),
            met_y: Vec::new(),
            perm_cache: None,
            lap_scratch: None,
            arn_state: None,
            polish_started: false,
            polish_row_sums: Vec::new(),
            prev_stage_exag: f64::NAN,
            precond_x: Vec::new(),
            precond_y: Vec::new(),
            next_x: Vec::new(),
            next_y: Vec::new(),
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

#[inline]
pub(super) fn validate_finite_slice(slice: &[f64], ctx: &'static str) -> CoreResult<()> {
    if slice.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::non_finite(ctx));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn step_2d<
    S: Scalar,
    R: TsNetRepulsion<Layout2d<S>>,
    K: TsNetStepKernels<Layout2d<S>>,
>(
    layout: &mut Layout2d<S>,
    core: &mut TsNetCore,
    workspace: &mut TsNetWorkspace,
    backend: &R,
    backend_state: &mut R::State,
    kernels: &K,
    kernel_state: &mut K::State,
) -> CoreResult<()> {
    let TsNetSpaceKind::Euclidean2d(ws) = &mut workspace.0 else {
        return Err(CoreError::numerical_breakdown(
            "TsNet2dWorkspace variant mismatch",
        ));
    };

    let stage = core.config.stages[core.stage_idx].clone();
    let compute_entropy = stage.lambda_r > 0.0;
    let use_met = stage.lambda_metric > 0.0 && core.metric_anchor.is_some();
    let n = core.num_nodes;

    if !core.stage_entered {
        sync_stage_affinities_2d(core, ws, &stage)?;
        let stage_lr = core.config.stage_lr(&stage);
        let lr_vel_scale = if stage_lr < core.prev_stage_lr {
            stage_lr / core.prev_stage_lr
        } else {
            1.0
        };
        let jumped = if core.stage_idx > 0 {
            let last_vq1 = backend.last_virial_q(backend_state);
            apply_virial_scale_jump_2d(layout, core, ws, &stage, last_vq1, lr_vel_scale)?
        } else {
            None
        };
        if jumped.is_none() && lr_vel_scale < 1.0 {
            for v in &mut ws.vel_x {
                *v *= lr_vel_scale;
            }
            for v in &mut ws.vel_y {
                *v *= lr_vel_scale;
            }
        }
        if ws.prev_stage_exag.is_finite()
            && stage.exaggeration < ws.prev_stage_exag
            && ws.prev_stage_exag > 0.0
            && let Some(ref mut arn) = ws.arn_state
            && arn.initialized
        {
            arn.reset_momentum();
        }
        ws.prev_stage_exag = stage.exaggeration;
        core.prev_stage_lr = stage_lr;
        core.active_stage_lr = stage_lr;
        core.enter_stage_continuation(&stage, stage_lr)?;
        backend.on_stage_enter(
            backend_state,
            core.config.epsilon_r,
            compute_entropy,
            core.config.entropy_kernel,
        )?;
        if let Some(ref anc) = core.metric_anchor
            && stage.lambda_metric > 0.0
            && let Some(alpha) = anc.compute_scale_alpha_2d_opt(layout.x(), layout.y())
        {
            core.active_scale_alpha = alpha;
        }
        core.stage_entered = true;
    } else if use_met {
        let alpha_interval = core.config.alpha_update_interval.max(1);
        if core.iteration.is_multiple_of(alpha_interval)
            && let Some(ref anc) = core.metric_anchor
            && let Some(alpha) = anc.compute_scale_alpha_2d_opt(layout.x(), layout.y())
        {
            core.active_scale_alpha = alpha;
        }
    }

    let eff_ek = core.config.entropy_kernel;

    if let Some(polish_cfg) = core.config.polish_config {
        let polish_steps = polish_cfg.resolve_polish_steps(core.total_iterations);
        let polish_start = core.total_iterations.saturating_sub(polish_steps);
        if polish_steps > 0 && core.iteration >= polish_start {
            return step_2d_polish(
                layout,
                core,
                ws,
                backend,
                backend_state,
                polish_cfg,
                polish_start,
                polish_steps,
            );
        }
    }

    if core.config.accel_policy.is_preconditioned_arn() {
        return step_2d_preconditioned_arn(
            layout,
            core,
            ws,
            backend,
            backend_state,
            kernels,
            kernel_state,
            &stage,
        );
    }

    if ws.attr_x.len() != n {
        ws.attr_x.resize(n, 0.0);
        ws.attr_y.resize(n, 0.0);
    }
    let attr_params = core.attraction_params(&stage);
    kernels.compute_attraction(
        kernel_state,
        layout,
        &attr_params,
        ForceBufferMut::Soa2d {
            x: &mut ws.attr_x,
            y: &mut ws.attr_y,
        },
    )?;
    validate_finite_slice(&ws.attr_x, "TsNetSolver(2d)::attr_x")?;
    validate_finite_slice(&ws.attr_y, "TsNetSolver(2d)::attr_y")?;

    if ws.rep_x.len() != n {
        ws.rep_x.resize(n, 0.0);
        ws.rep_y.resize(n, 0.0);
    }
    if compute_entropy && ws.ent_x.len() != n {
        ws.ent_x.resize(n, 0.0);
        ws.ent_y.resize(n, 0.0);
    }
    backend.evaluate_repulsion(
        backend_state,
        layout,
        core.config.repulsion_kernel,
        eff_ek,
        core.config.epsilon_r,
        compute_entropy,
        ForceBufferMut::Soa2d {
            x: &mut ws.rep_x,
            y: &mut ws.rep_y,
        },
        ForceBufferMut::Soa2d {
            x: &mut ws.ent_x,
            y: &mut ws.ent_y,
        },
    )?;
    validate_finite_slice(&ws.rep_x, "TsNetSolver(2d)::rep_x")?;
    validate_finite_slice(&ws.rep_y, "TsNetSolver(2d)::rep_y")?;
    if compute_entropy {
        validate_finite_slice(&ws.ent_x, "TsNetSolver(2d)::ent_x")?;
        validate_finite_slice(&ws.ent_y, "TsNetSolver(2d)::ent_y")?;
    }

    if use_met {
        if ws.met_x.len() != n {
            ws.met_x.resize(n, 0.0);
            ws.met_y.resize(n, 0.0);
        }
        if let Some(ref anc) = core.metric_anchor {
            let met_params = TsNetCore::metric_anchor_params(anc, core.active_scale_alpha, true);
            kernels.compute_metric_anchor(
                kernel_state,
                layout,
                &met_params,
                ForceBufferMut::Soa2d {
                    x: &mut ws.met_x,
                    y: &mut ws.met_y,
                },
            )?;
            validate_finite_slice(&ws.met_x, "TsNetSolver(2d)::met_x")?;
            validate_finite_slice(&ws.met_y, "TsNetSolver(2d)::met_y")?;
        }
    }

    let effective_lr = core.effective_step_lr(&stage);
    let update_params = TsNetUpdateParams {
        num_nodes: n,
        dims: 2,
        attr_forces: ForceBufferRef::Soa2d {
            x: &ws.attr_x,
            y: &ws.attr_y,
        },
        rep_forces: ForceBufferRef::Soa2d {
            x: &ws.rep_x,
            y: &ws.rep_y,
        },
        ent_forces: ForceBufferRef::Soa2d {
            x: &ws.ent_x,
            y: &ws.ent_y,
        },
        metric_forces: if use_met {
            Some(ForceBufferRef::Soa2d {
                x: &ws.met_x,
                y: &ws.met_y,
            })
        } else {
            None
        },
        inv_jacobi: &core.inv_jacobi,
        effective_lr,
        lambda_kl: stage.lambda_kl,
        lambda_c: stage.lambda_c,
        lambda_r: stage.lambda_r,
        lambda_metric: stage.lambda_metric,
        min_lambda_sum: core.config.min_lambda_sum,
        momentum: core.effective_momentum(&stage),
        jacobi_precondition: core.config.jacobi_precondition,
        adaptive_gains: core.config.adaptive_gains,
        compute_entropy,
        max_step_norm: core.config.max_step_norm,
    };
    kernels.apply_update(
        kernel_state,
        layout,
        ForceBufferMut::Soa2d {
            x: &mut ws.vel_x,
            y: &mut ws.vel_y,
        },
        ForceBufferMut::Soa2d {
            x: &mut ws.gains_x,
            y: &mut ws.gains_y,
        },
        &update_params,
    )?;

    LayoutStorage::validate_finite(layout)?;
    validate_finite_slice(&ws.vel_x, "TsNetSolver(2d)::vel_x")?;
    validate_finite_slice(&ws.vel_y, "TsNetSolver(2d)::vel_y")?;
    validate_finite_slice(&ws.gains_x, "TsNetSolver(2d)::gains_x")?;
    validate_finite_slice(&ws.gains_y, "TsNetSolver(2d)::gains_y")?;
    Ok(())
}

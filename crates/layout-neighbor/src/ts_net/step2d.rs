use egraph_core::{
    CoreError, CoreResult, ForceBufferMut, ForceBufferRef, Layout2d, LayoutStorage, Scalar,
};

use super::arn_state::{ArnLookaheadState, LaplacianMajorizerScratch};
use super::config_exag::{
    ExaggerationReleasePolicy, ExaggerationSchedulePolicy, resolve_spectral_exag_for_core,
};
use super::repulsion::{
    TsNetCore, TsNetRepulsion, TsNetSpaceKind, TsNetStepKernels, TsNetUpdateParams, TsNetWorkspace,
};
use super::repulsion_params::{
    TsNetAttractionGraph, TsNetAttractionParams, compute_amari_escort_csr_2d,
};
use super::stage::{
    compute_amari_escort_factorized_2d, critically_damped_release_omega,
    critically_damped_release_step, tsnet_stability_capped_stage_lr_with_exaggeration,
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
    pub(super) spectral_below_critical_exag: Option<f64>,
    pub(super) stage_target_exag: f64,
    pub(super) exag_release_val: f64,
    pub(super) exag_release_vel: f64,
    pub(super) exag_release_omega: f64,
    pub(super) last_effective_exag: f64,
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
            spectral_below_critical_exag: None,
            stage_target_exag: f64::NAN,
            exag_release_val: f64::NAN,
            exag_release_vel: 0.0,
            exag_release_omega: 0.25,
            last_effective_exag: f64::NAN,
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

fn compute_amari_escort_2d<S: Scalar>(
    layout: &Layout2d<S>,
    core: &TsNetCore,
    ws: &mut TsNet2dWorkspace,
    params: &TsNetAttractionParams<'_>,
    alpha: f64,
    exag: f64,
) -> CoreResult<()> {
    let xs = layout.x();
    let ys = layout.y();
    match params.graph() {
        TsNetAttractionGraph::SymmetricWeightedCsr {
            indptr,
            indices,
            p_vals,
        } => compute_amari_escort_csr_2d(
            xs,
            ys,
            indptr,
            indices,
            p_vals,
            params,
            core.config.repulsion_kernel,
            alpha,
            exag,
            &mut ws.attr_x,
            &mut ws.attr_y,
        ),
        TsNetAttractionGraph::UndirectedFactorized12Hop {
            u1,
            v1,
            u2,
            v2,
            w2,
            row_scale,
            row_scale_2hop,
            deg_scale,
            weights_2hop,
            ..
        } => {
            let perm_opt = if core.permuted_2d {
                ws.perm_cache.as_ref().map(|(p, _)| p.as_slice())
            } else {
                None
            };
            compute_amari_escort_factorized_2d(
                xs,
                ys,
                perm_opt,
                u1,
                v1,
                u2,
                v2,
                w2,
                row_scale,
                row_scale_2hop,
                deg_scale,
                weights_2hop,
                params.bridge_boosts,
                core.config.repulsion_kernel,
                alpha,
                exag,
                &mut ws.attr_x,
                &mut ws.attr_y,
            )
        }
    }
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
        let target_exag =
            resolve_spectral_exag_for_core(core, &mut ws.spectral_below_critical_exag, &stage)?;
        let mut eff_stage = stage.clone();
        let spectral_lowered = matches!(
            core.config.exaggeration_schedule,
            ExaggerationSchedulePolicy::SpectralBelowCritical { .. }
        ) && target_exag < stage.exaggeration;
        if spectral_lowered {
            eff_stage.exaggeration = target_exag;
        }
        let stage_lr = if spectral_lowered && stage.learning_rate.is_none() {
            tsnet_stability_capped_stage_lr_with_exaggeration(
                &eff_stage,
                n,
                core.config.learning_rate,
                core.config.momentum,
                core.config.min_lambda_sum,
            )
        } else {
            core.config.stage_lr(&eff_stage)
        };
        let lr_vel_scale = if stage_lr < core.prev_stage_lr {
            stage_lr / core.prev_stage_lr
        } else {
            1.0
        };
        let jumped = if core.stage_idx > 0 {
            let last_vq1 = backend.last_virial_q(backend_state);
            apply_virial_scale_jump_2d(layout, core, ws, &eff_stage, last_vq1, lr_vel_scale)?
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
        ws.stage_target_exag = target_exag;
        if core.config.release_damping == ExaggerationReleasePolicy::CriticallyDampedZetaOne
            && core.stage_idx > 0
            && ws.last_effective_exag.is_finite()
        {
            ws.exag_release_val = ws.last_effective_exag;
            ws.exag_release_vel = 0.0;
            ws.exag_release_omega = critically_damped_release_omega(stage.iterations);
        } else {
            ws.exag_release_val = f64::NAN;
            ws.exag_release_vel = 0.0;
        }
        if ws.prev_stage_exag.is_finite()
            && target_exag < ws.prev_stage_exag
            && ws.prev_stage_exag > 0.0
            && let Some(ref mut arn) = ws.arn_state
            && arn.initialized
        {
            arn.reset_momentum();
        }
        ws.prev_stage_exag = target_exag;
        core.prev_stage_lr = stage_lr;
        core.active_stage_lr = stage_lr;
        core.enter_stage_continuation(&eff_stage, stage_lr)?;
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
    let mut attr_params = core.attraction_params(&stage);
    let base_exag = if ws.stage_target_exag.is_finite() {
        if core.config.continuous_exag_cosine
            && core.stage_idx == 0
            && stage.iterations > 1
            && ws.stage_target_exag > 1.0
        {
            let t = (core.stage_iter as f64) / ((stage.iterations - 1) as f64);
            1.0 + 0.5 * (ws.stage_target_exag - 1.0) * (1.0 + (std::f64::consts::PI * t).cos())
        } else {
            ws.stage_target_exag
        }
    } else {
        attr_params.exaggeration
    };
    let effective_exag = if core.config.release_damping
        == ExaggerationReleasePolicy::CriticallyDampedZetaOne
        && core.stage_idx > 0
        && ws.exag_release_val.is_finite()
    {
        let (next_val, next_vel) = critically_damped_release_step(
            ws.exag_release_val,
            ws.exag_release_vel,
            base_exag,
            ws.exag_release_omega,
            1.0,
        );
        ws.exag_release_val = next_val;
        ws.exag_release_vel = next_vel;
        next_val
    } else {
        base_exag
    };
    ws.last_effective_exag = effective_exag;
    attr_params.exaggeration = effective_exag;

    if let Some(alpha) = core.config.amari_alpha {
        compute_amari_escort_2d(layout, core, ws, &attr_params, alpha, effective_exag)?;
    } else {
        kernels.compute_attraction(
            kernel_state,
            layout,
            &attr_params,
            ForceBufferMut::Soa2d {
                x: &mut ws.attr_x,
                y: &mut ws.attr_y,
            },
        )?;
    }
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

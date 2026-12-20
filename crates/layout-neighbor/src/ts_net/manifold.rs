use egraph_core::{
    CoreError, CoreResult, ForceBufferMut, ForceBufferRef, LayoutStorage, ManifoldKind,
    ManifoldLayout2d, Scalar,
};

use super::repulsion::{TsNetRepulsion, TsNetStepKernels, TsNetUpdateParams};
use super::space::TsNetCore;
use super::space_backend::{TsNetSpaceKind, TsNetWorkspace};
use super::stage_affinities::sync_stage_affinities;
use super::step2d::validate_finite_slice;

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

#[allow(clippy::too_many_arguments)]
pub(super) fn step_manifold<
    S: Scalar,
    R: TsNetRepulsion<ManifoldLayout2d<S>>,
    K: TsNetStepKernels<ManifoldLayout2d<S>>,
>(
    layout: &mut ManifoldLayout2d<S>,
    core: &mut TsNetCore,
    workspace: &mut TsNetWorkspace,
    backend: &R,
    backend_state: &mut R::State,
    kernels: &K,
    kernel_state: &mut K::State,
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
        sync_stage_affinities(core, &stage)?;
        let stage_lr = core.config.stage_lr(&stage);
        if stage_lr < core.prev_stage_lr {
            let vel_scale = stage_lr / core.prev_stage_lr;
            for v in &mut ws.vel {
                *v *= vel_scale;
            }
        }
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
            && let Some(alpha) = anc.compute_scale_alpha_riemannian_opt(layout)
        {
            core.active_scale_alpha = alpha;
        }
        core.stage_entered = true;
    } else if use_met {
        let alpha_interval = core.config.alpha_update_interval.max(1);
        if core.iteration.is_multiple_of(alpha_interval)
            && let Some(ref anc) = core.metric_anchor
            && let Some(alpha) = anc.compute_scale_alpha_riemannian_opt(layout)
        {
            core.active_scale_alpha = alpha;
        }
    }

    let n = core.num_nodes;
    let attr_params = core.attraction_params(&stage);
    kernels.compute_attraction(
        kernel_state,
        layout,
        &attr_params,
        ForceBufferMut::Interleaved {
            values: &mut ws.attr,
            num_nodes: n,
            dims: 2,
        },
    )?;
    validate_finite_slice(&ws.attr, "TsNetSolver(manifold)::attr")?;

    let eff_ek = core.config.entropy_kernel;
    let ent_nodes = ws.ent.len() / 2;
    backend.evaluate_repulsion(
        backend_state,
        layout,
        core.config.repulsion_kernel,
        eff_ek,
        core.config.epsilon_r,
        compute_entropy,
        ForceBufferMut::Interleaved {
            values: &mut ws.rep,
            num_nodes: n,
            dims: 2,
        },
        ForceBufferMut::Interleaved {
            values: &mut ws.ent,
            num_nodes: ent_nodes,
            dims: 2,
        },
    )?;
    validate_finite_slice(&ws.rep, "TsNetSolver(manifold)::rep")?;
    if compute_entropy {
        validate_finite_slice(&ws.ent, "TsNetSolver(manifold)::ent")?;
    }

    if use_met {
        if ws.met.len() != n * 2 {
            ws.met.resize(n * 2, 0.0);
        }
        if let Some(ref anc) = core.metric_anchor {
            let met_params = TsNetCore::metric_anchor_params(anc, core.active_scale_alpha, false);
            kernels.compute_metric_anchor(
                kernel_state,
                layout,
                &met_params,
                ForceBufferMut::Interleaved {
                    values: &mut ws.met,
                    num_nodes: n,
                    dims: 2,
                },
            )?;
            validate_finite_slice(&ws.met, "TsNetSolver(manifold)::met")?;
        }
    }

    let effective_lr = core.effective_step_lr(&stage);
    let update_params = TsNetUpdateParams {
        num_nodes: n,
        dims: 2,
        attr_forces: ForceBufferRef::Interleaved {
            values: &ws.attr,
            num_nodes: n,
            dims: 2,
        },
        rep_forces: ForceBufferRef::Interleaved {
            values: &ws.rep,
            num_nodes: n,
            dims: 2,
        },
        ent_forces: ForceBufferRef::Interleaved {
            values: &ws.ent,
            num_nodes: ws.ent.len() / 2,
            dims: 2,
        },
        metric_forces: use_met.then_some(ForceBufferRef::Interleaved {
            values: &ws.met,
            num_nodes: n,
            dims: 2,
        }),
        inv_jacobi: &core.inv_jacobi,
        jacobi_precondition: core.config.jacobi_precondition,
        compute_entropy,
        lambda_kl: stage.lambda_kl,
        lambda_c: stage.lambda_c,
        lambda_r: stage.lambda_r,
        min_lambda_sum: core.config.min_lambda_sum,
        lambda_metric: stage.lambda_metric,
        effective_lr,
        momentum: core.effective_momentum(&stage),
        adaptive_gains: core.config.adaptive_gains,
        max_step_norm: core.config.max_step_norm,
    };
    kernels.apply_update(
        kernel_state,
        layout,
        ForceBufferMut::Interleaved {
            values: &mut ws.vel,
            num_nodes: n,
            dims: 2,
        },
        ForceBufferMut::Interleaved {
            values: &mut ws.gains,
            num_nodes: n,
            dims: 2,
        },
        &update_params,
    )?;

    LayoutStorage::validate_finite(layout)?;
    validate_finite_slice(&ws.vel, "TsNetSolver(manifold)::vel")?;
    validate_finite_slice(&ws.gains, "TsNetSolver(manifold)::gains")?;
    Ok(())
}

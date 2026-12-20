use egraph_core::{CoreError, CoreResult, ForceBufferMut, ForceBufferRef, RiemannianLayout};

use super::repulsion::{TsNetRepulsion, TsNetStepKernels, TsNetUpdateParams};
use super::space::TsNetCore;
use super::space_backend::{TsNetSpaceKind, TsNetWorkspace};
use super::stage_affinities::sync_stage_affinities;
use super::step2d::validate_finite_slice;

#[derive(Debug, Clone)]
pub(super) struct TsNetRiemannianWorkspace {
    any_entropy: bool,
    dims: Option<usize>,
    attr: Vec<f64>,
    vel: Vec<f64>,
    gains: Vec<f64>,
    rep: Vec<f64>,
    ent: Vec<f64>,
    met: Vec<f64>,
}

impl TsNetRiemannianWorkspace {
    pub(super) fn new(_num_nodes: usize, any_entropy: bool) -> Self {
        Self {
            any_entropy,
            dims: None,
            attr: Vec::new(),
            vel: Vec::new(),
            gains: Vec::new(),
            rep: Vec::new(),
            ent: Vec::new(),
            met: Vec::new(),
        }
    }

    fn ensure_allocated(&mut self, n: usize, dims: usize) -> CoreResult<()> {
        if let Some(prev) = self.dims {
            if prev != dims {
                return Err(CoreError::dimension_mismatch(
                    prev,
                    dims,
                    "TsNetSolver::riemannian::tangent_dim",
                ));
            }
            return Ok(());
        }
        let total = n
            .checked_mul(dims)
            .ok_or_else(|| CoreError::invalid_input("RiemannianLayout scratch size overflow"))?;
        self.dims = Some(dims);
        self.attr.resize(total, 0.0);
        self.vel.resize(total, 0.0);
        self.gains.resize(total, 1.0);
        self.rep.resize(total, 0.0);
        if self.any_entropy {
            self.ent.resize(total, 0.0);
        }
        Ok(())
    }
}

pub(super) fn validate_riemannian<L: RiemannianLayout + ?Sized>(
    core: &TsNetCore,
    workspace: &TsNetWorkspace,
    target: &L,
) -> CoreResult<()> {
    if target.len() != core.num_nodes {
        return Err(CoreError::dimension_mismatch(
            core.num_nodes,
            target.len(),
            "TsNetSolver::validate_target",
        ));
    }
    let dims = target.tangent_dim();
    if dims == 0 && core.num_nodes > 0 {
        return Err(CoreError::invalid_input("tangent_dim must be >= 1"));
    }
    if let TsNetSpaceKind::Riemannian(ws) = &workspace.0
        && let Some(prev) = ws.dims
        && prev != dims
    {
        return Err(CoreError::dimension_mismatch(
            prev,
            dims,
            "TsNetSolver::riemannian::tangent_dim",
        ));
    }
    target.validate_finite()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn step_riemannian<
    L: RiemannianLayout + ?Sized,
    R: TsNetRepulsion<L>,
    K: TsNetStepKernels<L>,
>(
    layout: &mut L,
    core: &mut TsNetCore,
    workspace: &mut TsNetWorkspace,
    backend: &R,
    backend_state: &mut R::State,
    kernels: &K,
    kernel_state: &mut K::State,
) -> CoreResult<()> {
    let TsNetSpaceKind::Riemannian(ws) = &mut workspace.0 else {
        return Err(CoreError::numerical_breakdown(
            "TsNetRiemannianWorkspace variant mismatch",
        ));
    };

    let dims = layout.tangent_dim();
    ws.ensure_allocated(core.num_nodes, dims)?;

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
            dims,
        },
    )?;
    validate_finite_slice(&ws.attr, "TsNetSolver(riemannian)::attr")?;

    let eff_ek = core.config.entropy_kernel;
    let ent_nodes = ws.ent.len() / dims;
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
            dims,
        },
        ForceBufferMut::Interleaved {
            values: &mut ws.ent,
            num_nodes: ent_nodes,
            dims,
        },
    )?;
    validate_finite_slice(&ws.rep, "TsNetSolver(riemannian)::rep")?;
    if compute_entropy {
        validate_finite_slice(&ws.ent, "TsNetSolver(riemannian)::ent")?;
    }

    if use_met {
        let total = n * dims;
        if ws.met.len() != total {
            ws.met.resize(total, 0.0);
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
                    dims,
                },
            )?;
            validate_finite_slice(&ws.met, "TsNetSolver(riemannian)::met")?;
        }
    }

    let effective_lr = core.effective_step_lr(&stage);
    let update_params = TsNetUpdateParams {
        num_nodes: n,
        dims,
        attr_forces: ForceBufferRef::Interleaved {
            values: &ws.attr,
            num_nodes: n,
            dims,
        },
        rep_forces: ForceBufferRef::Interleaved {
            values: &ws.rep,
            num_nodes: n,
            dims,
        },
        ent_forces: ForceBufferRef::Interleaved {
            values: &ws.ent,
            num_nodes: ws.ent.len() / dims,
            dims,
        },
        metric_forces: use_met.then_some(ForceBufferRef::Interleaved {
            values: &ws.met,
            num_nodes: n,
            dims,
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
            dims,
        },
        ForceBufferMut::Interleaved {
            values: &mut ws.gains,
            num_nodes: n,
            dims,
        },
        &update_params,
    )?;

    layout.validate_finite()?;
    validate_finite_slice(&ws.vel, "TsNetSolver(riemannian)::vel")?;
    validate_finite_slice(&ws.gains, "TsNetSolver(riemannian)::gains")?;
    Ok(())
}

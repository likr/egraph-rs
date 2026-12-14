use egraph_core::{
    CoreError, CoreResult, EuclideanLayout, ForceBufferMut, ForceBufferRef, Layout3d,
    LayoutStorage, Scalar,
};

use super::repulsion::{
    TFdpAttractionParams, TFdpCore, TFdpRepulsion, TFdpSpaceKind, TFdpStepKernels,
    TFdpUpdateParams, TFdpWorkspace,
};

#[derive(Debug, Clone)]
pub(super) struct TFdp3dWorkspace {
    pub(super) attr_x: Vec<f64>,
    pub(super) attr_y: Vec<f64>,
    pub(super) attr_z: Vec<f64>,
    pub(super) vel_x: Vec<f64>,
    pub(super) vel_y: Vec<f64>,
    pub(super) vel_z: Vec<f64>,
    pub(super) rep_x: Vec<f64>,
    pub(super) rep_y: Vec<f64>,
    pub(super) rep_z: Vec<f64>,
}

impl TFdp3dWorkspace {
    pub(super) fn new(num_nodes: usize) -> Self {
        Self {
            attr_x: vec![0.0; num_nodes],
            attr_y: vec![0.0; num_nodes],
            attr_z: vec![0.0; num_nodes],
            vel_x: vec![0.0; num_nodes],
            vel_y: vec![0.0; num_nodes],
            vel_z: vec![0.0; num_nodes],
            rep_x: vec![0.0; num_nodes],
            rep_y: vec![0.0; num_nodes],
            rep_z: vec![0.0; num_nodes],
        }
    }
}

pub(super) fn validate_3d<S: Scalar>(core: &TFdpCore, layout: &Layout3d<S>) -> CoreResult<()> {
    if layout.len() != core.num_nodes {
        return Err(CoreError::dimension_mismatch(
            core.num_nodes,
            layout.len(),
            "TFdpSolver::validate_target",
        ));
    }
    LayoutStorage::validate_finite(layout)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn step_3d<S: Scalar, R: TFdpRepulsion<Layout3d<S>>, K: TFdpStepKernels<Layout3d<S>>>(
    layout: &mut Layout3d<S>,
    core: &mut TFdpCore,
    workspace: &mut TFdpWorkspace,
    backend: &R,
    backend_state: &mut R::State,
    kernels: &K,
    kernel_state: &mut K::State,
) -> CoreResult<()> {
    let TFdpSpaceKind::Euclidean3d(ws) = &mut workspace.0 else {
        return Err(CoreError::numerical_breakdown(
            "TFdp3dWorkspace variant mismatch",
        ));
    };

    let n = core.num_nodes;
    let mut staged: Option<Layout3d<S>> = None;
    let mut next_rng = None;
    if core.iteration == 0 {
        let (xs, ys, zs) = (layout.x(), layout.y(), layout.z());
        if xs.iter().all(|&v| v == S::ZERO)
            && ys.iter().all(|&v| v == S::ZERO)
            && zs.iter().all(|&v| v == S::ZERO)
        {
            let mut copy = layout.zeros_like(n)?;
            let mut rng_copy = core.rng.clone();
            let (sx, sy, sz) = copy.xyz_mut();
            for idx in 0..n {
                sx[idx] = S::from_f64(rng_copy.next_f64() * 2.0 - 1.0);
                sy[idx] = S::from_f64(rng_copy.next_f64() * 2.0 - 1.0);
                sz[idx] = S::from_f64(rng_copy.next_f64() * 2.0 - 1.0);
            }
            staged = Some(copy);
            next_rng = Some(rng_copy);
        }
    }
    let src_layout = staged.as_ref().unwrap_or(layout);

    let inv_alpha_sq = 1.0 / (core.config.alpha * core.config.alpha);
    let attr_params = TFdpAttractionParams {
        indptr: &core.indptr,
        indices: &core.indices,
        edge_weights: &core.edge_weights,
        inv_alpha_sq,
    };

    kernels.compute_attraction(
        kernel_state,
        src_layout,
        &attr_params,
        ForceBufferMut::Soa3d {
            x: &mut ws.attr_x,
            y: &mut ws.attr_y,
            z: &mut ws.attr_z,
        },
    )?;
    if ws.attr_x.iter().any(|v| !v.is_finite())
        || ws.attr_y.iter().any(|v| !v.is_finite())
        || ws.attr_z.iter().any(|v| !v.is_finite())
    {
        return Err(CoreError::non_finite(
            "TFdpStepKernels::compute_attraction::attr_forces",
        ));
    }

    backend.compute_repulsion(
        backend_state,
        src_layout,
        core.config.gamma,
        ForceBufferMut::Soa3d {
            x: &mut ws.rep_x,
            y: &mut ws.rep_y,
            z: &mut ws.rep_z,
        },
    )?;
    if ws.rep_x.iter().any(|v| !v.is_finite())
        || ws.rep_y.iter().any(|v| !v.is_finite())
        || ws.rep_z.iter().any(|v| !v.is_finite())
    {
        return Err(CoreError::non_finite(
            "TFdpRepulsion::compute_repulsion::rep_forces",
        ));
    }

    let rho = core.current_rho() * core.rep_scale;
    let step_lr = core.config.learning_rate
        * (1.0 - (core.iteration as f64) / (core.total_iterations as f64));
    let momentum = core.config.momentum;
    let max_step = 5.0 * core.config.alpha.max(1.0) * core.config.learning_rate.max(1.0);
    let update_params = TFdpUpdateParams {
        attr_forces: ForceBufferRef::Soa3d {
            x: &ws.attr_x,
            y: &ws.attr_y,
            z: &ws.attr_z,
        },
        rep_forces: ForceBufferRef::Soa3d {
            x: &ws.rep_x,
            y: &ws.rep_y,
            z: &ws.rep_z,
        },
        rho,
        step_lr,
        momentum,
        max_step,
    };

    if let Some(copy) = staged.as_mut() {
        kernels.apply_update(
            kernel_state,
            copy,
            ForceBufferMut::Soa3d {
                x: &mut ws.vel_x,
                y: &mut ws.vel_y,
                z: &mut ws.vel_z,
            },
            &update_params,
        )?;
        LayoutStorage::validate_finite(copy)?;
        if ws.vel_x.iter().any(|v| !v.is_finite())
            || ws.vel_y.iter().any(|v| !v.is_finite())
            || ws.vel_z.iter().any(|v| !v.is_finite())
        {
            return Err(CoreError::non_finite("TFdpStepKernels::apply_update::vel"));
        }
        if let Some(updated) = staged.take() {
            *layout = updated;
        }
    } else {
        kernels.apply_update(
            kernel_state,
            layout,
            ForceBufferMut::Soa3d {
                x: &mut ws.vel_x,
                y: &mut ws.vel_y,
                z: &mut ws.vel_z,
            },
            &update_params,
        )?;
        LayoutStorage::validate_finite(layout)?;
        if ws.vel_x.iter().any(|v| !v.is_finite())
            || ws.vel_y.iter().any(|v| !v.is_finite())
            || ws.vel_z.iter().any(|v| !v.is_finite())
        {
            return Err(CoreError::non_finite("TFdpStepKernels::apply_update::vel"));
        }
    }

    if let Some(rng_copy) = next_rng {
        core.rng = rng_copy;
    }
    Ok(())
}

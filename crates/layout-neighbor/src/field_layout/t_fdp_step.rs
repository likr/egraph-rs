use egraph_core::{
    CoreError, CoreResult, EuclideanLayout, ForceBufferMut, ForceBufferRef, Layout2d, LayoutNd,
    LayoutStorage, Scalar,
};

use super::repulsion::{
    TFdpAttractionParams, TFdpCore, TFdpRepulsion, TFdpSpaceKind, TFdpStepKernels,
    TFdpUpdateParams, TFdpWorkspace,
};

#[derive(Debug, Clone)]
pub(super) struct TFdp2dWorkspace {
    pub(super) attr_x: Vec<f64>,
    pub(super) attr_y: Vec<f64>,
    pub(super) vel_x: Vec<f64>,
    pub(super) vel_y: Vec<f64>,
    pub(super) rep_x: Vec<f64>,
    pub(super) rep_y: Vec<f64>,
}

impl TFdp2dWorkspace {
    pub(super) fn new(num_nodes: usize) -> Self {
        Self {
            attr_x: vec![0.0; num_nodes],
            attr_y: vec![0.0; num_nodes],
            vel_x: vec![0.0; num_nodes],
            vel_y: vec![0.0; num_nodes],
            rep_x: vec![0.0; num_nodes],
            rep_y: vec![0.0; num_nodes],
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct TFdpNdWorkspace {
    locked_dims: Option<usize>,
    pub(super) attr: Vec<f64>,
    pub(super) vel: Vec<f64>,
    pub(super) rep: Vec<f64>,
}

impl TFdpNdWorkspace {
    pub(super) fn new() -> Self {
        Self {
            locked_dims: None,
            attr: Vec::new(),
            vel: Vec::new(),
            rep: Vec::new(),
        }
    }

    fn ensure_allocated(&mut self, n: usize, dims: usize) -> CoreResult<()> {
        if self.locked_dims.is_some() {
            return Ok(());
        }
        let total = n
            .checked_mul(dims)
            .ok_or_else(|| CoreError::invalid_input("LayoutNd size overflow"))?;
        self.locked_dims = Some(dims);
        self.attr.resize(total, 0.0);
        self.vel.resize(total, 0.0);
        self.rep.resize(total, 0.0);
        Ok(())
    }
}

pub(super) fn validate_2d<S: Scalar>(core: &TFdpCore, layout: &Layout2d<S>) -> CoreResult<()> {
    if layout.len() != core.num_nodes {
        return Err(CoreError::dimension_mismatch(
            core.num_nodes,
            layout.len(),
            "TFdpSolver::validate_target",
        ));
    }
    LayoutStorage::validate_finite(layout)
}

pub(super) fn validate_nd<S: Scalar>(
    core: &TFdpCore,
    workspace: &TFdpWorkspace,
    layout: &LayoutNd<S>,
) -> CoreResult<()> {
    if layout.len() != core.num_nodes {
        return Err(CoreError::dimension_mismatch(
            core.num_nodes,
            layout.len(),
            "TFdpSolver::validate_target",
        ));
    }
    let dims = layout.dims();
    if dims == 0 {
        return Err(CoreError::invalid_input("LayoutNd dims must be >= 1"));
    }
    if let TFdpSpaceKind::EuclideanNd(ws) = &workspace.0
        && let Some(prev) = ws.locked_dims
        && prev != dims
    {
        return Err(CoreError::dimension_mismatch(
            prev,
            dims,
            "TFdpSolver::validate_target::dims",
        ));
    }
    LayoutStorage::validate_finite(layout)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn step_2d<S: Scalar, R: TFdpRepulsion<Layout2d<S>>, K: TFdpStepKernels<Layout2d<S>>>(
    layout: &mut Layout2d<S>,
    core: &mut TFdpCore,
    workspace: &mut TFdpWorkspace,
    backend: &R,
    backend_state: &mut R::State,
    kernels: &K,
    kernel_state: &mut K::State,
) -> CoreResult<()> {
    let TFdpSpaceKind::Euclidean2d(ws) = &mut workspace.0 else {
        return Err(CoreError::numerical_breakdown(
            "TFdp2dWorkspace variant mismatch",
        ));
    };

    let n = core.num_nodes;
    let mut staged: Option<Layout2d<S>> = None;
    let mut next_rng = None;
    if core.iteration == 0 {
        let (xs, ys) = (layout.x(), layout.y());
        if xs.iter().all(|&v| v == S::ZERO) && ys.iter().all(|&v| v == S::ZERO) {
            let mut copy = layout.zeros_like(n)?;
            let mut rng_copy = core.rng.clone();
            let (sx, sy) = copy.xy_mut();
            for idx in 0..n {
                sx[idx] = S::from_f64(rng_copy.next_f64() * 2.0 - 1.0);
                sy[idx] = S::from_f64(rng_copy.next_f64() * 2.0 - 1.0);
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
        ForceBufferMut::Soa2d {
            x: &mut ws.attr_x,
            y: &mut ws.attr_y,
        },
    )?;
    if ws.attr_x.iter().any(|v| !v.is_finite()) || ws.attr_y.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::non_finite(
            "TFdpStepKernels::compute_attraction::attr_forces",
        ));
    }

    backend.compute_repulsion(
        backend_state,
        src_layout,
        core.config.gamma,
        ForceBufferMut::Soa2d {
            x: &mut ws.rep_x,
            y: &mut ws.rep_y,
        },
    )?;
    if ws.rep_x.iter().any(|v| !v.is_finite()) || ws.rep_y.iter().any(|v| !v.is_finite()) {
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
        attr_forces: ForceBufferRef::Soa2d {
            x: &ws.attr_x,
            y: &ws.attr_y,
        },
        rep_forces: ForceBufferRef::Soa2d {
            x: &ws.rep_x,
            y: &ws.rep_y,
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
            ForceBufferMut::Soa2d {
                x: &mut ws.vel_x,
                y: &mut ws.vel_y,
            },
            &update_params,
        )?;
        LayoutStorage::validate_finite(copy)?;
        if ws.vel_x.iter().any(|v| !v.is_finite()) || ws.vel_y.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::non_finite("TFdpStepKernels::apply_update::vel"));
        }
        if let Some(updated) = staged.take() {
            *layout = updated;
        }
    } else {
        kernels.apply_update(
            kernel_state,
            layout,
            ForceBufferMut::Soa2d {
                x: &mut ws.vel_x,
                y: &mut ws.vel_y,
            },
            &update_params,
        )?;
        LayoutStorage::validate_finite(layout)?;
        if ws.vel_x.iter().any(|v| !v.is_finite()) || ws.vel_y.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::non_finite("TFdpStepKernels::apply_update::vel"));
        }
    }

    if let Some(rng_copy) = next_rng {
        core.rng = rng_copy;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn step_nd<S: Scalar, R: TFdpRepulsion<LayoutNd<S>>, K: TFdpStepKernels<LayoutNd<S>>>(
    layout: &mut LayoutNd<S>,
    core: &mut TFdpCore,
    workspace: &mut TFdpWorkspace,
    backend: &R,
    backend_state: &mut R::State,
    kernels: &K,
    kernel_state: &mut K::State,
) -> CoreResult<()> {
    let TFdpSpaceKind::EuclideanNd(ws) = &mut workspace.0 else {
        return Err(CoreError::numerical_breakdown(
            "TFdpNdWorkspace variant mismatch",
        ));
    };

    let n = core.num_nodes;
    let dims = layout.dims();
    ws.ensure_allocated(n, dims)?;

    let mut staged: Option<LayoutNd<S>> = None;
    let mut next_rng = None;
    if core.iteration == 0 && layout.coords().iter().all(|&v| v == S::ZERO) {
        let mut copy = layout.zeros_like(n)?;
        let mut rng_copy = core.rng.clone();
        for v in copy.coords_mut().iter_mut() {
            *v = S::from_f64(rng_copy.next_f64() * 2.0 - 1.0);
        }
        staged = Some(copy);
        next_rng = Some(rng_copy);
    }
    let src_layout = staged.as_ref().unwrap_or(layout);

    let rho = core.current_rho() * core.rep_scale;
    let step_lr = core.config.learning_rate
        * (1.0 - (core.iteration as f64) / (core.total_iterations as f64));
    let momentum = core.config.momentum;
    let max_step = 5.0 * core.config.alpha.max(1.0) * core.config.learning_rate.max(1.0);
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
        ForceBufferMut::Interleaved {
            values: &mut ws.attr,
            num_nodes: n,
            dims,
        },
    )?;
    if ws.attr.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::non_finite(
            "TFdpStepKernels::compute_attraction::attr_forces",
        ));
    }

    backend.compute_repulsion(
        backend_state,
        src_layout,
        core.config.gamma,
        ForceBufferMut::Interleaved {
            values: &mut ws.rep,
            num_nodes: n,
            dims,
        },
    )?;
    if ws.rep.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::non_finite(
            "TFdpRepulsion::compute_repulsion::rep_forces",
        ));
    }

    let update_params = TFdpUpdateParams {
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
        rho,
        step_lr,
        momentum,
        max_step,
    };

    if let Some(copy) = staged.as_mut() {
        kernels.apply_update(
            kernel_state,
            copy,
            ForceBufferMut::Interleaved {
                values: &mut ws.vel,
                num_nodes: n,
                dims,
            },
            &update_params,
        )?;
        LayoutStorage::validate_finite(copy)?;
        if ws.vel.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::non_finite("TFdpStepKernels::apply_update::vel"));
        }
        if let Some(updated) = staged.take() {
            *layout = updated;
        }
    } else {
        kernels.apply_update(
            kernel_state,
            layout,
            ForceBufferMut::Interleaved {
                values: &mut ws.vel,
                num_nodes: n,
                dims,
            },
            &update_params,
        )?;
        LayoutStorage::validate_finite(layout)?;
        if ws.vel.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::non_finite("TFdpStepKernels::apply_update::vel"));
        }
    }

    if let Some(rng_copy) = next_rng {
        core.rng = rng_copy;
    }
    Ok(())
}

use egraph_core::{
    CoreError, CoreResult, EuclideanLayout, ForceBufferMut, ForceBufferRef, Layout2d,
    LayoutStorage, Scalar,
};

use super::ib_umap_repulsion::{
    BasicIbUmapKernels, IbUmapAttractionParams, IbUmapCore, IbUmapRepulsion, IbUmapSpaceKind,
    IbUmapStepKernels, IbUmapUpdateParams, IbUmapWorkspace,
};

#[derive(Debug, Clone)]
pub(super) struct IbUmap2dWorkspace {
    pub(super) attr_x: Vec<f64>,
    pub(super) attr_y: Vec<f64>,
    pub(super) rep_x: Vec<f64>,
    pub(super) rep_y: Vec<f64>,
}

impl IbUmap2dWorkspace {
    pub(super) fn new(num_nodes: usize) -> Self {
        Self {
            attr_x: vec![0.0; num_nodes],
            attr_y: vec![0.0; num_nodes],
            rep_x: vec![0.0; num_nodes],
            rep_y: vec![0.0; num_nodes],
        }
    }
}

/// Scratch state owned by [`BasicIbUmapKernels`] for 2D layouts.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct BasicIbUmap2dKernelState {
    next_x: Vec<f64>,
    next_y: Vec<f64>,
}

impl<S: Scalar> IbUmapStepKernels<Layout2d<S>> for BasicIbUmapKernels {
    type State = BasicIbUmap2dKernelState;

    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }

    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State> {
        Ok(BasicIbUmap2dKernelState {
            next_x: vec![0.0; num_nodes],
            next_y: vec![0.0; num_nodes],
        })
    }

    fn compute_attraction(
        &self,
        _state: &mut Self::State,
        layout: &Layout2d<S>,
        params: &IbUmapAttractionParams<'_>,
        attr_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        attr_out.validate_shape(n, 2, "BasicIbUmapKernels::compute_attraction(2d)")?;
        if params.indptr.len() != n + 1 {
            return Err(CoreError::dimension_mismatch(
                n + 1,
                params.indptr.len(),
                "BasicIbUmapKernels::compute_attraction::indptr",
            ));
        }
        let nnz = params.indices.len();
        if params.edge_weights.len() != nnz {
            return Err(CoreError::dimension_mismatch(
                nnz,
                params.edge_weights.len(),
                "BasicIbUmapKernels::compute_attraction::edge_weights",
            ));
        }
        if n == 0 {
            return Ok(());
        }

        let two_ab = 2.0 * params.a * params.b;
        let scale_attr = params.attr_scale != 1.0;
        let xs = layout.x();
        let ys = layout.y();
        match attr_out {
            ForceBufferMut::Soa2d { x: ax, y: ay } => {
                for i in 0..n {
                    let xi = xs[i].to_f64();
                    let yi = ys[i].to_f64();
                    let start = params.indptr[i] as usize;
                    let end = params.indptr[i + 1] as usize;
                    let mut fx = 0.0_f64;
                    let mut fy = 0.0_f64;
                    for pos in start..end {
                        let j = params.indices[pos] as usize;
                        if j == i {
                            continue;
                        }
                        let p_ij = params.edge_weights[pos] as f64;
                        if p_ij <= 0.0 {
                            continue;
                        }
                        let dx = xi - xs[j].to_f64();
                        let dy = yi - ys[j].to_f64();
                        let d2 = (dx * dx + dy * dy).max(params.min_dist_sq_clamp);
                        let d_2b = d2.powf(params.b);
                        let d_pow = d_2b / d2;
                        let coeff = -two_ab * p_ij * d_pow / (1.0 + params.a * d_2b);
                        if coeff.is_finite() {
                            fx += coeff * dx;
                            fy += coeff * dy;
                        }
                    }
                    if scale_attr {
                        fx *= params.attr_scale;
                        fy *= params.attr_scale;
                    }
                    ax[i] = fx;
                    ay[i] = fy;
                }
            }
            ForceBufferMut::Interleaved { values, .. } => {
                for i in 0..n {
                    let xi = xs[i].to_f64();
                    let yi = ys[i].to_f64();
                    let start = params.indptr[i] as usize;
                    let end = params.indptr[i + 1] as usize;
                    let mut fx = 0.0_f64;
                    let mut fy = 0.0_f64;
                    for pos in start..end {
                        let j = params.indices[pos] as usize;
                        if j == i {
                            continue;
                        }
                        let p_ij = params.edge_weights[pos] as f64;
                        if p_ij <= 0.0 {
                            continue;
                        }
                        let dx = xi - xs[j].to_f64();
                        let dy = yi - ys[j].to_f64();
                        let d2 = (dx * dx + dy * dy).max(params.min_dist_sq_clamp);
                        let d_2b = d2.powf(params.b);
                        let d_pow = d_2b / d2;
                        let coeff = -two_ab * p_ij * d_pow / (1.0 + params.a * d_2b);
                        if coeff.is_finite() {
                            fx += coeff * dx;
                            fy += coeff * dy;
                        }
                    }
                    if scale_attr {
                        fx *= params.attr_scale;
                        fy *= params.attr_scale;
                    }
                    values[2 * i] = fx;
                    values[2 * i + 1] = fy;
                }
            }
            _ => {
                return Err(CoreError::invalid_input(
                    "BasicIbUmapKernels 2D requires Soa2d or Interleaved ForceBufferMut",
                ));
            }
        }
        Ok(())
    }

    fn apply_update(
        &self,
        state: &mut Self::State,
        layout: &mut Layout2d<S>,
        params: &IbUmapUpdateParams<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        params
            .attr_forces
            .validate_shape(n, 2, "BasicIbUmapKernels::apply_update::attr_forces")?;
        params
            .rep_forces
            .validate_shape(n, 2, "BasicIbUmapKernels::apply_update::rep_forces")?;
        if params.hub_eta.len() != n {
            return Err(CoreError::dimension_mismatch(
                n,
                params.hub_eta.len(),
                "BasicIbUmapKernels::apply_update::hub_eta",
            ));
        }
        if n == 0 {
            return Ok(());
        }
        if state.next_x.len() != n {
            state.next_x.resize(n, 0.0);
            state.next_y.resize(n, 0.0);
        }

        let mut mean_x = 0.0_f64;
        let mut mean_y = 0.0_f64;
        {
            let xs = layout.x();
            let ys = layout.y();
            for i in 0..n {
                let xi = xs[i].to_f64();
                let yi = ys[i].to_f64();
                let (ax, ay) = match params.attr_forces {
                    ForceBufferRef::Soa2d { x, y } => (x[i], y[i]),
                    ForceBufferRef::Interleaved { values, .. } => {
                        (values[2 * i], values[2 * i + 1])
                    }
                    _ => {
                        return Err(CoreError::invalid_input(
                            "BasicIbUmapKernels 2D requires Soa2d or Interleaved ForceBufferRef",
                        ));
                    }
                };
                let (rx, ry) = match params.rep_forces {
                    ForceBufferRef::Soa2d { x, y } => (x[i], y[i]),
                    ForceBufferRef::Interleaved { values, .. } => {
                        (values[2 * i], values[2 * i + 1])
                    }
                    _ => {
                        return Err(CoreError::invalid_input(
                            "BasicIbUmapKernels 2D requires Soa2d or Interleaved ForceBufferRef",
                        ));
                    }
                };
                let raw_fx = ax + rx * params.inv_n;
                let raw_fy = ay + ry * params.inv_n;
                let fx = if raw_fx.is_finite() { raw_fx } else { 0.0 };
                let fy = if raw_fy.is_finite() { raw_fy } else { 0.0 };

                let step_scale = params.alpha_t * params.hub_eta[i];
                let mut dx = step_scale * fx;
                let mut dy = step_scale * fy;
                if !dx.is_finite() {
                    dx = 0.0;
                }
                if !dy.is_finite() {
                    dy = 0.0;
                }
                let norm = dx.hypot(dy);
                if norm > params.tau_t && norm > 0.0 {
                    let clip = params.tau_t / norm;
                    dx *= clip;
                    dy *= clip;
                }

                let cand_x = xi + dx;
                let cand_y = yi + dy;
                let nx_val = if cand_x.is_finite() { cand_x } else { xi };
                let ny_val = if cand_y.is_finite() { cand_y } else { yi };
                state.next_x[i] = nx_val;
                state.next_y[i] = ny_val;
                mean_x += nx_val;
                mean_y += ny_val;
            }
        }

        mean_x *= params.inv_n;
        mean_y *= params.inv_n;
        let shift_x = if mean_x.is_finite() { mean_x } else { 0.0 };
        let shift_y = if mean_y.is_finite() { mean_y } else { 0.0 };

        let (xs_mut, ys_mut) = layout.xy_mut();
        for i in 0..n {
            let cx = S::from_f64(state.next_x[i] - shift_x);
            let cy = S::from_f64(state.next_y[i] - shift_y);
            if cx.is_finite() {
                xs_mut[i] = cx;
            }
            if cy.is_finite() {
                ys_mut[i] = cy;
            }
        }
        Ok(())
    }
}

pub(super) fn validate_2d<S: Scalar>(core: &IbUmapCore, layout: &Layout2d<S>) -> CoreResult<()> {
    if layout.len() != core.num_nodes {
        return Err(CoreError::dimension_mismatch(
            core.num_nodes,
            layout.len(),
            "IbUmapSolver::validate_target",
        ));
    }
    LayoutStorage::validate_finite(layout)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn step_2d<
    S: Scalar,
    R: IbUmapRepulsion<Layout2d<S>>,
    K: IbUmapStepKernels<Layout2d<S>>,
>(
    layout: &mut Layout2d<S>,
    core: &mut IbUmapCore,
    workspace: &mut IbUmapWorkspace,
    backend: &R,
    backend_state: &mut R::State,
    kernels: &K,
    kernel_state: &mut K::State,
) -> CoreResult<()> {
    let IbUmapSpaceKind::Euclidean2d(ws) = &mut workspace.0;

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
                sx[idx] = S::from_f64(rng_copy.next_f64() * 20.0 - 10.0);
                sy[idx] = S::from_f64(rng_copy.next_f64() * 20.0 - 10.0);
            }
            staged = Some(copy);
            next_rng = Some(rng_copy);
        }
    }
    let src_layout = staged.as_ref().unwrap_or(layout);

    let a = core.a;
    let b = core.b;
    let attr_scale = if core.config.normalize_attraction_by_median_row_sum {
        core.inv_median_row_sum
    } else {
        1.0
    };
    let attr_params = IbUmapAttractionParams {
        indptr: &core.indptr,
        indices: &core.indices,
        edge_weights: &core.edge_weights,
        a,
        b,
        attr_scale,
        min_dist_sq_clamp: core.config.min_dist_sq_clamp,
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
            "IbUmapStepKernels::compute_attraction::attr_forces",
        ));
    }

    backend.compute_repulsion(
        backend_state,
        src_layout,
        a,
        b,
        core.config.c_k,
        core.config.repulsive_eps,
        ForceBufferMut::Soa2d {
            x: &mut ws.rep_x,
            y: &mut ws.rep_y,
        },
    )?;
    if ws.rep_x.iter().any(|v| !v.is_finite()) || ws.rep_y.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::non_finite(
            "IbUmapRepulsion::compute_repulsion::rep_forces",
        ));
    }

    let alpha_t = core.config.learning_rate
        * (1.0 - (core.iteration as f64) / (core.total_iterations as f64));
    let tau_t = core.config.tau_scale * alpha_t;
    let inv_n = 1.0 / (n as f64);

    let update_params = IbUmapUpdateParams {
        attr_forces: ForceBufferRef::Soa2d {
            x: &ws.attr_x,
            y: &ws.attr_y,
        },
        rep_forces: ForceBufferRef::Soa2d {
            x: &ws.rep_x,
            y: &ws.rep_y,
        },
        hub_eta: &core.hub_eta,
        alpha_t,
        tau_t,
        inv_n,
    };

    if let Some(copy) = staged.as_mut() {
        kernels.apply_update(kernel_state, copy, &update_params)?;
        LayoutStorage::validate_finite(copy)?;
        if let Some(updated) = staged.take() {
            *layout = updated;
        }
    } else {
        kernels.apply_update(kernel_state, layout, &update_params)?;
        LayoutStorage::validate_finite(layout)?;
    }

    if let Some(rng_copy) = next_rng {
        core.rng = rng_copy;
    }
    Ok(())
}

use egraph_core::{CoreError, CoreResult, EuclideanLayout, Layout2d, LayoutStorage, Scalar};

use super::ib_umap_repulsion::{
    IbUmapAttractionParams, IbUmapCore, IbUmapRepulsion, IbUmapSpaceKind, IbUmapUpdateParams,
    IbUmapWorkspace,
};

const MIN_DIST_SQ_CLAMP: f64 = 1e-8;

#[derive(Debug, Clone)]
pub(super) struct IbUmap2dWorkspace {
    pub(super) attr: Vec<f64>,
    pub(super) next_x: Vec<f64>,
    pub(super) next_y: Vec<f64>,
    pub(super) rep: Vec<f64>,
}

impl IbUmap2dWorkspace {
    pub(super) fn new(num_nodes: usize) -> Self {
        Self {
            attr: vec![0.0; num_nodes * 2],
            next_x: vec![0.0; num_nodes],
            next_y: vec![0.0; num_nodes],
            rep: vec![0.0; num_nodes * 2],
        }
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

pub(super) fn step_2d<S: Scalar, B: IbUmapRepulsion<Layout2d<S>>>(
    layout: &mut Layout2d<S>,
    core: &mut IbUmapCore,
    workspace: &mut IbUmapWorkspace,
    backend: &B,
    backend_state: &mut B::State,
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
    };

    if let Some(res) =
        backend.try_compute_attraction(backend_state, src_layout, &attr_params, &mut ws.attr)
    {
        res?;
        if ws.attr.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::non_finite(
                "IbUmapRepulsion::try_compute_attraction::attr_forces",
            ));
        }
    } else {
        let two_ab = 2.0 * a * b;
        let scale_attr = core.config.normalize_attraction_by_median_row_sum;
        let xs = src_layout.x();
        let ys = src_layout.y();
        for i in 0..n {
            let xi = xs[i].to_f64();
            let yi = ys[i].to_f64();
            let start = core.indptr[i] as usize;
            let end = core.indptr[i + 1] as usize;
            let mut fx = 0.0_f64;
            let mut fy = 0.0_f64;
            for pos in start..end {
                let j = core.indices[pos] as usize;
                if j == i {
                    continue;
                }
                let p_ij = core.edge_weights[pos] as f64;
                if p_ij <= 0.0 {
                    continue;
                }
                let dx = xi - xs[j].to_f64();
                let dy = yi - ys[j].to_f64();
                let d2 = (dx * dx + dy * dy).max(MIN_DIST_SQ_CLAMP);
                let d_2b = d2.powf(b);
                let d_pow = d_2b / d2;
                let coeff = -two_ab * p_ij * d_pow / (1.0 + a * d_2b);
                if coeff.is_finite() {
                    fx += coeff * dx;
                    fy += coeff * dy;
                }
            }
            if scale_attr {
                fx *= attr_scale;
                fy *= attr_scale;
            }
            ws.attr[2 * i] = fx;
            ws.attr[2 * i + 1] = fy;
        }
    }

    backend.compute_repulsion(
        backend_state,
        src_layout,
        a,
        b,
        core.config.c_k,
        core.config.repulsive_eps,
        &mut ws.rep,
    )?;

    let alpha_t = core.config.learning_rate
        * (1.0 - (core.iteration as f64) / (core.total_iterations as f64));
    let tau_t = core.config.tau_scale * alpha_t;
    let inv_n = 1.0 / (n as f64);

    let update_params = IbUmapUpdateParams {
        attr_forces: &ws.attr,
        rep_forces: &ws.rep,
        hub_eta: &core.hub_eta,
        alpha_t,
        tau_t,
        inv_n,
    };

    let mut handled_update = false;
    if let Some(copy) = staged.as_mut() {
        if let Some(res) = backend.try_apply_update(backend_state, copy, &update_params) {
            res?;
            LayoutStorage::validate_finite(copy)?;
            if let Some(updated) = staged.take() {
                *layout = updated;
            }
            handled_update = true;
        }
    } else if let Some(res) = backend.try_apply_update(backend_state, layout, &update_params) {
        res?;
        LayoutStorage::validate_finite(layout)?;
        handled_update = true;
    }

    if !handled_update {
        let src_ref = staged.as_ref().unwrap_or(layout);
        let mut mean_x = 0.0_f64;
        let mut mean_y = 0.0_f64;
        {
            let xs = src_ref.x();
            let ys = src_ref.y();
            for i in 0..n {
                let xi = xs[i].to_f64();
                let yi = ys[i].to_f64();
                let raw_fx = ws.attr[2 * i] + ws.rep[2 * i] * inv_n;
                let raw_fy = ws.attr[2 * i + 1] + ws.rep[2 * i + 1] * inv_n;
                let fx = if raw_fx.is_finite() { raw_fx } else { 0.0 };
                let fy = if raw_fy.is_finite() { raw_fy } else { 0.0 };

                let step_scale = alpha_t * core.hub_eta[i];
                let mut dx = step_scale * fx;
                let mut dy = step_scale * fy;
                if !dx.is_finite() {
                    dx = 0.0;
                }
                if !dy.is_finite() {
                    dy = 0.0;
                }
                let norm = dx.hypot(dy);
                if norm > tau_t && norm > 0.0 {
                    let clip = tau_t / norm;
                    dx *= clip;
                    dy *= clip;
                }

                let cand_x = xi + dx;
                let cand_y = yi + dy;
                let nx_val = if cand_x.is_finite() { cand_x } else { xi };
                let ny_val = if cand_y.is_finite() { cand_y } else { yi };
                ws.next_x[i] = nx_val;
                ws.next_y[i] = ny_val;
                mean_x += nx_val;
                mean_y += ny_val;
            }
        }

        mean_x *= inv_n;
        mean_y *= inv_n;
        let shift_x = if mean_x.is_finite() { mean_x } else { 0.0 };
        let shift_y = if mean_y.is_finite() { mean_y } else { 0.0 };

        let (xs_mut, ys_mut) = layout.xy_mut();
        for i in 0..n {
            let cx = S::from_f64(ws.next_x[i] - shift_x);
            let cy = S::from_f64(ws.next_y[i] - shift_y);
            if cx.is_finite() {
                xs_mut[i] = cx;
            }
            if cy.is_finite() {
                ys_mut[i] = cy;
            }
        }
    }

    if let Some(rng_copy) = next_rng {
        core.rng = rng_copy;
    }
    Ok(())
}

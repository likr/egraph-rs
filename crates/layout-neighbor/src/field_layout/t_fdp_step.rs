use egraph_core::{
    CoreError, CoreResult, EuclideanLayout, Layout2d, LayoutNd, LayoutStorage, Scalar,
};

use super::repulsion::{
    TFdpAttractionParams, TFdpCore, TFdpRepulsion, TFdpSpaceKind, TFdpUpdateParams, TFdpWorkspace,
};

#[derive(Debug, Clone)]
pub(super) struct TFdp2dWorkspace {
    pub(super) attr: Vec<f64>,
    pub(super) vel: Vec<f64>,
    pub(super) next_x: Vec<f64>,
    pub(super) next_y: Vec<f64>,
    pub(super) rep: Vec<f64>,
}

impl TFdp2dWorkspace {
    pub(super) fn new(num_nodes: usize) -> Self {
        Self {
            attr: vec![0.0; num_nodes * 2],
            vel: vec![0.0; num_nodes * 2],
            next_x: vec![0.0; num_nodes],
            next_y: vec![0.0; num_nodes],
            rep: vec![0.0; num_nodes * 2],
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct TFdpNdWorkspace {
    locked_dims: Option<usize>,
    pub(super) attr: Vec<f64>,
    pub(super) vel: Vec<f64>,
    pub(super) next: Vec<f64>,
    pub(super) rep: Vec<f64>,
    mean: Vec<f64>,
}

impl TFdpNdWorkspace {
    pub(super) fn new() -> Self {
        Self {
            locked_dims: None,
            attr: Vec::new(),
            vel: Vec::new(),
            next: Vec::new(),
            rep: Vec::new(),
            mean: Vec::new(),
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
        self.next.resize(total, 0.0);
        self.rep.resize(total, 0.0);
        self.mean.resize(dims, 0.0);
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

pub(super) fn step_2d<S: Scalar, B: TFdpRepulsion<Layout2d<S>>>(
    layout: &mut Layout2d<S>,
    core: &mut TFdpCore,
    workspace: &mut TFdpWorkspace,
    backend: &B,
    backend_state: &mut B::State,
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

    if let Some(res) =
        backend.try_compute_attraction(backend_state, src_layout, &attr_params, &mut ws.attr)
    {
        res?;
        if ws.attr.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::non_finite(
                "TFdpRepulsion::try_compute_attraction::attr_forces",
            ));
        }
    } else {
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
                let dx = xi - xs[j].to_f64();
                let dy = yi - ys[j].to_f64();
                let d2 = dx * dx + dy * dy;
                let mult = (core.edge_weights[pos] as f64) / (1.0 + d2 * inv_alpha_sq);
                fx -= mult * dx;
                fy -= mult * dy;
            }
            ws.attr[2 * i] = fx;
            ws.attr[2 * i + 1] = fy;
        }
    }

    backend.compute_repulsion(backend_state, src_layout, core.config.gamma, &mut ws.rep)?;

    let rho = core.current_rho() * core.rep_scale;
    let step_lr = core.config.learning_rate
        * (1.0 - (core.iteration as f64) / (core.total_iterations as f64));
    let momentum = core.config.momentum;
    let max_step = 5.0 * core.config.alpha.max(1.0) * core.config.learning_rate.max(1.0);
    let update_params = TFdpUpdateParams {
        attr_forces: &ws.attr,
        rep_forces: &ws.rep,
        rho,
        step_lr,
        momentum,
        max_step,
    };

    let mut handled_update = false;
    if let Some(copy) = staged.as_mut() {
        if let Some(res) =
            backend.try_apply_update(backend_state, copy, &mut ws.vel, &update_params)
        {
            res?;
            LayoutStorage::validate_finite(copy)?;
            if ws.vel.iter().any(|v| !v.is_finite()) {
                return Err(CoreError::non_finite(
                    "TFdpRepulsion::try_apply_update::vel",
                ));
            }
            if let Some(updated) = staged.take() {
                *layout = updated;
            }
            handled_update = true;
        }
    } else if let Some(res) =
        backend.try_apply_update(backend_state, layout, &mut ws.vel, &update_params)
    {
        res?;
        LayoutStorage::validate_finite(layout)?;
        if ws.vel.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::non_finite(
                "TFdpRepulsion::try_apply_update::vel",
            ));
        }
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
                let raw_fx = ws.attr[2 * i] + rho * ws.rep[2 * i];
                let raw_fy = ws.attr[2 * i + 1] + rho * ws.rep[2 * i + 1];
                let fx = if raw_fx.is_finite() { raw_fx } else { 0.0 };
                let fy = if raw_fy.is_finite() { raw_fy } else { 0.0 };

                let mut vx = momentum * ws.vel[2 * i] + step_lr * fx;
                let mut vy = momentum * ws.vel[2 * i + 1] + step_lr * fy;
                if !vx.is_finite() {
                    vx = 0.0;
                }
                if !vy.is_finite() {
                    vy = 0.0;
                }
                let v_norm = vx.hypot(vy);
                if v_norm > max_step && v_norm > 0.0 {
                    let scale = max_step / v_norm;
                    vx *= scale;
                    vy *= scale;
                }
                ws.vel[2 * i] = vx;
                ws.vel[2 * i + 1] = vy;

                let cand_x = xi + vx;
                let cand_y = yi + vy;
                let nx_val = if cand_x.is_finite() { cand_x } else { xi };
                let ny_val = if cand_y.is_finite() { cand_y } else { yi };
                ws.next_x[i] = nx_val;
                ws.next_y[i] = ny_val;
                mean_x += nx_val;
                mean_y += ny_val;
            }
        }

        let inv_n = 1.0 / (n as f64);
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

pub(super) fn step_nd<S: Scalar, B: TFdpRepulsion<LayoutNd<S>>>(
    layout: &mut LayoutNd<S>,
    core: &mut TFdpCore,
    workspace: &mut TFdpWorkspace,
    backend: &B,
    backend_state: &mut B::State,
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

    if let Some(res) =
        backend.try_compute_attraction(backend_state, src_layout, &attr_params, &mut ws.attr)
    {
        res?;
        if ws.attr.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::non_finite(
                "TFdpRepulsion::try_compute_attraction::attr_forces",
            ));
        }
    } else {
        let coords = src_layout.coords();
        for i in 0..n {
            let i_base = i * dims;
            ws.attr[i_base..i_base + dims].fill(0.0);
            let start = core.indptr[i] as usize;
            let end = core.indptr[i + 1] as usize;
            for pos in start..end {
                let j = core.indices[pos] as usize;
                if j == i {
                    continue;
                }
                let j_base = j * dims;
                let mut d2 = 0.0_f64;
                for d in 0..dims {
                    let diff = coords[i_base + d].to_f64() - coords[j_base + d].to_f64();
                    d2 += diff * diff;
                }
                let mult = (core.edge_weights[pos] as f64) / (1.0 + d2 * inv_alpha_sq);
                for d in 0..dims {
                    let diff = coords[i_base + d].to_f64() - coords[j_base + d].to_f64();
                    ws.attr[i_base + d] -= mult * diff;
                }
            }
        }
    }

    backend.compute_repulsion(backend_state, src_layout, core.config.gamma, &mut ws.rep)?;

    let update_params = TFdpUpdateParams {
        attr_forces: &ws.attr,
        rep_forces: &ws.rep,
        rho,
        step_lr,
        momentum,
        max_step,
    };

    let mut handled_update = false;
    if let Some(copy) = staged.as_mut() {
        if let Some(res) =
            backend.try_apply_update(backend_state, copy, &mut ws.vel, &update_params)
        {
            res?;
            LayoutStorage::validate_finite(copy)?;
            if ws.vel.iter().any(|v| !v.is_finite()) {
                return Err(CoreError::non_finite(
                    "TFdpRepulsion::try_apply_update::vel",
                ));
            }
            if let Some(updated) = staged.take() {
                *layout = updated;
            }
            handled_update = true;
        }
    } else if let Some(res) =
        backend.try_apply_update(backend_state, layout, &mut ws.vel, &update_params)
    {
        res?;
        LayoutStorage::validate_finite(layout)?;
        if ws.vel.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::non_finite(
                "TFdpRepulsion::try_apply_update::vel",
            ));
        }
        handled_update = true;
    }

    if !handled_update {
        let src_ref = staged.as_ref().unwrap_or(layout);
        ws.mean.fill(0.0);
        {
            let coords = src_ref.coords();
            for i in 0..n {
                let i_base = i * dims;
                let mut v_sq = 0.0_f64;
                for d in 0..dims {
                    let idx = i_base + d;
                    let raw_f = ws.attr[idx] + rho * ws.rep[idx];
                    let f = if raw_f.is_finite() { raw_f } else { 0.0 };
                    let mut v = momentum * ws.vel[idx] + step_lr * f;
                    if !v.is_finite() {
                        v = 0.0;
                    }
                    ws.vel[idx] = v;
                    v_sq += v * v;
                }
                let v_norm = v_sq.sqrt();
                if v_norm > max_step && v_norm > 0.0 {
                    let scale = max_step / v_norm;
                    for d in 0..dims {
                        ws.vel[i_base + d] *= scale;
                    }
                }
                for d in 0..dims {
                    let idx = i_base + d;
                    let xi = coords[idx].to_f64();
                    let cand = xi + ws.vel[idx];
                    let nx = if cand.is_finite() { cand } else { xi };
                    ws.next[idx] = nx;
                    ws.mean[d] += nx;
                }
            }
        }

        let inv_n = 1.0 / (n as f64);
        for mean in &mut ws.mean {
            let m = *mean * inv_n;
            *mean = if m.is_finite() { m } else { 0.0 };
        }

        let coords_mut = layout.coords_mut();
        for i in 0..n {
            let i_base = i * dims;
            for d in 0..dims {
                let idx = i_base + d;
                let centered = S::from_f64(ws.next[idx] - ws.mean[d]);
                if centered.is_finite() {
                    coords_mut[idx] = centered;
                }
            }
        }
    }

    if let Some(rng_copy) = next_rng {
        core.rng = rng_copy;
    }
    Ok(())
}

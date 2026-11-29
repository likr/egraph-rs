use egraph_core::{CoreError, CoreResult, EuclideanLayout, Layout3d, LayoutStorage, Scalar};

use super::repulsion::{
    TFdpAttractionParams, TFdpCore, TFdpRepulsion, TFdpSpaceKind, TFdpUpdateParams, TFdpWorkspace,
};

#[derive(Debug, Clone)]
pub(super) struct TFdp3dWorkspace {
    pub(super) attr: Vec<f64>,
    pub(super) vel: Vec<f64>,
    pub(super) next_x: Vec<f64>,
    next_y: Vec<f64>,
    next_z: Vec<f64>,
    pub(super) rep: Vec<f64>,
}

impl TFdp3dWorkspace {
    pub(super) fn new(num_nodes: usize) -> Self {
        Self {
            attr: vec![0.0; num_nodes * 3],
            vel: vec![0.0; num_nodes * 3],
            next_x: vec![0.0; num_nodes],
            next_y: vec![0.0; num_nodes],
            next_z: vec![0.0; num_nodes],
            rep: vec![0.0; num_nodes * 3],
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

pub(super) fn step_3d<S: Scalar, B: TFdpRepulsion<Layout3d<S>>>(
    layout: &mut Layout3d<S>,
    core: &mut TFdpCore,
    workspace: &mut TFdpWorkspace,
    backend: &B,
    backend_state: &mut B::State,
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
        let zs = src_layout.z();
        for i in 0..n {
            let xi = xs[i].to_f64();
            let yi = ys[i].to_f64();
            let zi = zs[i].to_f64();
            let start = core.indptr[i] as usize;
            let end = core.indptr[i + 1] as usize;
            let mut fx = 0.0_f64;
            let mut fy = 0.0_f64;
            let mut fz = 0.0_f64;
            for pos in start..end {
                let j = core.indices[pos] as usize;
                if j == i {
                    continue;
                }
                let dx = xi - xs[j].to_f64();
                let dy = yi - ys[j].to_f64();
                let dz = zi - zs[j].to_f64();
                let d2 = dx * dx + dy * dy + dz * dz;
                let mult = (core.edge_weights[pos] as f64) / (1.0 + d2 * inv_alpha_sq);
                fx -= mult * dx;
                fy -= mult * dy;
                fz -= mult * dz;
            }
            ws.attr[3 * i] = fx;
            ws.attr[3 * i + 1] = fy;
            ws.attr[3 * i + 2] = fz;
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
        let mut mean_z = 0.0_f64;
        {
            let xs = src_ref.x();
            let ys = src_ref.y();
            let zs = src_ref.z();
            for i in 0..n {
                let xi = xs[i].to_f64();
                let yi = ys[i].to_f64();
                let zi = zs[i].to_f64();
                let raw_fx = ws.attr[3 * i] + rho * ws.rep[3 * i];
                let raw_fy = ws.attr[3 * i + 1] + rho * ws.rep[3 * i + 1];
                let raw_fz = ws.attr[3 * i + 2] + rho * ws.rep[3 * i + 2];
                let fx = if raw_fx.is_finite() { raw_fx } else { 0.0 };
                let fy = if raw_fy.is_finite() { raw_fy } else { 0.0 };
                let fz = if raw_fz.is_finite() { raw_fz } else { 0.0 };

                let mut vx = momentum * ws.vel[3 * i] + step_lr * fx;
                let mut vy = momentum * ws.vel[3 * i + 1] + step_lr * fy;
                let mut vz = momentum * ws.vel[3 * i + 2] + step_lr * fz;
                if !vx.is_finite() {
                    vx = 0.0;
                }
                if !vy.is_finite() {
                    vy = 0.0;
                }
                if !vz.is_finite() {
                    vz = 0.0;
                }
                let v_norm = (vx * vx + vy * vy + vz * vz).sqrt();
                if v_norm > max_step && v_norm > 0.0 {
                    let scale = max_step / v_norm;
                    vx *= scale;
                    vy *= scale;
                    vz *= scale;
                }
                ws.vel[3 * i] = vx;
                ws.vel[3 * i + 1] = vy;
                ws.vel[3 * i + 2] = vz;

                let cand_x = xi + vx;
                let cand_y = yi + vy;
                let cand_z = zi + vz;
                let nx_val = if cand_x.is_finite() { cand_x } else { xi };
                let ny_val = if cand_y.is_finite() { cand_y } else { yi };
                let nz_val = if cand_z.is_finite() { cand_z } else { zi };
                ws.next_x[i] = nx_val;
                ws.next_y[i] = ny_val;
                ws.next_z[i] = nz_val;
                mean_x += nx_val;
                mean_y += ny_val;
                mean_z += nz_val;
            }
        }

        let inv_n = 1.0 / (n as f64);
        mean_x *= inv_n;
        mean_y *= inv_n;
        mean_z *= inv_n;
        let shift_x = if mean_x.is_finite() { mean_x } else { 0.0 };
        let shift_y = if mean_y.is_finite() { mean_y } else { 0.0 };
        let shift_z = if mean_z.is_finite() { mean_z } else { 0.0 };

        let (xs_mut, ys_mut, zs_mut) = layout.xyz_mut();
        for i in 0..n {
            let cx = S::from_f64(ws.next_x[i] - shift_x);
            let cy = S::from_f64(ws.next_y[i] - shift_y);
            let cz = S::from_f64(ws.next_z[i] - shift_z);
            if cx.is_finite() {
                xs_mut[i] = cx;
            }
            if cy.is_finite() {
                ys_mut[i] = cy;
            }
            if cz.is_finite() {
                zs_mut[i] = cz;
            }
        }
    }

    if let Some(rng_copy) = next_rng {
        core.rng = rng_copy;
    }
    Ok(())
}

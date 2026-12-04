use egraph_core::{CoreError, CoreResult, LayoutNd, LayoutStorage, Scalar};

use super::config::TsNetStage;
use super::repulsion::{
    TsNetAttractionGraph, TsNetCore, TsNetForceLayout, TsNetRepulsion, TsNetSpaceKind,
    TsNetUpdateParams, TsNetWorkspace,
};

/// Lazily allocated N-D scratch buffers for [`TsNetSolver`](super::TsNetSolver) on [`LayoutNd`].
#[derive(Debug, Clone)]
pub(super) struct TsNetNdWorkspace {
    locked_dims: Option<usize>,
    any_entropy: bool,
    attr: Vec<f64>,
    vel: Vec<f64>,
    gains: Vec<f64>,
    rep: Vec<f64>,
    ent: Vec<f64>,
    met: Vec<f64>,
    log_buf: Vec<f64>,
    mean: Vec<f64>,
}

impl TsNetNdWorkspace {
    pub(super) fn new(any_entropy: bool) -> Self {
        Self {
            locked_dims: None,
            any_entropy,
            attr: Vec::new(),
            vel: Vec::new(),
            gains: Vec::new(),
            rep: Vec::new(),
            ent: Vec::new(),
            met: Vec::new(),
            log_buf: Vec::new(),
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
        self.gains.resize(total, 1.0);
        self.rep.resize(total, 0.0);
        if self.any_entropy {
            self.ent.resize(total, 0.0);
        }
        self.log_buf.resize(dims, 0.0);
        self.mean.resize(dims, 0.0);
        Ok(())
    }
}

pub(super) fn validate_nd<S: Scalar>(
    core: &TsNetCore,
    workspace: &TsNetWorkspace,
    layout: &LayoutNd<S>,
) -> CoreResult<()> {
    if layout.len() != core.num_nodes {
        return Err(CoreError::dimension_mismatch(
            core.num_nodes,
            layout.len(),
            "TsNetSolver::validate_target",
        ));
    }
    let dims = layout.dims();
    if dims == 0 {
        return Err(CoreError::invalid_input("LayoutNd dims must be >= 1"));
    }
    if let TsNetSpaceKind::EuclideanNd(ws) = &workspace.0
        && let Some(prev) = ws.locked_dims
        && prev != dims
    {
        return Err(CoreError::dimension_mismatch(
            prev,
            dims,
            "TsNetSolver::validate_target::dims",
        ));
    }
    LayoutStorage::validate_finite(layout)
}

fn compute_attractions_nd<S: Scalar>(
    core: &TsNetCore,
    ws: &mut TsNetNdWorkspace,
    coords: &[S],
    dims: usize,
    stage: &TsNetStage,
) {
    let n = core.num_nodes;
    let exag = stage.exaggeration;
    let attr_gamma = core.config.repulsion_kernel.attr_gamma();
    let coer = stage.coercive_1hop;
    let spring = stage.spring_1hop;
    let dz = stage.spring_deadzone;
    let tether = if coer > 0.0 || spring > 0.0 {
        core.edge_tether.as_deref()
    } else {
        None
    };

    match core.attraction_graph(stage) {
        TsNetAttractionGraph::SymmetricWeightedCsr {
            indptr,
            indices,
            p_vals,
        } => {
            for i in 0..n {
                let i_base = i * dims;
                ws.attr[i_base..i_base + dims].fill(0.0);
                let start = indptr[i] as usize;
                let end = indptr[i + 1] as usize;
                for pos in start..end {
                    let j = indices[pos] as usize;
                    if j == i {
                        continue;
                    }
                    let j_base = j * dims;
                    let mut dist_sq = 0.0_f64;
                    for d in 0..dims {
                        let dx = coords[i_base + d].to_f64() - coords[j_base + d].to_f64();
                        dist_sq += dx * dx;
                    }
                    let tw = tether.map_or(0.0, |t| t[pos] as f64);
                    let mult = TsNetCore::attraction_edge_mult(
                        p_vals[pos],
                        exag,
                        attr_gamma,
                        dist_sq,
                        tw,
                        coer,
                        spring,
                        dz,
                    );
                    for d in 0..dims {
                        let dx = coords[i_base + d].to_f64() - coords[j_base + d].to_f64();
                        ws.attr[i_base + d] += mult * dx;
                    }
                }
            }
        }
        TsNetAttractionGraph::UndirectedFactorized12Hop {
            u1,
            v1,
            u2,
            v2,
            w2,
            row_scale,
            deg_scale,
            ..
        } => {
            ws.attr.fill(0.0);
            let exag_gamma = exag * attr_gamma;
            let has_deg = !deg_scale.is_empty();
            let mut accum = |us: &[u32], vs: &[u32], scale: f64| {
                for (&u, &v) in us.iter().zip(vs.iter()) {
                    let ui = u as usize;
                    let vi = v as usize;
                    let u_base = ui * dims;
                    let v_base = vi * dims;
                    let mut dist_sq = 0.0_f64;
                    for d in 0..dims {
                        let dx = coords[u_base + d].to_f64() - coords[v_base + d].to_f64();
                        ws.log_buf[d] = dx;
                        dist_sq += dx * dx;
                    }
                    let s = if has_deg {
                        deg_scale[ui] * deg_scale[vi]
                    } else {
                        1.0
                    };
                    let p = scale * s * (row_scale[ui] + row_scale[vi]);
                    let mult = (p * exag_gamma) / (1.0 + dist_sq);
                    for d in 0..dims {
                        let f = mult * ws.log_buf[d];
                        ws.attr[u_base + d] += f;
                        ws.attr[v_base + d] -= f;
                    }
                }
            };
            accum(u1, v1, 1.0);
            if w2 > 0.0 && !u2.is_empty() {
                accum(u2, v2, w2);
            }
        }
    }
}

fn apply_nd_update<S: Scalar>(
    core: &TsNetCore,
    ws: &mut TsNetNdWorkspace,
    layout: &mut LayoutNd<S>,
    dims: usize,
    stage: &TsNetStage,
    effective_lr: f64,
    use_met: bool,
) {
    let n = core.num_nodes;
    let n_f64 = n as f64;
    let n_sq_f64 = n_f64 * n_f64;
    let lambda_sum =
        (stage.lambda_kl + stage.lambda_c + stage.lambda_r).max(core.config.min_lambda_sum);
    let momentum = stage.momentum.unwrap_or(core.config.momentum);
    let use_jacobi = core.config.jacobi_precondition;
    let adaptive_gains = core.config.adaptive_gains;
    let compute_entropy = stage.lambda_r > 0.0;

    ws.mean.fill(0.0);
    let coords = layout.coords_mut();
    // `core.inv_jacobi` is empty when `use_jacobi` is false, so iterating over `0..n` is required.
    #[allow(clippy::needless_range_loop)]
    for i in 0..n {
        let lr_i = if use_jacobi {
            effective_lr * core.inv_jacobi[i]
        } else {
            effective_lr
        };
        let i_base = i * dims;
        let mut vel_norm = 0.0_f64;
        for d in 0..dims {
            let idx = i_base + d;
            let x_d = coords[idx].to_f64();
            let grad_kl = 4.0 * (ws.attr[idx] - ws.rep[idx]);
            let grad_c = x_d / n_f64;
            let grad_r = if compute_entropy {
                -ws.ent[idx] / n_sq_f64
            } else {
                0.0
            };

            let mut raw_g =
                (stage.lambda_kl * grad_kl + stage.lambda_c * grad_c + stage.lambda_r * grad_r)
                    / lambda_sum;
            if use_met {
                raw_g += stage.lambda_metric * (4.0 * ws.met[idx]);
            }
            let g = if raw_g.is_finite() { raw_g } else { 0.0 };

            let mut v = if adaptive_gains {
                let next_gain = TsNetCore::jacobs_gain_step(g, ws.vel[idx], ws.gains[idx]);
                ws.gains[idx] = next_gain;
                momentum * ws.vel[idx] - lr_i * next_gain * g
            } else {
                momentum * ws.vel[idx] - lr_i * g
            };
            if !v.is_finite() {
                v = 0.0;
            }
            ws.vel[idx] = v;
            vel_norm = vel_norm.hypot(v);
        }
        if let Some(cap) = core.config.max_step_norm
            && vel_norm > cap
        {
            let scale = cap / vel_norm;
            for d in 0..dims {
                ws.vel[i_base + d] *= scale;
            }
        }
        for d in 0..dims {
            let idx = i_base + d;
            let x_d = coords[idx].to_f64();
            let cand = x_d + ws.vel[idx];
            let new_val = if cand.is_finite() { cand } else { x_d };
            ws.attr[idx] = new_val;
            ws.mean[d] += new_val;
        }
    }

    for mean in &mut ws.mean {
        let m = *mean / n_f64;
        *mean = if m.is_finite() { m } else { 0.0 };
    }

    for i in 0..n {
        let i_base = i * dims;
        for d in 0..dims {
            let idx = i_base + d;
            let centered = S::from_f64(ws.attr[idx] - ws.mean[d]);
            if centered.is_finite() {
                coords[idx] = centered;
            }
        }
    }
}

pub(super) fn step_nd<S: Scalar, B: TsNetRepulsion<LayoutNd<S>>>(
    layout: &mut LayoutNd<S>,
    core: &mut TsNetCore,
    workspace: &mut TsNetWorkspace,
    backend: &B,
    backend_state: &mut B::State,
) -> CoreResult<()> {
    let TsNetSpaceKind::EuclideanNd(ws) = &mut workspace.0 else {
        return Err(CoreError::numerical_breakdown(
            "TsNetNdWorkspace variant mismatch",
        ));
    };

    let dims = layout.dims();
    ws.ensure_allocated(core.num_nodes, dims)?;

    let stage = core.config.stages[core.stage_idx].clone();
    let compute_entropy = stage.lambda_r > 0.0;
    let use_met = stage.lambda_metric > 0.0 && core.metric_anchor.is_some();

    if !core.stage_entered {
        let stage_lr = core.config.compute_stage_lr(&stage, core.num_nodes);
        if stage_lr < core.prev_stage_lr {
            let vel_scale = stage_lr / core.prev_stage_lr;
            for v in &mut ws.vel {
                *v *= vel_scale;
            }
        }
        core.prev_stage_lr = stage_lr;
        core.active_stage_lr = stage_lr;
        backend.on_stage_enter_with_kernels(
            backend_state,
            core.config.epsilon_r,
            compute_entropy,
            core.config.entropy_kernel,
            core.config.kernel_cache_tolerance,
        )?;
        if let Some(ref mut anc) = core.metric_anchor
            && stage.lambda_metric > 0.0
        {
            anc.update_scale_alpha_riemannian(layout);
        }
        core.stage_entered = true;
    } else if use_met {
        let alpha_interval = core.config.alpha_update_interval.max(1);
        if core.iteration.is_multiple_of(alpha_interval)
            && let Some(ref mut anc) = core.metric_anchor
        {
            anc.update_scale_alpha_riemannian(layout);
        }
    }

    let attr_params = core.attraction_params(&stage);
    if let Some(res) =
        backend.try_compute_attraction(backend_state, layout, &attr_params, &mut ws.attr)
    {
        res?;
        if ws.attr.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::non_finite(
                "TsNetRepulsion::try_compute_attraction::attr_forces",
            ));
        }
    } else {
        compute_attractions_nd(core, ws, layout.coords(), dims, &stage);
    }

    let eff_ek = core
        .config
        .entropy_kernel
        .unwrap_or_else(|| backend.default_entropy_kernel_for_state(backend_state));
    backend.compute_repulsion_with_kernels(
        backend_state,
        layout,
        core.config.repulsion_kernel,
        eff_ek,
        core.config.epsilon_r,
        compute_entropy,
        &mut ws.rep,
        &mut ws.ent,
    )?;

    if use_met {
        let total = core.num_nodes * dims;
        if ws.met.len() != total {
            ws.met.resize(total, 0.0);
        }
        if let Some(ref anc) = core.metric_anchor {
            let met_params = TsNetCore::metric_anchor_params(anc, true);
            if let Some(res) =
                backend.try_compute_metric_anchor(backend_state, layout, &met_params, &mut ws.met)
            {
                res?;
                if ws.met.iter().any(|v| !v.is_finite()) {
                    return Err(CoreError::non_finite(
                        "TsNetRepulsion::try_compute_metric_anchor::met_forces",
                    ));
                }
            } else {
                anc.accumulate_forces_riemannian(layout, dims, &mut ws.met, &mut ws.log_buf, true)?;
            }
        }
    }

    let effective_lr = core.effective_step_lr(&stage);
    let momentum = stage.momentum.unwrap_or(core.config.momentum);
    let ent_slice = if compute_entropy {
        ws.ent.as_slice()
    } else {
        &[]
    };
    let update_params = TsNetUpdateParams {
        attr_forces: &ws.attr,
        rep_forces: &ws.rep,
        ent_forces: ent_slice,
        forces: TsNetForceLayout::Interleaved {
            attr_forces: &ws.attr,
            rep_forces: &ws.rep,
            ent_forces: ent_slice,
        },
        metric_forces: use_met.then_some(ws.met.as_slice()),
        inv_jacobi: &core.inv_jacobi,
        jacobi_precondition: core.config.jacobi_precondition,
        compute_entropy,
        lambda_kl: stage.lambda_kl,
        lambda_c: stage.lambda_c,
        lambda_r: stage.lambda_r,
        lambda_metric: stage.lambda_metric,
        effective_lr,
        momentum,
        adaptive_gains: core.config.adaptive_gains,
        max_step_norm: core.config.max_step_norm,
    };
    if let Some(res) = backend.try_apply_update_with_gains(
        backend_state,
        layout,
        &mut ws.vel,
        &mut ws.gains,
        &update_params,
    ) {
        res?;
        LayoutStorage::validate_finite(layout)?;
        if ws.vel.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::non_finite(
                "TsNetRepulsion::try_apply_update::vel",
            ));
        }
        if ws.gains.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::non_finite(
                "TsNetRepulsion::try_apply_update_with_gains::gains",
            ));
        }
        return Ok(());
    }

    apply_nd_update(core, ws, layout, dims, &stage, effective_lr, use_met);
    Ok(())
}

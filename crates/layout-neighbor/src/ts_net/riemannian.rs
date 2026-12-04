use egraph_core::{CoreError, CoreResult, RiemannianLayout};

use super::repulsion::{
    TsNetAttractionGraph, TsNetCore, TsNetForceLayout, TsNetRepulsion, TsNetSpaceKind,
    TsNetUpdateParams, TsNetWorkspace,
};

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
    log_buf: Vec<f64>,
    delta_buf: Vec<f64>,
    vel_buf: Vec<f64>,
}

impl TsNetRiemannianWorkspace {
    pub(super) fn new(num_nodes: usize, any_entropy: bool) -> Self {
        let _ = num_nodes;
        Self {
            any_entropy,
            dims: None,
            attr: Vec::new(),
            vel: Vec::new(),
            gains: Vec::new(),
            rep: Vec::new(),
            ent: Vec::new(),
            met: Vec::new(),
            log_buf: Vec::new(),
            delta_buf: Vec::new(),
            vel_buf: Vec::new(),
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
        self.log_buf.resize(dims, 0.0);
        self.delta_buf.resize(dims, 0.0);
        self.vel_buf.resize(dims, 0.0);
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

pub(super) fn step_riemannian<L: RiemannianLayout + ?Sized, B: TsNetRepulsion<L>>(
    layout: &mut L,
    core: &mut TsNetCore,
    workspace: &mut TsNetWorkspace,
    backend: &B,
    backend_state: &mut B::State,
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

    let n = core.num_nodes;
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
        let attr_gamma = core.config.repulsion_kernel.attr_gamma();
        let coer = stage.coercive_1hop;
        let spring = stage.spring_1hop;
        let dz = stage.spring_deadzone;
        let tether = if coer > 0.0 || spring > 0.0 {
            core.edge_tether.as_deref()
        } else {
            None
        };
        match core.attraction_graph(&stage) {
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
                        layout.log_map_into(i, j, &mut ws.log_buf)?;
                        let mut dist_sq = 0.0_f64;
                        for &v in &ws.log_buf {
                            dist_sq += v * v;
                        }
                        let tw = tether.map_or(0.0, |t| t[pos] as f64);
                        let mult = TsNetCore::attraction_edge_mult(
                            p_vals[pos],
                            stage.exaggeration,
                            attr_gamma,
                            dist_sq,
                            tw,
                            coer,
                            spring,
                            dz,
                        );
                        for d in 0..dims {
                            ws.attr[i_base + d] += mult * (-ws.log_buf[d]);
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
                let exag_gamma = stage.exaggeration * attr_gamma;
                let has_deg = !deg_scale.is_empty();
                let mut accum = |us: &[u32], vs: &[u32], scale: f64| -> CoreResult<()> {
                    for (&u, &v) in us.iter().zip(vs.iter()) {
                        let ui = u as usize;
                        let vi = v as usize;
                        let s = if has_deg {
                            deg_scale[ui] * deg_scale[vi]
                        } else {
                            1.0
                        };
                        let p = scale * s * (row_scale[ui] + row_scale[vi]);

                        layout.log_map_into(ui, vi, &mut ws.log_buf)?;
                        let mut d2_u = 0.0_f64;
                        for &val in &ws.log_buf {
                            d2_u += val * val;
                        }
                        let mult_u = (p * exag_gamma) / (1.0 + d2_u);
                        let u_base = ui * dims;
                        for d in 0..dims {
                            ws.attr[u_base + d] += mult_u * (-ws.log_buf[d]);
                        }

                        layout.log_map_into(vi, ui, &mut ws.log_buf)?;
                        let mut d2_v = 0.0_f64;
                        for &val in &ws.log_buf {
                            d2_v += val * val;
                        }
                        let mult_v = (p * exag_gamma) / (1.0 + d2_v);
                        let v_base = vi * dims;
                        for d in 0..dims {
                            ws.attr[v_base + d] += mult_v * (-ws.log_buf[d]);
                        }
                    }
                    Ok(())
                };
                accum(u1, v1, 1.0)?;
                if w2 > 0.0 && !u2.is_empty() {
                    accum(u2, v2, w2)?;
                }
            }
        }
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
        let total = n * dims;
        if ws.met.len() != total {
            ws.met.resize(total, 0.0);
        }
        if let Some(ref anc) = core.metric_anchor {
            let met_params = TsNetCore::metric_anchor_params(anc, false);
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
                anc.accumulate_forces_riemannian(
                    layout,
                    dims,
                    &mut ws.met,
                    &mut ws.log_buf,
                    false,
                )?;
            }
        }
    }

    let effective_lr = core.effective_step_lr(&stage);
    let momentum = stage.momentum.unwrap_or(core.config.momentum);
    let use_jacobi = core.config.jacobi_precondition;
    let adaptive_gains = core.config.adaptive_gains;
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
        jacobi_precondition: use_jacobi,
        compute_entropy,
        lambda_kl: stage.lambda_kl,
        lambda_c: stage.lambda_c,
        lambda_r: stage.lambda_r,
        lambda_metric: stage.lambda_metric,
        effective_lr,
        momentum,
        adaptive_gains,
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
        layout.validate_finite()?;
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

    let n_sq_f64 = (n as f64) * (n as f64);
    let lambda_sum =
        (stage.lambda_kl + stage.lambda_c + stage.lambda_r).max(core.config.min_lambda_sum);

    // `core.inv_jacobi` is empty when `use_jacobi` is false, so iterating over `0..n` is required.
    #[allow(clippy::needless_range_loop)]
    for i in 0..n {
        let i_base = i * dims;
        let lr_i = if use_jacobi {
            effective_lr * core.inv_jacobi[i]
        } else {
            effective_lr
        };
        let mut norm = 0.0_f64;
        for d in 0..dims {
            let idx = i_base + d;
            let grad_kl = 4.0 * (ws.attr[idx] - ws.rep[idx]);
            let grad_r = if compute_entropy {
                -ws.ent[idx] / n_sq_f64
            } else {
                0.0
            };
            let mut raw_g = (stage.lambda_kl * grad_kl + stage.lambda_r * grad_r) / lambda_sum;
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
            norm = norm.hypot(v);
        }
        if let Some(cap) = core.config.max_step_norm
            && norm > cap
        {
            let scale = cap / norm;
            for d in 0..dims {
                ws.vel[i_base + d] *= scale;
            }
        }
        let mut any_nonzero = false;
        for d in 0..dims {
            let v = ws.vel[i_base + d];
            ws.delta_buf[d] = v;
            ws.vel_buf[d] = v;
            if v != 0.0 {
                any_nonzero = true;
            }
        }
        if any_nonzero {
            layout.exp_map_and_transport(i, &ws.delta_buf, &mut ws.vel_buf)?;
            for d in 0..dims {
                let transported = ws.vel_buf[d];
                ws.vel[i_base + d] = if transported.is_finite() {
                    transported
                } else {
                    0.0
                };
            }
        }
    }
    Ok(())
}

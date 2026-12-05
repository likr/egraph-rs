use egraph_core::{CoreError, CoreResult, Layout2d, LayoutStorage, Scalar};

use super::config::TsNetStage;
use super::repulsion::{TsNetCore, TsNetRepulsion, TsNetSpaceKind, TsNetWorkspace};
use super::step2d_attraction::compute_attractions_2d_soa;
use super::step2d_attraction_tiled::Factorized2dCache;
use super::step2d_custom::{LegacyInterleaved2d, step_2d_custom};

#[derive(Debug, Clone)]
pub(super) struct TsNet2dWorkspace {
    pub(super) attr_x: Vec<f64>,
    pub(super) attr_y: Vec<f64>,
    pub(super) attr_from_p_attr: bool,
    pub(super) vel_x: Vec<f64>,
    pub(super) vel_y: Vec<f64>,
    pub(super) gains_x: Vec<f64>,
    pub(super) gains_y: Vec<f64>,
    pub(super) rep_x: Vec<f64>,
    pub(super) rep_y: Vec<f64>,
    pub(super) ent_x: Vec<f64>,
    pub(super) ent_y: Vec<f64>,
    pub(super) xy_pack: Vec<[f64; 2]>,
    pub(super) xy_r3: Vec<[f64; 3]>,
    pub(super) xy_r4: Vec<[f64; 4]>,
    pub(super) met: Vec<f64>,
    pub(super) factorized_cache: Option<Factorized2dCache>,
    pub(super) legacy: Option<LegacyInterleaved2d>,
}

impl TsNet2dWorkspace {
    pub(super) fn new(num_nodes: usize, _any_entropy: bool) -> Self {
        Self {
            attr_x: vec![0.0; num_nodes],
            attr_y: vec![0.0; num_nodes],
            attr_from_p_attr: false,
            vel_x: vec![0.0; num_nodes],
            vel_y: vec![0.0; num_nodes],
            gains_x: vec![1.0; num_nodes],
            gains_y: vec![1.0; num_nodes],
            rep_x: Vec::new(),
            rep_y: Vec::new(),
            ent_x: Vec::new(),
            ent_y: Vec::new(),
            xy_pack: Vec::new(),
            xy_r3: Vec::new(),
            xy_r4: Vec::new(),
            met: Vec::new(),
            factorized_cache: None,
            legacy: None,
        }
    }
}

pub(super) fn validate_2d<S: Scalar>(core: &TsNetCore, layout: &Layout2d<S>) -> CoreResult<()> {
    if layout.len() != core.num_nodes {
        return Err(CoreError::dimension_mismatch(
            core.num_nodes,
            layout.len(),
            "TsNetSolver::validate_target",
        ));
    }
    LayoutStorage::validate_finite(layout)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn apply_2d_update_soa<S: Scalar>(
    core: &TsNetCore,
    attr_x: &mut [f64],
    attr_y: &mut [f64],
    p_attr: Option<&[[f32; 2]]>,
    vel_x: &mut [f64],
    vel_y: &mut [f64],
    gains_x: &mut [f64],
    gains_y: &mut [f64],
    met: &[f64],
    layout: &mut Layout2d<S>,
    stage: &TsNetStage,
    effective_lr: f64,
    use_met: bool,
    rep_x: &[f64],
    rep_y: &[f64],
    ent_x: &[f64],
    ent_y: &[f64],
) {
    #[cfg(target_arch = "aarch64")]
    if !use_met
        && super::step2d_update_neon::apply_2d_update_soa_f64_neon(
            core,
            attr_x,
            attr_y,
            p_attr,
            vel_x,
            vel_y,
            gains_x,
            gains_y,
            layout,
            stage,
            effective_lr,
            rep_x,
            rep_y,
            ent_x,
            ent_y,
        )
    {
        return;
    }

    if let Some(pa) = p_attr {
        let n = core.num_nodes;
        for (i, &pair) in pa.iter().take(n).enumerate() {
            attr_x[i] = pair[0] as f64;
            attr_y[i] = pair[1] as f64;
        }
    }

    let n = core.num_nodes;
    let n_f64 = n as f64;
    let n_sq_f64 = n_f64 * n_f64;
    let lambda_sum =
        (stage.lambda_kl + stage.lambda_c + stage.lambda_r).max(core.config.min_lambda_sum);
    let momentum = stage.momentum.unwrap_or(core.config.momentum);
    let use_jacobi = core.config.jacobi_precondition;
    let adaptive_gains = core.config.adaptive_gains;
    let compute_entropy = stage.lambda_r > 0.0;

    let mut mean_x = 0.0_f64;
    let mut mean_y = 0.0_f64;
    let cap_opt = core.config.max_step_norm;
    let cap_sq_guard_opt = cap_opt.map(|cap| cap * cap * 0.999_999_999);
    let use_recip = n >= 256;
    let inv_n = 1.0 / n_f64;
    let inv_n_sq = 1.0 / n_sq_f64;
    let inv_lambda_sum = 1.0 / lambda_sum;
    let kl_scale = 4.0 * stage.lambda_kl * inv_lambda_sum;
    let c_scale = stage.lambda_c * inv_n * inv_lambda_sum;
    let r_scale = -stage.lambda_r * inv_n_sq * inv_lambda_sum;
    {
        let xs = layout.x();
        let ys = layout.y();
        for i in 0..n {
            let xi = xs[i].to_f64();
            let yi = ys[i].to_f64();

            let (mut raw_gx, mut raw_gy) = if use_recip {
                let mut rx = kl_scale * (attr_x[i] - rep_x[i]) + c_scale * xi;
                let mut ry = kl_scale * (attr_y[i] - rep_y[i]) + c_scale * yi;
                if compute_entropy {
                    rx += r_scale * ent_x[i];
                    ry += r_scale * ent_y[i];
                }
                (rx, ry)
            } else {
                let grad_kl_x = 4.0 * (attr_x[i] - rep_x[i]);
                let grad_kl_y = 4.0 * (attr_y[i] - rep_y[i]);

                let grad_c_x = xi / n_f64;
                let grad_c_y = yi / n_f64;

                let (grad_r_x, grad_r_y) = if compute_entropy {
                    (-ent_x[i] / n_sq_f64, -ent_y[i] / n_sq_f64)
                } else {
                    (0.0, 0.0)
                };

                (
                    (stage.lambda_kl * grad_kl_x
                        + stage.lambda_c * grad_c_x
                        + stage.lambda_r * grad_r_x)
                        / lambda_sum,
                    (stage.lambda_kl * grad_kl_y
                        + stage.lambda_c * grad_c_y
                        + stage.lambda_r * grad_r_y)
                        / lambda_sum,
                )
            };
            if use_met {
                raw_gx += stage.lambda_metric * (4.0 * met[2 * i]);
                raw_gy += stage.lambda_metric * (4.0 * met[2 * i + 1]);
            }
            let gx = if raw_gx.is_finite() { raw_gx } else { 0.0 };
            let gy = if raw_gy.is_finite() { raw_gy } else { 0.0 };

            let lr_i = if use_jacobi {
                effective_lr * core.inv_jacobi[i]
            } else {
                effective_lr
            };

            let (mut vx, mut vy) = if adaptive_gains {
                let next_gx = TsNetCore::jacobs_gain_step(gx, vel_x[i], gains_x[i]);
                let next_gy = TsNetCore::jacobs_gain_step(gy, vel_y[i], gains_y[i]);
                gains_x[i] = next_gx;
                gains_y[i] = next_gy;
                (
                    momentum * vel_x[i] - lr_i * next_gx * gx,
                    momentum * vel_y[i] - lr_i * next_gy * gy,
                )
            } else {
                (
                    momentum * vel_x[i] - lr_i * gx,
                    momentum * vel_y[i] - lr_i * gy,
                )
            };

            if !vx.is_finite() {
                vx = 0.0;
            }
            if !vy.is_finite() {
                vy = 0.0;
            }
            if let (Some(cap), Some(cap_sq_guard)) = (cap_opt, cap_sq_guard_opt) {
                let n2 = vx * vx + vy * vy;
                if !n2.is_finite() || n2 >= cap_sq_guard {
                    let norm = vx.hypot(vy);
                    if norm > cap {
                        let scale = cap / norm;
                        vx *= scale;
                        vy *= scale;
                    }
                }
            }
            vel_x[i] = vx;
            vel_y[i] = vy;

            let cand_x = xi + vx;
            let cand_y = yi + vy;
            let new_x = if cand_x.is_finite() { cand_x } else { xi };
            let new_y = if cand_y.is_finite() { cand_y } else { yi };

            // Reuse `attr_x`/`attr_y` as temporary `f64` coordinate buffers before recentering.
            attr_x[i] = new_x;
            attr_y[i] = new_y;
            mean_x += new_x;
            mean_y += new_y;
        }
    }

    mean_x /= n_f64;
    mean_y /= n_f64;
    let shift_x = if mean_x.is_finite() { mean_x } else { 0.0 };
    let shift_y = if mean_y.is_finite() { mean_y } else { 0.0 };

    let (xs_mut, ys_mut) = layout.xy_mut();
    for i in 0..n {
        let cx = S::from_f64(attr_x[i] - shift_x);
        let cy = S::from_f64(attr_y[i] - shift_y);
        if cx.is_finite() {
            xs_mut[i] = cx;
        }
        if cy.is_finite() {
            ys_mut[i] = cy;
        }
    }
}

pub(super) fn step_2d<S: Scalar, B: TsNetRepulsion<Layout2d<S>>>(
    layout: &mut Layout2d<S>,
    core: &mut TsNetCore,
    workspace: &mut TsNetWorkspace,
    backend: &B,
    backend_state: &mut B::State,
) -> CoreResult<()> {
    let TsNetSpaceKind::Euclidean2d(ws) = &mut workspace.0 else {
        return Err(CoreError::numerical_breakdown(
            "TsNet2dWorkspace variant mismatch",
        ));
    };

    let stage = core.config.stages[core.stage_idx].clone();
    let compute_entropy = stage.lambda_r > 0.0;
    let use_met = stage.lambda_metric > 0.0 && core.metric_anchor.is_some();
    let n = core.num_nodes;

    if !core.stage_entered {
        let stage_lr = core.config.compute_stage_lr(&stage, n);
        if stage_lr < core.prev_stage_lr {
            let vel_scale = stage_lr / core.prev_stage_lr;
            for v in &mut ws.vel_x {
                *v *= vel_scale;
            }
            for v in &mut ws.vel_y {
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
            anc.update_scale_alpha_2d(layout.x(), layout.y());
        }
        core.stage_entered = true;
    } else if use_met {
        let alpha_interval = core.config.alpha_update_interval.max(1);
        if core.iteration.is_multiple_of(alpha_interval)
            && let Some(ref mut anc) = core.metric_anchor
        {
            anc.update_scale_alpha_2d(layout.x(), layout.y());
        }
    }

    let eff_ek = core
        .config
        .entropy_kernel
        .unwrap_or_else(|| backend.default_entropy_kernel_for_state(backend_state));

    if backend.has_builtin_step_kernels() {
        ws.attr_from_p_attr = false;
        compute_attractions_2d_soa(core, ws, layout.x(), layout.y(), &stage);
        let rep_view = backend
            .try_compute_repulsion_2d_soa(
                backend_state,
                layout,
                core.config.repulsion_kernel,
                eff_ek,
                core.config.epsilon_r,
                compute_entropy,
            )
            .ok_or_else(|| {
                CoreError::numerical_breakdown(
                    "built-in 2D backend missing try_compute_repulsion_2d_soa",
                )
            })??;

        if use_met {
            if ws.met.len() != n * 2 {
                ws.met.resize(n * 2, 0.0);
            }
            if let Some(ref anc) = core.metric_anchor {
                anc.accumulate_forces_2d(layout.x(), layout.y(), &mut ws.met);
            }
        }

        let p_attr_opt = if ws.attr_from_p_attr {
            ws.factorized_cache.as_ref().and_then(|c| c.p_attr_f32())
        } else {
            None
        };
        let effective_lr = core.effective_step_lr(&stage);
        apply_2d_update_soa(
            core,
            &mut ws.attr_x,
            &mut ws.attr_y,
            p_attr_opt,
            &mut ws.vel_x,
            &mut ws.vel_y,
            &mut ws.gains_x,
            &mut ws.gains_y,
            &ws.met,
            layout,
            &stage,
            effective_lr,
            use_met,
            rep_view.rep_x,
            rep_view.rep_y,
            rep_view.ent_x,
            rep_view.ent_y,
        );
        return Ok(());
    }

    step_2d_custom(
        layout,
        core,
        ws,
        backend,
        backend_state,
        &stage,
        compute_entropy,
        use_met,
        eff_ek,
    )
}

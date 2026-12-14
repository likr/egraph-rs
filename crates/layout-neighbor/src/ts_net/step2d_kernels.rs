use egraph_core::{CoreError, CoreResult, ForceBufferMut, ForceBufferRef, Layout2d, Scalar};

use super::repulsion::{
    BasicTsNetKernels, TsNetAttractionParams, TsNetKernelInit, TsNetMetricAnchorParams,
    TsNetStepKernels, TsNetUpdateParams,
};
use super::space::TsNetCore;
use super::step2d_attraction::compute_attractions_2d_soa;
use super::step2d_attraction_tiled::Factorized2dCache;

/// Per-solver scratch state for 2D [`BasicTsNetKernels`].
#[doc(hidden)]
#[derive(Debug, Clone, Default)]
pub struct BasicTsNet2dKernelState {
    pub(super) xy_pack: Vec<[f64; 2]>,
    pub(super) xy_r3: Vec<[f64; 3]>,
    pub(super) xy_r4: Vec<[f64; 4]>,
    pub(super) next_x: Vec<f64>,
    pub(super) next_y: Vec<f64>,
    pub(super) factorized_cache: Option<Factorized2dCache>,
}

#[inline]
fn read_force_2d(buf: &ForceBufferRef<'_>, i: usize) -> (f64, f64) {
    match buf {
        ForceBufferRef::Soa2d { x, y } => (x[i], y[i]),
        ForceBufferRef::Interleaved { values, .. } => (values[2 * i], values[2 * i + 1]),
        _ => unreachable!("validated 2D buffer"),
    }
}

#[inline]
fn validate_2d_opt_ref(
    opt: Option<&ForceBufferRef<'_>>,
    n: usize,
    ctx: &'static str,
) -> CoreResult<()> {
    if let Some(buf) = opt {
        buf.validate_shape(n, 2, ctx)?;
    }
    Ok(())
}

impl<S: Scalar> TsNetStepKernels<Layout2d<S>> for BasicTsNetKernels {
    type State = BasicTsNet2dKernelState;

    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }

    fn init_state(
        &self,
        num_nodes: usize,
        _params: &TsNetKernelInit<'_>,
    ) -> CoreResult<Self::State> {
        Ok(BasicTsNet2dKernelState {
            xy_pack: Vec::new(),
            xy_r3: Vec::new(),
            xy_r4: Vec::new(),
            next_x: vec![0.0; num_nodes],
            next_y: vec![0.0; num_nodes],
            factorized_cache: None,
        })
    }

    #[inline]
    fn supports_2d_node_permutation(&self) -> bool {
        true
    }

    fn compute_attraction(
        &self,
        state: &mut Self::State,
        layout: &Layout2d<S>,
        params: &TsNetAttractionParams<'_>,
        attr_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        attr_out.validate_shape(n, 2, "BasicTsNetKernels::compute_attraction")?;
        let xs = layout.x();
        let ys = layout.y();
        match attr_out {
            ForceBufferMut::Soa2d { x, y } => {
                compute_attractions_2d_soa(state, params.graph(), params, xs, ys, x, y)
            }
            ForceBufferMut::Interleaved { values, .. } => {
                state.next_x.resize(n, 0.0);
                state.next_y.resize(n, 0.0);
                let mut tmp_x = std::mem::take(&mut state.next_x);
                let mut tmp_y = std::mem::take(&mut state.next_y);
                let res = compute_attractions_2d_soa(
                    state,
                    params.graph(),
                    params,
                    xs,
                    ys,
                    &mut tmp_x,
                    &mut tmp_y,
                );
                if res.is_ok() {
                    for i in 0..n {
                        values[2 * i] = tmp_x[i];
                        values[2 * i + 1] = tmp_y[i];
                    }
                }
                state.next_x = tmp_x;
                state.next_y = tmp_y;
                res
            }
            _ => Err(CoreError::dimension_mismatch(
                2,
                3,
                "BasicTsNetKernels(2d)::compute_attraction",
            )),
        }
    }

    fn compute_metric_anchor(
        &self,
        _state: &mut Self::State,
        layout: &Layout2d<S>,
        params: &TsNetMetricAnchorParams<'_>,
        met_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        if params.num_nodes != n {
            return Err(CoreError::dimension_mismatch(
                n,
                params.num_nodes,
                "BasicTsNetKernels(2d)::compute_metric_anchor",
            ));
        }
        met_out.validate_shape(n, 2, "BasicTsNetKernels::compute_metric_anchor")?;
        params.anchor.accumulate_forces_2d_buffer_with_alpha(
            layout.x(),
            layout.y(),
            met_out,
            params.scale_alpha,
        )
    }

    fn apply_update(
        &self,
        state: &mut Self::State,
        layout: &mut Layout2d<S>,
        mut vel: ForceBufferMut<'_>,
        mut gains: ForceBufferMut<'_>,
        params: &TsNetUpdateParams<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        if params.num_nodes != n {
            return Err(CoreError::dimension_mismatch(
                n,
                params.num_nodes,
                "BasicTsNetKernels(2d)::apply_update",
            ));
        }
        vel.validate_shape(n, 2, "BasicTsNetKernels::apply_update vel")?;
        gains.validate_shape(n, 2, "BasicTsNetKernels::apply_update gains")?;
        params
            .attr_forces
            .validate_shape(n, 2, "BasicTsNetKernels::apply_update attr")?;
        params
            .rep_forces
            .validate_shape(n, 2, "BasicTsNetKernels::apply_update rep")?;
        if params.compute_entropy {
            params
                .ent_forces
                .validate_shape(n, 2, "BasicTsNetKernels::apply_update ent")?;
        }
        validate_2d_opt_ref(
            params.metric_forces.as_ref(),
            n,
            "BasicTsNetKernels::apply_update metric",
        )?;
        if params.jacobi_precondition && params.inv_jacobi.len() != n {
            return Err(CoreError::dimension_mismatch(
                n,
                params.inv_jacobi.len(),
                "BasicTsNetKernels(2d)::inv_jacobi",
            ));
        }
        if n == 0 {
            return Ok(());
        }

        state.next_x.resize(n, 0.0);
        state.next_y.resize(n, 0.0);

        let n_f64 = n as f64;
        let n_sq_f64 = n_f64 * n_f64;
        let lambda_sum =
            (params.lambda_kl + params.lambda_c + params.lambda_r).max(params.min_lambda_sum);
        let momentum = params.momentum;
        let use_jacobi = params.jacobi_precondition;
        let adaptive_gains = params.adaptive_gains;
        let compute_entropy = params.compute_entropy;
        let use_met = params.lambda_metric > 0.0 && params.metric_forces.is_some();
        let cap_opt = params.max_step_norm;
        let cap_sq_guard_opt = cap_opt.map(|cap| cap * cap * 0.999_999_999);
        let use_recip = n >= 256;
        let inv_n = 1.0 / n_f64;
        let inv_n_sq = 1.0 / n_sq_f64;
        let inv_lambda_sum = 1.0 / lambda_sum;
        let kl_scale = 4.0 * params.lambda_kl * inv_lambda_sum;
        let c_scale = params.lambda_c * inv_n * inv_lambda_sum;
        let r_scale = -params.lambda_r * inv_n_sq * inv_lambda_sum;

        let mut mean_x = 0.0_f64;
        let mut mean_y = 0.0_f64;

        let xs = layout.x();
        let ys = layout.y();
        if let (
            Some((ax, ay)),
            Some((rx, ry)),
            ForceBufferMut::Soa2d {
                x: vx_buf,
                y: vy_buf,
            },
            ForceBufferMut::Soa2d {
                x: gx_buf,
                y: gy_buf,
            },
        ) = (
            params.attr_forces.as_soa2d(),
            params.rep_forces.as_soa2d(),
            vel.reborrow(),
            gains.reborrow(),
        ) {
            let ent_soa = if compute_entropy {
                params.ent_forces.as_soa2d()
            } else {
                None
            };
            let met_soa = if use_met {
                params
                    .metric_forces
                    .as_ref()
                    .and_then(ForceBufferRef::as_soa2d)
            } else {
                None
            };
            for i in 0..n {
                let xi = xs[i].to_f64();
                let yi = ys[i].to_f64();

                let (mut raw_gx, mut raw_gy) = if use_recip {
                    let mut grx = kl_scale * (ax[i] - rx[i]) + c_scale * xi;
                    let mut gry = kl_scale * (ay[i] - ry[i]) + c_scale * yi;
                    if compute_entropy {
                        let (ex_i, ey_i) = if let Some((ex, ey)) = ent_soa {
                            (ex[i], ey[i])
                        } else {
                            read_force_2d(&params.ent_forces, i)
                        };
                        grx += r_scale * ex_i;
                        gry += r_scale * ey_i;
                    }
                    (grx, gry)
                } else {
                    let grad_kl_x = 4.0 * (ax[i] - rx[i]);
                    let grad_kl_y = 4.0 * (ay[i] - ry[i]);
                    let grad_c_x = xi / n_f64;
                    let grad_c_y = yi / n_f64;
                    let (grad_r_x, grad_r_y) = if compute_entropy {
                        let (ex_i, ey_i) = if let Some((ex, ey)) = ent_soa {
                            (ex[i], ey[i])
                        } else {
                            read_force_2d(&params.ent_forces, i)
                        };
                        (-ex_i / n_sq_f64, -ey_i / n_sq_f64)
                    } else {
                        (0.0, 0.0)
                    };
                    (
                        (params.lambda_kl * grad_kl_x
                            + params.lambda_c * grad_c_x
                            + params.lambda_r * grad_r_x)
                            / lambda_sum,
                        (params.lambda_kl * grad_kl_y
                            + params.lambda_c * grad_c_y
                            + params.lambda_r * grad_r_y)
                            / lambda_sum,
                    )
                };
                if use_met {
                    let (mx_i, my_i) = if let Some((mx, my)) = met_soa {
                        (mx[i], my[i])
                    } else {
                        read_force_2d(params.metric_forces.as_ref().expect("checked"), i)
                    };
                    raw_gx += params.lambda_metric * (4.0 * mx_i);
                    raw_gy += params.lambda_metric * (4.0 * my_i);
                }
                let gx = if raw_gx.is_finite() { raw_gx } else { 0.0 };
                let gy = if raw_gy.is_finite() { raw_gy } else { 0.0 };
                let lr_i = if use_jacobi {
                    params.effective_lr * params.inv_jacobi[i]
                } else {
                    params.effective_lr
                };
                let (mut vx, mut vy) = if adaptive_gains {
                    let next_gx = TsNetCore::jacobs_gain_step(gx, vx_buf[i], gx_buf[i]);
                    let next_gy = TsNetCore::jacobs_gain_step(gy, vy_buf[i], gy_buf[i]);
                    gx_buf[i] = next_gx;
                    gy_buf[i] = next_gy;
                    (
                        momentum * vx_buf[i] - lr_i * next_gx * gx,
                        momentum * vy_buf[i] - lr_i * next_gy * gy,
                    )
                } else {
                    (
                        momentum * vx_buf[i] - lr_i * gx,
                        momentum * vy_buf[i] - lr_i * gy,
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
                vx_buf[i] = vx;
                vy_buf[i] = vy;
                let cand_x = xi + vx;
                let cand_y = yi + vy;
                let new_x = if cand_x.is_finite() { cand_x } else { xi };
                let new_y = if cand_y.is_finite() { cand_y } else { yi };
                state.next_x[i] = new_x;
                state.next_y[i] = new_y;
                mean_x += new_x;
                mean_y += new_y;
            }
        } else {
            for i in 0..n {
                let xi = xs[i].to_f64();
                let yi = ys[i].to_f64();
                let (ax_i, ay_i) = read_force_2d(&params.attr_forces, i);
                let (rx_i, ry_i) = read_force_2d(&params.rep_forces, i);
                let (mut raw_gx, mut raw_gy) = (
                    (params.lambda_kl * (4.0 * (ax_i - rx_i))
                        + params.lambda_c * (xi / n_f64)
                        + if compute_entropy {
                            let (ex_i, _) = read_force_2d(&params.ent_forces, i);
                            params.lambda_r * (-ex_i / n_sq_f64)
                        } else {
                            0.0
                        })
                        / lambda_sum,
                    (params.lambda_kl * (4.0 * (ay_i - ry_i))
                        + params.lambda_c * (yi / n_f64)
                        + if compute_entropy {
                            let (_, ey_i) = read_force_2d(&params.ent_forces, i);
                            params.lambda_r * (-ey_i / n_sq_f64)
                        } else {
                            0.0
                        })
                        / lambda_sum,
                );
                if use_met {
                    let (mx_i, my_i) =
                        read_force_2d(params.metric_forces.as_ref().expect("checked"), i);
                    raw_gx += params.lambda_metric * (4.0 * mx_i);
                    raw_gy += params.lambda_metric * (4.0 * my_i);
                }
                let gx = if raw_gx.is_finite() { raw_gx } else { 0.0 };
                let gy = if raw_gy.is_finite() { raw_gy } else { 0.0 };
                let lr_i = if use_jacobi {
                    params.effective_lr * params.inv_jacobi[i]
                } else {
                    params.effective_lr
                };
                let (prev_vx, prev_vy) = match &vel {
                    ForceBufferMut::Soa2d { x, y } => (x[i], y[i]),
                    ForceBufferMut::Interleaved { values, .. } => {
                        (values[2 * i], values[2 * i + 1])
                    }
                    _ => unreachable!(),
                };
                let (mut vx, mut vy) = if adaptive_gains {
                    let (prev_gx, prev_gy) = match &gains {
                        ForceBufferMut::Soa2d { x, y } => (x[i], y[i]),
                        ForceBufferMut::Interleaved { values, .. } => {
                            (values[2 * i], values[2 * i + 1])
                        }
                        _ => unreachable!(),
                    };
                    let next_gx = TsNetCore::jacobs_gain_step(gx, prev_vx, prev_gx);
                    let next_gy = TsNetCore::jacobs_gain_step(gy, prev_vy, prev_gy);
                    match &mut gains {
                        ForceBufferMut::Soa2d { x, y } => {
                            x[i] = next_gx;
                            y[i] = next_gy;
                        }
                        ForceBufferMut::Interleaved { values, .. } => {
                            values[2 * i] = next_gx;
                            values[2 * i + 1] = next_gy;
                        }
                        _ => unreachable!(),
                    }
                    (
                        momentum * prev_vx - lr_i * next_gx * gx,
                        momentum * prev_vy - lr_i * next_gy * gy,
                    )
                } else {
                    (
                        momentum * prev_vx - lr_i * gx,
                        momentum * prev_vy - lr_i * gy,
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
                match &mut vel {
                    ForceBufferMut::Soa2d { x, y } => {
                        x[i] = vx;
                        y[i] = vy;
                    }
                    ForceBufferMut::Interleaved { values, .. } => {
                        values[2 * i] = vx;
                        values[2 * i + 1] = vy;
                    }
                    _ => unreachable!(),
                }
                let cand_x = xi + vx;
                let cand_y = yi + vy;
                let new_x = if cand_x.is_finite() { cand_x } else { xi };
                let new_y = if cand_y.is_finite() { cand_y } else { yi };
                state.next_x[i] = new_x;
                state.next_y[i] = new_y;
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

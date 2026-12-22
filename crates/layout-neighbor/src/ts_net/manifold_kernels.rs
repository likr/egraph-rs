use egraph_core::{
    CoreError, CoreResult, ForceBufferMut, ForceBufferRef, ManifoldLayout2d, RiemannianLayout,
    Scalar,
};

use crate::manifold_utils::{clamp_manifold_tangent_step, guard_spherical_boundary};

use super::manifold_center::CompressionCenter;
use super::repulsion::{
    BasicTsNetKernels, TsNetAttractionGraph, TsNetAttractionParams, TsNetKernelInit,
    TsNetMetricAnchorParams, TsNetStepKernels, TsNetUpdateParams,
};
use super::space::TsNetCore;

/// Per-solver scratch state for [`BasicTsNetKernels`] on [`ManifoldLayout2d`].
#[doc(hidden)]
#[derive(Debug, Clone, Default)]
pub struct BasicTsNetManifoldKernelState {
    log_buf: [f64; 2],
}

#[inline]
fn read_2d_ref(buf: &ForceBufferRef<'_>, i: usize) -> (f64, f64) {
    match buf {
        ForceBufferRef::Soa2d { x, y } => (x[i], y[i]),
        ForceBufferRef::Interleaved { values, .. } => (values[2 * i], values[2 * i + 1]),
        _ => unreachable!("validated 2D buffer"),
    }
}

#[inline]
fn read_2d_mut(buf: &ForceBufferMut<'_>, i: usize) -> (f64, f64) {
    match buf {
        ForceBufferMut::Soa2d { x, y } => (x[i], y[i]),
        ForceBufferMut::Interleaved { values, .. } => (values[2 * i], values[2 * i + 1]),
        _ => unreachable!("validated 2D buffer"),
    }
}

#[inline]
fn write_2d_mut(buf: &mut ForceBufferMut<'_>, i: usize, vx: f64, vy: f64) {
    match buf {
        ForceBufferMut::Soa2d { x, y } => {
            x[i] = vx;
            y[i] = vy;
        }
        ForceBufferMut::Interleaved { values, .. } => {
            values[2 * i] = vx;
            values[2 * i + 1] = vy;
        }
        _ => unreachable!("validated 2D buffer"),
    }
}

#[inline]
fn add_2d_mut(buf: &mut ForceBufferMut<'_>, i: usize, fx: f64, fy: f64) {
    match buf {
        ForceBufferMut::Soa2d { x, y } => {
            x[i] += fx;
            y[i] += fy;
        }
        ForceBufferMut::Interleaved { values, .. } => {
            values[2 * i] += fx;
            values[2 * i + 1] += fy;
        }
        _ => unreachable!("validated 2D buffer"),
    }
}

impl<S: Scalar> TsNetStepKernels<ManifoldLayout2d<S>> for BasicTsNetKernels {
    type State = BasicTsNetManifoldKernelState;

    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }

    fn init_state(
        &self,
        _num_nodes: usize,
        _params: &TsNetKernelInit<'_>,
    ) -> CoreResult<Self::State> {
        Ok(BasicTsNetManifoldKernelState::default())
    }

    fn compute_attraction(
        &self,
        _state: &mut Self::State,
        layout: &ManifoldLayout2d<S>,
        params: &TsNetAttractionParams<'_>,
        mut attr_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        attr_out.validate_shape(n, 2, "BasicTsNetKernels(manifold)::compute_attraction")?;
        params.validate_graph(n, "BasicTsNetKernels(manifold)::compute_attraction")?;

        let exag = params.exaggeration;
        let attr_gamma = params.attr_gamma;
        let coer = params.coercive_1hop;
        let spring = params.spring_1hop;
        let dz = params.spring_deadzone;
        let tether = if coer > 0.0 || spring > 0.0 {
            params.edge_tether
        } else {
            None
        };

        match params.graph() {
            TsNetAttractionGraph::SymmetricWeightedCsr {
                indptr,
                indices,
                p_vals,
            } => {
                for i in 0..n {
                    let start = indptr[i] as usize;
                    let end = indptr[i + 1] as usize;
                    let mut ax = 0.0_f64;
                    let mut ay = 0.0_f64;
                    for pos in start..end {
                        let j = indices[pos] as usize;
                        if j == i {
                            continue;
                        }
                        let (tx_s, ty_s) = layout.tangent_delta(i, j)?;
                        let dx = -tx_s.to_f64();
                        let dy = -ty_s.to_f64();
                        let dist_sq = dx * dx + dy * dy;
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
                        ax += mult * dx;
                        ay += mult * dy;
                    }
                    write_2d_mut(&mut attr_out, i, ax, ay);
                }
            }
            TsNetAttractionGraph::UndirectedFactorized12Hop {
                u1,
                v1,
                u2,
                v2,
                w2,
                row_scale,
                row_scale_2hop,
                deg_scale,
                weights_2hop,
                ..
            } => {
                attr_out.zero_fill();
                let exag_gamma = exag * attr_gamma;
                let has_deg = !deg_scale.is_empty();
                let mut accum =
                    |us: &[u32], vs: &[u32], rs: &[f64], w2h: &[f32]| -> CoreResult<()> {
                        for (idx, (&u, &v)) in us.iter().zip(vs.iter()).enumerate() {
                            let ui = u as usize;
                            let vi = v as usize;
                            let s = if has_deg {
                                deg_scale[ui] * deg_scale[vi]
                            } else {
                                1.0
                            };
                            let w = if w2h.is_empty() { 1.0 } else { w2h[idx] as f64 };
                            let p = w * s * (rs[ui] + rs[vi]);
                            let (tx_u, ty_u) = layout.tangent_delta(ui, vi)?;
                            let dx_u = -tx_u.to_f64();
                            let dy_u = -ty_u.to_f64();
                            let mult_u = (p * exag_gamma) / (1.0 + dx_u * dx_u + dy_u * dy_u);
                            add_2d_mut(&mut attr_out, ui, mult_u * dx_u, mult_u * dy_u);

                            let (tx_v, ty_v) = layout.tangent_delta(vi, ui)?;
                            let dx_v = -tx_v.to_f64();
                            let dy_v = -ty_v.to_f64();
                            let mult_v = (p * exag_gamma) / (1.0 + dx_v * dx_v + dy_v * dy_v);
                            add_2d_mut(&mut attr_out, vi, mult_v * dx_v, mult_v * dy_v);
                        }
                        Ok(())
                    };
                accum(u1, v1, row_scale, &[])?;
                if w2 > 0.0 && !u2.is_empty() {
                    accum(u2, v2, row_scale_2hop, weights_2hop)?;
                }
                for &(e_idx, mult) in params.bridge_boosts {
                    let e = e_idx as usize;
                    let ui = u1[e] as usize;
                    let vi = v1[e] as usize;
                    let s = if has_deg {
                        deg_scale[ui] * deg_scale[vi]
                    } else {
                        1.0
                    };
                    let p = (mult - 1.0) * s * (row_scale[ui] + row_scale[vi]);
                    let (tx_u, ty_u) = layout.tangent_delta(ui, vi)?;
                    let dx_u = -tx_u.to_f64();
                    let dy_u = -ty_u.to_f64();
                    let mult_u = (p * exag_gamma) / (1.0 + dx_u * dx_u + dy_u * dy_u);
                    add_2d_mut(&mut attr_out, ui, mult_u * dx_u, mult_u * dy_u);

                    let (tx_v, ty_v) = layout.tangent_delta(vi, ui)?;
                    let dx_v = -tx_v.to_f64();
                    let dy_v = -ty_v.to_f64();
                    let mult_v = (p * exag_gamma) / (1.0 + dx_v * dx_v + dy_v * dy_v);
                    add_2d_mut(&mut attr_out, vi, mult_v * dx_v, mult_v * dy_v);
                }
            }
        }
        Ok(())
    }

    fn compute_metric_anchor(
        &self,
        state: &mut Self::State,
        layout: &ManifoldLayout2d<S>,
        params: &TsNetMetricAnchorParams<'_>,
        met_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        if params.num_nodes != n {
            return Err(CoreError::dimension_mismatch(
                n,
                params.num_nodes,
                "BasicTsNetKernels(manifold)::compute_metric_anchor",
            ));
        }
        met_out.validate_shape(n, 2, "BasicTsNetKernels(manifold)::compute_metric_anchor")?;
        match met_out {
            ForceBufferMut::Interleaved { values, .. } => {
                params.anchor.accumulate_forces_riemannian_with_alpha(
                    layout,
                    2,
                    values,
                    &mut state.log_buf,
                    params.zero_mean,
                    params.scale_alpha,
                )
            }
            ForceBufferMut::Soa2d { x, y } => {
                let mut tmp = vec![0.0; n * 2];
                params.anchor.accumulate_forces_riemannian_with_alpha(
                    layout,
                    2,
                    &mut tmp,
                    &mut state.log_buf,
                    params.zero_mean,
                    params.scale_alpha,
                )?;
                for i in 0..n {
                    x[i] = tmp[2 * i];
                    y[i] = tmp[2 * i + 1];
                }
                Ok(())
            }
            _ => Err(CoreError::dimension_mismatch(
                2,
                3,
                "BasicTsNetKernels(manifold)::compute_metric_anchor",
            )),
        }
    }

    fn apply_update(
        &self,
        _state: &mut Self::State,
        layout: &mut ManifoldLayout2d<S>,
        mut vel_buf: ForceBufferMut<'_>,
        mut gains_buf: ForceBufferMut<'_>,
        params: &TsNetUpdateParams<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        vel_buf.validate_shape(n, 2, "BasicTsNetKernels(manifold)::apply_update vel")?;
        gains_buf.validate_shape(n, 2, "BasicTsNetKernels(manifold)::apply_update gains")?;
        params.validate_buffers(n, 2, "BasicTsNetKernels(manifold)::apply_update")?;
        if n == 0 {
            return Ok(());
        }

        let n_sq_f64 = (n as f64) * (n as f64);
        let lambda_sum =
            (params.lambda_kl + params.lambda_c + params.lambda_r).max(params.min_lambda_sum);
        let momentum = params.momentum;
        let use_jacobi = params.jacobi_precondition;
        let adaptive_gains = params.adaptive_gains;
        let compute_entropy = params.compute_entropy;
        let use_met = params.lambda_metric > 0.0 && params.metric_forces.is_some();
        let center = if params.lambda_c > 0.0 {
            CompressionCenter::compute(layout)
        } else {
            CompressionCenter::None
        };

        for i in 0..n {
            let (ax, ay) = read_2d_ref(&params.attr_forces, i);
            let (rx, ry) = read_2d_ref(&params.rep_forces, i);
            let (grad_c_x, grad_c_y) = if params.lambda_c > 0.0 {
                center.gradient_at(layout, i)
            } else {
                (0.0, 0.0)
            };
            let (grad_r_x, grad_r_y) = if compute_entropy {
                let (ex, ey) = read_2d_ref(&params.ent_forces, i);
                (-ex / n_sq_f64, -ey / n_sq_f64)
            } else {
                (0.0, 0.0)
            };

            let mut raw_gx = (params.lambda_kl * (4.0 * (ax - rx))
                + params.lambda_c * grad_c_x
                + params.lambda_r * grad_r_x)
                / lambda_sum;
            let mut raw_gy = (params.lambda_kl * (4.0 * (ay - ry))
                + params.lambda_c * grad_c_y
                + params.lambda_r * grad_r_y)
                / lambda_sum;
            if use_met {
                let (mx, my) = read_2d_ref(params.metric_forces.as_ref().expect("checked"), i);
                raw_gx += params.lambda_metric * (4.0 * mx);
                raw_gy += params.lambda_metric * (4.0 * my);
            }
            let gx = if raw_gx.is_finite() { raw_gx } else { 0.0 };
            let gy = if raw_gy.is_finite() { raw_gy } else { 0.0 };

            let lr_i = if use_jacobi {
                params.effective_lr * params.inv_jacobi[i]
            } else {
                params.effective_lr
            };
            let (pvx, pvy) = read_2d_mut(&vel_buf, i);
            let (raw_vx, raw_vy) = if adaptive_gains {
                let (pgx, _pgy) = read_2d_mut(&gains_buf, i);
                let dot = gx * pvx + gy * pvy;
                let g_iso = TsNetCore::jacobs_gain_step(dot, 1.0, pgx);
                write_2d_mut(&mut gains_buf, i, g_iso, g_iso);
                (
                    momentum * pvx - lr_i * g_iso * gx,
                    momentum * pvy - lr_i * g_iso * gy,
                )
            } else {
                (momentum * pvx - lr_i * gx, momentum * pvy - lr_i * gy)
            };
            let (mut cvx, mut cvy) = clamp_manifold_tangent_step(layout, raw_vx, raw_vy);
            if let Some(cap) = params.max_step_norm {
                let norm = cvx.hypot(cvy);
                if norm > cap {
                    let scale = cap / norm;
                    cvx *= scale;
                    cvy *= scale;
                }
            }
            write_2d_mut(&mut vel_buf, i, cvx, cvy);
        }

        for i in 0..n {
            let (vx, vy) = read_2d_mut(&vel_buf, i);
            if vx != 0.0 || vy != 0.0 {
                let delta = [vx, vy];
                let mut vel = [vx, vy];
                layout.exp_map_and_transport(i, &delta, &mut vel)?;
                guard_spherical_boundary(layout, i)?;
                let tx = if vel[0].is_finite() { vel[0] } else { 0.0 };
                let ty = if vel[1].is_finite() { vel[1] } else { 0.0 };
                write_2d_mut(&mut vel_buf, i, tx, ty);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::ts_net::{TsNetConfig, TsNetSolver, TsNetStage};
    use egraph_core::{IterativeSolver, ManifoldKind, ManifoldLayout2d};
    use egraph_neighborhood::SparseProbabilities;

    #[test]
    fn test_t33_manifold_kernels_so2_equivariance_with_adaptive_gains() {
        // Isotropic Jacobs gains eliminate the 0.5*(g_x - g_y)*sin(2*psi) Wigner holonomy bias.
        let xs = [0.22, 0.48, -0.18, 0.31];
        let ys = [0.12, -0.24, 0.37, 0.19];
        let theta = 0.89_f64;
        let (st, ct) = theta.sin_cos();
        let rxs: Vec<f64> = xs.iter().zip(&ys).map(|(&x, &y)| ct * x - st * y).collect();
        let rys: Vec<f64> = xs.iter().zip(&ys).map(|(&x, &y)| st * x + ct * y).collect();

        let mut l1 =
            ManifoldLayout2d::from_xy(ManifoldKind::HyperbolicPoincare, xs.to_vec(), ys.to_vec())
                .unwrap();
        let mut l2 = ManifoldLayout2d::from_xy(ManifoldKind::HyperbolicPoincare, rxs, rys).unwrap();

        let probs = SparseProbabilities::from_csr(
            4,
            vec![0, 2, 4, 6, 8],
            vec![1, 2, 0, 3, 0, 3, 1, 2],
            vec![0.15, 0.1, 0.15, 0.1, 0.1, 0.15, 0.1, 0.15],
        )
        .unwrap();
        let cfg = TsNetConfig::pure_2hop()
            .with_learning_rate(0.4)
            .with_adaptive_gains(true)
            .with_jacobi_precondition(false)
            .with_stages(vec![
                TsNetStage::new()
                    .with_iterations(12)
                    .with_lambda_kl(1.0)
                    .with_lambda_c(0.1)
                    .with_lambda_r(0.2),
            ]);

        let mut s1 =
            TsNetSolver::<ManifoldLayout2d<f64>>::from_probabilities(probs.clone(), cfg.clone())
                .unwrap();
        let mut s2 = TsNetSolver::<ManifoldLayout2d<f64>>::from_probabilities(probs, cfg).unwrap();
        s1.run(&mut l1).unwrap();
        s2.run(&mut l2).unwrap();

        for i in 0..4 {
            let ex = ct * l1.x()[i] - st * l1.y()[i];
            let ey = st * l1.x()[i] + ct * l1.y()[i];
            assert!(
                (ex - l2.x()[i]).abs() < 1e-11 && (ey - l2.y()[i]).abs() < 1e-11,
                "vertex {i} broke SO(2) equivariance: ({ex}, {ey}) vs ({}, {})",
                l2.x()[i],
                l2.y()[i]
            );
        }
    }
}

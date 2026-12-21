use egraph_core::{CoreError, CoreResult, ForceBufferMut, ForceBufferRef, LayoutNd, Scalar};

use super::repulsion::{
    BasicTsNetKernels, TsNetAttractionGraph, TsNetAttractionParams, TsNetKernelInit,
    TsNetMetricAnchorParams, TsNetStepKernels, TsNetUpdateParams,
};
use super::space::TsNetCore;

/// Per-solver scratch state for N-D [`BasicTsNetKernels`].
#[doc(hidden)]
#[derive(Debug, Clone, Default)]
pub struct BasicTsNetNdKernelState {
    log_buf: Vec<f64>,
    mean: Vec<f64>,
    next_coords: Vec<f64>,
}

impl<S: Scalar> TsNetStepKernels<LayoutNd<S>> for BasicTsNetKernels {
    type State = BasicTsNetNdKernelState;

    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }

    fn init_state(
        &self,
        num_nodes: usize,
        params: &TsNetKernelInit<'_>,
    ) -> CoreResult<Self::State> {
        let dims = params.dims;
        let mut state = BasicTsNetNdKernelState::default();
        if dims > 0 {
            let total = num_nodes
                .checked_mul(dims)
                .ok_or_else(|| CoreError::invalid_input("LayoutNd kernel state overflow"))?;
            state.log_buf.resize(dims, 0.0);
            state.mean.resize(dims, 0.0);
            state.next_coords.resize(total, 0.0);
        }
        Ok(state)
    }

    fn compute_attraction(
        &self,
        state: &mut Self::State,
        layout: &LayoutNd<S>,
        params: &TsNetAttractionParams<'_>,
        mut attr_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        let dims = layout.dims();
        if dims == 0 {
            return Err(CoreError::invalid_input("LayoutNd dims must be >= 1"));
        }
        attr_out.validate_shape(n, dims, "BasicTsNetKernels(nd)::compute_attraction")?;
        params.validate_graph(n, "BasicTsNetKernels(nd)::compute_attraction")?;
        if state.log_buf.len() != dims {
            state.log_buf.resize(dims, 0.0);
        }

        let ForceBufferMut::Interleaved { values: attr, .. } = &mut attr_out else {
            return Err(CoreError::invalid_input(
                "BasicTsNetKernels(nd) expects Interleaved ForceBufferMut",
            ));
        };

        let coords = layout.coords();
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
                    let i_base = i * dims;
                    attr[i_base..i_base + dims].fill(0.0);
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
                            attr[i_base + d] += mult * dx;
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
                row_scale_2hop,
                deg_scale,
                weights_2hop,
                ..
            } => {
                attr.fill(0.0);
                let exag_gamma = exag * attr_gamma;
                let has_deg = !deg_scale.is_empty();
                let mut accum = |us: &[u32], vs: &[u32], rs: &[f64], w2h: &[f32]| {
                    for (idx, (&u, &v)) in us.iter().zip(vs.iter()).enumerate() {
                        let ui = u as usize;
                        let vi = v as usize;
                        let u_base = ui * dims;
                        let v_base = vi * dims;
                        let mut dist_sq = 0.0_f64;
                        for d in 0..dims {
                            let dx = coords[u_base + d].to_f64() - coords[v_base + d].to_f64();
                            state.log_buf[d] = dx;
                            dist_sq += dx * dx;
                        }
                        let s = if has_deg {
                            deg_scale[ui] * deg_scale[vi]
                        } else {
                            1.0
                        };
                        let w = if w2h.is_empty() { 1.0 } else { w2h[idx] as f64 };
                        let p = w * s * (rs[ui] + rs[vi]);
                        let mult = (p * exag_gamma) / (1.0 + dist_sq);
                        for d in 0..dims {
                            let f = mult * state.log_buf[d];
                            attr[u_base + d] += f;
                            attr[v_base + d] -= f;
                        }
                    }
                };
                accum(u1, v1, row_scale, &[]);
                if w2 > 0.0 && !u2.is_empty() {
                    accum(u2, v2, row_scale_2hop, weights_2hop);
                }
                for &(e_idx, mult) in params.bridge_boosts {
                    let e = e_idx as usize;
                    let ui = u1[e] as usize;
                    let vi = v1[e] as usize;
                    let u_base = ui * dims;
                    let v_base = vi * dims;
                    let mut dist_sq = 0.0_f64;
                    for d in 0..dims {
                        let dx = coords[u_base + d].to_f64() - coords[v_base + d].to_f64();
                        state.log_buf[d] = dx;
                        dist_sq += dx * dx;
                    }
                    let s = if has_deg {
                        deg_scale[ui] * deg_scale[vi]
                    } else {
                        1.0
                    };
                    let p = (mult - 1.0) * s * (row_scale[ui] + row_scale[vi]);
                    let delta = (p * exag_gamma) / (1.0 + dist_sq);
                    for d in 0..dims {
                        let f = delta * state.log_buf[d];
                        attr[u_base + d] += f;
                        attr[v_base + d] -= f;
                    }
                }
            }
        }
        Ok(())
    }

    fn compute_metric_anchor(
        &self,
        state: &mut Self::State,
        layout: &LayoutNd<S>,
        params: &TsNetMetricAnchorParams<'_>,
        mut met_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        let dims = layout.dims();
        if params.num_nodes != n {
            return Err(CoreError::dimension_mismatch(
                n,
                params.num_nodes,
                "BasicTsNetKernels(nd)::compute_metric_anchor",
            ));
        }
        met_out.validate_shape(n, dims, "BasicTsNetKernels(nd)::compute_metric_anchor")?;
        let ForceBufferMut::Interleaved { values: met, .. } = &mut met_out else {
            return Err(CoreError::invalid_input(
                "BasicTsNetKernels(nd) expects Interleaved ForceBufferMut",
            ));
        };
        if state.log_buf.len() != dims {
            state.log_buf.resize(dims, 0.0);
        }
        params.anchor.accumulate_forces_riemannian_with_alpha(
            layout,
            dims,
            met,
            &mut state.log_buf,
            params.zero_mean,
            params.scale_alpha,
        )
    }

    fn apply_update(
        &self,
        state: &mut Self::State,
        layout: &mut LayoutNd<S>,
        mut vel_buf: ForceBufferMut<'_>,
        mut gains_buf: ForceBufferMut<'_>,
        params: &TsNetUpdateParams<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        let dims = layout.dims();
        if dims == 0 {
            return Err(CoreError::invalid_input("LayoutNd dims must be >= 1"));
        }
        vel_buf.validate_shape(n, dims, "BasicTsNetKernels(nd)::apply_update vel")?;
        gains_buf.validate_shape(n, dims, "BasicTsNetKernels(nd)::apply_update gains")?;
        params.validate_buffers(n, dims, "BasicTsNetKernels(nd)::apply_update")?;
        if n == 0 {
            return Ok(());
        }

        let total = n * dims;
        if state.mean.len() != dims {
            state.mean.resize(dims, 0.0);
        }
        if state.next_coords.len() != total {
            state.next_coords.resize(total, 0.0);
        }

        let (
            ForceBufferRef::Interleaved { values: attr, .. },
            ForceBufferRef::Interleaved { values: rep, .. },
            ForceBufferMut::Interleaved { values: vel, .. },
            ForceBufferMut::Interleaved { values: gains, .. },
        ) = (
            &params.attr_forces,
            &params.rep_forces,
            &mut vel_buf,
            &mut gains_buf,
        )
        else {
            return Err(CoreError::invalid_input(
                "BasicTsNetKernels(nd) expects Interleaved ForceBuffer",
            ));
        };
        let ent = match &params.ent_forces {
            ForceBufferRef::Interleaved { values, .. } => *values,
            _ if !params.compute_entropy => &[],
            _ => {
                return Err(CoreError::invalid_input(
                    "BasicTsNetKernels(nd) expects Interleaved ent_forces",
                ));
            }
        };
        let met = match &params.metric_forces {
            Some(ForceBufferRef::Interleaved { values, .. }) => Some(*values),
            None => None,
            Some(_) => {
                return Err(CoreError::invalid_input(
                    "BasicTsNetKernels(nd) expects Interleaved metric_forces",
                ));
            }
        };

        let n_f64 = n as f64;
        let n_sq_f64 = n_f64 * n_f64;
        let lambda_sum =
            (params.lambda_kl + params.lambda_c + params.lambda_r).max(params.min_lambda_sum);
        let momentum = params.momentum;
        let use_jacobi = params.jacobi_precondition;
        let adaptive_gains = params.adaptive_gains;
        let compute_entropy = params.compute_entropy;
        let use_met = params.lambda_metric > 0.0 && met.is_some();

        state.mean.fill(0.0);
        let coords = layout.coords_mut();
        #[allow(clippy::needless_range_loop)]
        for i in 0..n {
            let lr_i = if use_jacobi {
                params.effective_lr * params.inv_jacobi[i]
            } else {
                params.effective_lr
            };
            let i_base = i * dims;
            let mut vel_norm = 0.0_f64;
            for d in 0..dims {
                let idx = i_base + d;
                let x_d = coords[idx].to_f64();
                let grad_kl = 4.0 * (attr[idx] - rep[idx]);
                let grad_c = x_d / n_f64;
                let grad_r = if compute_entropy {
                    -ent[idx] / n_sq_f64
                } else {
                    0.0
                };

                let mut raw_g = (params.lambda_kl * grad_kl
                    + params.lambda_c * grad_c
                    + params.lambda_r * grad_r)
                    / lambda_sum;
                if let Some(m_buf) = met
                    && use_met
                {
                    raw_g += params.lambda_metric * (4.0 * m_buf[idx]);
                }
                let g = if raw_g.is_finite() { raw_g } else { 0.0 };

                let mut v = if adaptive_gains {
                    let next_gain = TsNetCore::jacobs_gain_step(g, vel[idx], gains[idx]);
                    gains[idx] = next_gain;
                    momentum * vel[idx] - lr_i * next_gain * g
                } else {
                    momentum * vel[idx] - lr_i * g
                };
                if !v.is_finite() {
                    v = 0.0;
                }
                vel[idx] = v;
                vel_norm = vel_norm.hypot(v);
            }
            if let Some(cap) = params.max_step_norm
                && vel_norm > cap
            {
                let scale = cap / vel_norm;
                for d in 0..dims {
                    vel[i_base + d] *= scale;
                }
            }
            for d in 0..dims {
                let idx = i_base + d;
                let x_d = coords[idx].to_f64();
                let cand = x_d + vel[idx];
                let new_val = if cand.is_finite() { cand } else { x_d };
                state.next_coords[idx] = new_val;
                state.mean[d] += new_val;
            }
        }

        for mean in &mut state.mean {
            let m = *mean / n_f64;
            *mean = if m.is_finite() { m } else { 0.0 };
        }
        for i in 0..n {
            let i_base = i * dims;
            for d in 0..dims {
                let idx = i_base + d;
                let centered = S::from_f64(state.next_coords[idx] - state.mean[d]);
                if centered.is_finite() {
                    coords[idx] = centered;
                }
            }
        }
        Ok(())
    }
}

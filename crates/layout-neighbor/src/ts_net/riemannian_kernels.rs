use egraph_core::{CoreError, CoreResult, ForceBufferMut, ForceBufferRef, RiemannianLayout};

use super::repulsion::{
    RiemannianTsNetKernels, TsNetAttractionGraph, TsNetAttractionParams, TsNetKernelInit,
    TsNetMetricAnchorParams, TsNetStepKernels, TsNetUpdateParams,
};
use super::space::TsNetCore;

/// Per-solver scratch state for [`RiemannianTsNetKernels`].
#[doc(hidden)]
#[derive(Debug, Clone, Default)]
pub struct RiemannianTsNetKernelState {
    log_buf: Vec<f64>,
    delta_buf: Vec<f64>,
    vel_buf: Vec<f64>,
}

impl<L: RiemannianLayout + ?Sized> TsNetStepKernels<L> for RiemannianTsNetKernels {
    type State = RiemannianTsNetKernelState;

    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }

    fn init_state(
        &self,
        _num_nodes: usize,
        params: &TsNetKernelInit<'_>,
    ) -> CoreResult<Self::State> {
        let dims = params.dims;
        Ok(RiemannianTsNetKernelState {
            log_buf: vec![0.0; dims],
            delta_buf: vec![0.0; dims],
            vel_buf: vec![0.0; dims],
        })
    }

    fn compute_attraction(
        &self,
        state: &mut Self::State,
        layout: &L,
        params: &TsNetAttractionParams<'_>,
        mut attr_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        let dims = layout.tangent_dim();
        if dims == 0 && n > 0 {
            return Err(CoreError::invalid_input("tangent_dim must be >= 1"));
        }
        attr_out.validate_shape(n, dims, "RiemannianTsNetKernels::compute_attraction")?;
        params.validate_graph(n, "RiemannianTsNetKernels::compute_attraction")?;
        if state.log_buf.len() != dims {
            state.log_buf.resize(dims, 0.0);
        }

        let ForceBufferMut::Interleaved { values: attr, .. } = &mut attr_out else {
            return Err(CoreError::invalid_input(
                "RiemannianTsNetKernels expects Interleaved ForceBufferMut",
            ));
        };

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
                        layout.log_map_into(i, j, &mut state.log_buf)?;
                        let mut dist_sq = 0.0_f64;
                        for &v in &state.log_buf {
                            dist_sq += v * v;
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
                            attr[i_base + d] += mult * (-state.log_buf[d]);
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

                            layout.log_map_into(ui, vi, &mut state.log_buf)?;
                            let mut d2_u = 0.0_f64;
                            for &val in &state.log_buf {
                                d2_u += val * val;
                            }
                            let mult_u = (p * exag_gamma) / (1.0 + d2_u);
                            let u_base = ui * dims;
                            for d in 0..dims {
                                attr[u_base + d] += mult_u * (-state.log_buf[d]);
                            }

                            layout.log_map_into(vi, ui, &mut state.log_buf)?;
                            let mut d2_v = 0.0_f64;
                            for &val in &state.log_buf {
                                d2_v += val * val;
                            }
                            let mult_v = (p * exag_gamma) / (1.0 + d2_v);
                            let v_base = vi * dims;
                            for d in 0..dims {
                                attr[v_base + d] += mult_v * (-state.log_buf[d]);
                            }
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

                    layout.log_map_into(ui, vi, &mut state.log_buf)?;
                    let mut d2_u = 0.0_f64;
                    for &val in &state.log_buf {
                        d2_u += val * val;
                    }
                    let mult_u = (p * exag_gamma) / (1.0 + d2_u);
                    let u_base = ui * dims;
                    for d in 0..dims {
                        attr[u_base + d] += mult_u * (-state.log_buf[d]);
                    }

                    layout.log_map_into(vi, ui, &mut state.log_buf)?;
                    let mut d2_v = 0.0_f64;
                    for &val in &state.log_buf {
                        d2_v += val * val;
                    }
                    let mult_v = (p * exag_gamma) / (1.0 + d2_v);
                    let v_base = vi * dims;
                    for d in 0..dims {
                        attr[v_base + d] += mult_v * (-state.log_buf[d]);
                    }
                }
            }
        }
        Ok(())
    }

    fn compute_metric_anchor(
        &self,
        state: &mut Self::State,
        layout: &L,
        params: &TsNetMetricAnchorParams<'_>,
        mut met_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        let dims = layout.tangent_dim();
        if params.num_nodes != n {
            return Err(CoreError::dimension_mismatch(
                n,
                params.num_nodes,
                "RiemannianTsNetKernels::compute_metric_anchor",
            ));
        }
        met_out.validate_shape(n, dims, "RiemannianTsNetKernels::compute_metric_anchor")?;
        let ForceBufferMut::Interleaved { values: met, .. } = &mut met_out else {
            return Err(CoreError::invalid_input(
                "RiemannianTsNetKernels expects Interleaved ForceBufferMut",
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
        layout: &mut L,
        mut vel_buf: ForceBufferMut<'_>,
        mut gains_buf: ForceBufferMut<'_>,
        params: &TsNetUpdateParams<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        let dims = layout.tangent_dim();
        if dims == 0 && n > 0 {
            return Err(CoreError::invalid_input("tangent_dim must be >= 1"));
        }
        vel_buf.validate_shape(n, dims, "RiemannianTsNetKernels::apply_update vel")?;
        gains_buf.validate_shape(n, dims, "RiemannianTsNetKernels::apply_update gains")?;
        params.validate_buffers(n, dims, "RiemannianTsNetKernels::apply_update")?;
        if n == 0 || dims == 0 {
            return Ok(());
        }

        if state.delta_buf.len() != dims {
            state.delta_buf.resize(dims, 0.0);
            state.vel_buf.resize(dims, 0.0);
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
                "RiemannianTsNetKernels expects Interleaved ForceBuffer",
            ));
        };
        let ent = match &params.ent_forces {
            ForceBufferRef::Interleaved { values, .. } => *values,
            _ if !params.compute_entropy => &[],
            _ => {
                return Err(CoreError::invalid_input(
                    "RiemannianTsNetKernels expects Interleaved ent_forces",
                ));
            }
        };
        let met = match &params.metric_forces {
            Some(ForceBufferRef::Interleaved { values, .. }) => Some(*values),
            None => None,
            Some(_) => {
                return Err(CoreError::invalid_input(
                    "RiemannianTsNetKernels expects Interleaved metric_forces",
                ));
            }
        };

        let n_sq_f64 = (n as f64) * (n as f64);
        let lambda_sum =
            (params.lambda_kl + params.lambda_c + params.lambda_r).max(params.min_lambda_sum);
        let momentum = params.momentum;
        let use_jacobi = params.jacobi_precondition;
        let adaptive_gains = params.adaptive_gains;
        let compute_entropy = params.compute_entropy;
        let use_met = params.lambda_metric > 0.0 && met.is_some();

        #[allow(clippy::needless_range_loop)]
        for i in 0..n {
            let i_base = i * dims;
            let lr_i = if use_jacobi {
                params.effective_lr * params.inv_jacobi[i]
            } else {
                params.effective_lr
            };
            let mut norm = 0.0_f64;
            for d in 0..dims {
                let idx = i_base + d;
                let grad_kl = 4.0 * (attr[idx] - rep[idx]);
                let grad_r = if compute_entropy {
                    -ent[idx] / n_sq_f64
                } else {
                    0.0
                };
                let mut raw_g =
                    (params.lambda_kl * grad_kl + params.lambda_r * grad_r) / lambda_sum;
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
                norm = norm.hypot(v);
            }
            if let Some(cap) = params.max_step_norm
                && norm > cap
            {
                let scale = cap / norm;
                for d in 0..dims {
                    vel[i_base + d] *= scale;
                }
            }
            let mut any_nonzero = false;
            for d in 0..dims {
                let v = vel[i_base + d];
                state.delta_buf[d] = v;
                state.vel_buf[d] = v;
                if v != 0.0 {
                    any_nonzero = true;
                }
            }
            if any_nonzero {
                layout.exp_map_and_transport(i, &state.delta_buf, &mut state.vel_buf)?;
                for d in 0..dims {
                    let transported = state.vel_buf[d];
                    vel[i_base + d] = if transported.is_finite() {
                        transported
                    } else {
                        0.0
                    };
                }
            }
        }
        Ok(())
    }
}

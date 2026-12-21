use egraph_core::{CoreError, CoreResult, ForceBufferMut, Layout3d, Scalar};

use super::dim3::read_force_3d;
use super::repulsion::{
    BasicTsNetKernels, TsNetAttractionGraph, TsNetAttractionParams, TsNetKernelInit,
    TsNetMetricAnchorParams, TsNetStepKernels, TsNetUpdateParams,
};
use super::space::TsNetCore;

/// Per-solver scratch state for 3D [`BasicTsNetKernels`].
#[doc(hidden)]
#[derive(Debug, Clone, Default)]
pub struct BasicTsNet3dKernelState {
    next_coords: Vec<f64>,
    met_tmp: Vec<f64>,
}

#[inline]
fn read_mut_3d(buf: &ForceBufferMut<'_>, i: usize) -> (f64, f64, f64) {
    match buf {
        ForceBufferMut::Soa3d { x, y, z } => (x[i], y[i], z[i]),
        ForceBufferMut::Interleaved { values, .. } => {
            (values[3 * i], values[3 * i + 1], values[3 * i + 2])
        }
        _ => unreachable!("validated 3D buffer"),
    }
}

#[inline]
fn write_mut_3d(buf: &mut ForceBufferMut<'_>, i: usize, vx: f64, vy: f64, vz: f64) {
    match buf {
        ForceBufferMut::Soa3d { x, y, z } => {
            x[i] = vx;
            y[i] = vy;
            z[i] = vz;
        }
        ForceBufferMut::Interleaved { values, .. } => {
            values[3 * i] = vx;
            values[3 * i + 1] = vy;
            values[3 * i + 2] = vz;
        }
        _ => unreachable!("validated 3D buffer"),
    }
}

#[inline]
fn add_mut_3d(buf: &mut ForceBufferMut<'_>, i: usize, fx: f64, fy: f64, fz: f64) {
    match buf {
        ForceBufferMut::Soa3d { x, y, z } => {
            x[i] += fx;
            y[i] += fy;
            z[i] += fz;
        }
        ForceBufferMut::Interleaved { values, .. } => {
            values[3 * i] += fx;
            values[3 * i + 1] += fy;
            values[3 * i + 2] += fz;
        }
        _ => unreachable!("validated 3D buffer"),
    }
}

impl<S: Scalar> TsNetStepKernels<Layout3d<S>> for BasicTsNetKernels {
    type State = BasicTsNet3dKernelState;

    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }

    fn init_state(
        &self,
        num_nodes: usize,
        _params: &TsNetKernelInit<'_>,
    ) -> CoreResult<Self::State> {
        Ok(BasicTsNet3dKernelState {
            next_coords: vec![0.0; num_nodes * 3],
            met_tmp: Vec::new(),
        })
    }

    fn compute_attraction(
        &self,
        _state: &mut Self::State,
        layout: &Layout3d<S>,
        params: &TsNetAttractionParams<'_>,
        mut attr_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        attr_out.validate_shape(n, 3, "BasicTsNetKernels(3d)::compute_attraction")?;
        params.validate_graph(n, "BasicTsNetKernels(3d)::compute_attraction")?;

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
        let xs = layout.x();
        let ys = layout.y();
        let zs = layout.z();

        match params.graph() {
            TsNetAttractionGraph::SymmetricWeightedCsr {
                indptr,
                indices,
                p_vals,
            } => {
                for i in 0..n {
                    let xi = xs[i].to_f64();
                    let yi = ys[i].to_f64();
                    let zi = zs[i].to_f64();
                    let start = indptr[i] as usize;
                    let end = indptr[i + 1] as usize;
                    let mut ax = 0.0_f64;
                    let mut ay = 0.0_f64;
                    let mut az = 0.0_f64;
                    for pos in start..end {
                        let j = indices[pos] as usize;
                        if j == i {
                            continue;
                        }
                        let dx = xi - xs[j].to_f64();
                        let dy = yi - ys[j].to_f64();
                        let dz_v = zi - zs[j].to_f64();
                        let dist_sq = dx * dx + dy * dy + dz_v * dz_v;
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
                        az += mult * dz_v;
                    }
                    write_mut_3d(&mut attr_out, i, ax, ay, az);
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
                let mut accum = |us: &[u32], vs: &[u32], rs: &[f64], w2h: &[f32]| {
                    for (idx, (&u, &v)) in us.iter().zip(vs.iter()).enumerate() {
                        let ui = u as usize;
                        let vi = v as usize;
                        let dx = xs[ui].to_f64() - xs[vi].to_f64();
                        let dy = ys[ui].to_f64() - ys[vi].to_f64();
                        let dz_v = zs[ui].to_f64() - zs[vi].to_f64();
                        let s = if has_deg {
                            deg_scale[ui] * deg_scale[vi]
                        } else {
                            1.0
                        };
                        let w = if w2h.is_empty() { 1.0 } else { w2h[idx] as f64 };
                        let p = w * s * (rs[ui] + rs[vi]);
                        let mult = (p * exag_gamma) / (1.0 + dx * dx + dy * dy + dz_v * dz_v);
                        let fx = mult * dx;
                        let fy = mult * dy;
                        let fz = mult * dz_v;
                        add_mut_3d(&mut attr_out, ui, fx, fy, fz);
                        add_mut_3d(&mut attr_out, vi, -fx, -fy, -fz);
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
                    let dx = xs[ui].to_f64() - xs[vi].to_f64();
                    let dy = ys[ui].to_f64() - ys[vi].to_f64();
                    let dz_v = zs[ui].to_f64() - zs[vi].to_f64();
                    let s = if has_deg {
                        deg_scale[ui] * deg_scale[vi]
                    } else {
                        1.0
                    };
                    let p = (mult - 1.0) * s * (row_scale[ui] + row_scale[vi]);
                    let d = (p * exag_gamma) / (1.0 + dx * dx + dy * dy + dz_v * dz_v);
                    let fx = d * dx;
                    let fy = d * dy;
                    let fz = d * dz_v;
                    add_mut_3d(&mut attr_out, ui, fx, fy, fz);
                    add_mut_3d(&mut attr_out, vi, -fx, -fy, -fz);
                }
            }
        }
        Ok(())
    }

    fn compute_metric_anchor(
        &self,
        state: &mut Self::State,
        layout: &Layout3d<S>,
        params: &TsNetMetricAnchorParams<'_>,
        met_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        if params.num_nodes != n {
            return Err(CoreError::dimension_mismatch(
                n,
                params.num_nodes,
                "BasicTsNetKernels(3d)::compute_metric_anchor",
            ));
        }
        met_out.validate_shape(n, 3, "BasicTsNetKernels(3d)::compute_metric_anchor")?;
        match met_out {
            ForceBufferMut::Interleaved { values, .. } => {
                params.anchor.accumulate_forces_3d_with_alpha(
                    layout.x(),
                    layout.y(),
                    layout.z(),
                    values,
                    params.scale_alpha,
                );
                Ok(())
            }
            ForceBufferMut::Soa3d { x, y, z } => {
                state.met_tmp.resize(n * 3, 0.0);
                params.anchor.accumulate_forces_3d_with_alpha(
                    layout.x(),
                    layout.y(),
                    layout.z(),
                    &mut state.met_tmp,
                    params.scale_alpha,
                );
                for i in 0..n {
                    x[i] = state.met_tmp[3 * i];
                    y[i] = state.met_tmp[3 * i + 1];
                    z[i] = state.met_tmp[3 * i + 2];
                }
                Ok(())
            }
            _ => Err(CoreError::dimension_mismatch(
                3,
                2,
                "BasicTsNetKernels(3d)::compute_metric_anchor",
            )),
        }
    }

    fn apply_update(
        &self,
        state: &mut Self::State,
        layout: &mut Layout3d<S>,
        mut vel: ForceBufferMut<'_>,
        mut gains: ForceBufferMut<'_>,
        params: &TsNetUpdateParams<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        vel.validate_shape(n, 3, "BasicTsNetKernels(3d)::apply_update vel")?;
        gains.validate_shape(n, 3, "BasicTsNetKernels(3d)::apply_update gains")?;
        params.validate_buffers(n, 3, "BasicTsNetKernels(3d)::apply_update")?;
        if n == 0 {
            return Ok(());
        }

        state.next_coords.resize(n * 3, 0.0);
        let n_f64 = n as f64;
        let n_sq_f64 = n_f64 * n_f64;
        let lambda_sum =
            (params.lambda_kl + params.lambda_c + params.lambda_r).max(params.min_lambda_sum);
        let momentum = params.momentum;
        let use_jacobi = params.jacobi_precondition;
        let adaptive_gains = params.adaptive_gains;
        let compute_entropy = params.compute_entropy;
        let use_met = params.lambda_metric > 0.0 && params.metric_forces.is_some();

        let mut mean_x = 0.0_f64;
        let mut mean_y = 0.0_f64;
        let mut mean_z = 0.0_f64;
        {
            let xs = layout.x();
            let ys = layout.y();
            let zs = layout.z();
            for i in 0..n {
                let xi = xs[i].to_f64();
                let yi = ys[i].to_f64();
                let zi = zs[i].to_f64();
                let (ax, ay, az) = read_force_3d(&params.attr_forces, i);
                let (rx, ry, rz) = read_force_3d(&params.rep_forces, i);
                let (grad_r_x, grad_r_y, grad_r_z) = if compute_entropy {
                    let (ex, ey, ez) = read_force_3d(&params.ent_forces, i);
                    (-ex / n_sq_f64, -ey / n_sq_f64, -ez / n_sq_f64)
                } else {
                    (0.0, 0.0, 0.0)
                };

                let mut raw_gx = (params.lambda_kl * (4.0 * (ax - rx))
                    + params.lambda_c * (xi / n_f64)
                    + params.lambda_r * grad_r_x)
                    / lambda_sum;
                let mut raw_gy = (params.lambda_kl * (4.0 * (ay - ry))
                    + params.lambda_c * (yi / n_f64)
                    + params.lambda_r * grad_r_y)
                    / lambda_sum;
                let mut raw_gz = (params.lambda_kl * (4.0 * (az - rz))
                    + params.lambda_c * (zi / n_f64)
                    + params.lambda_r * grad_r_z)
                    / lambda_sum;
                if use_met {
                    let (mx, my, mz) =
                        read_force_3d(params.metric_forces.as_ref().expect("checked"), i);
                    raw_gx += params.lambda_metric * (4.0 * mx);
                    raw_gy += params.lambda_metric * (4.0 * my);
                    raw_gz += params.lambda_metric * (4.0 * mz);
                }
                let gx = if raw_gx.is_finite() { raw_gx } else { 0.0 };
                let gy = if raw_gy.is_finite() { raw_gy } else { 0.0 };
                let gz = if raw_gz.is_finite() { raw_gz } else { 0.0 };

                let lr_i = if use_jacobi {
                    params.effective_lr * params.inv_jacobi[i]
                } else {
                    params.effective_lr
                };
                let (pvx, pvy, pvz) = read_mut_3d(&vel, i);
                let (mut vx, mut vy, mut vz) = if adaptive_gains {
                    let (pgx, pgy, pgz) = read_mut_3d(&gains, i);
                    let g_x = TsNetCore::jacobs_gain_step(gx, pvx, pgx);
                    let g_y = TsNetCore::jacobs_gain_step(gy, pvy, pgy);
                    let g_z = TsNetCore::jacobs_gain_step(gz, pvz, pgz);
                    write_mut_3d(&mut gains, i, g_x, g_y, g_z);
                    (
                        momentum * pvx - lr_i * g_x * gx,
                        momentum * pvy - lr_i * g_y * gy,
                        momentum * pvz - lr_i * g_z * gz,
                    )
                } else {
                    (
                        momentum * pvx - lr_i * gx,
                        momentum * pvy - lr_i * gy,
                        momentum * pvz - lr_i * gz,
                    )
                };
                if !vx.is_finite() {
                    vx = 0.0;
                }
                if !vy.is_finite() {
                    vy = 0.0;
                }
                if !vz.is_finite() {
                    vz = 0.0;
                }
                if let Some(cap) = params.max_step_norm {
                    let norm = vx.hypot(vy).hypot(vz);
                    if norm > cap {
                        let scale = cap / norm;
                        vx *= scale;
                        vy *= scale;
                        vz *= scale;
                    }
                }
                write_mut_3d(&mut vel, i, vx, vy, vz);

                let cand_x = xi + vx;
                let cand_y = yi + vy;
                let cand_z = zi + vz;
                let new_x = if cand_x.is_finite() { cand_x } else { xi };
                let new_y = if cand_y.is_finite() { cand_y } else { yi };
                let new_z = if cand_z.is_finite() { cand_z } else { zi };

                state.next_coords[3 * i] = new_x;
                state.next_coords[3 * i + 1] = new_y;
                state.next_coords[3 * i + 2] = new_z;
                mean_x += new_x;
                mean_y += new_y;
                mean_z += new_z;
            }
        }

        mean_x /= n_f64;
        mean_y /= n_f64;
        mean_z /= n_f64;
        let shift_x = if mean_x.is_finite() { mean_x } else { 0.0 };
        let shift_y = if mean_y.is_finite() { mean_y } else { 0.0 };
        let shift_z = if mean_z.is_finite() { mean_z } else { 0.0 };

        let (xs_mut, ys_mut, zs_mut) = layout.xyz_mut();
        for i in 0..n {
            let cx = S::from_f64(state.next_coords[3 * i] - shift_x);
            let cy = S::from_f64(state.next_coords[3 * i + 1] - shift_y);
            let cz = S::from_f64(state.next_coords[3 * i + 2] - shift_z);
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
        Ok(())
    }
}

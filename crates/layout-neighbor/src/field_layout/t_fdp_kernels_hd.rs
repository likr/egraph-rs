use egraph_core::{
    CoreError, CoreResult, ForceBufferMut, ForceBufferRef, Layout3d, LayoutNd, Scalar,
};

use super::repulsion::{BasicTFdpKernels, TFdpAttractionParams, TFdpStepKernels, TFdpUpdateParams};
use super::t_fdp_kernels::validate_csr;

#[inline]
fn read_3d(buf: ForceBufferRef<'_>, i: usize) -> (f64, f64, f64) {
    match buf {
        ForceBufferRef::Soa3d { x, y, z } => (x[i], y[i], z[i]),
        ForceBufferRef::Interleaved { values, .. } => {
            (values[3 * i], values[3 * i + 1], values[3 * i + 2])
        }
        _ => unreachable!("validated 3D ForceBufferRef"),
    }
}

/// Scratch state owned by [`BasicTFdpKernels`] for 3D layouts.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct BasicTFdp3dKernelState {
    next_x: Vec<f64>,
    next_y: Vec<f64>,
    next_z: Vec<f64>,
}

/// Scratch state owned by [`BasicTFdpKernels`] for N-D layouts.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct BasicTFdpNdKernelState {
    next: Vec<f64>,
    mean: Vec<f64>,
}

impl<S: Scalar> TFdpStepKernels<Layout3d<S>> for BasicTFdpKernels {
    type State = BasicTFdp3dKernelState;

    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }

    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State> {
        Ok(BasicTFdp3dKernelState {
            next_x: vec![0.0; num_nodes],
            next_y: vec![0.0; num_nodes],
            next_z: vec![0.0; num_nodes],
        })
    }

    fn compute_attraction(
        &self,
        _state: &mut Self::State,
        layout: &Layout3d<S>,
        params: &TFdpAttractionParams<'_>,
        attr_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        attr_out.validate_shape(n, 3, "BasicTFdpKernels::compute_attraction(3d)")?;
        validate_csr(n, params, "BasicTFdpKernels::compute_attraction(3d)")?;
        if n == 0 {
            return Ok(());
        }
        let xs = layout.x();
        let ys = layout.y();
        let zs = layout.z();
        match attr_out {
            ForceBufferMut::Soa3d {
                x: ax,
                y: ay,
                z: az,
            } => {
                for i in 0..n {
                    let xi = xs[i].to_f64();
                    let yi = ys[i].to_f64();
                    let zi = zs[i].to_f64();
                    let start = params.indptr[i] as usize;
                    let end = params.indptr[i + 1] as usize;
                    let (mut fx, mut fy, mut fz) = (0.0_f64, 0.0_f64, 0.0_f64);
                    for pos in start..end {
                        let j = params.indices[pos] as usize;
                        if j == i {
                            continue;
                        }
                        let dx = xi - xs[j].to_f64();
                        let dy = yi - ys[j].to_f64();
                        let dz = zi - zs[j].to_f64();
                        let d2 = dx * dx + dy * dy + dz * dz;
                        let mult =
                            (params.edge_weights[pos] as f64) / (1.0 + d2 * params.inv_alpha_sq);
                        fx -= mult * dx;
                        fy -= mult * dy;
                        fz -= mult * dz;
                    }
                    ax[i] = fx;
                    ay[i] = fy;
                    az[i] = fz;
                }
            }
            ForceBufferMut::Interleaved { values, .. } => {
                for i in 0..n {
                    let xi = xs[i].to_f64();
                    let yi = ys[i].to_f64();
                    let zi = zs[i].to_f64();
                    let start = params.indptr[i] as usize;
                    let end = params.indptr[i + 1] as usize;
                    let (mut fx, mut fy, mut fz) = (0.0_f64, 0.0_f64, 0.0_f64);
                    for pos in start..end {
                        let j = params.indices[pos] as usize;
                        if j == i {
                            continue;
                        }
                        let dx = xi - xs[j].to_f64();
                        let dy = yi - ys[j].to_f64();
                        let dz = zi - zs[j].to_f64();
                        let d2 = dx * dx + dy * dy + dz * dz;
                        let mult =
                            (params.edge_weights[pos] as f64) / (1.0 + d2 * params.inv_alpha_sq);
                        fx -= mult * dx;
                        fy -= mult * dy;
                        fz -= mult * dz;
                    }
                    values[3 * i] = fx;
                    values[3 * i + 1] = fy;
                    values[3 * i + 2] = fz;
                }
            }
            _ => {
                return Err(CoreError::invalid_input(
                    "BasicTFdpKernels 3D requires Soa3d or Interleaved ForceBufferMut",
                ));
            }
        }
        Ok(())
    }

    fn apply_update(
        &self,
        state: &mut Self::State,
        layout: &mut Layout3d<S>,
        mut vel: ForceBufferMut<'_>,
        params: &TFdpUpdateParams<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        vel.validate_shape(n, 3, "BasicTFdpKernels::apply_update(3d)::vel")?;
        params.attr_forces.validate_shape(
            n,
            3,
            "BasicTFdpKernels::apply_update(3d)::attr_forces",
        )?;
        params
            .rep_forces
            .validate_shape(n, 3, "BasicTFdpKernels::apply_update(3d)::rep_forces")?;
        if n == 0 {
            return Ok(());
        }
        if state.next_x.len() != n {
            state.next_x.resize(n, 0.0);
            state.next_y.resize(n, 0.0);
            state.next_z.resize(n, 0.0);
        }

        let (mut mean_x, mut mean_y, mut mean_z) = (0.0_f64, 0.0_f64, 0.0_f64);
        {
            let xs = layout.x();
            let ys = layout.y();
            let zs = layout.z();
            for i in 0..n {
                let (xi, yi, zi) = (xs[i].to_f64(), ys[i].to_f64(), zs[i].to_f64());
                let (ax, ay, az) = read_3d(params.attr_forces, i);
                let (rx, ry, rz) = read_3d(params.rep_forces, i);
                let raw_fx = ax + params.rho * rx;
                let raw_fy = ay + params.rho * ry;
                let raw_fz = az + params.rho * rz;
                let fx = if raw_fx.is_finite() { raw_fx } else { 0.0 };
                let fy = if raw_fy.is_finite() { raw_fy } else { 0.0 };
                let fz = if raw_fz.is_finite() { raw_fz } else { 0.0 };
                let (vx_old, vy_old, vz_old) = read_3d(vel.as_ref(), i);
                let mut vx = params.momentum * vx_old + params.step_lr * fx;
                let mut vy = params.momentum * vy_old + params.step_lr * fy;
                let mut vz = params.momentum * vz_old + params.step_lr * fz;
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
                if v_norm > params.max_step && v_norm > 0.0 {
                    let scale = params.max_step / v_norm;
                    vx *= scale;
                    vy *= scale;
                    vz *= scale;
                }
                match vel.reborrow() {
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
                    _ => unreachable!(),
                }
                let nx = if (xi + vx).is_finite() { xi + vx } else { xi };
                let ny = if (yi + vy).is_finite() { yi + vy } else { yi };
                let nz = if (zi + vz).is_finite() { zi + vz } else { zi };
                state.next_x[i] = nx;
                state.next_y[i] = ny;
                state.next_z[i] = nz;
                mean_x += nx;
                mean_y += ny;
                mean_z += nz;
            }
        }
        let inv_n = 1.0 / (n as f64);
        let shift_x = if (mean_x * inv_n).is_finite() {
            mean_x * inv_n
        } else {
            0.0
        };
        let shift_y = if (mean_y * inv_n).is_finite() {
            mean_y * inv_n
        } else {
            0.0
        };
        let shift_z = if (mean_z * inv_n).is_finite() {
            mean_z * inv_n
        } else {
            0.0
        };
        let (xs_mut, ys_mut, zs_mut) = layout.xyz_mut();
        for i in 0..n {
            let cx = S::from_f64(state.next_x[i] - shift_x);
            let cy = S::from_f64(state.next_y[i] - shift_y);
            let cz = S::from_f64(state.next_z[i] - shift_z);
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

impl<S: Scalar> TFdpStepKernels<LayoutNd<S>> for BasicTFdpKernels {
    type State = BasicTFdpNdKernelState;

    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }

    fn init_state(&self, _num_nodes: usize) -> CoreResult<Self::State> {
        Ok(BasicTFdpNdKernelState {
            next: Vec::new(),
            mean: Vec::new(),
        })
    }

    fn compute_attraction(
        &self,
        _state: &mut Self::State,
        layout: &LayoutNd<S>,
        params: &TFdpAttractionParams<'_>,
        attr_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        let dims = layout.dims();
        attr_out.validate_shape(n, dims, "BasicTFdpKernels::compute_attraction(nd)")?;
        validate_csr(n, params, "BasicTFdpKernels::compute_attraction(nd)")?;
        let ForceBufferMut::Interleaved { values, .. } = attr_out else {
            return Err(CoreError::invalid_input(
                "BasicTFdpKernels N-D requires Interleaved ForceBufferMut",
            ));
        };
        let coords = layout.coords();
        for i in 0..n {
            let i_base = i * dims;
            values[i_base..i_base + dims].fill(0.0);
            let start = params.indptr[i] as usize;
            let end = params.indptr[i + 1] as usize;
            for pos in start..end {
                let j = params.indices[pos] as usize;
                if j == i {
                    continue;
                }
                let j_base = j * dims;
                let mut d2 = 0.0_f64;
                for d in 0..dims {
                    let diff = coords[i_base + d].to_f64() - coords[j_base + d].to_f64();
                    d2 += diff * diff;
                }
                let mult = (params.edge_weights[pos] as f64) / (1.0 + d2 * params.inv_alpha_sq);
                for d in 0..dims {
                    let diff = coords[i_base + d].to_f64() - coords[j_base + d].to_f64();
                    values[i_base + d] -= mult * diff;
                }
            }
        }
        Ok(())
    }

    fn apply_update(
        &self,
        state: &mut Self::State,
        layout: &mut LayoutNd<S>,
        vel: ForceBufferMut<'_>,
        params: &TFdpUpdateParams<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        let dims = layout.dims();
        vel.validate_shape(n, dims, "BasicTFdpKernels::apply_update(nd)::vel")?;
        params.attr_forces.validate_shape(
            n,
            dims,
            "BasicTFdpKernels::apply_update(nd)::attr_forces",
        )?;
        params.rep_forces.validate_shape(
            n,
            dims,
            "BasicTFdpKernels::apply_update(nd)::rep_forces",
        )?;
        if n == 0 {
            return Ok(());
        }
        let (
            ForceBufferMut::Interleaved {
                values: vel_buf, ..
            },
            ForceBufferRef::Interleaved {
                values: attr_buf, ..
            },
            ForceBufferRef::Interleaved {
                values: rep_buf, ..
            },
        ) = (vel, params.attr_forces, params.rep_forces)
        else {
            return Err(CoreError::invalid_input(
                "BasicTFdpKernels N-D requires Interleaved ForceBuffer",
            ));
        };
        let total = n * dims;
        if state.next.len() != total {
            state.next.resize(total, 0.0);
        }
        if state.mean.len() != dims {
            state.mean.resize(dims, 0.0);
        }
        state.mean.fill(0.0);
        let coords = layout.coords_mut();
        for i in 0..n {
            let i_base = i * dims;
            let mut v_sq = 0.0_f64;
            for d in 0..dims {
                let idx = i_base + d;
                let raw_f = attr_buf[idx] + params.rho * rep_buf[idx];
                let f = if raw_f.is_finite() { raw_f } else { 0.0 };
                let mut v = params.momentum * vel_buf[idx] + params.step_lr * f;
                if !v.is_finite() {
                    v = 0.0;
                }
                vel_buf[idx] = v;
                v_sq += v * v;
            }
            let v_norm = v_sq.sqrt();
            if v_norm > params.max_step && v_norm > 0.0 {
                let scale = params.max_step / v_norm;
                for d in 0..dims {
                    vel_buf[i_base + d] *= scale;
                }
            }
            for d in 0..dims {
                let idx = i_base + d;
                let xi = coords[idx].to_f64();
                let cand = xi + vel_buf[idx];
                let nx = if cand.is_finite() { cand } else { xi };
                state.next[idx] = nx;
                state.mean[d] += nx;
            }
        }
        let inv_n = 1.0 / (n as f64);
        for mean in &mut state.mean {
            let m = *mean * inv_n;
            *mean = if m.is_finite() { m } else { 0.0 };
        }
        for i in 0..n {
            let i_base = i * dims;
            for d in 0..dims {
                let idx = i_base + d;
                let centered = S::from_f64(state.next[idx] - state.mean[d]);
                if centered.is_finite() {
                    coords[idx] = centered;
                }
            }
        }
        Ok(())
    }
}

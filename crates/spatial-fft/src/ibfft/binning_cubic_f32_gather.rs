use egraph_core::Scalar;

use crate::Complex32;

use super::IbFft2d;
use super::binning_cubic_f32::cubic_weights_f32;
use super::binning_cubic_f32_helpers::self_z_cubic_f32;
use super::grid_spec::IbFftGridSpec;

impl<S: Scalar> IbFft2d<S> {
    pub(crate) fn gather_c1_cubic_f32(
        &self,
        spec: &IbFftGridSpec,
        grid: &[Complex32],
        k1_nonneg: &[[f64; 4]; 4],
        k2_nonneg: &[[f64; 4]; 4],
        phi_1_k2: &mut [f32],
    ) -> (f64, f64) {
        let pad_nx = spec.pad_nx;
        let k1_f32: [[f32; 4]; 4] =
            std::array::from_fn(|r| std::array::from_fn(|c| k1_nonneg[r][c] as f32));
        let k2_f32: [[f32; 4]; 4] =
            std::array::from_fn(|r| std::array::from_fn(|c| k2_nonneg[r][c] as f32));
        let mut total_z = 0.0_f64;
        let mut total_z2 = 0.0_f64;
        for cell in &self.active_cells {
            let u_start = cell.u0 - 1;
            let v_start = cell.v0 - 1;
            let slice = &self.binned_cubic_f32[cell.start..cell.end];
            let dst = &mut phi_1_k2[cell.start..cell.end];
            let mut tile_re = [[0.0_f32; 4]; 4];
            let mut tile_im = [[0.0_f32; 4]; 4];
            for k in 0..4 {
                let row_off = (v_start + k) * pad_nx + u_start;
                for l in 0..4 {
                    let val = grid[row_off + l];
                    tile_re[k][l] = val.re;
                    tile_im[k][l] = val.im;
                }
            }
            for (p, out) in slice.iter().zip(dst.iter_mut()) {
                let wu = cubic_weights_f32(p.tu);
                let wv = cubic_weights_f32(p.tv);
                let (mut az, mut ak2) = (0.0_f32, 0.0_f32);
                for k in 0..4 {
                    let (mut rz, mut rk2) = (0.0_f32, 0.0_f32);
                    for l in 0..4 {
                        rz += wu[l] * tile_re[k][l];
                        rk2 += wu[l] * tile_im[k][l];
                    }
                    az += wv[k] * rz;
                    ak2 += wv[k] * rk2;
                }
                let sz = self_z_cubic_f32(&wu, &wv, &k1_f32);
                let sz2 = self_z_cubic_f32(&wu, &wv, &k2_f32);
                total_z += (f64::from(az) - sz).max(0.0);
                total_z2 += (f64::from(ak2) - sz2).max(0.0);
                *out = ak2;
            }
        }
        (total_z, total_z2)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn assemble_kl_cubic_f32(
        &self,
        spec: &IbFftGridSpec,
        grid: &[Complex32],
        phi_1_k2: &[f32],
        inv_denom: f64,
        max_norm: f64,
        out_x: &mut [S],
        out_y: &mut [S],
    ) {
        let pad_nx = spec.pad_nx;
        let inv_d = inv_denom as f32;
        let max_n = max_norm as f32;
        let max_n_sq = (max_norm * max_norm) as f32;
        for cell in &self.active_cells {
            let u_start = cell.u0 - 1;
            let v_start = cell.v0 - 1;
            let slice = &self.binned_cubic_f32[cell.start..cell.end];
            let phi_slice = &phi_1_k2[cell.start..cell.end];
            let mut tile_re = [[0.0_f32; 4]; 4];
            let mut tile_im = [[0.0_f32; 4]; 4];
            for k in 0..4 {
                let row_off = (v_start + k) * pad_nx + u_start;
                for l in 0..4 {
                    let val = grid[row_off + l];
                    tile_re[k][l] = val.re;
                    tile_im[k][l] = val.im;
                }
            }
            for (p, &k2) in slice.iter().zip(phi_slice.iter()) {
                let wu = cubic_weights_f32(p.tu);
                let wv = cubic_weights_f32(p.tv);
                let (mut ax, mut ay) = (0.0_f32, 0.0_f32);
                for k in 0..4 {
                    let (mut rx, mut ry) = (0.0_f32, 0.0_f32);
                    for l in 0..4 {
                        rx += wu[l] * tile_re[k][l];
                        ry += wu[l] * tile_im[k][l];
                    }
                    ax += wv[k] * rx;
                    ay += wv[k] * ry;
                }
                let mut fx = (p.qx * k2 - ax) * inv_d;
                let mut fy = (p.qy * k2 - ay) * inv_d;
                let n2 = fx * fx + fy * fy;
                if !n2.is_finite() || n2 > max_n_sq {
                    let norm = if n2.is_finite() {
                        n2.sqrt()
                    } else {
                        fx.hypot(fy)
                    };
                    if norm > max_n {
                        let s = max_n / norm;
                        fx *= s;
                        fy *= s;
                    }
                }
                let idx = p.orig_idx as usize;
                out_x[idx] = S::from_f64(f64::from(fx));
                out_y[idx] = S::from_f64(f64::from(fy));
            }
        }
    }
}

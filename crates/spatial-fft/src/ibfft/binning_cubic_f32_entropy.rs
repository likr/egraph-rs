use egraph_core::Scalar;

use crate::Complex32;

use super::IbFft2d;
use super::binning_cubic_f32::cubic_weights_f32;
use super::binning_cubic_f32_helpers::read_cubic_real_row;
use super::grid_spec::IbFftGridSpec;

impl<S: Scalar> IbFft2d<S> {
    pub(crate) fn gather_r2c_real_cubic_f32(
        &self,
        spec: &IbFftGridSpec,
        grid_r2c: &[Complex32],
        h1: &mut [f32],
    ) {
        let stride = spec.pad_nx / 2 + 1;
        for cell in &self.active_cells {
            let u_start = cell.u0 - 1;
            let v_start = cell.v0 - 1;
            let slice = &self.binned_cubic_f32[cell.start..cell.end];
            let dst = &mut h1[cell.start..cell.end];
            let tile = [
                read_cubic_real_row(grid_r2c, v_start, u_start, stride),
                read_cubic_real_row(grid_r2c, v_start + 1, u_start, stride),
                read_cubic_real_row(grid_r2c, v_start + 2, u_start, stride),
                read_cubic_real_row(grid_r2c, v_start + 3, u_start, stride),
            ];
            for (p, out) in slice.iter().zip(dst.iter_mut()) {
                let wu = cubic_weights_f32(p.tu);
                let wv = cubic_weights_f32(p.tv);
                let mut acc = 0.0_f32;
                for k in 0..4 {
                    let mut r = 0.0_f32;
                    for l in 0..4 {
                        r += wu[l] * tile[k][l];
                    }
                    acc += wv[k] * r;
                }
                *out = acc;
            }
        }
    }

    pub(crate) fn assemble_entropy_cubic_f32(
        &self,
        spec: &IbFftGridSpec,
        grid: &[Complex32],
        h1: &[f32],
        out_x: &mut [S],
        out_y: &mut [S],
    ) {
        let pad_nx = spec.pad_nx;
        for cell in &self.active_cells {
            let u_start = cell.u0 - 1;
            let v_start = cell.v0 - 1;
            let slice = &self.binned_cubic_f32[cell.start..cell.end];
            let h1_slice = &h1[cell.start..cell.end];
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
            for (p, &hv) in slice.iter().zip(h1_slice.iter()) {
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
                let idx = p.orig_idx as usize;
                out_x[idx] = S::from_f64(f64::from(p.qx * hv - ax));
                out_y[idx] = S::from_f64(f64::from(p.qy * hv - ay));
            }
        }
    }
}

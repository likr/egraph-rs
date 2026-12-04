use egraph_core::Scalar;

use crate::Complex32;

use super::IbFft2d;
use super::binning_gather::{eval_self_z_bilinear, eval_self_z_separable, interp_2x2};
use super::config::{IbFftGridSpec, InterpolationOrder, cell_grid_indices};

impl<S: Scalar> IbFft2d<S> {
    pub(crate) fn gather_g_dual_r2c_real_f32<F>(
        &self,
        spec: &IbFftGridSpec,
        grid_r2c: &[Complex32],
        mut on_particle: F,
    ) where
        F: FnMut(usize, f64),
    {
        let order = spec.effective_order;
        let stride = spec.pad_nx / 2 + 1;
        let read_real = |u: usize, v: usize| -> f64 {
            let slot = grid_r2c[v * stride + (u >> 1)];
            f64::from(if (u & 1) == 0 { slot.re } else { slot.im })
        };
        match order {
            InterpolationOrder::Bilinear => {
                for cell in &self.active_cells {
                    let u0 = cell.u0;
                    let v0 = cell.v0;
                    let t00 = read_real(u0, v0);
                    let t01 = read_real(u0 + 1, v0);
                    let t10 = read_real(u0, v0 + 1);
                    let t11 = read_real(u0 + 1, v0 + 1);
                    for (off, p) in self.binned_bilinear_f32[cell.start..cell.end]
                        .iter()
                        .enumerate()
                    {
                        let acc =
                            interp_2x2(f64::from(p.wu0), f64::from(p.wv0), t00, t01, t10, t11);
                        on_particle(cell.start + off, acc);
                    }
                }
            }
            InterpolationOrder::Cubic => {
                for cell in &self.active_cells {
                    let (u_idx, v_idx, len) = cell_grid_indices(cell.u0, cell.v0, order);
                    let mut tile_re = [[0.0_f64; 4]; 4];
                    for k in 0..len {
                        let v = v_idx[k];
                        for l in 0..len {
                            tile_re[k][l] = read_real(u_idx[l], v);
                        }
                    }
                    for (off, p) in self.binned[cell.start..cell.end].iter().enumerate() {
                        let mut acc = 0.0;
                        for k in 0..len {
                            let mut r = 0.0;
                            for l in 0..len {
                                r += p.wu[l] * tile_re[k][l];
                            }
                            acc += p.wv[k] * r;
                        }
                        on_particle(cell.start + off, acc);
                    }
                }
            }
        }
    }

    pub(crate) fn gather_g_dual_re_im_f32<F>(
        &self,
        spec: &IbFftGridSpec,
        grid: &[Complex32],
        mut on_particle: F,
    ) where
        F: FnMut(usize, u32, f64, f64, f64, f64),
    {
        let order = spec.effective_order;
        let pad_nx = spec.pad_nx;
        match order {
            InterpolationOrder::Bilinear => {
                for cell in &self.active_cells {
                    let r0 = cell.v0 * pad_nx + cell.u0;
                    let r1 = r0 + pad_nx;
                    let (c00, c01, c10, c11) = (grid[r0], grid[r0 + 1], grid[r1], grid[r1 + 1]);
                    for (off, p) in self.binned_bilinear_f32[cell.start..cell.end]
                        .iter()
                        .enumerate()
                    {
                        let wu0 = f64::from(p.wu0);
                        let wv0 = f64::from(p.wv0);
                        let acc_re = interp_2x2(
                            wu0,
                            wv0,
                            f64::from(c00.re),
                            f64::from(c01.re),
                            f64::from(c10.re),
                            f64::from(c11.re),
                        );
                        let acc_im = interp_2x2(
                            wu0,
                            wv0,
                            f64::from(c00.im),
                            f64::from(c01.im),
                            f64::from(c10.im),
                            f64::from(c11.im),
                        );
                        on_particle(
                            cell.start + off,
                            p.orig_idx,
                            f64::from(p.qx),
                            f64::from(p.qy),
                            acc_re,
                            acc_im,
                        );
                    }
                }
            }
            InterpolationOrder::Cubic => {
                for cell in &self.active_cells {
                    let (u_idx, v_idx, len) = cell_grid_indices(cell.u0, cell.v0, order);
                    let mut tile_re = [[0.0_f64; 4]; 4];
                    let mut tile_im = [[0.0_f64; 4]; 4];
                    for k in 0..len {
                        let row_off = v_idx[k] * pad_nx;
                        for l in 0..len {
                            let val = grid[row_off + u_idx[l]];
                            tile_re[k][l] = f64::from(val.re);
                            tile_im[k][l] = f64::from(val.im);
                        }
                    }
                    for (off, p) in self.binned[cell.start..cell.end].iter().enumerate() {
                        let mut acc_re = 0.0;
                        let mut acc_im = 0.0;
                        for k in 0..len {
                            let mut r_re = 0.0;
                            let mut r_im = 0.0;
                            for l in 0..len {
                                r_re += p.wu[l] * tile_re[k][l];
                                r_im += p.wu[l] * tile_im[k][l];
                            }
                            acc_re += p.wv[k] * r_re;
                            acc_im += p.wv[k] * r_im;
                        }
                        on_particle(cell.start + off, p.orig_idx, p.qx, p.qy, acc_re, acc_im);
                    }
                }
            }
        }
    }

    pub(crate) fn gather_g_dual_c1_f32<F>(
        &self,
        spec: &IbFftGridSpec,
        grid: &[Complex32],
        k1_nonneg: &[[f64; 4]; 4],
        mut on_particle: F,
    ) where
        F: FnMut(usize, f64, f64, f64),
    {
        let order = spec.effective_order;
        let pad_nx = spec.pad_nx;
        match order {
            InterpolationOrder::Bilinear => {
                for cell in &self.active_cells {
                    let r0 = cell.v0 * pad_nx + cell.u0;
                    let r1 = r0 + pad_nx;
                    let (c00, c01, c10, c11) = (grid[r0], grid[r0 + 1], grid[r1], grid[r1 + 1]);
                    for (off, p) in self.binned_bilinear_f32[cell.start..cell.end]
                        .iter()
                        .enumerate()
                    {
                        let wu0 = f64::from(p.wu0);
                        let wv0 = f64::from(p.wv0);
                        let acc_z = interp_2x2(
                            wu0,
                            wv0,
                            f64::from(c00.re),
                            f64::from(c01.re),
                            f64::from(c10.re),
                            f64::from(c11.re),
                        );
                        let acc_k2 = interp_2x2(
                            wu0,
                            wv0,
                            f64::from(c00.im),
                            f64::from(c01.im),
                            f64::from(c10.im),
                            f64::from(c11.im),
                        );
                        let self_z = eval_self_z_bilinear(wu0, wv0, k1_nonneg);
                        on_particle(cell.start + off, acc_z, acc_k2, self_z);
                    }
                }
            }
            InterpolationOrder::Cubic => {
                let len = order.stencil_len();
                for cell in &self.active_cells {
                    let (u_idx, v_idx, _) = cell_grid_indices(cell.u0, cell.v0, order);
                    let mut tile_re = [[0.0_f64; 4]; 4];
                    let mut tile_im = [[0.0_f64; 4]; 4];
                    for k in 0..len {
                        let row_off = v_idx[k] * pad_nx;
                        for l in 0..len {
                            let val = grid[row_off + u_idx[l]];
                            tile_re[k][l] = f64::from(val.re);
                            tile_im[k][l] = f64::from(val.im);
                        }
                    }
                    for (off, p) in self.binned[cell.start..cell.end].iter().enumerate() {
                        let mut acc_z = 0.0;
                        let mut acc_k2 = 0.0;
                        for k in 0..len {
                            let mut rz = 0.0;
                            let mut rk2 = 0.0;
                            for l in 0..len {
                                rz += p.wu[l] * tile_re[k][l];
                                rk2 += p.wu[l] * tile_im[k][l];
                            }
                            acc_z += p.wv[k] * rz;
                            acc_k2 += p.wv[k] * rk2;
                        }
                        let self_z = eval_self_z_separable(&p.wu, &p.wv, k1_nonneg, len);
                        on_particle(cell.start + off, acc_z, acc_k2, self_z);
                    }
                }
            }
        }
    }
}

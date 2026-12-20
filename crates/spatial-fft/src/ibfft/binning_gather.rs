use std::any::TypeId;

use egraph_core::Scalar;

use crate::Complex64;

use super::IbFft2d;
use super::config::InterpolationOrder;
use super::grid_spec::{IbFftGridSpec, cell_grid_indices};

#[inline]
pub(super) fn eval_self_z_bilinear(wu0: f64, wv0: f64, k1_nonneg: &[[f64; 4]; 4]) -> f64 {
    let wu1 = 1.0 - wu0;
    let wv1 = 1.0 - wv0;
    let au0 = wu0 * wu0 + wu1 * wu1;
    let au1 = 2.0 * wu0 * wu1;
    let av0 = wv0 * wv0 + wv1 * wv1;
    let av1 = 2.0 * wv0 * wv1;
    au0 * (av0 * k1_nonneg[0][0] + av1 * k1_nonneg[0][1])
        + au1 * (av0 * k1_nonneg[1][0] + av1 * k1_nonneg[1][1])
}

#[inline]
fn stencil_autocorr_1d(w: &[f64; 4], len: usize) -> [f64; 4] {
    let mut a = [0.0_f64; 4];
    let mut s0 = 0.0;
    for &wk in &w[..len] {
        s0 += wk * wk;
    }
    a[0] = s0;
    for d in 1..len {
        let mut s = 0.0;
        for k in 0..(len - d) {
            s += w[k] * w[k + d];
        }
        a[d] = 2.0 * s;
    }
    a
}

/// Evaluates the self-interaction contribution `self_z` in O(len^2) operations using
/// separability of the tensor-product stencil weights and even symmetry of `K_1(dx^2 + dy^2)`.
#[inline]
pub(crate) fn eval_self_z_separable(
    wu: &[f64; 4],
    wv: &[f64; 4],
    k1_nonneg: &[[f64; 4]; 4],
    len: usize,
) -> f64 {
    let au = stencil_autocorr_1d(wu, len);
    let av = stencil_autocorr_1d(wv, len);
    let mut sum = 0.0;
    for du in 0..len {
        let aud = au[du];
        let mut inner = 0.0;
        for dv in 0..len {
            inner += av[dv] * k1_nonneg[du][dv];
        }
        sum += aud * inner;
    }
    sum
}

#[inline]
pub(super) fn interp_2x2(wu0: f64, wv0: f64, t00: f64, t01: f64, t10: f64, t11: f64) -> f64 {
    let wu1 = 1.0 - wu0;
    let wv1 = 1.0 - wv0;
    wv0 * (wu0 * t00 + wu1 * t01) + wv1 * (wu0 * t10 + wu1 * t11)
}

impl<S: Scalar> IbFft2d<S> {
    pub(crate) fn gather_g_dual_re_f64<F>(
        &self,
        spec: &IbFftGridSpec,
        grid: &[Complex64],
        mut on_particle: F,
    ) where
        F: FnMut(usize, u32, f64, f64, f64),
    {
        let order = spec.order;
        let pad_nx = spec.pad_nx;
        let is_f32 = TypeId::of::<S>() == TypeId::of::<f32>();
        match order {
            InterpolationOrder::Bilinear if is_f32 => {
                for cell in &self.active_cells {
                    let r0 = cell.v0 * pad_nx + cell.u0;
                    let r1 = r0 + pad_nx;
                    let t00 = grid[r0].re;
                    let t01 = grid[r0 + 1].re;
                    let t10 = grid[r1].re;
                    let t11 = grid[r1 + 1].re;
                    for (off, p) in self.binned_bilinear_f32[cell.start..cell.end]
                        .iter()
                        .enumerate()
                    {
                        let acc =
                            interp_2x2(f64::from(p.wu0), f64::from(p.wv0), t00, t01, t10, t11);
                        on_particle(
                            cell.start + off,
                            p.orig_idx,
                            f64::from(p.qx),
                            f64::from(p.qy),
                            acc,
                        );
                    }
                }
            }
            InterpolationOrder::Bilinear => {
                for cell in &self.active_cells {
                    let r0 = cell.v0 * pad_nx + cell.u0;
                    let r1 = r0 + pad_nx;
                    let t00 = grid[r0].re;
                    let t01 = grid[r0 + 1].re;
                    let t10 = grid[r1].re;
                    let t11 = grid[r1 + 1].re;
                    for (off, p) in self.binned_bilinear_f64[cell.start..cell.end]
                        .iter()
                        .enumerate()
                    {
                        let acc = interp_2x2(p.wu0, p.wv0, t00, t01, t10, t11);
                        on_particle(cell.start + off, p.orig_idx, p.qx, p.qy, acc);
                    }
                }
            }
            InterpolationOrder::Cubic => {
                for cell in &self.active_cells {
                    let (u_idx, v_idx, len) = cell_grid_indices(cell.u0, cell.v0, order);
                    let mut tile_re = [[0.0_f64; 4]; 4];
                    for k in 0..len {
                        let row_off = v_idx[k] * pad_nx;
                        for l in 0..len {
                            tile_re[k][l] = grid[row_off + u_idx[l]].re;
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
                        on_particle(cell.start + off, p.orig_idx, p.qx, p.qy, acc);
                    }
                }
            }
        }
    }

    pub(crate) fn gather_g_dual_re_im_f64<F>(
        &self,
        spec: &IbFftGridSpec,
        grid: &[Complex64],
        mut on_particle: F,
    ) where
        F: FnMut(usize, u32, f64, f64, f64, f64),
    {
        let order = spec.order;
        let pad_nx = spec.pad_nx;
        let is_f32 = TypeId::of::<S>() == TypeId::of::<f32>();
        match order {
            InterpolationOrder::Bilinear if is_f32 => {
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
                        let acc_re = interp_2x2(wu0, wv0, c00.re, c01.re, c10.re, c11.re);
                        let acc_im = interp_2x2(wu0, wv0, c00.im, c01.im, c10.im, c11.im);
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
            InterpolationOrder::Bilinear => {
                for cell in &self.active_cells {
                    let r0 = cell.v0 * pad_nx + cell.u0;
                    let r1 = r0 + pad_nx;
                    let (c00, c01, c10, c11) = (grid[r0], grid[r0 + 1], grid[r1], grid[r1 + 1]);
                    for (off, p) in self.binned_bilinear_f64[cell.start..cell.end]
                        .iter()
                        .enumerate()
                    {
                        let acc_re = interp_2x2(p.wu0, p.wv0, c00.re, c01.re, c10.re, c11.re);
                        let acc_im = interp_2x2(p.wu0, p.wv0, c00.im, c01.im, c10.im, c11.im);
                        on_particle(cell.start + off, p.orig_idx, p.qx, p.qy, acc_re, acc_im);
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
                            tile_re[k][l] = val.re;
                            tile_im[k][l] = val.im;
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

    pub(crate) fn gather_g_dual_c1_f64<F>(
        &self,
        spec: &IbFftGridSpec,
        grid: &[Complex64],
        k1_nonneg: &[[f64; 4]; 4],
        k2_nonneg: &[[f64; 4]; 4],
        mut on_particle: F,
    ) where
        F: FnMut(usize, f64, f64, f64, f64),
    {
        let order = spec.order;
        let pad_nx = spec.pad_nx;
        let is_f32 = TypeId::of::<S>() == TypeId::of::<f32>();
        match order {
            InterpolationOrder::Bilinear if is_f32 => {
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
                        let acc_z = interp_2x2(wu0, wv0, c00.re, c01.re, c10.re, c11.re);
                        let acc_k2 = interp_2x2(wu0, wv0, c00.im, c01.im, c10.im, c11.im);
                        let self_z = eval_self_z_bilinear(wu0, wv0, k1_nonneg);
                        let self_z2 = eval_self_z_bilinear(wu0, wv0, k2_nonneg);
                        on_particle(cell.start + off, acc_z, acc_k2, self_z, self_z2);
                    }
                }
            }
            InterpolationOrder::Bilinear => {
                for cell in &self.active_cells {
                    let r0 = cell.v0 * pad_nx + cell.u0;
                    let r1 = r0 + pad_nx;
                    let (c00, c01, c10, c11) = (grid[r0], grid[r0 + 1], grid[r1], grid[r1 + 1]);
                    for (off, p) in self.binned_bilinear_f64[cell.start..cell.end]
                        .iter()
                        .enumerate()
                    {
                        let acc_z = interp_2x2(p.wu0, p.wv0, c00.re, c01.re, c10.re, c11.re);
                        let acc_k2 = interp_2x2(p.wu0, p.wv0, c00.im, c01.im, c10.im, c11.im);
                        let self_z = eval_self_z_bilinear(p.wu0, p.wv0, k1_nonneg);
                        let self_z2 = eval_self_z_bilinear(p.wu0, p.wv0, k2_nonneg);
                        on_particle(cell.start + off, acc_z, acc_k2, self_z, self_z2);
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
                            tile_re[k][l] = val.re;
                            tile_im[k][l] = val.im;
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
                        let self_z2 = eval_self_z_separable(&p.wu, &p.wv, k2_nonneg, len);
                        on_particle(cell.start + off, acc_z, acc_k2, self_z, self_z2);
                    }
                }
            }
        }
    }
}

use egraph_core::Scalar;

use crate::Complex32;

use super::IbFft2d;
use super::binning_gather::eval_self_z_separable;
use super::config::InterpolationOrder;
use super::grid_spec::{
    BilinearCoeffsF32, CompactBinnedParticleF32, IbFftGridSpec, cell_grid_indices,
    eval_self_z_bilinear_hoisted_f32,
};

impl<S: Scalar> IbFft2d<S> {
    pub(crate) fn gather_g_dual_r2c_real_f32<F>(
        &self,
        spec: &IbFftGridSpec,
        grid_r2c: &[Complex32],
        mut on_particle: F,
    ) where
        F: FnMut(usize, f64),
    {
        let order = spec.order;
        let stride = spec.pad_nx / 2 + 1;
        let read_real = |u: usize, v: usize| -> f32 {
            let slot = grid_r2c[v * stride + (u >> 1)];
            if (u & 1) == 0 { slot.re } else { slot.im }
        };
        match order {
            InterpolationOrder::Bilinear => {
                for cell in &self.active_cells {
                    let c_re =
                        BilinearCoeffsF32::from_real_grid(grid_r2c, cell.u0, cell.v0, stride);
                    for (off, p) in self.binned_bilinear_f32[cell.start..cell.end]
                        .iter()
                        .enumerate()
                    {
                        let acc = c_re.eval(p.wu0, p.wv0);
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
                            tile_re[k][l] = f64::from(read_real(u_idx[l], v));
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
        let order = spec.order;
        let pad_nx = spec.pad_nx;
        match order {
            InterpolationOrder::Bilinear => {
                for cell in &self.active_cells {
                    let (coeff_re, coeff_im) =
                        BilinearCoeffsF32::from_complex_grid(grid, cell.u0, cell.v0, pad_nx);
                    for (off, p) in self.binned_bilinear_f32[cell.start..cell.end]
                        .iter()
                        .enumerate()
                    {
                        on_particle(
                            cell.start + off,
                            p.orig_idx,
                            f64::from(p.qx),
                            f64::from(p.qy),
                            coeff_re.eval(p.wu0, p.wv0),
                            coeff_im.eval(p.wu0, p.wv0),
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
        k2_nonneg: &[[f64; 4]; 4],
        mut on_particle: F,
    ) where
        F: FnMut(usize, f64, f64, f64, f64),
    {
        let order = spec.order;
        let pad_nx = spec.pad_nx;
        match order {
            InterpolationOrder::Bilinear => {
                let k1_self = BilinearCoeffsF32::new(
                    k1_nonneg[1][1] as f32,
                    k1_nonneg[0][1] as f32,
                    k1_nonneg[1][0] as f32,
                    k1_nonneg[0][0] as f32,
                );
                let k2_self = BilinearCoeffsF32::new(
                    k2_nonneg[1][1] as f32,
                    k2_nonneg[0][1] as f32,
                    k2_nonneg[1][0] as f32,
                    k2_nonneg[0][0] as f32,
                );
                for cell in &self.active_cells {
                    let (coeff_re, coeff_im) =
                        BilinearCoeffsF32::from_complex_grid(grid, cell.u0, cell.v0, pad_nx);
                    for (off, p) in self.binned_bilinear_f32[cell.start..cell.end]
                        .iter()
                        .enumerate()
                    {
                        let wu0 = p.wu0;
                        let wv0 = p.wv0;
                        on_particle(
                            cell.start + off,
                            coeff_re.eval(wu0, wv0),
                            coeff_im.eval(wu0, wv0),
                            eval_self_z_bilinear_hoisted_f32(wu0, wv0, k1_self),
                            eval_self_z_bilinear_hoisted_f32(wu0, wv0, k2_self),
                        );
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
                        let self_z2 = eval_self_z_separable(&p.wu, &p.wv, k2_nonneg, len);
                        on_particle(cell.start + off, acc_z, acc_k2, self_z, self_z2);
                    }
                }
            }
        }
    }

    pub(super) fn bin_particles_bilinear_f32_pass1(
        &mut self,
        xs: &[S],
        ys: &[S],
        spec: &IbFftGridSpec,
        inv_hx: f64,
        inv_hy: f64,
    ) {
        let n = xs.len();
        if self.scratch_bins.len() != n {
            self.scratch_bins.resize(n, 0);
        }
        if self.scratch_bilinear_f32.len() != n {
            self.scratch_bilinear_f32
                .resize(n, CompactBinnedParticleF32::default());
        }
        let scratch_bins = &mut self.scratch_bins[..n];
        let scratch_parts = &mut self.scratch_bilinear_f32[..n];
        let origin_x = spec.center_x + spec.bbox_min_x;
        let origin_y = spec.center_y + spec.bbox_min_y;
        let nx = spec.nx;
        let nx_max = (nx as isize) - 2;
        let ny_max = (spec.ny as isize) - 2;
        assert!(
            xs.len() >= n
                && ys.len() >= n
                && nx_max >= 0
                && ny_max >= 0
                && nx * spec.ny <= self.bin_counts.len()
                && (nx * spec.ny).div_ceil(64) <= self.active_bits.len()
        );
        // SAFETY: Bounds `0..n` and `0..nx*ny` verified above; `u0 <= nx - 2` and `v0 <= ny - 2`.
        unsafe {
            for i in 0..n {
                let x = xs.get_unchecked(i).to_f64();
                let y = ys.get_unchecked(i).to_f64();
                let qx = x - spec.center_x;
                let qy = y - spec.center_y;
                let u_real = (x - origin_x) * inv_hx;
                let v_real = (y - origin_y) * inv_hy;
                let u0 = (u_real.floor() as isize).clamp(0, nx_max) as usize;
                let v0 = (v_real.floor() as isize).clamp(0, ny_max) as usize;
                let wu0 = 1.0 - (u_real - (u0 as f64)).clamp(0.0, 1.0);
                let wv0 = 1.0 - (v_real - (v0 as f64)).clamp(0.0, 1.0);
                let bin = v0 * nx + u0;
                *self.bin_counts.get_unchecked_mut(bin) += 1;
                *self.active_bits.get_unchecked_mut(bin >> 6) |= 1u64 << (bin & 63);
                *scratch_bins.get_unchecked_mut(i) = bin as u32;
                *scratch_parts.get_unchecked_mut(i) = CompactBinnedParticleF32 {
                    qx: qx as f32,
                    qy: qy as f32,
                    wu0: wu0 as f32,
                    wv0: wv0 as f32,
                    orig_idx: i as u32,
                };
            }
        }
    }
}

#[inline]
pub(super) fn scatter_g_dual_cell_sums(
    slice: &[CompactBinnedParticleF32],
) -> (f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64) {
    let (mut s_wu, mut s_wv, mut s_wuv) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut s_x, mut s_x_wu, mut s_x_wv, mut s_x_wuv) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut s_y, mut s_y_wu, mut s_y_wv, mut s_y_wuv) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for p in slice {
        let (wu0, wv0, qx, qy) = (
            f64::from(p.wu0),
            f64::from(p.wv0),
            f64::from(p.qx),
            f64::from(p.qy),
        );
        let wuv = wu0 * wv0;
        s_wu += wu0;
        s_wv += wv0;
        s_wuv += wuv;
        s_x += qx;
        s_x_wu += qx * wu0;
        s_x_wv += qx * wv0;
        s_x_wuv += qx * wuv;
        s_y += qy;
        s_y_wu += qy * wu0;
        s_y_wv += qy * wv0;
        s_y_wuv += qy * wuv;
    }
    (
        s_wu, s_wv, s_wuv, s_x, s_x_wu, s_x_wv, s_x_wuv, s_y, s_y_wu, s_y_wv, s_y_wuv,
    )
}

impl<S: Scalar> IbFft2d<S> {
    pub(super) fn scatter_g_dual_bilinear_f32_direct(
        &self,
        spec: &IbFftGridSpec,
        grid_1_r2c: &mut [Complex32],
        grid_xy: &mut [Complex32],
    ) {
        let pad_nx = spec.pad_nx;
        let r2c_stride = pad_nx / 2 + 1;
        for cell in &self.active_cells {
            let u0 = cell.u0;
            let v0 = cell.v0;
            let slice = &self.binned_bilinear_f32[cell.start..cell.end];
            let s_1 = slice.len() as f64;
            let (s_wu, s_wv, s_wuv, s_x, s_x_wu, s_x_wv, s_x_wuv, s_y, s_y_wu, s_y_wv, s_y_wuv) =
                scatter_g_dual_cell_sums(slice);
            let (l00, l01, l10, l11) = (
                s_wuv as f32,
                (s_wv - s_wuv) as f32,
                (s_wu - s_wuv) as f32,
                (s_1 - s_wu - s_wv + s_wuv) as f32,
            );
            let (lx00, lx01, lx10, lx11) = (
                s_x_wuv as f32,
                (s_x_wv - s_x_wuv) as f32,
                (s_x_wu - s_x_wuv) as f32,
                (s_x - s_x_wu - s_x_wv + s_x_wuv) as f32,
            );
            let (ly00, ly01, ly10, ly11) = (
                s_y_wuv as f32,
                (s_y_wv - s_y_wuv) as f32,
                (s_y_wu - s_y_wuv) as f32,
                (s_y - s_y_wu - s_y_wv + s_y_wuv) as f32,
            );
            let r0 = v0 * r2c_stride + (u0 >> 1);
            let r1 = r0 + r2c_stride;
            if (u0 & 1) == 0 {
                grid_1_r2c[r0].re += l00;
                grid_1_r2c[r0].im += l01;
                grid_1_r2c[r1].re += l10;
                grid_1_r2c[r1].im += l11;
            } else {
                grid_1_r2c[r0].im += l00;
                grid_1_r2c[r0 + 1].re += l01;
                grid_1_r2c[r1].im += l10;
                grid_1_r2c[r1 + 1].re += l11;
            }
            let c0 = v0 * pad_nx + u0;
            let c1 = c0 + pad_nx;
            grid_xy[c0].re += lx00;
            grid_xy[c0].im += ly00;
            grid_xy[c0 + 1].re += lx01;
            grid_xy[c0 + 1].im += ly01;
            grid_xy[c1].re += lx10;
            grid_xy[c1].im += ly10;
            grid_xy[c1 + 1].re += lx11;
            grid_xy[c1 + 1].im += ly11;
        }
    }

    pub(super) fn scatter_g_dual_bilinear_f32_cells<F>(&self, mut add_entry: F)
    where
        F: FnMut(usize, usize, f64, f64, f64),
    {
        for cell in &self.active_cells {
            let u0 = cell.u0;
            let v0 = cell.v0;
            let slice = &self.binned_bilinear_f32[cell.start..cell.end];
            let s_1 = slice.len() as f64;
            let (s_wu, s_wv, s_wuv, s_x, s_x_wu, s_x_wv, s_x_wuv, s_y, s_y_wu, s_y_wv, s_y_wuv) =
                scatter_g_dual_cell_sums(slice);
            let (l00, l01, l10, l11) =
                (s_wuv, s_wv - s_wuv, s_wu - s_wuv, s_1 - s_wu - s_wv + s_wuv);
            let (lx00, lx01, lx10, lx11) = (
                s_x_wuv,
                s_x_wv - s_x_wuv,
                s_x_wu - s_x_wuv,
                s_x - s_x_wu - s_x_wv + s_x_wuv,
            );
            let (ly00, ly01, ly10, ly11) = (
                s_y_wuv,
                s_y_wv - s_y_wuv,
                s_y_wu - s_y_wuv,
                s_y - s_y_wu - s_y_wv + s_y_wuv,
            );
            add_entry(u0, v0, l00, lx00, ly00);
            add_entry(u0 + 1, v0, l01, lx01, ly01);
            add_entry(u0, v0 + 1, l10, lx10, ly10);
            add_entry(u0 + 1, v0 + 1, l11, lx11, ly11);
        }
    }
}

use egraph_core::Scalar;

use crate::Complex32;

use super::IbFft2d;
use super::binning_gather::eval_self_z_separable;
use super::config::{
    BilinearCoeffsF32, CompactBinnedParticleF32, IbFftGridSpec, InterpolationOrder,
    cell_grid_indices, eval_self_z_bilinear_hoisted_f32,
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
        let order = spec.effective_order;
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
        let order = spec.effective_order;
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
        mut on_particle: F,
    ) where
        F: FnMut(usize, f64, f64, f64),
    {
        let order = spec.effective_order;
        let pad_nx = spec.pad_nx;
        match order {
            InterpolationOrder::Bilinear => {
                let k_self = BilinearCoeffsF32::new(
                    k1_nonneg[1][1] as f32,
                    k1_nonneg[0][1] as f32,
                    k1_nonneg[1][0] as f32,
                    k1_nonneg[0][0] as f32,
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
                            eval_self_z_bilinear_hoisted_f32(wu0, wv0, k_self),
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
                        on_particle(cell.start + off, acc_z, acc_k2, self_z);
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
            let mut i = 0usize;
            #[cfg(target_arch = "aarch64")]
            if std::any::TypeId::of::<S>() == std::any::TypeId::of::<f64>() {
                use std::arch::aarch64::{
                    vcombine_f32, vcvt_f32_f64, vcvtq_s64_f64, vdupq_n_f64, vgetq_lane_s64,
                    vld1q_f64, vmaxnmq_f64, vminnmq_f64, vmulq_f64, vrndmq_f64, vst1q_f32,
                    vsubq_f64, vtrn1_f32, vtrn2_f32,
                };
                let xs_ptr = xs.as_ptr().cast::<f64>();
                let ys_ptr = ys.as_ptr().cast::<f64>();
                let bc_ptr = self.bin_counts.as_mut_ptr();
                let ab_ptr = self.active_bits.as_mut_ptr();
                let v_cx = vdupq_n_f64(spec.center_x);
                let v_cy = vdupq_n_f64(spec.center_y);
                let v_ox = vdupq_n_f64(origin_x);
                let v_oy = vdupq_n_f64(origin_y);
                let v_ihx = vdupq_n_f64(inv_hx);
                let v_ihy = vdupq_n_f64(inv_hy);
                let v_zero = vdupq_n_f64(0.0);
                let v_one = vdupq_n_f64(1.0);
                let v_nx_max = vdupq_n_f64(nx_max as f64);
                let v_ny_max = vdupq_n_f64(ny_max as f64);
                macro_rules! bin2 {
                    ($off:expr) => {{
                        let xv = vld1q_f64(xs_ptr.add($off));
                        let yv = vld1q_f64(ys_ptr.add($off));
                        let qx = vsubq_f64(xv, v_cx);
                        let qy = vsubq_f64(yv, v_cy);
                        let ur = vmulq_f64(vsubq_f64(xv, v_ox), v_ihx);
                        let vr = vmulq_f64(vsubq_f64(yv, v_oy), v_ihy);
                        let ufc = vminnmq_f64(vmaxnmq_f64(vrndmq_f64(ur), v_zero), v_nx_max);
                        let vfc = vminnmq_f64(vmaxnmq_f64(vrndmq_f64(vr), v_zero), v_ny_max);
                        let u0i = vcvtq_s64_f64(ufc);
                        let v0i = vcvtq_s64_f64(vfc);
                        let wu = vsubq_f64(
                            v_one,
                            vminnmq_f64(vmaxnmq_f64(vsubq_f64(ur, ufc), v_zero), v_one),
                        );
                        let wv = vsubq_f64(
                            v_one,
                            vminnmq_f64(vmaxnmq_f64(vsubq_f64(vr, vfc), v_zero), v_one),
                        );
                        let qx32 = vcvt_f32_f64(qx);
                        let qy32 = vcvt_f32_f64(qy);
                        let wu32 = vcvt_f32_f64(wu);
                        let wv32 = vcvt_f32_f64(wv);
                        let p0 = vcombine_f32(vtrn1_f32(qx32, qy32), vtrn1_f32(wu32, wv32));
                        let p1 = vcombine_f32(vtrn2_f32(qx32, qy32), vtrn2_f32(wu32, wv32));
                        let bin0 = (vgetq_lane_s64::<0>(v0i) as usize) * nx
                            + (vgetq_lane_s64::<0>(u0i) as usize);
                        let bin1 = (vgetq_lane_s64::<1>(v0i) as usize) * nx
                            + (vgetq_lane_s64::<1>(u0i) as usize);
                        *bc_ptr.add(bin0) += 1;
                        *ab_ptr.add(bin0 >> 6) |= 1u64 << (bin0 & 63);
                        *bc_ptr.add(bin1) += 1;
                        *ab_ptr.add(bin1 >> 6) |= 1u64 << (bin1 & 63);
                        *scratch_bins.get_unchecked_mut($off) = bin0 as u32;
                        *scratch_bins.get_unchecked_mut($off + 1) = bin1 as u32;
                        let dst0 = scratch_parts.as_mut_ptr().add($off);
                        vst1q_f32(std::ptr::addr_of_mut!((*dst0).qx), p0);
                        (*dst0).orig_idx = $off as u32;
                        let dst1 = scratch_parts.as_mut_ptr().add($off + 1);
                        vst1q_f32(std::ptr::addr_of_mut!((*dst1).qx), p1);
                        (*dst1).orig_idx = ($off + 1) as u32;
                    }};
                }
                let n4 = n & !3usize;
                while i < n4 {
                    bin2!(i);
                    bin2!(i + 2);
                    i += 4;
                }
                if i + 2 <= n {
                    bin2!(i);
                    i += 2;
                }
            }
            while i < n {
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
                i += 1;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
pub(super) fn scatter_g_dual_cell_sums(
    slice: &[CompactBinnedParticleF32],
) -> (f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64) {
    use std::arch::aarch64::*;
    // SAFETY: `CompactBinnedParticleF32` is `#[repr(C)]` with `[qx, qy, wu0, wv0]`.
    unsafe {
        let zero = vdupq_n_f64(0.0);
        let (mut vwu, mut vwv, mut vwuv) = (zero, zero, zero);
        let (mut vx, mut vx_wu, mut vx_wv, mut vx_wuv) = (zero, zero, zero, zero);
        let (mut vy, mut vy_wu, mut vy_wv, mut vy_wuv) = (zero, zero, zero, zero);
        let (chunks2, rem) = slice.as_chunks::<2>();
        for ch in chunks2 {
            let r0 = vld1q_f32(std::ptr::addr_of!(ch[0].qx));
            let r1 = vld1q_f32(std::ptr::addr_of!(ch[1].qx));
            let xy01_lo = vget_low_f32(vtrn1q_f32(r0, r1));
            let xy01_hi = vget_low_f32(vtrn2q_f32(r0, r1));
            let w01_lo = vget_high_f32(vtrn1q_f32(r0, r1));
            let w01_hi = vget_high_f32(vtrn2q_f32(r0, r1));
            let qx = vcvt_f64_f32(xy01_lo);
            let qy = vcvt_f64_f32(xy01_hi);
            let wu = vcvt_f64_f32(w01_lo);
            let wv = vcvt_f64_f32(w01_hi);
            let wuv = vmulq_f64(wu, wv);
            vwu = vaddq_f64(vwu, wu);
            vwv = vaddq_f64(vwv, wv);
            vwuv = vaddq_f64(vwuv, wuv);
            vx = vaddq_f64(vx, qx);
            vx_wu = vfmaq_f64(vx_wu, qx, wu);
            vx_wv = vfmaq_f64(vx_wv, qx, wv);
            vx_wuv = vfmaq_f64(vx_wuv, qx, wuv);
            vy = vaddq_f64(vy, qy);
            vy_wu = vfmaq_f64(vy_wu, qy, wu);
            vy_wv = vfmaq_f64(vy_wv, qy, wv);
            vy_wuv = vfmaq_f64(vy_wuv, qy, wuv);
        }
        let mut s_wu = vaddvq_f64(vwu);
        let mut s_wv = vaddvq_f64(vwv);
        let mut s_wuv = vaddvq_f64(vwuv);
        let mut s_x = vaddvq_f64(vx);
        let mut s_x_wu = vaddvq_f64(vx_wu);
        let mut s_x_wv = vaddvq_f64(vx_wv);
        let mut s_x_wuv = vaddvq_f64(vx_wuv);
        let mut s_y = vaddvq_f64(vy);
        let mut s_y_wu = vaddvq_f64(vy_wu);
        let mut s_y_wv = vaddvq_f64(vy_wv);
        let mut s_y_wuv = vaddvq_f64(vy_wuv);
        if let Some(p) = rem.first() {
            let wu0 = f64::from(p.wu0);
            let wv0 = f64::from(p.wv0);
            let qx = f64::from(p.qx);
            let qy = f64::from(p.qy);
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
}

#[cfg(not(target_arch = "aarch64"))]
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

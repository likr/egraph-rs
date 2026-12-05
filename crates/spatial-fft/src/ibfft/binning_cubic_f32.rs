use egraph_core::Scalar;

use crate::Complex32;

use super::IbFft2d;
use super::config::{CompactCubicParticleF32, IbFftGridSpec};

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(super) unsafe fn cubic_weights_f32_neon(t: f32) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::{vdupq_n_f32, vfmaq_f32, vld1q_f32, vmulq_f32};
    unsafe {
        let c0 = vld1q_f32([0.0_f32, 1.0, 0.0, 0.0].as_ptr());
        let c1 = vld1q_f32([-0.5_f32, 0.0, 0.5, 0.0].as_ptr());
        let c2 = vld1q_f32([1.0_f32, -2.5, 2.0, -0.5].as_ptr());
        let c3 = vld1q_f32([-0.5_f32, 1.5, -1.5, 0.5].as_ptr());
        let vt = vdupq_n_f32(t);
        let vt2 = vmulq_f32(vt, vt);
        let vt3 = vmulq_f32(vt2, vt);
        vfmaq_f32(vfmaq_f32(vfmaq_f32(c0, c1, vt), c2, vt2), c3, vt3)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(super) unsafe fn cubic_weights_x4_neon(
    t: std::arch::aarch64::float32x4_t,
) -> [std::arch::aarch64::float32x4_t; 4] {
    use std::arch::aarch64::{vdupq_n_f32, vfmaq_f32, vmulq_f32, vsubq_f32};
    unsafe {
        let t2 = vmulq_f32(t, t);
        let t3 = vmulq_f32(t2, t);
        let c05 = vdupq_n_f32(0.5);
        let cm05 = vdupq_n_f32(-0.5);
        let c1 = vdupq_n_f32(1.0);
        let c15 = vdupq_n_f32(1.5);
        let cm25 = vdupq_n_f32(-2.5);
        let c2 = vdupq_n_f32(2.0);
        let w0 = vfmaq_f32(vfmaq_f32(t2, cm05, t), cm05, t3);
        let w1 = vfmaq_f32(vfmaq_f32(c1, cm25, t2), c15, t3);
        let w2 = vfmaq_f32(vfmaq_f32(vmulq_f32(c05, t), c2, t2), vdupq_n_f32(-1.5), t3);
        let w3 = vmulq_f32(c05, vsubq_f32(t3, t2));
        [w0, w1, w2, w3]
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
pub(super) fn cubic_weights_f32(t: f32) -> [f32; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        0.5 * (t3 - t2),
    ]
}

impl<S: Scalar> IbFft2d<S> {
    pub(super) fn bin_particles_cubic_f32_pass1(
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
        if self.scratch_cubic_f32.len() != n {
            self.scratch_cubic_f32
                .resize(n, CompactCubicParticleF32::default());
        }
        let scratch_bins = &mut self.scratch_bins[..n];
        let scratch_parts = &mut self.scratch_cubic_f32[..n];
        let origin_x = spec.center_x + spec.bbox_min_x;
        let origin_y = spec.center_y + spec.bbox_min_y;
        let nx = spec.nx;
        let nx_max = (nx as isize) - 3;
        let ny_max = (spec.ny as isize) - 3;
        assert!(
            xs.len() >= n
                && ys.len() >= n
                && nx_max >= 1
                && ny_max >= 1
                && nx * spec.ny <= self.bin_counts.len()
                && (nx * spec.ny).div_ceil(64) <= self.active_bits.len()
        );
        // SAFETY: Bounds `0..n` and `0..nx*ny` verified above; `1 <= u0 <= nx - 3`, `1 <= v0 <= ny - 3`.
        unsafe {
            let mut i = 0usize;
            #[cfg(target_arch = "aarch64")]
            if std::any::TypeId::of::<S>() == std::any::TypeId::of::<f64>() {
                use std::arch::aarch64::{
                    vcvt_f32_f64, vcvtq_s64_f64, vdupq_n_f64, vgetq_lane_s64, vld1q_f64,
                    vmaxnmq_f64, vminnmq_f64, vmulq_f64, vrndmq_f64, vst1_f32, vsubq_f64,
                };
                let xs_ptr = xs.as_ptr().cast::<f64>();
                let ys_ptr = ys.as_ptr().cast::<f64>();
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
                let n2 = n & !1usize;
                while i < n2 {
                    let xv = vld1q_f64(xs_ptr.add(i));
                    let yv = vld1q_f64(ys_ptr.add(i));
                    let qx = vsubq_f64(xv, v_cx);
                    let qy = vsubq_f64(yv, v_cy);
                    let ur = vmulq_f64(vsubq_f64(xv, v_ox), v_ihx);
                    let vr = vmulq_f64(vsubq_f64(yv, v_oy), v_ihy);
                    let ufc = vminnmq_f64(vmaxnmq_f64(vrndmq_f64(ur), v_one), v_nx_max);
                    let vfc = vminnmq_f64(vmaxnmq_f64(vrndmq_f64(vr), v_one), v_ny_max);
                    let u0i = vcvtq_s64_f64(ufc);
                    let v0i = vcvtq_s64_f64(vfc);
                    let tu = vminnmq_f64(vmaxnmq_f64(vsubq_f64(ur, ufc), v_zero), v_one);
                    let tv = vminnmq_f64(vmaxnmq_f64(vsubq_f64(vr, vfc), v_zero), v_one);
                    let mut qa = [0.0_f32; 4];
                    let mut ta = [0.0_f32; 4];
                    vst1_f32(qa.as_mut_ptr(), vcvt_f32_f64(qx));
                    vst1_f32(qa.as_mut_ptr().add(2), vcvt_f32_f64(qy));
                    vst1_f32(ta.as_mut_ptr(), vcvt_f32_f64(tu));
                    vst1_f32(ta.as_mut_ptr().add(2), vcvt_f32_f64(tv));
                    let bin0 = (vgetq_lane_s64::<0>(v0i) as usize) * nx
                        + (vgetq_lane_s64::<0>(u0i) as usize);
                    let bin1 = (vgetq_lane_s64::<1>(v0i) as usize) * nx
                        + (vgetq_lane_s64::<1>(u0i) as usize);
                    *self.bin_counts.get_unchecked_mut(bin0) += 1;
                    *self.active_bits.get_unchecked_mut(bin0 >> 6) |= 1u64 << (bin0 & 63);
                    *self.bin_counts.get_unchecked_mut(bin1) += 1;
                    *self.active_bits.get_unchecked_mut(bin1 >> 6) |= 1u64 << (bin1 & 63);
                    *scratch_bins.get_unchecked_mut(i) = bin0 as u32;
                    *scratch_bins.get_unchecked_mut(i + 1) = bin1 as u32;
                    *scratch_parts.get_unchecked_mut(i) = CompactCubicParticleF32 {
                        qx: qa[0],
                        qy: qa[2],
                        tu: ta[0],
                        tv: ta[2],
                        orig_idx: i as u32,
                    };
                    *scratch_parts.get_unchecked_mut(i + 1) = CompactCubicParticleF32 {
                        qx: qa[1],
                        qy: qa[3],
                        tu: ta[1],
                        tv: ta[3],
                        orig_idx: (i + 1) as u32,
                    };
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
                let u0 = (u_real.floor() as isize).clamp(1, nx_max) as usize;
                let v0 = (v_real.floor() as isize).clamp(1, ny_max) as usize;
                let tu = (u_real - (u0 as f64)).clamp(0.0, 1.0) as f32;
                let tv = (v_real - (v0 as f64)).clamp(0.0, 1.0) as f32;
                let bin = v0 * nx + u0;
                *self.bin_counts.get_unchecked_mut(bin) += 1;
                *self.active_bits.get_unchecked_mut(bin >> 6) |= 1u64 << (bin & 63);
                *scratch_bins.get_unchecked_mut(i) = bin as u32;
                *scratch_parts.get_unchecked_mut(i) = CompactCubicParticleF32 {
                    qx: qx as f32,
                    qy: qy as f32,
                    tu,
                    tv,
                    orig_idx: i as u32,
                };
                i += 1;
            }
        }
    }

    pub(super) fn scatter_g_dual_cubic_f32_direct(
        &self,
        spec: &IbFftGridSpec,
        grid_1_r2c: &mut [Complex32],
        grid_xy: &mut [Complex32],
    ) {
        let pad_nx = spec.pad_nx;
        let r2c_stride = pad_nx / 2 + 1;
        #[cfg(target_arch = "aarch64")]
        {
            use std::arch::aarch64::*;
            for cell in &self.active_cells {
                let u_start = cell.u0 - 1;
                let v_start = cell.v0 - 1;
                let slice = &self.binned_cubic_f32[cell.start..cell.end];
                // SAFETY: `1 <= u0 <= nx - 3` and `1 <= v0 <= ny - 3`, so `u_start + 3 < pad_nx`
                // and `v_start + 3 < pad_ny`.
                unsafe {
                    let z = vdupq_n_f32(0.0);
                    let (mut l1_0, mut l1_1, mut l1_2, mut l1_3) = (z, z, z, z);
                    let (mut lx_0, mut lx_1, mut lx_2, mut lx_3) = (z, z, z, z);
                    let (mut ly_0, mut ly_1, mut ly_2, mut ly_3) = (z, z, z, z);
                    for p in slice {
                        let wu = cubic_weights_f32_neon(p.tu);
                        let wv = cubic_weights_f32_neon(p.tv);
                        let qx = vdupq_n_f32(p.qx);
                        let qy = vdupq_n_f32(p.qy);
                        let w0 = vmulq_laneq_f32::<0>(wu, wv);
                        let w1 = vmulq_laneq_f32::<1>(wu, wv);
                        let w2 = vmulq_laneq_f32::<2>(wu, wv);
                        let w3 = vmulq_laneq_f32::<3>(wu, wv);
                        l1_0 = vaddq_f32(l1_0, w0);
                        l1_1 = vaddq_f32(l1_1, w1);
                        l1_2 = vaddq_f32(l1_2, w2);
                        l1_3 = vaddq_f32(l1_3, w3);
                        lx_0 = vfmaq_f32(lx_0, w0, qx);
                        lx_1 = vfmaq_f32(lx_1, w1, qx);
                        lx_2 = vfmaq_f32(lx_2, w2, qx);
                        lx_3 = vfmaq_f32(lx_3, w3, qx);
                        ly_0 = vfmaq_f32(ly_0, w0, qy);
                        ly_1 = vfmaq_f32(ly_1, w1, qy);
                        ly_2 = vfmaq_f32(ly_2, w2, qy);
                        ly_3 = vfmaq_f32(ly_3, w3, qy);
                    }
                    let l1 = [l1_0, l1_1, l1_2, l1_3];
                    let lx = [lx_0, lx_1, lx_2, lx_3];
                    let ly = [ly_0, ly_1, ly_2, ly_3];
                    for k in 0..4 {
                        let v = v_start + k;
                        let r2c_row = v * r2c_stride;
                        if (u_start & 1) == 0 {
                            let gp = grid_1_r2c
                                .as_mut_ptr()
                                .add(r2c_row + (u_start >> 1))
                                .cast::<f32>();
                            vst1q_f32(gp, vaddq_f32(vld1q_f32(gp), l1[k]));
                        } else {
                            let mut a = [0.0_f32; 4];
                            vst1q_f32(a.as_mut_ptr(), l1[k]);
                            let c = r2c_row + (u_start >> 1);
                            grid_1_r2c.get_unchecked_mut(c).im += a[0];
                            let s1 = grid_1_r2c.get_unchecked_mut(c + 1);
                            s1.re += a[1];
                            s1.im += a[2];
                            grid_1_r2c.get_unchecked_mut(c + 2).re += a[3];
                        }
                        let xy_p = grid_xy.as_mut_ptr().add(v * pad_nx + u_start).cast::<f32>();
                        let cur = vld2q_f32(xy_p);
                        vst2q_f32(
                            xy_p,
                            float32x4x2_t(vaddq_f32(cur.0, lx[k]), vaddq_f32(cur.1, ly[k])),
                        );
                    }
                }
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        for cell in &self.active_cells {
            let u_start = cell.u0 - 1;
            let v_start = cell.v0 - 1;
            let mut l1 = [[0.0_f32; 4]; 4];
            let mut lx = [[0.0_f32; 4]; 4];
            let mut ly = [[0.0_f32; 4]; 4];
            for p in &self.binned_cubic_f32[cell.start..cell.end] {
                let wu = cubic_weights_f32(p.tu);
                let wv = cubic_weights_f32(p.tv);
                for k in 0..4 {
                    let wvk = wv[k];
                    for l in 0..4 {
                        let w = wvk * wu[l];
                        l1[k][l] += w;
                        lx[k][l] += w * p.qx;
                        ly[k][l] += w * p.qy;
                    }
                }
            }
            for k in 0..4 {
                let v = v_start + k;
                for l in 0..4 {
                    let u = u_start + l;
                    let slot = &mut grid_1_r2c[v * r2c_stride + (u >> 1)];
                    if (u & 1) == 0 {
                        slot.re += l1[k][l];
                    } else {
                        slot.im += l1[k][l];
                    }
                    let dst = &mut grid_xy[v * pad_nx + u];
                    dst.re += lx[k][l];
                    dst.im += ly[k][l];
                }
            }
        }
    }
}

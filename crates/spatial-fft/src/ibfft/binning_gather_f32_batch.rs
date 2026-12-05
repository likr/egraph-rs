use egraph_core::Scalar;

use crate::Complex32;

use super::IbFft2d;
use super::config::{
    BilinearCoeffsF32, CompactBinnedParticleF32, IbFftGridSpec, eval_self_z_bilinear_hoisted_f32,
};

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn store_kl_force<S: Scalar>(
    p: &CompactBinnedParticleF32,
    phi_k2: f64,
    acc_x: f64,
    acc_y: f64,
    inv_denom: f64,
    max_norm: f64,
    max_norm_sq: f64,
    out_x: &mut [S],
    out_y: &mut [S],
) {
    let mut fx = (f64::from(p.qx) * phi_k2 - acc_x) * inv_denom;
    let mut fy = (f64::from(p.qy) * phi_k2 - acc_y) * inv_denom;
    let n2 = fx * fx + fy * fy;
    if !n2.is_finite() || n2 > max_norm_sq {
        let norm = if n2.is_finite() {
            n2.sqrt()
        } else {
            fx.hypot(fy)
        };
        if norm > max_norm {
            let scale = max_norm / norm;
            fx *= scale;
            fy *= scale;
        }
    }
    let idx = p.orig_idx as usize;
    out_x[idx] = S::from_f64(fx);
    out_y[idx] = S::from_f64(fy);
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn load_bilinear4_wuwv_neon(
    ch: &[CompactBinnedParticleF32; 4],
) -> (
    std::arch::aarch64::float32x4_t,
    std::arch::aarch64::float32x4_t,
) {
    use std::arch::aarch64::*;
    // SAFETY: `[wu0, wv0]` are two contiguous `f32`s at offset 8 inside each particle.
    unsafe {
        let p0 = vld1_f32(std::ptr::addr_of!(ch[0].wu0));
        let p1 = vld1_f32(std::ptr::addr_of!(ch[1].wu0));
        let p2 = vld1_f32(std::ptr::addr_of!(ch[2].wu0));
        let p3 = vld1_f32(std::ptr::addr_of!(ch[3].wu0));
        let u01 = vtrn1_f32(p0, p1);
        let v01 = vtrn2_f32(p0, p1);
        let u23 = vtrn1_f32(p2, p3);
        let v23 = vtrn2_f32(p2, p3);
        (vcombine_f32(u01, u23), vcombine_f32(v01, v23))
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(super) unsafe fn load_bilinear4_neon(
    ch: &[CompactBinnedParticleF32; 4],
) -> (
    std::arch::aarch64::float32x4_t,
    std::arch::aarch64::float32x4_t,
    std::arch::aarch64::float32x4_t,
    std::arch::aarch64::float32x4_t,
) {
    use std::arch::aarch64::*;
    // SAFETY: `CompactBinnedParticleF32` has `[qx, qy, wu0, wv0]` as 4 contiguous `f32`s.
    unsafe {
        let q0 = vld1q_f32(std::ptr::addr_of!(ch[0].qx));
        let q1 = vld1q_f32(std::ptr::addr_of!(ch[1].qx));
        let q2 = vld1q_f32(std::ptr::addr_of!(ch[2].qx));
        let q3 = vld1q_f32(std::ptr::addr_of!(ch[3].qx));
        let t01_lo = vtrn1q_f32(q0, q1);
        let t01_hi = vtrn2q_f32(q0, q1);
        let t23_lo = vtrn1q_f32(q2, q3);
        let t23_hi = vtrn2q_f32(q2, q3);
        (
            vreinterpretq_f32_f64(vtrn1q_f64(
                vreinterpretq_f64_f32(t01_lo),
                vreinterpretq_f64_f32(t23_lo),
            )),
            vreinterpretq_f32_f64(vtrn1q_f64(
                vreinterpretq_f64_f32(t01_hi),
                vreinterpretq_f64_f32(t23_hi),
            )),
            vreinterpretq_f32_f64(vtrn2q_f64(
                vreinterpretq_f64_f32(t01_lo),
                vreinterpretq_f64_f32(t23_lo),
            )),
            vreinterpretq_f32_f64(vtrn2q_f64(
                vreinterpretq_f64_f32(t01_hi),
                vreinterpretq_f64_f32(t23_hi),
            )),
        )
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn eval_bilinear_neon4(
    vc11: std::arch::aarch64::float32x4_t,
    vdu1: std::arch::aarch64::float32x4_t,
    vdv1: std::arch::aarch64::float32x4_t,
    vduv: std::arch::aarch64::float32x4_t,
    vwu: std::arch::aarch64::float32x4_t,
    vwv: std::arch::aarch64::float32x4_t,
) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::vfmaq_f32;
    unsafe {
        let r1 = vfmaq_f32(vc11, vdu1, vwu);
        let dr = vfmaq_f32(vdv1, vduv, vwu);
        vfmaq_f32(r1, dr, vwv)
    }
}

impl<S: Scalar> IbFft2d<S> {
    /// Vectorizable batch C1 gather for bilinear `f32` bins, returning `total_z` and filling
    /// `phi_1_k2[..n]`.
    pub(crate) fn gather_c1_bilinear_f32(
        &self,
        spec: &IbFftGridSpec,
        grid: &[Complex32],
        k1_nonneg: &[[f64; 4]; 4],
        phi_1_k2: &mut [f32],
    ) -> f64 {
        let pad_nx = spec.pad_nx;
        let k_self = BilinearCoeffsF32::new(
            k1_nonneg[1][1] as f32,
            k1_nonneg[0][1] as f32,
            k1_nonneg[1][0] as f32,
            k1_nonneg[0][0] as f32,
        );
        let mut total_z = 0.0_f64;
        for cell in &self.active_cells {
            let (coeff_re, coeff_im) =
                BilinearCoeffsF32::from_complex_grid(grid, cell.u0, cell.v0, pad_nx);
            let slice = &self.binned_bilinear_f32[cell.start..cell.end];
            let dst = &mut phi_1_k2[cell.start..cell.end];
            #[cfg(target_arch = "aarch64")]
            let mut idx = 0usize;
            #[cfg(not(target_arch = "aarch64"))]
            let idx = 0usize;
            #[cfg(target_arch = "aarch64")]
            let rem = {
                use std::arch::aarch64::*;
                let (chunks4, rem) = slice.as_chunks::<4>();
                if !chunks4.is_empty() {
                    unsafe {
                        let (rz_c11, rz_du1, rz_dv1, rz_duv) = (
                            vdupq_n_f32(coeff_re.c11),
                            vdupq_n_f32(coeff_re.du1),
                            vdupq_n_f32(coeff_re.dv1),
                            vdupq_n_f32(coeff_re.duv),
                        );
                        let (ik_c11, ik_du1, ik_dv1, ik_duv) = (
                            vdupq_n_f32(coeff_im.c11),
                            vdupq_n_f32(coeff_im.du1),
                            vdupq_n_f32(coeff_im.dv1),
                            vdupq_n_f32(coeff_im.duv),
                        );
                        let (sk_c11, sk_du1, sk_dv1, sk_duv) = (
                            vdupq_n_f32(k_self.c11),
                            vdupq_n_f32(k_self.du1),
                            vdupq_n_f32(k_self.dv1),
                            vdupq_n_f32(k_self.duv),
                        );
                        let (ones, twos, zeros) =
                            (vdupq_n_f32(1.0), vdupq_n_f32(2.0), vdupq_n_f32(0.0));
                        let mut vcell_z = zeros;
                        for ch in chunks4 {
                            let (wu, wv) = load_bilinear4_wuwv_neon(ch);
                            let az = eval_bilinear_neon4(rz_c11, rz_du1, rz_dv1, rz_duv, wu, wv);
                            let ak = eval_bilinear_neon4(ik_c11, ik_du1, ik_dv1, ik_duv, wu, wv);
                            let au1 = vmulq_f32(twos, vmulq_f32(wu, vsubq_f32(ones, wu)));
                            let av1 = vmulq_f32(twos, vmulq_f32(wv, vsubq_f32(ones, wv)));
                            let sz = eval_bilinear_neon4(sk_c11, sk_du1, sk_dv1, sk_duv, au1, av1);
                            vst1q_f32(dst.get_unchecked_mut(idx), ak);
                            vcell_z = vaddq_f32(vcell_z, vmaxq_f32(vsubq_f32(az, sz), zeros));
                            idx += 4;
                        }
                        total_z += f64::from(vaddvq_f32(vcell_z));
                    }
                }
                rem
            };
            #[cfg(not(target_arch = "aarch64"))]
            let rem = slice;
            for (p, out_k2) in rem.iter().zip(dst[idx..].iter_mut()) {
                let wu0 = p.wu0;
                let wv0 = p.wv0;
                let acc_z = coeff_re.eval(wu0, wv0);
                let self_z = eval_self_z_bilinear_hoisted_f32(wu0, wv0, k_self);
                total_z += (acc_z - self_z).max(0.0);
                *out_k2 = coeff_im.eval(wu0, wv0) as f32;
            }
        }
        total_z
    }

    /// Direct bilinear `f32` KL force assembly avoiding closure dispatch.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn assemble_kl_bilinear_f32(
        &self,
        spec: &IbFftGridSpec,
        grid: &[Complex32],
        phi_1_k2: &[f32],
        inv_denom: f64,
        max_norm: f64,
        out_x: &mut [S],
        out_y: &mut [S],
    ) {
        assert!(out_x.len() >= self.num_points && out_y.len() >= self.num_points);
        let pad_nx = spec.pad_nx;
        let max_norm_sq = max_norm * max_norm;
        #[cfg(target_arch = "aarch64")]
        let is_f64 = std::any::TypeId::of::<S>() == std::any::TypeId::of::<f64>();
        for cell in &self.active_cells {
            let (coeff_re, coeff_im) =
                BilinearCoeffsF32::from_complex_grid(grid, cell.u0, cell.v0, pad_nx);
            let slice = &self.binned_bilinear_f32[cell.start..cell.end];
            let phi_slice = &phi_1_k2[cell.start..cell.end];
            #[cfg(target_arch = "aarch64")]
            let mut idx_base = 0usize;
            #[cfg(not(target_arch = "aarch64"))]
            let idx_base = 0usize;
            #[cfg(target_arch = "aarch64")]
            let rem = {
                use std::arch::aarch64::*;
                let (chunks4, rem) = slice.as_chunks::<4>();
                if !chunks4.is_empty() {
                    unsafe {
                        let (rx_c11, rx_du1, rx_dv1, rx_duv) = (
                            vdupq_n_f32(coeff_re.c11),
                            vdupq_n_f32(coeff_re.du1),
                            vdupq_n_f32(coeff_re.dv1),
                            vdupq_n_f32(coeff_re.duv),
                        );
                        let (ry_c11, ry_du1, ry_dv1, ry_duv) = (
                            vdupq_n_f32(coeff_im.c11),
                            vdupq_n_f32(coeff_im.du1),
                            vdupq_n_f32(coeff_im.dv1),
                            vdupq_n_f32(coeff_im.duv),
                        );
                        let vinv_d = vdupq_n_f32(inv_denom as f32);
                        let vmax_sq = vdupq_n_f32((max_norm * max_norm) as f32);
                        let max_norm32 = max_norm as f32;
                        let max_norm_sq32 = (max_norm * max_norm) as f32;
                        let mut fx4 = [0.0_f32; 4];
                        let mut fy4 = [0.0_f32; 4];
                        let ox_f64 = out_x.as_mut_ptr().cast::<f64>();
                        let oy_f64 = out_y.as_mut_ptr().cast::<f64>();
                        for ch in chunks4 {
                            let vk2 = vld1q_f32(phi_slice.get_unchecked(idx_base));
                            let (qx, qy, wu, wv) = load_bilinear4_neon(ch);
                            let ax = eval_bilinear_neon4(rx_c11, rx_du1, rx_dv1, rx_duv, wu, wv);
                            let ay = eval_bilinear_neon4(ry_c11, ry_du1, ry_dv1, ry_duv, wu, wv);
                            let fx = vnegq_f32(vmulq_f32(vfmsq_f32(ax, qx, vk2), vinv_d));
                            let fy = vnegq_f32(vmulq_f32(vfmsq_f32(ay, qy, vk2), vinv_d));
                            let n2 = vfmaq_f32(vmulq_f32(fx, fx), fy, fy);
                            let all_ok = vminvq_u32(vcleq_f32(n2, vmax_sq)) != 0;
                            if is_f64 && all_ok {
                                let fx_lo = vcvt_f64_f32(vget_low_f32(fx));
                                let fx_hi = vcvt_f64_f32(vget_high_f32(fx));
                                let fy_lo = vcvt_f64_f32(vget_low_f32(fy));
                                let fy_hi = vcvt_f64_f32(vget_high_f32(fy));
                                let i0 = ch[0].orig_idx as usize;
                                let i1 = ch[1].orig_idx as usize;
                                let i2 = ch[2].orig_idx as usize;
                                let i3 = ch[3].orig_idx as usize;
                                *ox_f64.add(i0) = vgetq_lane_f64::<0>(fx_lo);
                                *oy_f64.add(i0) = vgetq_lane_f64::<0>(fy_lo);
                                *ox_f64.add(i1) = vgetq_lane_f64::<1>(fx_lo);
                                *oy_f64.add(i1) = vgetq_lane_f64::<1>(fy_lo);
                                *ox_f64.add(i2) = vgetq_lane_f64::<0>(fx_hi);
                                *oy_f64.add(i2) = vgetq_lane_f64::<0>(fy_hi);
                                *ox_f64.add(i3) = vgetq_lane_f64::<1>(fx_hi);
                                *oy_f64.add(i3) = vgetq_lane_f64::<1>(fy_hi);
                            } else {
                                vst1q_f32(fx4.as_mut_ptr(), fx);
                                vst1q_f32(fy4.as_mut_ptr(), fy);
                                if !all_ok {
                                    for k in 0..4 {
                                        let n2_s = fx4[k] * fx4[k] + fy4[k] * fy4[k];
                                        if !n2_s.is_finite() || n2_s > max_norm_sq32 {
                                            let norm = if n2_s.is_finite() {
                                                n2_s.sqrt()
                                            } else {
                                                fx4[k].hypot(fy4[k])
                                            };
                                            if norm > max_norm32 {
                                                let s = max_norm32 / norm;
                                                fx4[k] *= s;
                                                fy4[k] *= s;
                                            }
                                        }
                                    }
                                }
                                for k in 0..4 {
                                    let idx = ch[k].orig_idx as usize;
                                    *out_x.get_unchecked_mut(idx) = S::from_f64(f64::from(fx4[k]));
                                    *out_y.get_unchecked_mut(idx) = S::from_f64(f64::from(fy4[k]));
                                }
                            }
                            idx_base += 4;
                        }
                    }
                }
                rem
            };
            #[cfg(not(target_arch = "aarch64"))]
            let rem = slice;
            for (p, &phi_k2) in rem.iter().zip(phi_slice[idx_base..].iter()) {
                store_kl_force(
                    p,
                    f64::from(phi_k2),
                    coeff_re.eval(p.wu0, p.wv0),
                    coeff_im.eval(p.wu0, p.wv0),
                    inv_denom,
                    max_norm,
                    max_norm_sq,
                    out_x,
                    out_y,
                );
            }
        }
    }

    /// Direct bilinear `f32` C2 `h_1` gather from packed R2C output.
    pub(crate) fn gather_r2c_real_bilinear_f32(
        &self,
        spec: &IbFftGridSpec,
        grid_r2c: &[Complex32],
        h1: &mut [f32],
    ) {
        let stride = spec.pad_nx / 2 + 1;
        for cell in &self.active_cells {
            let c_re = BilinearCoeffsF32::from_real_grid(grid_r2c, cell.u0, cell.v0, stride);
            let slice = &self.binned_bilinear_f32[cell.start..cell.end];
            let dst = &mut h1[cell.start..cell.end];
            #[cfg(target_arch = "aarch64")]
            let mut idx = 0usize;
            #[cfg(not(target_arch = "aarch64"))]
            let idx = 0usize;
            #[cfg(target_arch = "aarch64")]
            let rem = {
                use std::arch::aarch64::*;
                let (chunks4, rem) = slice.as_chunks::<4>();
                if !chunks4.is_empty() {
                    unsafe {
                        let (c11, du1, dv1, duv) = (
                            vdupq_n_f32(c_re.c11),
                            vdupq_n_f32(c_re.du1),
                            vdupq_n_f32(c_re.dv1),
                            vdupq_n_f32(c_re.duv),
                        );
                        for ch in chunks4 {
                            let (wu, wv) = load_bilinear4_wuwv_neon(ch);
                            let val = eval_bilinear_neon4(c11, du1, dv1, duv, wu, wv);
                            vst1q_f32(dst.get_unchecked_mut(idx), val);
                            idx += 4;
                        }
                    }
                }
                rem
            };
            #[cfg(not(target_arch = "aarch64"))]
            let rem = slice;
            for (p, out) in rem.iter().zip(dst[idx..].iter_mut()) {
                *out = c_re.eval(p.wu0, p.wv0) as f32;
            }
        }
    }

    /// Direct bilinear `f32` entropy force assembly avoiding closure dispatch.
    pub(crate) fn assemble_entropy_bilinear_f32(
        &self,
        spec: &IbFftGridSpec,
        grid: &[Complex32],
        h1: &[f32],
        out_x: &mut [S],
        out_y: &mut [S],
    ) {
        assert!(out_x.len() >= self.num_points && out_y.len() >= self.num_points);
        let pad_nx = spec.pad_nx;
        #[cfg(target_arch = "aarch64")]
        let is_f64 = std::any::TypeId::of::<S>() == std::any::TypeId::of::<f64>();
        for cell in &self.active_cells {
            let (coeff_re, coeff_im) =
                BilinearCoeffsF32::from_complex_grid(grid, cell.u0, cell.v0, pad_nx);
            let slice = &self.binned_bilinear_f32[cell.start..cell.end];
            let h1_slice = &h1[cell.start..cell.end];
            #[cfg(target_arch = "aarch64")]
            let mut idx_base = 0usize;
            #[cfg(not(target_arch = "aarch64"))]
            let idx_base = 0usize;
            #[cfg(target_arch = "aarch64")]
            let rem = {
                use std::arch::aarch64::*;
                let (chunks4, rem) = slice.as_chunks::<4>();
                if !chunks4.is_empty() {
                    unsafe {
                        let (rx_c11, rx_du1, rx_dv1, rx_duv) = (
                            vdupq_n_f32(coeff_re.c11),
                            vdupq_n_f32(coeff_re.du1),
                            vdupq_n_f32(coeff_re.dv1),
                            vdupq_n_f32(coeff_re.duv),
                        );
                        let (ry_c11, ry_du1, ry_dv1, ry_duv) = (
                            vdupq_n_f32(coeff_im.c11),
                            vdupq_n_f32(coeff_im.du1),
                            vdupq_n_f32(coeff_im.dv1),
                            vdupq_n_f32(coeff_im.duv),
                        );
                        let mut fx4 = [0.0_f32; 4];
                        let mut fy4 = [0.0_f32; 4];
                        let ox_f64 = out_x.as_mut_ptr().cast::<f64>();
                        let oy_f64 = out_y.as_mut_ptr().cast::<f64>();
                        for ch in chunks4 {
                            let vh1 = vld1q_f32(h1_slice.get_unchecked(idx_base));
                            let (qx, qy, wu, wv) = load_bilinear4_neon(ch);
                            let ax = eval_bilinear_neon4(rx_c11, rx_du1, rx_dv1, rx_duv, wu, wv);
                            let ay = eval_bilinear_neon4(ry_c11, ry_du1, ry_dv1, ry_duv, wu, wv);
                            let fx = vnegq_f32(vfmsq_f32(ax, qx, vh1));
                            let fy = vnegq_f32(vfmsq_f32(ay, qy, vh1));
                            if is_f64 {
                                let fx_lo = vcvt_f64_f32(vget_low_f32(fx));
                                let fx_hi = vcvt_f64_f32(vget_high_f32(fx));
                                let fy_lo = vcvt_f64_f32(vget_low_f32(fy));
                                let fy_hi = vcvt_f64_f32(vget_high_f32(fy));
                                let i0 = ch[0].orig_idx as usize;
                                let i1 = ch[1].orig_idx as usize;
                                let i2 = ch[2].orig_idx as usize;
                                let i3 = ch[3].orig_idx as usize;
                                *ox_f64.add(i0) = vgetq_lane_f64::<0>(fx_lo);
                                *oy_f64.add(i0) = vgetq_lane_f64::<0>(fy_lo);
                                *ox_f64.add(i1) = vgetq_lane_f64::<1>(fx_lo);
                                *oy_f64.add(i1) = vgetq_lane_f64::<1>(fy_lo);
                                *ox_f64.add(i2) = vgetq_lane_f64::<0>(fx_hi);
                                *oy_f64.add(i2) = vgetq_lane_f64::<0>(fy_hi);
                                *ox_f64.add(i3) = vgetq_lane_f64::<1>(fx_hi);
                                *oy_f64.add(i3) = vgetq_lane_f64::<1>(fy_hi);
                            } else {
                                vst1q_f32(fx4.as_mut_ptr(), fx);
                                vst1q_f32(fy4.as_mut_ptr(), fy);
                                for k in 0..4 {
                                    let idx = ch[k].orig_idx as usize;
                                    *out_x.get_unchecked_mut(idx) = S::from_f64(f64::from(fx4[k]));
                                    *out_y.get_unchecked_mut(idx) = S::from_f64(f64::from(fy4[k]));
                                }
                            }
                            idx_base += 4;
                        }
                    }
                }
                rem
            };
            #[cfg(not(target_arch = "aarch64"))]
            let rem = slice;
            for (p, &h1_val) in rem.iter().zip(h1_slice[idx_base..].iter()) {
                let acc_2 = coeff_re.eval(p.wu0, p.wv0);
                let acc_3 = coeff_im.eval(p.wu0, p.wv0);
                let idx = p.orig_idx as usize;
                out_x[idx] = S::from_f64(f64::from(p.qx) * f64::from(h1_val) - acc_2);
                out_y[idx] = S::from_f64(f64::from(p.qy) * f64::from(h1_val) - acc_3);
            }
        }
    }
}

use egraph_core::Scalar;

use crate::Complex32;

use super::IbFft2d;
#[cfg(not(target_arch = "aarch64"))]
use super::binning_cubic_f32::cubic_weights_f32;
#[cfg(target_arch = "aarch64")]
use super::binning_cubic_f32::cubic_weights_x4_neon;
#[cfg(not(target_arch = "aarch64"))]
use super::binning_cubic_f32_helpers::self_z_cubic_f32;
#[cfg(target_arch = "aarch64")]
use super::binning_cubic_f32_helpers::{
    eval_cubic_tile_dual_neon, eval_cubic_x4_dual_neon, load_4_cubic_soa_neon,
    load_cubic_tile_dual_neon, self_z_cubic_neon, self_z_cubic_x4_neon,
};
use super::config::IbFftGridSpec;

impl<S: Scalar> IbFft2d<S> {
    pub(crate) fn gather_c1_cubic_f32(
        &self,
        spec: &IbFftGridSpec,
        grid: &[Complex32],
        k1_nonneg: &[[f64; 4]; 4],
        phi_1_k2: &mut [f32],
    ) -> f64 {
        let pad_nx = spec.pad_nx;
        let k1_f32: [[f32; 4]; 4] =
            std::array::from_fn(|r| std::array::from_fn(|c| k1_nonneg[r][c] as f32));
        #[cfg(target_arch = "aarch64")]
        let k_rows = {
            use std::arch::aarch64::vld1q_f32;
            unsafe {
                [
                    vld1q_f32(k1_f32[0].as_ptr()),
                    vld1q_f32(k1_f32[1].as_ptr()),
                    vld1q_f32(k1_f32[2].as_ptr()),
                    vld1q_f32(k1_f32[3].as_ptr()),
                ]
            }
        };
        let mut total_z = 0.0_f64;
        #[cfg(target_arch = "aarch64")]
        let mut total_z_v = unsafe { std::arch::aarch64::vdupq_n_f64(0.0) };
        for cell in &self.active_cells {
            let u_start = cell.u0 - 1;
            let v_start = cell.v0 - 1;
            let slice = &self.binned_cubic_f32[cell.start..cell.end];
            let dst = &mut phi_1_k2[cell.start..cell.end];
            #[cfg(target_arch = "aarch64")]
            unsafe {
                use std::arch::aarch64::*;
                let rows = load_cubic_tile_dual_neon(grid, v_start, u_start, pad_nx);
                let len = slice.len();
                let mut idx = 0usize;
                let n4 = len & !3usize;
                let z64 = vdupq_n_f64(0.0);
                while idx < n4 {
                    let sub = slice.get_unchecked(idx..idx + 4);
                    let (_qx4, _qy4, tu4, tv4) = load_4_cubic_soa_neon(sub);
                    let wu = cubic_weights_x4_neon(tu4);
                    let wv = cubic_weights_x4_neon(tv4);
                    let (az4, ak2_4) = eval_cubic_x4_dual_neon(&wu, &wv, &rows);
                    let sz4 = self_z_cubic_x4_neon(&wu, &wv, &k_rows);
                    vst1q_f32(dst.as_mut_ptr().add(idx), ak2_4);
                    let d_lo = vmaxq_f64(
                        vsubq_f64(
                            vcvt_f64_f32(vget_low_f32(az4)),
                            vcvt_f64_f32(vget_low_f32(sz4)),
                        ),
                        z64,
                    );
                    let d_hi = vmaxq_f64(
                        vsubq_f64(vcvt_high_f64_f32(az4), vcvt_high_f64_f32(sz4)),
                        z64,
                    );
                    total_z_v = vaddq_f64(total_z_v, vaddq_f64(d_lo, d_hi));
                    idx += 4;
                }
                while idx < len {
                    let p = slice.get_unchecked(idx);
                    let av = eval_cubic_tile_dual_neon(p, &rows);
                    let az = vget_lane_f32::<0>(av);
                    let ak2 = vget_lane_f32::<1>(av);
                    let sz = self_z_cubic_neon(p, &k_rows);
                    total_z += (f64::from(az) - sz).max(0.0);
                    *dst.get_unchecked_mut(idx) = ak2;
                    idx += 1;
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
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
                    total_z += (f64::from(az) - sz).max(0.0);
                    *out = ak2;
                }
            }
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            total_z += std::arch::aarch64::vaddvq_f64(total_z_v);
        }
        total_z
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
            #[cfg(target_arch = "aarch64")]
            unsafe {
                use std::arch::aarch64::*;
                let vinv_d = vdupq_n_f32(inv_d);
                let vinv_d2 = vdup_n_f32(inv_d);
                let rows = load_cubic_tile_dual_neon(grid, v_start, u_start, pad_nx);
                let len = slice.len();
                let mut idx = 0usize;
                let n4 = len & !3usize;
                while idx < n4 {
                    let sub = slice.get_unchecked(idx..idx + 4);
                    let (qx4, qy4, tu4, tv4) = load_4_cubic_soa_neon(sub);
                    let wu = cubic_weights_x4_neon(tu4);
                    let wv = cubic_weights_x4_neon(tv4);
                    let (ax4, ay4) = eval_cubic_x4_dual_neon(&wu, &wv, &rows);
                    let k2_4 = vld1q_f32(phi_slice.as_ptr().add(idx));
                    let fx4 = vmulq_f32(vfmsq_f32(vnegq_f32(ax4), qx4, vnegq_f32(k2_4)), vinv_d);
                    let fy4 = vmulq_f32(vfmsq_f32(vnegq_f32(ay4), qy4, vnegq_f32(k2_4)), vinv_d);
                    let mut fxa = [0.0_f32; 4];
                    let mut fya = [0.0_f32; 4];
                    vst1q_f32(fxa.as_mut_ptr(), fx4);
                    vst1q_f32(fya.as_mut_ptr(), fy4);
                    for j in 0..4 {
                        let mut fx = fxa[j];
                        let mut fy = fya[j];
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
                        let o = sub.get_unchecked(j).orig_idx as usize;
                        *out_x.get_unchecked_mut(o) = S::from_f64(f64::from(fx));
                        *out_y.get_unchecked_mut(o) = S::from_f64(f64::from(fy));
                    }
                    idx += 4;
                }
                while idx < len {
                    let p = slice.get_unchecked(idx);
                    let k2 = *phi_slice.get_unchecked(idx);
                    let axy = eval_cubic_tile_dual_neon(p, &rows);
                    let qxy = vld1_f32(&p.qx);
                    let fxy = vmul_f32(vfms_f32(vneg_f32(axy), qxy, vdup_n_f32(-k2)), vinv_d2);
                    let mut fx = vget_lane_f32::<0>(fxy);
                    let mut fy = vget_lane_f32::<1>(fxy);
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
                    let o = p.orig_idx as usize;
                    *out_x.get_unchecked_mut(o) = S::from_f64(f64::from(fx));
                    *out_y.get_unchecked_mut(o) = S::from_f64(f64::from(fy));
                    idx += 1;
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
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
}

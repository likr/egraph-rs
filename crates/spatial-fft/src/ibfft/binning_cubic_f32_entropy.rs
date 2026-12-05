use egraph_core::Scalar;

use crate::Complex32;

use super::IbFft2d;
#[cfg(not(target_arch = "aarch64"))]
use super::binning_cubic_f32::cubic_weights_f32;
#[cfg(target_arch = "aarch64")]
use super::binning_cubic_f32::{cubic_weights_f32_neon, cubic_weights_x4_neon};
use super::binning_cubic_f32_helpers::read_cubic_real_row;
#[cfg(target_arch = "aarch64")]
use super::binning_cubic_f32_helpers::{
    eval_cubic_tile_dual_neon, eval_cubic_x4_dual_neon, load_4_cubic_soa_neon,
    load_cubic_tile_dual_neon,
};
use super::config::IbFftGridSpec;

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
            #[cfg(target_arch = "aarch64")]
            unsafe {
                use std::arch::aarch64::*;
                let r0 =
                    vld1q_f32(read_cubic_real_row(grid_r2c, v_start, u_start, stride).as_ptr());
                let r1 =
                    vld1q_f32(read_cubic_real_row(grid_r2c, v_start + 1, u_start, stride).as_ptr());
                let r2 =
                    vld1q_f32(read_cubic_real_row(grid_r2c, v_start + 2, u_start, stride).as_ptr());
                let r3 =
                    vld1q_f32(read_cubic_real_row(grid_r2c, v_start + 3, u_start, stride).as_ptr());
                let rows = [r0, r1, r2, r3];
                let len = slice.len();
                let mut idx = 0usize;
                let n4 = len & !3usize;
                while idx < n4 {
                    let sub = slice.get_unchecked(idx..idx + 4);
                    let (_qx4, _qy4, tu4, tv4) = load_4_cubic_soa_neon(sub);
                    let wu = cubic_weights_x4_neon(tu4);
                    let wv = cubic_weights_x4_neon(tv4);
                    let mut acc = vdupq_n_f32(0.0);
                    for k in 0..4 {
                        let rk = rows[k];
                        let s = vfmaq_laneq_f32::<3>(
                            vfmaq_laneq_f32::<2>(
                                vfmaq_laneq_f32::<1>(vmulq_laneq_f32::<0>(wu[0], rk), wu[1], rk),
                                wu[2],
                                rk,
                            ),
                            wu[3],
                            rk,
                        );
                        acc = vfmaq_f32(acc, wv[k], s);
                    }
                    vst1q_f32(dst.as_mut_ptr().add(idx), acc);
                    idx += 4;
                }
                while idx < len {
                    let p = slice.get_unchecked(idx);
                    let wu = cubic_weights_f32_neon(p.tu);
                    let wv = cubic_weights_f32_neon(p.tv);
                    let w0 = vmulq_laneq_f32::<0>(wu, wv);
                    let w1 = vmulq_laneq_f32::<1>(wu, wv);
                    let w2 = vmulq_laneq_f32::<2>(wu, wv);
                    let w3 = vmulq_laneq_f32::<3>(wu, wv);
                    let a = vfmaq_f32(
                        vfmaq_f32(vfmaq_f32(vmulq_f32(w0, rows[0]), w1, rows[1]), w2, rows[2]),
                        w3,
                        rows[3],
                    );
                    *dst.get_unchecked_mut(idx) = vaddvq_f32(a);
                    idx += 1;
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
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
            #[cfg(target_arch = "aarch64")]
            unsafe {
                use std::arch::aarch64::*;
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
                    let hv4 = vld1q_f32(h1_slice.as_ptr().add(idx));
                    let fx4 = vfmsq_f32(vnegq_f32(ax4), qx4, vnegq_f32(hv4));
                    let fy4 = vfmsq_f32(vnegq_f32(ay4), qy4, vnegq_f32(hv4));
                    let mut fxa = [0.0_f32; 4];
                    let mut fya = [0.0_f32; 4];
                    vst1q_f32(fxa.as_mut_ptr(), fx4);
                    vst1q_f32(fya.as_mut_ptr(), fy4);
                    for j in 0..4 {
                        let o = sub.get_unchecked(j).orig_idx as usize;
                        *out_x.get_unchecked_mut(o) = S::from_f64(f64::from(fxa[j]));
                        *out_y.get_unchecked_mut(o) = S::from_f64(f64::from(fya[j]));
                    }
                    idx += 4;
                }
                while idx < len {
                    let p = slice.get_unchecked(idx);
                    let hv = *h1_slice.get_unchecked(idx);
                    let axy = eval_cubic_tile_dual_neon(p, &rows);
                    let qxy = vld1_f32(&p.qx);
                    let fxy = vfms_f32(vneg_f32(axy), qxy, vdup_n_f32(-hv));
                    let o = p.orig_idx as usize;
                    *out_x.get_unchecked_mut(o) = S::from_f64(f64::from(vget_lane_f32::<0>(fxy)));
                    *out_y.get_unchecked_mut(o) = S::from_f64(f64::from(vget_lane_f32::<1>(fxy)));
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
}

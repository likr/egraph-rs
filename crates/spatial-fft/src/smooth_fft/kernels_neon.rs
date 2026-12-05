use std::arch::aarch64::{
    float32x4_t, vaddq_f32, vdupq_n_f32, vfmaq_f32, vfmsq_f32, vld1q_f32, vmulq_f32, vrev64q_f32,
    vst1q_f32, vsubq_f32,
};

const SQRT_3_OVER_2_F32: f32 = 0.866_025_4;
const COS_2PI_5_F32: f32 = 0.309_017;
const COS_4PI_5_F32: f32 = -0.809_017;
const SIN_2PI_5_F32: f32 = 0.951_056_54;
const SIN_4PI_5_F32: f32 = 0.587_785_24;

use crate::Complex32;

use super::plan::StagePlan;

#[inline(always)]
unsafe fn twiddle_vecs(tw: Complex32, inverse: bool) -> (float32x4_t, float32x4_t) {
    let im = if inverse { -tw.im } else { tw.im };
    let im_arr = [-im, im, -im, im];
    // SAFETY: Caller runs on aarch64; stack array `[f32; 4]` is valid for 128-bit load.
    unsafe { (vdupq_n_f32(tw.re), vld1q_f32(im_arr.as_ptr())) }
}

#[inline(always)]
unsafe fn cmul_neon(x: float32x4_t, w_re: float32x4_t, w_im_alt: float32x4_t) -> float32x4_t {
    // SAFETY: Caller runs on aarch64.
    unsafe {
        let x_swap = vrev64q_f32(x);
        vfmaq_f32(vmulq_f32(x, w_re), x_swap, w_im_alt)
    }
}

/// NEON Stockham radix-2/4 stage for `Complex32` (`p >= 2`).
///
/// Returns `true` if handled, `false` if the caller should run the scalar path.
#[inline]
pub(super) fn stockham_stage_c32_neon<const INVERSE: bool>(
    src: &[Complex32],
    dst: &mut [Complex32],
    stage: &StagePlan<Complex32>,
) -> bool {
    let q = stage.q;
    let r = stage.r;
    let p = stage.p;
    if p < 2 || !matches!(r, 2..=5) {
        return false;
    }
    let pr = p * r;
    let total = q * pr;
    if src.len() < total || dst.len() < total {
        return false;
    }
    let twiddles = &stage.twiddles;
    if q > 1 && twiddles.len() < q * (r - 1) {
        return false;
    }

    // SAFETY: `Complex32` is `#[repr(C)]` with two `f32` fields (`re`, `im`), and slice bounds
    // `src.len() >= total`, `dst.len() >= total`, and `twiddles` length are verified above.
    unsafe {
        let src_ptr = src.as_ptr().cast::<f32>();
        let dst_ptr = dst.as_mut_ptr().cast::<f32>();
        let vec_end = p & !1usize;

        match r {
            2 => {
                for kq in 0..q {
                    let src0 = src_ptr.add((kq * pr) * 2);
                    let src1 = src_ptr.add((kq * pr + p) * 2);
                    let dst0 = dst_ptr.add((kq * p) * 2);
                    let dst1 = dst_ptr.add(((kq + q) * p) * 2);

                    if q == 1 {
                        let mut np = 0usize;
                        while np < vec_end {
                            let off = np * 2;
                            let a0 = vld1q_f32(src0.add(off));
                            let a1 = vld1q_f32(src1.add(off));
                            vst1q_f32(dst0.add(off), vaddq_f32(a0, a1));
                            vst1q_f32(dst1.add(off), vsubq_f32(a0, a1));
                            np += 2;
                        }
                        if np < p {
                            let a0 = *src.get_unchecked(kq * pr + np);
                            let a1 = *src.get_unchecked(kq * pr + p + np);
                            *dst.get_unchecked_mut(kq * p + np) = a0 + a1;
                            *dst.get_unchecked_mut((kq + q) * p + np) = a0 - a1;
                        }
                    } else {
                        let tw = *twiddles.get_unchecked(kq);
                        let (w_re, w_im_alt) = twiddle_vecs(tw, INVERSE);
                        let w_scalar = if INVERSE { tw.conj() } else { tw };
                        let mut np = 0usize;
                        while np < vec_end {
                            let off = np * 2;
                            let a0 = vld1q_f32(src0.add(off));
                            let raw1 = vld1q_f32(src1.add(off));
                            let a1 = cmul_neon(raw1, w_re, w_im_alt);
                            vst1q_f32(dst0.add(off), vaddq_f32(a0, a1));
                            vst1q_f32(dst1.add(off), vsubq_f32(a0, a1));
                            np += 2;
                        }
                        if np < p {
                            let a0 = *src.get_unchecked(kq * pr + np);
                            let a1 = *src.get_unchecked(kq * pr + p + np) * w_scalar;
                            *dst.get_unchecked_mut(kq * p + np) = a0 + a1;
                            *dst.get_unchecked_mut((kq + q) * p + np) = a0 - a1;
                        }
                    }
                }
                true
            }
            4 => {
                let rot_arr: [f32; 4] = if INVERSE {
                    [-1.0, 1.0, -1.0, 1.0]
                } else {
                    [1.0, -1.0, 1.0, -1.0]
                };
                let rot_sign = vld1q_f32(rot_arr.as_ptr());
                for kq in 0..q {
                    let s_base = kq * pr;
                    let src0 = src_ptr.add(s_base * 2);
                    let src1 = src_ptr.add((s_base + p) * 2);
                    let src2 = src_ptr.add((s_base + 2 * p) * 2);
                    let src3 = src_ptr.add((s_base + 3 * p) * 2);
                    let dst0 = dst_ptr.add((kq * p) * 2);
                    let dst1 = dst_ptr.add(((kq + q) * p) * 2);
                    let dst2 = dst_ptr.add(((kq + 2 * q) * p) * 2);
                    let dst3 = dst_ptr.add(((kq + 3 * q) * p) * 2);

                    if q == 1 {
                        let mut np = 0usize;
                        while np < vec_end {
                            let off = np * 2;
                            let a0 = vld1q_f32(src0.add(off));
                            let a1 = vld1q_f32(src1.add(off));
                            let a2 = vld1q_f32(src2.add(off));
                            let a3 = vld1q_f32(src3.add(off));
                            let s0 = vaddq_f32(a0, a2);
                            let d0 = vsubq_f32(a0, a2);
                            let s1 = vaddq_f32(a1, a3);
                            let d1 = vsubq_f32(a1, a3);
                            let d1_rot = vmulq_f32(vrev64q_f32(d1), rot_sign);
                            vst1q_f32(dst0.add(off), vaddq_f32(s0, s1));
                            vst1q_f32(dst1.add(off), vaddq_f32(d0, d1_rot));
                            vst1q_f32(dst2.add(off), vsubq_f32(s0, s1));
                            vst1q_f32(dst3.add(off), vsubq_f32(d0, d1_rot));
                            np += 2;
                        }
                        if np < p {
                            let a0 = *src.get_unchecked(s_base + np);
                            let a1 = *src.get_unchecked(s_base + p + np);
                            let a2 = *src.get_unchecked(s_base + 2 * p + np);
                            let a3 = *src.get_unchecked(s_base + 3 * p + np);
                            let s0 = a0 + a2;
                            let d0 = a0 - a2;
                            let s1 = a1 + a3;
                            let d1 = a1 - a3;
                            let d1_rot = if INVERSE {
                                Complex32::new(-d1.im, d1.re)
                            } else {
                                Complex32::new(d1.im, -d1.re)
                            };
                            *dst.get_unchecked_mut(kq * p + np) = s0 + s1;
                            *dst.get_unchecked_mut((kq + q) * p + np) = d0 + d1_rot;
                            *dst.get_unchecked_mut((kq + 2 * q) * p + np) = s0 - s1;
                            *dst.get_unchecked_mut((kq + 3 * q) * p + np) = d0 - d1_rot;
                        }
                    } else {
                        let tw1 = *twiddles.get_unchecked(kq * 3);
                        let tw2 = *twiddles.get_unchecked(kq * 3 + 1);
                        let tw3 = *twiddles.get_unchecked(kq * 3 + 2);
                        let (w1_re, w1_im) = twiddle_vecs(tw1, INVERSE);
                        let (w2_re, w2_im) = twiddle_vecs(tw2, INVERSE);
                        let (w3_re, w3_im) = twiddle_vecs(tw3, INVERSE);
                        let (ws1, ws2, ws3) = if INVERSE {
                            (tw1.conj(), tw2.conj(), tw3.conj())
                        } else {
                            (tw1, tw2, tw3)
                        };
                        let mut np = 0usize;
                        while np < vec_end {
                            let off = np * 2;
                            let a0 = vld1q_f32(src0.add(off));
                            let a1 = cmul_neon(vld1q_f32(src1.add(off)), w1_re, w1_im);
                            let a2 = cmul_neon(vld1q_f32(src2.add(off)), w2_re, w2_im);
                            let a3 = cmul_neon(vld1q_f32(src3.add(off)), w3_re, w3_im);
                            let s0 = vaddq_f32(a0, a2);
                            let d0 = vsubq_f32(a0, a2);
                            let s1 = vaddq_f32(a1, a3);
                            let d1 = vsubq_f32(a1, a3);
                            let d1_rot = vmulq_f32(vrev64q_f32(d1), rot_sign);
                            vst1q_f32(dst0.add(off), vaddq_f32(s0, s1));
                            vst1q_f32(dst1.add(off), vaddq_f32(d0, d1_rot));
                            vst1q_f32(dst2.add(off), vsubq_f32(s0, s1));
                            vst1q_f32(dst3.add(off), vsubq_f32(d0, d1_rot));
                            np += 2;
                        }
                        if np < p {
                            let a0 = *src.get_unchecked(s_base + np);
                            let a1 = *src.get_unchecked(s_base + p + np) * ws1;
                            let a2 = *src.get_unchecked(s_base + 2 * p + np) * ws2;
                            let a3 = *src.get_unchecked(s_base + 3 * p + np) * ws3;
                            let s0 = a0 + a2;
                            let d0 = a0 - a2;
                            let s1 = a1 + a3;
                            let d1 = a1 - a3;
                            let d1_rot = if INVERSE {
                                Complex32::new(-d1.im, d1.re)
                            } else {
                                Complex32::new(d1.im, -d1.re)
                            };
                            *dst.get_unchecked_mut(kq * p + np) = s0 + s1;
                            *dst.get_unchecked_mut((kq + q) * p + np) = d0 + d1_rot;
                            *dst.get_unchecked_mut((kq + 2 * q) * p + np) = s0 - s1;
                            *dst.get_unchecked_mut((kq + 3 * q) * p + np) = d0 - d1_rot;
                        }
                    }
                }
                true
            }
            3 => {
                let half = vdupq_n_f32(0.5);
                let rot_arr: [f32; 4] = if INVERSE {
                    [
                        -SQRT_3_OVER_2_F32,
                        SQRT_3_OVER_2_F32,
                        -SQRT_3_OVER_2_F32,
                        SQRT_3_OVER_2_F32,
                    ]
                } else {
                    [
                        SQRT_3_OVER_2_F32,
                        -SQRT_3_OVER_2_F32,
                        SQRT_3_OVER_2_F32,
                        -SQRT_3_OVER_2_F32,
                    ]
                };
                let rot_s3 = vld1q_f32(rot_arr.as_ptr());
                for kq in 0..q {
                    let s_base = kq * pr;
                    let src0 = src_ptr.add(s_base * 2);
                    let src1 = src_ptr.add((s_base + p) * 2);
                    let src2 = src_ptr.add((s_base + 2 * p) * 2);
                    let dst0 = dst_ptr.add((kq * p) * 2);
                    let dst1 = dst_ptr.add(((kq + q) * p) * 2);
                    let dst2 = dst_ptr.add(((kq + 2 * q) * p) * 2);

                    let (w1_re, w1_im, w2_re, w2_im, ws1, ws2) = if q == 1 {
                        (
                            vdupq_n_f32(1.0),
                            vdupq_n_f32(0.0),
                            vdupq_n_f32(1.0),
                            vdupq_n_f32(0.0),
                            Complex32::new(1.0, 0.0),
                            Complex32::new(1.0, 0.0),
                        )
                    } else {
                        let tw1 = *twiddles.get_unchecked(kq * 2);
                        let tw2 = *twiddles.get_unchecked(kq * 2 + 1);
                        let (r1, i1) = twiddle_vecs(tw1, INVERSE);
                        let (r2, i2) = twiddle_vecs(tw2, INVERSE);
                        let (s1, s2) = if INVERSE {
                            (tw1.conj(), tw2.conj())
                        } else {
                            (tw1, tw2)
                        };
                        (r1, i1, r2, i2, s1, s2)
                    };

                    let mut np = 0usize;
                    while np < vec_end {
                        let off = np * 2;
                        let a0 = vld1q_f32(src0.add(off));
                        let raw1 = vld1q_f32(src1.add(off));
                        let raw2 = vld1q_f32(src2.add(off));
                        let (a1, a2) = if q == 1 {
                            (raw1, raw2)
                        } else {
                            (cmul_neon(raw1, w1_re, w1_im), cmul_neon(raw2, w2_re, w2_im))
                        };
                        let t1 = vaddq_f32(a1, a2);
                        let t2 = vsubq_f32(a1, a2);
                        let m1 = vfmsq_f32(a0, t1, half);
                        let m2 = vmulq_f32(vrev64q_f32(t2), rot_s3);
                        vst1q_f32(dst0.add(off), vaddq_f32(a0, t1));
                        vst1q_f32(dst1.add(off), vaddq_f32(m1, m2));
                        vst1q_f32(dst2.add(off), vsubq_f32(m1, m2));
                        np += 2;
                    }
                    if np < p {
                        let a0 = *src.get_unchecked(s_base + np);
                        let raw1 = *src.get_unchecked(s_base + p + np);
                        let raw2 = *src.get_unchecked(s_base + 2 * p + np);
                        let (a1, a2) = if q == 1 {
                            (raw1, raw2)
                        } else {
                            (raw1 * ws1, raw2 * ws2)
                        };
                        let t1 = a1 + a2;
                        let t2 = a1 - a2;
                        let m1 = Complex32::new(a0.re - 0.5 * t1.re, a0.im - 0.5 * t1.im);
                        let m2 = if INVERSE {
                            Complex32::new(-t2.im * SQRT_3_OVER_2_F32, t2.re * SQRT_3_OVER_2_F32)
                        } else {
                            Complex32::new(t2.im * SQRT_3_OVER_2_F32, -t2.re * SQRT_3_OVER_2_F32)
                        };
                        *dst.get_unchecked_mut(kq * p + np) = a0 + t1;
                        *dst.get_unchecked_mut((kq + q) * p + np) = m1 + m2;
                        *dst.get_unchecked_mut((kq + 2 * q) * p + np) = m1 - m2;
                    }
                }
                true
            }
            5 => {
                let c1 = vdupq_n_f32(COS_2PI_5_F32);
                let c2 = vdupq_n_f32(COS_4PI_5_F32);
                let s1 = vdupq_n_f32(SIN_2PI_5_F32);
                let s2 = vdupq_n_f32(SIN_4PI_5_F32);
                let rot_arr: [f32; 4] = if INVERSE {
                    [-1.0, 1.0, -1.0, 1.0]
                } else {
                    [1.0, -1.0, 1.0, -1.0]
                };
                let rot_sign = vld1q_f32(rot_arr.as_ptr());
                for kq in 0..q {
                    let s_base = kq * pr;
                    let src0 = src_ptr.add(s_base * 2);
                    let src1 = src_ptr.add((s_base + p) * 2);
                    let src2 = src_ptr.add((s_base + 2 * p) * 2);
                    let src3 = src_ptr.add((s_base + 3 * p) * 2);
                    let src4 = src_ptr.add((s_base + 4 * p) * 2);
                    let dst0 = dst_ptr.add((kq * p) * 2);
                    let dst1 = dst_ptr.add(((kq + q) * p) * 2);
                    let dst2 = dst_ptr.add(((kq + 2 * q) * p) * 2);
                    let dst3 = dst_ptr.add(((kq + 3 * q) * p) * 2);
                    let dst4 = dst_ptr.add(((kq + 4 * q) * p) * 2);

                    let (w1_re, w1_im, w2_re, w2_im, w3_re, w3_im, w4_re, w4_im, ws) = if q == 1 {
                        let z = vdupq_n_f32(0.0);
                        let o = vdupq_n_f32(1.0);
                        (o, z, o, z, o, z, o, z, [Complex32::new(1.0, 0.0); 4])
                    } else {
                        let tw1 = *twiddles.get_unchecked(kq * 4);
                        let tw2 = *twiddles.get_unchecked(kq * 4 + 1);
                        let tw3 = *twiddles.get_unchecked(kq * 4 + 2);
                        let tw4 = *twiddles.get_unchecked(kq * 4 + 3);
                        let (r1, i1) = twiddle_vecs(tw1, INVERSE);
                        let (r2, i2) = twiddle_vecs(tw2, INVERSE);
                        let (r3, i3) = twiddle_vecs(tw3, INVERSE);
                        let (r4, i4) = twiddle_vecs(tw4, INVERSE);
                        let ws = if INVERSE {
                            [tw1.conj(), tw2.conj(), tw3.conj(), tw4.conj()]
                        } else {
                            [tw1, tw2, tw3, tw4]
                        };
                        (r1, i1, r2, i2, r3, i3, r4, i4, ws)
                    };

                    let mut np = 0usize;
                    while np < vec_end {
                        let off = np * 2;
                        let a0 = vld1q_f32(src0.add(off));
                        let raw1 = vld1q_f32(src1.add(off));
                        let raw2 = vld1q_f32(src2.add(off));
                        let raw3 = vld1q_f32(src3.add(off));
                        let raw4 = vld1q_f32(src4.add(off));
                        let (a1, a2, a3, a4) = if q == 1 {
                            (raw1, raw2, raw3, raw4)
                        } else {
                            (
                                cmul_neon(raw1, w1_re, w1_im),
                                cmul_neon(raw2, w2_re, w2_im),
                                cmul_neon(raw3, w3_re, w3_im),
                                cmul_neon(raw4, w4_re, w4_im),
                            )
                        };
                        let t1 = vaddq_f32(a1, a4);
                        let t2 = vaddq_f32(a2, a3);
                        let t3 = vsubq_f32(a1, a4);
                        let t4 = vsubq_f32(a2, a3);
                        let r1 = vfmaq_f32(vfmaq_f32(a0, t1, c1), t2, c2);
                        let r2 = vfmaq_f32(vfmaq_f32(a0, t1, c2), t2, c1);
                        let u1 = vfmaq_f32(vmulq_f32(t3, s1), t4, s2);
                        let u2 = vfmsq_f32(vmulq_f32(t3, s2), t4, s1);
                        let i1 = vmulq_f32(vrev64q_f32(u1), rot_sign);
                        let i2 = vmulq_f32(vrev64q_f32(u2), rot_sign);
                        vst1q_f32(dst0.add(off), vaddq_f32(a0, vaddq_f32(t1, t2)));
                        vst1q_f32(dst1.add(off), vaddq_f32(r1, i1));
                        vst1q_f32(dst2.add(off), vaddq_f32(r2, i2));
                        vst1q_f32(dst3.add(off), vsubq_f32(r2, i2));
                        vst1q_f32(dst4.add(off), vsubq_f32(r1, i1));
                        np += 2;
                    }
                    if np < p {
                        let a0 = *src.get_unchecked(s_base + np);
                        let raw1 = *src.get_unchecked(s_base + p + np);
                        let raw2 = *src.get_unchecked(s_base + 2 * p + np);
                        let raw3 = *src.get_unchecked(s_base + 3 * p + np);
                        let raw4 = *src.get_unchecked(s_base + 4 * p + np);
                        let (a1, a2, a3, a4) = if q == 1 {
                            (raw1, raw2, raw3, raw4)
                        } else {
                            (raw1 * ws[0], raw2 * ws[1], raw3 * ws[2], raw4 * ws[3])
                        };
                        let t1 = a1 + a4;
                        let t2 = a2 + a3;
                        let t3 = a1 - a4;
                        let t4 = a2 - a3;
                        let scale = |z: Complex32, f: f32| Complex32::new(z.re * f, z.im * f);
                        let r1 = a0 + scale(t1, COS_2PI_5_F32) + scale(t2, COS_4PI_5_F32);
                        let r2 = a0 + scale(t1, COS_4PI_5_F32) + scale(t2, COS_2PI_5_F32);
                        let u1 = scale(t3, SIN_2PI_5_F32) + scale(t4, SIN_4PI_5_F32);
                        let u2 = scale(t3, SIN_4PI_5_F32) - scale(t4, SIN_2PI_5_F32);
                        let (i1, i2) = if INVERSE {
                            (Complex32::new(-u1.im, u1.re), Complex32::new(-u2.im, u2.re))
                        } else {
                            (Complex32::new(u1.im, -u1.re), Complex32::new(u2.im, -u2.re))
                        };
                        *dst.get_unchecked_mut(kq * p + np) = a0 + t1 + t2;
                        *dst.get_unchecked_mut((kq + q) * p + np) = r1 + i1;
                        *dst.get_unchecked_mut((kq + 2 * q) * p + np) = r2 + i2;
                        *dst.get_unchecked_mut((kq + 3 * q) * p + np) = r2 - i2;
                        *dst.get_unchecked_mut((kq + 4 * q) * p + np) = r1 - i1;
                    }
                }
                true
            }
            _ => false,
        }
    }
}

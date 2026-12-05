#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

#[cfg(target_arch = "aarch64")]
use crate::Complex32;

#[cfg(target_arch = "aarch64")]
use super::batch8_pack_neon::{Reg4, load8, scale8, store8};
#[cfg(target_arch = "aarch64")]
use super::plan::SmoothPlan1d;

#[cfg(target_arch = "aarch64")]
const SQRT_3_OVER_2: f32 = 0.866_025_4;
#[cfg(target_arch = "aarch64")]
const COS_2PI_5: f32 = 0.309_017;
#[cfg(target_arch = "aarch64")]
const COS_4PI_5: f32 = -0.809_017;
#[cfg(target_arch = "aarch64")]
const SIN_2PI_5: f32 = 0.951_056_5;
#[cfg(target_arch = "aarch64")]
const SIN_4PI_5: f32 = 0.587_785_24;

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn add8(a: Reg4, b: Reg4) -> Reg4 {
    // SAFETY: Caller is inside `#[cfg(target_arch = "aarch64")]`.
    unsafe {
        (
            vaddq_f32(a.0, b.0),
            vaddq_f32(a.1, b.1),
            vaddq_f32(a.2, b.2),
            vaddq_f32(a.3, b.3),
        )
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn sub8(a: Reg4, b: Reg4) -> Reg4 {
    // SAFETY: Caller is inside `#[cfg(target_arch = "aarch64")]`.
    unsafe {
        (
            vsubq_f32(a.0, b.0),
            vsubq_f32(a.1, b.1),
            vsubq_f32(a.2, b.2),
            vsubq_f32(a.3, b.3),
        )
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn mul_tw8<const INVERSE: bool>(a: Reg4, tw: Complex32) -> Reg4 {
    // SAFETY: Caller is inside `#[cfg(target_arch = "aarch64")]`.
    unsafe {
        let wre = vdupq_n_f32(tw.re);
        let wim = vdupq_n_f32(if INVERSE { -tw.im } else { tw.im });
        (
            vfmsq_f32(vmulq_f32(a.0, wre), a.1, wim),
            vfmaq_f32(vmulq_f32(a.1, wre), a.0, wim),
            vfmsq_f32(vmulq_f32(a.2, wre), a.3, wim),
            vfmaq_f32(vmulq_f32(a.3, wre), a.2, wim),
        )
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn rot8<const INVERSE: bool>(a: Reg4) -> Reg4 {
    // SAFETY: Caller is inside `#[cfg(target_arch = "aarch64")]`.
    unsafe {
        if INVERSE {
            (vnegq_f32(a.1), a.0, vnegq_f32(a.3), a.2)
        } else {
            (a.1, vnegq_f32(a.0), a.3, vnegq_f32(a.2))
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[allow(clippy::needless_range_loop)]
unsafe fn stockham_stage_soa8<const INVERSE: bool>(
    src: &[f32],
    dst: &mut [f32],
    q: usize,
    r: usize,
    p: usize,
    twiddles: &[Complex32],
) {
    let pr = p * r;
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    unsafe {
        match r {
            2 => {
                for kq in 0..q {
                    let sb = kq * pr;
                    let db0 = kq * p;
                    let db1 = (kq + q) * p;
                    if q == 1 {
                        for np in 0..p {
                            let a0 = load8(sp, sb + np);
                            let a1 = load8(sp, sb + p + np);
                            store8(dp, db0 + np, add8(a0, a1));
                            store8(dp, db1 + np, sub8(a0, a1));
                        }
                    } else {
                        let tw = twiddles[kq];
                        for np in 0..p {
                            let a0 = load8(sp, sb + np);
                            let a1 = mul_tw8::<INVERSE>(load8(sp, sb + p + np), tw);
                            store8(dp, db0 + np, add8(a0, a1));
                            store8(dp, db1 + np, sub8(a0, a1));
                        }
                    }
                }
            }
            3 => {
                let half = vdupq_n_f32(0.5);
                let s32 = vdupq_n_f32(SQRT_3_OVER_2);
                for kq in 0..q {
                    let sb = kq * pr;
                    let db0 = kq * p;
                    let db1 = (kq + q) * p;
                    let db2 = (kq + 2 * q) * p;
                    for np in 0..p {
                        let a0 = load8(sp, sb + np);
                        let raw1 = load8(sp, sb + p + np);
                        let raw2 = load8(sp, sb + 2 * p + np);
                        let (a1, a2) = if q == 1 {
                            (raw1, raw2)
                        } else {
                            (
                                mul_tw8::<INVERSE>(raw1, twiddles[kq * 2]),
                                mul_tw8::<INVERSE>(raw2, twiddles[kq * 2 + 1]),
                            )
                        };
                        let t1 = add8(a1, a2);
                        let t2 = sub8(a1, a2);
                        let m1 = sub8(a0, scale8(t1, half));
                        let m2 = scale8(rot8::<INVERSE>(t2), s32);
                        store8(dp, db0 + np, add8(a0, t1));
                        store8(dp, db1 + np, add8(m1, m2));
                        store8(dp, db2 + np, sub8(m1, m2));
                    }
                }
            }
            4 => {
                for kq in 0..q {
                    let sb = kq * pr;
                    let db0 = kq * p;
                    let db1 = (kq + q) * p;
                    let db2 = (kq + 2 * q) * p;
                    let db3 = (kq + 3 * q) * p;
                    if q == 1 {
                        for np in 0..p {
                            let a0 = load8(sp, sb + np);
                            let a1 = load8(sp, sb + p + np);
                            let a2 = load8(sp, sb + 2 * p + np);
                            let a3 = load8(sp, sb + 3 * p + np);
                            let s0 = add8(a0, a2);
                            let d0 = sub8(a0, a2);
                            let s1 = add8(a1, a3);
                            let d1_rot = rot8::<INVERSE>(sub8(a1, a3));
                            store8(dp, db0 + np, add8(s0, s1));
                            store8(dp, db1 + np, add8(d0, d1_rot));
                            store8(dp, db2 + np, sub8(s0, s1));
                            store8(dp, db3 + np, sub8(d0, d1_rot));
                        }
                    } else {
                        let tw1 = twiddles[kq * 3];
                        let tw2 = twiddles[kq * 3 + 1];
                        let tw3 = twiddles[kq * 3 + 2];
                        for np in 0..p {
                            let a0 = load8(sp, sb + np);
                            let a1 = mul_tw8::<INVERSE>(load8(sp, sb + p + np), tw1);
                            let a2 = mul_tw8::<INVERSE>(load8(sp, sb + 2 * p + np), tw2);
                            let a3 = mul_tw8::<INVERSE>(load8(sp, sb + 3 * p + np), tw3);
                            let s0 = add8(a0, a2);
                            let d0 = sub8(a0, a2);
                            let s1 = add8(a1, a3);
                            let d1_rot = rot8::<INVERSE>(sub8(a1, a3));
                            store8(dp, db0 + np, add8(s0, s1));
                            store8(dp, db1 + np, add8(d0, d1_rot));
                            store8(dp, db2 + np, sub8(s0, s1));
                            store8(dp, db3 + np, sub8(d0, d1_rot));
                        }
                    }
                }
            }
            5 => {
                let c1 = vdupq_n_f32(COS_2PI_5);
                let c2 = vdupq_n_f32(COS_4PI_5);
                let s1 = vdupq_n_f32(SIN_2PI_5);
                let s2 = vdupq_n_f32(SIN_4PI_5);
                for kq in 0..q {
                    let sb = kq * pr;
                    let db0 = kq * p;
                    let db1 = (kq + q) * p;
                    let db2 = (kq + 2 * q) * p;
                    let db3 = (kq + 3 * q) * p;
                    let db4 = (kq + 4 * q) * p;
                    for np in 0..p {
                        let a0 = load8(sp, sb + np);
                        let raw1 = load8(sp, sb + p + np);
                        let raw2 = load8(sp, sb + 2 * p + np);
                        let raw3 = load8(sp, sb + 3 * p + np);
                        let raw4 = load8(sp, sb + 4 * p + np);
                        let (a1, a2, a3, a4) = if q == 1 {
                            (raw1, raw2, raw3, raw4)
                        } else {
                            (
                                mul_tw8::<INVERSE>(raw1, twiddles[kq * 4]),
                                mul_tw8::<INVERSE>(raw2, twiddles[kq * 4 + 1]),
                                mul_tw8::<INVERSE>(raw3, twiddles[kq * 4 + 2]),
                                mul_tw8::<INVERSE>(raw4, twiddles[kq * 4 + 3]),
                            )
                        };
                        let t1 = add8(a1, a4);
                        let t2 = add8(a2, a3);
                        let t3 = sub8(a1, a4);
                        let t4 = sub8(a2, a3);
                        let r1 = add8(a0, add8(scale8(t1, c1), scale8(t2, c2)));
                        let r2 = add8(a0, add8(scale8(t1, c2), scale8(t2, c1)));
                        let u1 = add8(scale8(t3, s1), scale8(t4, s2));
                        let u2 = sub8(scale8(t3, s2), scale8(t4, s1));
                        let i1 = rot8::<INVERSE>(u1);
                        let i2 = rot8::<INVERSE>(u2);
                        store8(dp, db0 + np, add8(a0, add8(t1, t2)));
                        store8(dp, db1 + np, add8(r1, i1));
                        store8(dp, db2 + np, add8(r2, i2));
                        store8(dp, db3 + np, sub8(r2, i2));
                        store8(dp, db4 + np, sub8(r1, i1));
                    }
                }
            }
            _ => unreachable!("only radices 2, 3, 4, 5 are scheduled"),
        }
    }
}

/// Executes 8 parallel 1D Stockham FFTs in SoA format (`16 * n` `f32` elements in `buf_a`).
/// Returns `true` if final output resides in `buf_a`, `false` if it resides in `buf_b`.
#[cfg(target_arch = "aarch64")]
pub(super) unsafe fn smooth_fft_soa8_neon(
    buf_a: &mut [f32],
    buf_b: &mut [f32],
    plan: &SmoothPlan1d<Complex32>,
    inverse: bool,
) -> bool {
    let n = plan.len;
    if n <= 1 {
        return true;
    }
    unsafe {
        for (idx, stage) in plan.stages.iter().enumerate() {
            if (idx & 1) == 0 {
                if inverse {
                    stockham_stage_soa8::<true>(
                        buf_a,
                        buf_b,
                        stage.q,
                        stage.r,
                        stage.p,
                        &stage.twiddles,
                    );
                } else {
                    stockham_stage_soa8::<false>(
                        buf_a,
                        buf_b,
                        stage.q,
                        stage.r,
                        stage.p,
                        &stage.twiddles,
                    );
                }
            } else if inverse {
                stockham_stage_soa8::<true>(
                    buf_b,
                    buf_a,
                    stage.q,
                    stage.r,
                    stage.p,
                    &stage.twiddles,
                );
            } else {
                stockham_stage_soa8::<false>(
                    buf_b,
                    buf_a,
                    stage.q,
                    stage.r,
                    stage.p,
                    &stage.twiddles,
                );
            }
        }
    }
    (plan.stages.len() & 1) == 0
}

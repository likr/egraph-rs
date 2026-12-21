use super::plan::{SmoothComplex, SmoothPlan1d, StagePlan};

const SQRT_3_OVER_2: f64 = 0.866_025_403_784_438_6;
const COS_2PI_5: f64 = 0.309_016_994_374_947_45;
const COS_4PI_5: f64 = -0.809_016_994_374_947_5;
const SIN_2PI_5: f64 = 0.951_056_516_295_153_5;
const SIN_4PI_5: f64 = 0.587_785_252_292_473_1;

#[inline]
fn stockham_stage<C: SmoothComplex, const INVERSE: bool>(
    src: &[C],
    dst: &mut [C],
    stage: &StagePlan<C>,
) {
    let q = stage.q;
    let r = stage.r;
    let p = stage.p;
    let pr = p * r;
    let twiddles = &stage.twiddles;

    match r {
        2 => {
            for kq in 0..q {
                let src_base = kq * pr;
                let dst_b0 = kq * p;
                let dst_b1 = (kq + q) * p;
                let w1 = twiddles
                    .get(kq)
                    .filter(|_| q > 1)
                    .map(|&tw| if INVERSE { tw.conj() } else { tw });
                for np in 0..p {
                    let a0 = src[src_base + np];
                    let raw1 = src[src_base + p + np];
                    let a1 = match w1 {
                        Some(w) => raw1 * w,
                        None => raw1,
                    };
                    dst[dst_b0 + np] = a0 + a1;
                    dst[dst_b1 + np] = a0 - a1;
                }
            }
        }
        3 => {
            for kq in 0..q {
                let src_base = kq * pr;
                let dst_b0 = kq * p;
                let dst_b1 = (kq + q) * p;
                let dst_b2 = (kq + 2 * q) * p;
                let ws = if q == 1 {
                    None
                } else {
                    let t1 = twiddles[kq * 2];
                    let t2 = twiddles[kq * 2 + 1];
                    Some(if INVERSE {
                        (t1.conj(), t2.conj())
                    } else {
                        (t1, t2)
                    })
                };
                for np in 0..p {
                    let a0 = src[src_base + np];
                    let raw1 = src[src_base + p + np];
                    let raw2 = src[src_base + 2 * p + np];
                    let (a1, a2) = match ws {
                        Some((w1, w2)) => (raw1 * w1, raw2 * w2),
                        None => (raw1, raw2),
                    };
                    let t1 = a1 + a2;
                    let t2 = a1 - a2;
                    let m1 = a0 - t1.scale_f64(0.5);
                    let m2 = (if INVERSE { t2.rot_inv() } else { t2.rot_fwd() })
                        .scale_f64(SQRT_3_OVER_2);
                    dst[dst_b0 + np] = a0 + t1;
                    dst[dst_b1 + np] = m1 + m2;
                    dst[dst_b2 + np] = m1 - m2;
                }
            }
        }
        4 => {
            for kq in 0..q {
                let src_base = kq * pr;
                let dst_b0 = kq * p;
                let dst_b1 = (kq + q) * p;
                let dst_b2 = (kq + 2 * q) * p;
                let dst_b3 = (kq + 3 * q) * p;
                let ws = if q == 1 {
                    None
                } else {
                    let t1 = twiddles[kq * 3];
                    let t2 = twiddles[kq * 3 + 1];
                    let t3 = twiddles[kq * 3 + 2];
                    Some(if INVERSE {
                        (t1.conj(), t2.conj(), t3.conj())
                    } else {
                        (t1, t2, t3)
                    })
                };
                for np in 0..p {
                    let a0 = src[src_base + np];
                    let raw1 = src[src_base + p + np];
                    let raw2 = src[src_base + 2 * p + np];
                    let raw3 = src[src_base + 3 * p + np];
                    let (a1, a2, a3) = match ws {
                        Some((w1, w2, w3)) => (raw1 * w1, raw2 * w2, raw3 * w3),
                        None => (raw1, raw2, raw3),
                    };
                    let s0 = a0 + a2;
                    let d0 = a0 - a2;
                    let s1 = a1 + a3;
                    let d1 = a1 - a3;
                    let d1_rot = if INVERSE { d1.rot_inv() } else { d1.rot_fwd() };
                    dst[dst_b0 + np] = s0 + s1;
                    dst[dst_b1 + np] = d0 + d1_rot;
                    dst[dst_b2 + np] = s0 - s1;
                    dst[dst_b3 + np] = d0 - d1_rot;
                }
            }
        }
        5 => {
            for kq in 0..q {
                let src_base = kq * pr;
                let dst_b0 = kq * p;
                let dst_b1 = (kq + q) * p;
                let dst_b2 = (kq + 2 * q) * p;
                let dst_b3 = (kq + 3 * q) * p;
                let dst_b4 = (kq + 4 * q) * p;
                let ws = if q == 1 {
                    None
                } else {
                    let t1 = twiddles[kq * 4];
                    let t2 = twiddles[kq * 4 + 1];
                    let t3 = twiddles[kq * 4 + 2];
                    let t4 = twiddles[kq * 4 + 3];
                    Some(if INVERSE {
                        (t1.conj(), t2.conj(), t3.conj(), t4.conj())
                    } else {
                        (t1, t2, t3, t4)
                    })
                };
                for np in 0..p {
                    let a0 = src[src_base + np];
                    let raw1 = src[src_base + p + np];
                    let raw2 = src[src_base + 2 * p + np];
                    let raw3 = src[src_base + 3 * p + np];
                    let raw4 = src[src_base + 4 * p + np];
                    let (a1, a2, a3, a4) = match ws {
                        Some((w1, w2, w3, w4)) => (raw1 * w1, raw2 * w2, raw3 * w3, raw4 * w4),
                        None => (raw1, raw2, raw3, raw4),
                    };
                    let t1 = a1 + a4;
                    let t2 = a2 + a3;
                    let t3 = a1 - a4;
                    let t4 = a2 - a3;
                    let r1 = a0 + t1.scale_f64(COS_2PI_5) + t2.scale_f64(COS_4PI_5);
                    let r2 = a0 + t1.scale_f64(COS_4PI_5) + t2.scale_f64(COS_2PI_5);
                    let u1 = t3.scale_f64(SIN_2PI_5) + t4.scale_f64(SIN_4PI_5);
                    let u2 = t3.scale_f64(SIN_4PI_5) - t4.scale_f64(SIN_2PI_5);
                    let i1 = if INVERSE { u1.rot_inv() } else { u1.rot_fwd() };
                    let i2 = if INVERSE { u2.rot_inv() } else { u2.rot_fwd() };
                    dst[dst_b0 + np] = a0 + t1 + t2;
                    dst[dst_b1 + np] = r1 + i1;
                    dst[dst_b2 + np] = r2 + i2;
                    dst[dst_b3 + np] = r2 - i2;
                    dst[dst_b4 + np] = r1 - i1;
                }
            }
        }
        _ => unreachable!("only radices 2, 3, 4, 5 are scheduled"),
    }
}

pub(super) fn smooth_fft_1d_dispatched<C: SmoothComplex + 'static>(
    data: &mut [C],
    scratch: &mut [C],
    plan: &SmoothPlan1d<C>,
    inverse: bool,
) {
    let n = plan.len;
    if n <= 1 {
        return;
    }
    let work_scratch = &mut scratch[..n];
    for (idx, stage) in plan.stages.iter().enumerate() {
        if idx % 2 == 0 {
            if inverse {
                stockham_stage::<C, true>(data, work_scratch, stage);
            } else {
                stockham_stage::<C, false>(data, work_scratch, stage);
            }
        } else if inverse {
            stockham_stage::<C, true>(work_scratch, data, stage);
        } else {
            stockham_stage::<C, false>(work_scratch, data, stage);
        }
    }
    if plan.stages.len() % 2 == 1 {
        data.copy_from_slice(work_scratch);
    }
    if inverse {
        for val in data.iter_mut() {
            *val = val.scale_inv_n(n);
        }
    }
}

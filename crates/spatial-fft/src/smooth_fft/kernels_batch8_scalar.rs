use crate::Complex32;

use super::kernels_batch8::Batch8Bufs;
use super::plan::{SmoothPlan1d, StagePlan};

const SQRT_3_OVER_2: f32 = 0.866_025_4;
const COS_2PI_5: f32 = 0.309_017;
const COS_4PI_5: f32 = -0.809_017;
const SIN_2PI_5: f32 = 0.951_056_54;
const SIN_4PI_5: f32 = 0.587_785_24;

#[inline(always)]
fn mul_tw<const INVERSE: bool>(
    ar: [f32; 8],
    ai: [f32; 8],
    wr: f32,
    wi: f32,
) -> ([f32; 8], [f32; 8]) {
    let mut rr = [0.0_f32; 8];
    let mut ri = [0.0_f32; 8];
    let eff_wi = if INVERSE { -wi } else { wi };
    for l in 0..8 {
        rr[l] = ar[l] * wr - ai[l] * eff_wi;
        ri[l] = ar[l] * eff_wi + ai[l] * wr;
    }
    (rr, ri)
}

#[inline(always)]
fn add8(a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
    std::array::from_fn(|l| a[l] + b[l])
}

#[inline(always)]
fn sub8(a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
    std::array::from_fn(|l| a[l] - b[l])
}

#[inline(always)]
fn scale8(a: [f32; 8], s: f32) -> [f32; 8] {
    std::array::from_fn(|l| a[l] * s)
}

fn stockham_stage_batch8<const INVERSE: bool>(
    sr: &[[f32; 8]],
    si: &[[f32; 8]],
    dr: &mut [[f32; 8]],
    di: &mut [[f32; 8]],
    stage: &StagePlan<Complex32>,
) {
    let q = stage.q;
    let r = stage.r;
    let p = stage.p;
    let pr = p * r;
    let twiddles = &stage.twiddles;

    match r {
        2 => {
            for kq in 0..q {
                let sb = kq * pr;
                let db0 = kq * p;
                let db1 = (kq + q) * p;
                let w1 = twiddles.get(kq).copied().filter(|_| q > 1);
                for np in 0..p {
                    let (a0r, a0i) = (sr[sb + np], si[sb + np]);
                    let (raw1r, raw1i) = (sr[sb + p + np], si[sb + p + np]);
                    let (a1r, a1i) = match w1 {
                        Some(w) => mul_tw::<INVERSE>(raw1r, raw1i, w.re, w.im),
                        None => (raw1r, raw1i),
                    };
                    dr[db0 + np] = add8(a0r, a1r);
                    di[db0 + np] = add8(a0i, a1i);
                    dr[db1 + np] = sub8(a0r, a1r);
                    di[db1 + np] = sub8(a0i, a1i);
                }
            }
        }
        3 => {
            for kq in 0..q {
                let sb = kq * pr;
                let db0 = kq * p;
                let db1 = (kq + q) * p;
                let db2 = (kq + 2 * q) * p;
                let ws = (q > 1).then(|| (twiddles[kq * 2], twiddles[kq * 2 + 1]));
                for np in 0..p {
                    let (a0r, a0i) = (sr[sb + np], si[sb + np]);
                    let (r1r, r1i) = (sr[sb + p + np], si[sb + p + np]);
                    let (r2r, r2i) = (sr[sb + 2 * p + np], si[sb + 2 * p + np]);
                    let ((a1r, a1i), (a2r, a2i)) = match ws {
                        Some((w1, w2)) => (
                            mul_tw::<INVERSE>(r1r, r1i, w1.re, w1.im),
                            mul_tw::<INVERSE>(r2r, r2i, w2.re, w2.im),
                        ),
                        None => ((r1r, r1i), (r2r, r2i)),
                    };
                    let t1r = add8(a1r, a2r);
                    let t1i = add8(a1i, a2i);
                    let t2r = sub8(a1r, a2r);
                    let t2i = sub8(a1i, a2i);
                    let m1r = sub8(a0r, scale8(t1r, 0.5));
                    let m1i = sub8(a0i, scale8(t1i, 0.5));
                    let (m2r, m2i) = if INVERSE {
                        (scale8(t2i, -SQRT_3_OVER_2), scale8(t2r, SQRT_3_OVER_2))
                    } else {
                        (scale8(t2i, SQRT_3_OVER_2), scale8(t2r, -SQRT_3_OVER_2))
                    };
                    dr[db0 + np] = add8(a0r, t1r);
                    di[db0 + np] = add8(a0i, t1i);
                    dr[db1 + np] = add8(m1r, m2r);
                    di[db1 + np] = add8(m1i, m2i);
                    dr[db2 + np] = sub8(m1r, m2r);
                    di[db2 + np] = sub8(m1i, m2i);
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
                let ws =
                    (q > 1).then(|| (twiddles[kq * 3], twiddles[kq * 3 + 1], twiddles[kq * 3 + 2]));
                for np in 0..p {
                    let (a0r, a0i) = (sr[sb + np], si[sb + np]);
                    let (r1r, r1i) = (sr[sb + p + np], si[sb + p + np]);
                    let (r2r, r2i) = (sr[sb + 2 * p + np], si[sb + 2 * p + np]);
                    let (r3r, r3i) = (sr[sb + 3 * p + np], si[sb + 3 * p + np]);
                    let ((a1r, a1i), (a2r, a2i), (a3r, a3i)) = match ws {
                        Some((w1, w2, w3)) => (
                            mul_tw::<INVERSE>(r1r, r1i, w1.re, w1.im),
                            mul_tw::<INVERSE>(r2r, r2i, w2.re, w2.im),
                            mul_tw::<INVERSE>(r3r, r3i, w3.re, w3.im),
                        ),
                        None => ((r1r, r1i), (r2r, r2i), (r3r, r3i)),
                    };
                    let s0r = add8(a0r, a2r);
                    let s0i = add8(a0i, a2i);
                    let d0r = sub8(a0r, a2r);
                    let d0i = sub8(a0i, a2i);
                    let s1r = add8(a1r, a3r);
                    let s1i = add8(a1i, a3i);
                    let d1r = sub8(a1r, a3r);
                    let d1i = sub8(a1i, a3i);
                    let (rot_r, rot_i) = if INVERSE {
                        (scale8(d1i, -1.0), d1r)
                    } else {
                        (d1i, scale8(d1r, -1.0))
                    };
                    dr[db0 + np] = add8(s0r, s1r);
                    di[db0 + np] = add8(s0i, s1i);
                    dr[db1 + np] = add8(d0r, rot_r);
                    di[db1 + np] = add8(d0i, rot_i);
                    dr[db2 + np] = sub8(s0r, s1r);
                    di[db2 + np] = sub8(s0i, s1i);
                    dr[db3 + np] = sub8(d0r, rot_r);
                    di[db3 + np] = sub8(d0i, rot_i);
                }
            }
        }
        5 => {
            for kq in 0..q {
                let sb = kq * pr;
                let db0 = kq * p;
                let db1 = (kq + q) * p;
                let db2 = (kq + 2 * q) * p;
                let db3 = (kq + 3 * q) * p;
                let db4 = (kq + 4 * q) * p;
                let ws = (q > 1).then(|| {
                    (
                        twiddles[kq * 4],
                        twiddles[kq * 4 + 1],
                        twiddles[kq * 4 + 2],
                        twiddles[kq * 4 + 3],
                    )
                });
                for np in 0..p {
                    let (a0r, a0i) = (sr[sb + np], si[sb + np]);
                    let (r1r, r1i) = (sr[sb + p + np], si[sb + p + np]);
                    let (r2r, r2i) = (sr[sb + 2 * p + np], si[sb + 2 * p + np]);
                    let (r3r, r3i) = (sr[sb + 3 * p + np], si[sb + 3 * p + np]);
                    let (r4r, r4i) = (sr[sb + 4 * p + np], si[sb + 4 * p + np]);
                    let ((a1r, a1i), (a2r, a2i), (a3r, a3i), (a4r, a4i)) = match ws {
                        Some((w1, w2, w3, w4)) => (
                            mul_tw::<INVERSE>(r1r, r1i, w1.re, w1.im),
                            mul_tw::<INVERSE>(r2r, r2i, w2.re, w2.im),
                            mul_tw::<INVERSE>(r3r, r3i, w3.re, w3.im),
                            mul_tw::<INVERSE>(r4r, r4i, w4.re, w4.im),
                        ),
                        None => ((r1r, r1i), (r2r, r2i), (r3r, r3i), (r4r, r4i)),
                    };
                    let t1r = add8(a1r, a4r);
                    let t1i = add8(a1i, a4i);
                    let t2r = add8(a2r, a3r);
                    let t2i = add8(a2i, a3i);
                    let t3r = sub8(a1r, a4r);
                    let t3i = sub8(a1i, a4i);
                    let t4r = sub8(a2r, a3r);
                    let t4i = sub8(a2i, a3i);
                    let c1r = add8(a0r, add8(scale8(t1r, COS_2PI_5), scale8(t2r, COS_4PI_5)));
                    let c1i = add8(a0i, add8(scale8(t1i, COS_2PI_5), scale8(t2i, COS_4PI_5)));
                    let c2r = add8(a0r, add8(scale8(t1r, COS_4PI_5), scale8(t2r, COS_2PI_5)));
                    let c2i = add8(a0i, add8(scale8(t1i, COS_4PI_5), scale8(t2i, COS_2PI_5)));
                    let u1r = add8(scale8(t3r, SIN_2PI_5), scale8(t4r, SIN_4PI_5));
                    let u1i = add8(scale8(t3i, SIN_2PI_5), scale8(t4i, SIN_4PI_5));
                    let u2r = sub8(scale8(t3r, SIN_4PI_5), scale8(t4r, SIN_2PI_5));
                    let u2i = sub8(scale8(t3i, SIN_4PI_5), scale8(t4i, SIN_2PI_5));
                    let ((i1r, i1i), (i2r, i2i)) = if INVERSE {
                        ((scale8(u1i, -1.0), u1r), (scale8(u2i, -1.0), u2r))
                    } else {
                        ((u1i, scale8(u1r, -1.0)), (u2i, scale8(u2r, -1.0)))
                    };
                    dr[db0 + np] = add8(a0r, add8(t1r, t2r));
                    di[db0 + np] = add8(a0i, add8(t1i, t2i));
                    dr[db1 + np] = add8(c1r, i1r);
                    di[db1 + np] = add8(c1i, i1i);
                    dr[db2 + np] = add8(c2r, i2r);
                    di[db2 + np] = add8(c2i, i2i);
                    dr[db3 + np] = sub8(c2r, i2r);
                    di[db3 + np] = sub8(c2i, i2i);
                    dr[db4 + np] = sub8(c1r, i1r);
                    di[db4 + np] = sub8(c1i, i1i);
                }
            }
        }
        _ => unreachable!("only radices 2, 3, 4, 5 are scheduled"),
    }
}

pub(super) fn fft_1d_batch8_f32(
    batch: &mut Batch8Bufs,
    plan: &SmoothPlan1d<Complex32>,
    inverse: bool,
) {
    let n = plan.len;
    if n <= 1 {
        return;
    }
    let br = &mut batch.re[..n];
    let bi = &mut batch.im[..n];
    let sr = &mut batch.scr_re[..n];
    let si = &mut batch.scr_im[..n];
    for (idx, stage) in plan.stages.iter().enumerate() {
        if idx.is_multiple_of(2) {
            if inverse {
                stockham_stage_batch8::<true>(br, bi, sr, si, stage);
            } else {
                stockham_stage_batch8::<false>(br, bi, sr, si, stage);
            }
        } else if inverse {
            stockham_stage_batch8::<true>(sr, si, br, bi, stage);
        } else {
            stockham_stage_batch8::<false>(sr, si, br, bi, stage);
        }
    }
    if plan.stages.len() % 2 == 1 {
        br.copy_from_slice(sr);
        bi.copy_from_slice(si);
    }
    if inverse {
        let inv_n = 1.0_f32 / (n as f32);
        for k in 0..n {
            br[k] = scale8(br[k], inv_n);
            bi[k] = scale8(bi[k], inv_n);
        }
    }
}

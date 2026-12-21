use crate::{Complex32, Complex64};

use super::kernels_batch8::Batch8Bufs;
use super::plan::{SmoothComplex, SmoothPlan1d, StagePlan};

pub(super) trait Batch8Float: Copy + Default + 'static {
    const ZERO: Self;
    const HALF: Self;
    const SQRT_3_OVER_2: Self;
    const COS_2PI_5: Self;
    const COS_4PI_5: Self;
    const SIN_2PI_5: Self;
    const SIN_4PI_5: Self;
    type Complex: SmoothComplex;

    fn inv_n(n: usize) -> Self;
    fn complex_parts(c: Self::Complex) -> (Self, Self);
    fn make_complex(re: Self, im: Self) -> Self::Complex;
    fn add8(a: [Self; 8], b: [Self; 8]) -> [Self; 8];
    fn sub8(a: [Self; 8], b: [Self; 8]) -> [Self; 8];
    fn scale8(a: [Self; 8], s: Self) -> [Self; 8];
    fn neg8(a: [Self; 8]) -> [Self; 8];
    fn mul_tw<const INVERSE: bool>(
        ar: [Self; 8],
        ai: [Self; 8],
        wr: Self,
        wi: Self,
    ) -> ([Self; 8], [Self; 8]);
}

impl Batch8Float for f32 {
    const ZERO: Self = 0.0;
    const HALF: Self = 0.5;
    const SQRT_3_OVER_2: Self = 0.866_025_4;
    const COS_2PI_5: Self = 0.309_017;
    const COS_4PI_5: Self = -0.809_017;
    const SIN_2PI_5: Self = 0.951_056_54;
    const SIN_4PI_5: Self = 0.587_785_24;
    type Complex = Complex32;

    #[inline(always)]
    fn inv_n(n: usize) -> Self {
        1.0_f32 / (n as f32)
    }

    #[inline(always)]
    fn complex_parts(c: Self::Complex) -> (Self, Self) {
        (c.re, c.im)
    }

    #[inline(always)]
    fn make_complex(re: Self, im: Self) -> Self::Complex {
        Complex32::new(re, im)
    }

    #[inline(always)]
    fn add8(a: [Self; 8], b: [Self; 8]) -> [Self; 8] {
        std::array::from_fn(|l| a[l] + b[l])
    }

    #[inline(always)]
    fn sub8(a: [Self; 8], b: [Self; 8]) -> [Self; 8] {
        std::array::from_fn(|l| a[l] - b[l])
    }

    #[inline(always)]
    fn scale8(a: [Self; 8], s: Self) -> [Self; 8] {
        std::array::from_fn(|l| a[l] * s)
    }

    #[inline(always)]
    fn neg8(a: [Self; 8]) -> [Self; 8] {
        std::array::from_fn(|l| -a[l])
    }

    #[inline(always)]
    fn mul_tw<const INVERSE: bool>(
        ar: [Self; 8],
        ai: [Self; 8],
        wr: Self,
        wi: Self,
    ) -> ([Self; 8], [Self; 8]) {
        let mut rr = [0.0_f32; 8];
        let mut ri = [0.0_f32; 8];
        let eff_wi = if INVERSE { -wi } else { wi };
        for l in 0..8 {
            rr[l] = ar[l] * wr - ai[l] * eff_wi;
            ri[l] = ar[l] * eff_wi + ai[l] * wr;
        }
        (rr, ri)
    }
}

impl Batch8Float for f64 {
    const ZERO: Self = 0.0;
    const HALF: Self = 0.5;
    const SQRT_3_OVER_2: Self = 0.866_025_403_784_438_6;
    const COS_2PI_5: Self = 0.309_016_994_374_947_45;
    const COS_4PI_5: Self = -0.809_016_994_374_947_5;
    const SIN_2PI_5: Self = 0.951_056_516_295_153_5;
    const SIN_4PI_5: Self = 0.587_785_252_292_473_1;
    type Complex = Complex64;

    #[inline(always)]
    fn inv_n(n: usize) -> Self {
        1.0_f64 / (n as f64)
    }

    #[inline(always)]
    fn complex_parts(c: Self::Complex) -> (Self, Self) {
        (c.re, c.im)
    }

    #[inline(always)]
    fn make_complex(re: Self, im: Self) -> Self::Complex {
        Complex64::new(re, im)
    }

    #[inline(always)]
    fn add8(a: [Self; 8], b: [Self; 8]) -> [Self; 8] {
        std::array::from_fn(|l| a[l] + b[l])
    }

    #[inline(always)]
    fn sub8(a: [Self; 8], b: [Self; 8]) -> [Self; 8] {
        std::array::from_fn(|l| a[l] - b[l])
    }

    #[inline(always)]
    fn scale8(a: [Self; 8], s: Self) -> [Self; 8] {
        std::array::from_fn(|l| a[l] * s)
    }

    #[inline(always)]
    fn neg8(a: [Self; 8]) -> [Self; 8] {
        std::array::from_fn(|l| -a[l])
    }

    #[inline(always)]
    fn mul_tw<const INVERSE: bool>(
        ar: [Self; 8],
        ai: [Self; 8],
        wr: Self,
        wi: Self,
    ) -> ([Self; 8], [Self; 8]) {
        let mut rr = [0.0_f64; 8];
        let mut ri = [0.0_f64; 8];
        let eff_wi = if INVERSE { -wi } else { wi };
        for l in 0..8 {
            rr[l] = ar[l] * wr - ai[l] * eff_wi;
            ri[l] = ar[l] * eff_wi + ai[l] * wr;
        }
        (rr, ri)
    }
}

fn stockham_stage_batch8<T: Batch8Float, const INVERSE: bool>(
    sr: &[[T; 8]],
    si: &[[T; 8]],
    dr: &mut [[T; 8]],
    di: &mut [[T; 8]],
    stage: &StagePlan<T::Complex>,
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
                        Some(w) => {
                            let (wr, wi) = T::complex_parts(w);
                            T::mul_tw::<INVERSE>(raw1r, raw1i, wr, wi)
                        }
                        None => (raw1r, raw1i),
                    };
                    dr[db0 + np] = T::add8(a0r, a1r);
                    di[db0 + np] = T::add8(a0i, a1i);
                    dr[db1 + np] = T::sub8(a0r, a1r);
                    di[db1 + np] = T::sub8(a0i, a1i);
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
                        Some((w1, w2)) => {
                            let (w1r, w1i) = T::complex_parts(w1);
                            let (w2r, w2i) = T::complex_parts(w2);
                            (
                                T::mul_tw::<INVERSE>(r1r, r1i, w1r, w1i),
                                T::mul_tw::<INVERSE>(r2r, r2i, w2r, w2i),
                            )
                        }
                        None => ((r1r, r1i), (r2r, r2i)),
                    };
                    let t1r = T::add8(a1r, a2r);
                    let t1i = T::add8(a1i, a2i);
                    let t2r = T::sub8(a1r, a2r);
                    let t2i = T::sub8(a1i, a2i);
                    let m1r = T::sub8(a0r, T::scale8(t1r, T::HALF));
                    let m1i = T::sub8(a0i, T::scale8(t1i, T::HALF));
                    let (m2r, m2i) = if INVERSE {
                        (
                            T::neg8(T::scale8(t2i, T::SQRT_3_OVER_2)),
                            T::scale8(t2r, T::SQRT_3_OVER_2),
                        )
                    } else {
                        (
                            T::scale8(t2i, T::SQRT_3_OVER_2),
                            T::neg8(T::scale8(t2r, T::SQRT_3_OVER_2)),
                        )
                    };
                    dr[db0 + np] = T::add8(a0r, t1r);
                    di[db0 + np] = T::add8(a0i, t1i);
                    dr[db1 + np] = T::add8(m1r, m2r);
                    di[db1 + np] = T::add8(m1i, m2i);
                    dr[db2 + np] = T::sub8(m1r, m2r);
                    di[db2 + np] = T::sub8(m1i, m2i);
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
                        Some((w1, w2, w3)) => {
                            let (w1r, w1i) = T::complex_parts(w1);
                            let (w2r, w2i) = T::complex_parts(w2);
                            let (w3r, w3i) = T::complex_parts(w3);
                            (
                                T::mul_tw::<INVERSE>(r1r, r1i, w1r, w1i),
                                T::mul_tw::<INVERSE>(r2r, r2i, w2r, w2i),
                                T::mul_tw::<INVERSE>(r3r, r3i, w3r, w3i),
                            )
                        }
                        None => ((r1r, r1i), (r2r, r2i), (r3r, r3i)),
                    };
                    let s0r = T::add8(a0r, a2r);
                    let s0i = T::add8(a0i, a2i);
                    let d0r = T::sub8(a0r, a2r);
                    let d0i = T::sub8(a0i, a2i);
                    let s1r = T::add8(a1r, a3r);
                    let s1i = T::add8(a1i, a3i);
                    let d1r = T::sub8(a1r, a3r);
                    let d1i = T::sub8(a1i, a3i);
                    let (rot_r, rot_i) = if INVERSE {
                        (T::neg8(d1i), d1r)
                    } else {
                        (d1i, T::neg8(d1r))
                    };
                    dr[db0 + np] = T::add8(s0r, s1r);
                    di[db0 + np] = T::add8(s0i, s1i);
                    dr[db1 + np] = T::add8(d0r, rot_r);
                    di[db1 + np] = T::add8(d0i, rot_i);
                    dr[db2 + np] = T::sub8(s0r, s1r);
                    di[db2 + np] = T::sub8(s0i, s1i);
                    dr[db3 + np] = T::sub8(d0r, rot_r);
                    di[db3 + np] = T::sub8(d0i, rot_i);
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
                        Some((w1, w2, w3, w4)) => {
                            let (w1r, w1i) = T::complex_parts(w1);
                            let (w2r, w2i) = T::complex_parts(w2);
                            let (w3r, w3i) = T::complex_parts(w3);
                            let (w4r, w4i) = T::complex_parts(w4);
                            (
                                T::mul_tw::<INVERSE>(r1r, r1i, w1r, w1i),
                                T::mul_tw::<INVERSE>(r2r, r2i, w2r, w2i),
                                T::mul_tw::<INVERSE>(r3r, r3i, w3r, w3i),
                                T::mul_tw::<INVERSE>(r4r, r4i, w4r, w4i),
                            )
                        }
                        None => ((r1r, r1i), (r2r, r2i), (r3r, r3i), (r4r, r4i)),
                    };
                    let t1r = T::add8(a1r, a4r);
                    let t1i = T::add8(a1i, a4i);
                    let t2r = T::add8(a2r, a3r);
                    let t2i = T::add8(a2i, a3i);
                    let t3r = T::sub8(a1r, a4r);
                    let t3i = T::sub8(a1i, a4i);
                    let t4r = T::sub8(a2r, a3r);
                    let t4i = T::sub8(a2i, a3i);
                    let c1r = T::add8(
                        T::add8(a0r, T::scale8(t1r, T::COS_2PI_5)),
                        T::scale8(t2r, T::COS_4PI_5),
                    );
                    let c1i = T::add8(
                        T::add8(a0i, T::scale8(t1i, T::COS_2PI_5)),
                        T::scale8(t2i, T::COS_4PI_5),
                    );
                    let c2r = T::add8(
                        T::add8(a0r, T::scale8(t1r, T::COS_4PI_5)),
                        T::scale8(t2r, T::COS_2PI_5),
                    );
                    let c2i = T::add8(
                        T::add8(a0i, T::scale8(t1i, T::COS_4PI_5)),
                        T::scale8(t2i, T::COS_2PI_5),
                    );
                    let u1r = T::add8(T::scale8(t3r, T::SIN_2PI_5), T::scale8(t4r, T::SIN_4PI_5));
                    let u1i = T::add8(T::scale8(t3i, T::SIN_2PI_5), T::scale8(t4i, T::SIN_4PI_5));
                    let u2r = T::sub8(T::scale8(t3r, T::SIN_4PI_5), T::scale8(t4r, T::SIN_2PI_5));
                    let u2i = T::sub8(T::scale8(t3i, T::SIN_4PI_5), T::scale8(t4i, T::SIN_2PI_5));
                    let ((i1r, i1i), (i2r, i2i)) = if INVERSE {
                        ((T::neg8(u1i), u1r), (T::neg8(u2i), u2r))
                    } else {
                        ((u1i, T::neg8(u1r)), (u2i, T::neg8(u2r)))
                    };
                    dr[db0 + np] = T::add8(T::add8(a0r, t1r), t2r);
                    di[db0 + np] = T::add8(T::add8(a0i, t1i), t2i);
                    dr[db1 + np] = T::add8(c1r, i1r);
                    di[db1 + np] = T::add8(c1i, i1i);
                    dr[db2 + np] = T::add8(c2r, i2r);
                    di[db2 + np] = T::add8(c2i, i2i);
                    dr[db3 + np] = T::sub8(c2r, i2r);
                    di[db3 + np] = T::sub8(c2i, i2i);
                    dr[db4 + np] = T::sub8(c1r, i1r);
                    di[db4 + np] = T::sub8(c1i, i1i);
                }
            }
        }
        _ => unreachable!("only radices 2, 3, 4, 5 are scheduled"),
    }
}

pub(super) fn fft_1d_batch8<T: Batch8Float>(
    batch: &mut Batch8Bufs<T>,
    plan: &SmoothPlan1d<T::Complex>,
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
                stockham_stage_batch8::<T, true>(br, bi, sr, si, stage);
            } else {
                stockham_stage_batch8::<T, false>(br, bi, sr, si, stage);
            }
        } else if inverse {
            stockham_stage_batch8::<T, true>(sr, si, br, bi, stage);
        } else {
            stockham_stage_batch8::<T, false>(sr, si, br, bi, stage);
        }
    }
    if plan.stages.len() % 2 == 1 {
        br.copy_from_slice(sr);
        bi.copy_from_slice(si);
    }
    if inverse {
        let inv_n = T::inv_n(n);
        for k in 0..n {
            br[k] = T::scale8(br[k], inv_n);
            bi[k] = T::scale8(bi[k], inv_n);
        }
    }
}

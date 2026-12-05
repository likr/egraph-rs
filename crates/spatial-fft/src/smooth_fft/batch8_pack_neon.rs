#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

#[cfg(target_arch = "aarch64")]
use crate::Complex32;

#[cfg(target_arch = "aarch64")]
pub(super) type Reg4 = (float32x4_t, float32x4_t, float32x4_t, float32x4_t);

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(super) unsafe fn load8(p: *const f32, k: usize) -> Reg4 {
    let base = k * 16;
    unsafe {
        (
            vld1q_f32(p.add(base)),
            vld1q_f32(p.add(base + 4)),
            vld1q_f32(p.add(base + 8)),
            vld1q_f32(p.add(base + 12)),
        )
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(super) unsafe fn store8(p: *mut f32, k: usize, v: Reg4) {
    let base = k * 16;
    unsafe {
        vst1q_f32(p.add(base), v.0);
        vst1q_f32(p.add(base + 4), v.1);
        vst1q_f32(p.add(base + 8), v.2);
        vst1q_f32(p.add(base + 12), v.3);
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(super) fn scale8(a: Reg4, s: float32x4_t) -> Reg4 {
    // SAFETY: Caller is inside `#[cfg(target_arch = "aarch64")]`.
    unsafe {
        (
            vmulq_f32(a.0, s),
            vmulq_f32(a.1, s),
            vmulq_f32(a.2, s),
            vmulq_f32(a.3, s),
        )
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
pub(super) unsafe fn pack_8cols_to_soa8(
    data: &[Complex32],
    stride: usize,
    col: usize,
    active_read_rows: usize,
    height: usize,
    soa: &mut [f32],
) {
    let d_p = data.as_ptr() as *const f32;
    let s_p = soa.as_mut_ptr();
    unsafe {
        for row in 0..active_read_rows {
            let p = d_p.add((row * stride + col) * 2);
            let ab = vld1q_f32(p);
            let cd = vld1q_f32(p.add(4));
            let ef = vld1q_f32(p.add(8));
            let gh = vld1q_f32(p.add(12));
            store8(
                s_p,
                row,
                (
                    vuzp1q_f32(ab, cd),
                    vuzp2q_f32(ab, cd),
                    vuzp1q_f32(ef, gh),
                    vuzp2q_f32(ef, gh),
                ),
            );
        }
        if active_read_rows < height {
            soa[active_read_rows * 16..height * 16].fill(0.0);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
pub(super) unsafe fn unpack_soa8_to_8cols(
    soa: &[f32],
    data: &mut [Complex32],
    stride: usize,
    col: usize,
    active_write_rows: usize,
    scale: Option<f32>,
) {
    let s_p = soa.as_ptr();
    let d_p = data.as_mut_ptr() as *mut f32;
    unsafe {
        let vs = scale.map(|v| vdupq_n_f32(v));
        for row in 0..active_write_rows {
            let mut v = load8(s_p, row);
            if let Some(s) = vs {
                v = scale8(v, s);
            }
            let p = d_p.add((row * stride + col) * 2);
            vst1q_f32(p, vzip1q_f32(v.0, v.1));
            vst1q_f32(p.add(4), vzip2q_f32(v.0, v.1));
            vst1q_f32(p.add(8), vzip1q_f32(v.2, v.3));
            vst1q_f32(p.add(12), vzip2q_f32(v.2, v.3));
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
pub(super) unsafe fn pack_8rows_to_soa8(
    data: &[Complex32],
    stride: usize,
    row_start: usize,
    len: usize,
    soa: &mut [f32],
) {
    let d_p = data.as_ptr() as *const f32;
    let s_p = soa.as_mut_ptr();
    let pairs = len / 2;
    unsafe {
        let p0 = d_p.add(row_start * stride * 2);
        let p1 = p0.add(stride * 2);
        let p2 = p1.add(stride * 2);
        let p3 = p2.add(stride * 2);
        let p4 = p3.add(stride * 2);
        let p5 = p4.add(stride * 2);
        let p6 = p5.add(stride * 2);
        let p7 = p6.add(stride * 2);
        for k2 in 0..pairs {
            let off = k2 * 4;
            let (a0, a1, a2, a3) = (
                vld1q_f32(p0.add(off)),
                vld1q_f32(p1.add(off)),
                vld1q_f32(p2.add(off)),
                vld1q_f32(p3.add(off)),
            );
            let (b0, b1, b2, b3) = (
                vld1q_f32(p4.add(off)),
                vld1q_f32(p5.add(off)),
                vld1q_f32(p6.add(off)),
                vld1q_f32(p7.add(off)),
            );
            let (ar01, ar23) = (
                vreinterpretq_u64_f32(vtrn1q_f32(a0, a1)),
                vreinterpretq_u64_f32(vtrn1q_f32(a2, a3)),
            );
            let (ai01, ai23) = (
                vreinterpretq_u64_f32(vtrn2q_f32(a0, a1)),
                vreinterpretq_u64_f32(vtrn2q_f32(a2, a3)),
            );
            let (br01, br23) = (
                vreinterpretq_u64_f32(vtrn1q_f32(b0, b1)),
                vreinterpretq_u64_f32(vtrn1q_f32(b2, b3)),
            );
            let (bi01, bi23) = (
                vreinterpretq_u64_f32(vtrn2q_f32(b0, b1)),
                vreinterpretq_u64_f32(vtrn2q_f32(b2, b3)),
            );
            let k = k2 * 2;
            store8(
                s_p,
                k,
                (
                    vreinterpretq_f32_u64(vtrn1q_u64(ar01, ar23)),
                    vreinterpretq_f32_u64(vtrn1q_u64(ai01, ai23)),
                    vreinterpretq_f32_u64(vtrn1q_u64(br01, br23)),
                    vreinterpretq_f32_u64(vtrn1q_u64(bi01, bi23)),
                ),
            );
            store8(
                s_p,
                k + 1,
                (
                    vreinterpretq_f32_u64(vtrn2q_u64(ar01, ar23)),
                    vreinterpretq_f32_u64(vtrn2q_u64(ai01, ai23)),
                    vreinterpretq_f32_u64(vtrn2q_u64(br01, br23)),
                    vreinterpretq_f32_u64(vtrn2q_u64(bi01, bi23)),
                ),
            );
        }
        if (len & 1) != 0 {
            let k = pairs * 2;
            let base = k * 16;
            for r in 0..8 {
                let c = data[(row_start + r) * stride + k];
                let slot = if r < 4 { r } else { 4 + r };
                soa[base + slot] = c.re;
                soa[base + slot + 4] = c.im;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
pub(super) unsafe fn unpack_soa8_to_8rows(
    soa: &[f32],
    data: &mut [Complex32],
    stride: usize,
    row_start: usize,
    len: usize,
    scale: Option<f32>,
) {
    let s_p = soa.as_ptr();
    let d_p = data.as_mut_ptr() as *mut f32;
    let pairs = len / 2;
    unsafe {
        let vs = scale.map(|v| vdupq_n_f32(v));
        let p0 = d_p.add(row_start * stride * 2);
        let p1 = p0.add(stride * 2);
        let p2 = p1.add(stride * 2);
        let p3 = p2.add(stride * 2);
        let p4 = p3.add(stride * 2);
        let p5 = p4.add(stride * 2);
        let p6 = p5.add(stride * 2);
        let p7 = p6.add(stride * 2);
        for k2 in 0..pairs {
            let k = k2 * 2;
            let mut v0 = load8(s_p, k);
            let mut v1 = load8(s_p, k + 1);
            if let Some(s) = vs {
                v0 = scale8(v0, s);
                v1 = scale8(v1, s);
            }
            let a_lo0 = vreinterpretq_u64_f32(vzip1q_f32(v0.0, v0.1));
            let a_lo1 = vreinterpretq_u64_f32(vzip1q_f32(v1.0, v1.1));
            let a_hi0 = vreinterpretq_u64_f32(vzip2q_f32(v0.0, v0.1));
            let a_hi1 = vreinterpretq_u64_f32(vzip2q_f32(v1.0, v1.1));
            let b_lo0 = vreinterpretq_u64_f32(vzip1q_f32(v0.2, v0.3));
            let b_lo1 = vreinterpretq_u64_f32(vzip1q_f32(v1.2, v1.3));
            let b_hi0 = vreinterpretq_u64_f32(vzip2q_f32(v0.2, v0.3));
            let b_hi1 = vreinterpretq_u64_f32(vzip2q_f32(v1.2, v1.3));
            let off = k2 * 4;
            vst1q_f32(p0.add(off), vreinterpretq_f32_u64(vtrn1q_u64(a_lo0, a_lo1)));
            vst1q_f32(p1.add(off), vreinterpretq_f32_u64(vtrn2q_u64(a_lo0, a_lo1)));
            vst1q_f32(p2.add(off), vreinterpretq_f32_u64(vtrn1q_u64(a_hi0, a_hi1)));
            vst1q_f32(p3.add(off), vreinterpretq_f32_u64(vtrn2q_u64(a_hi0, a_hi1)));
            vst1q_f32(p4.add(off), vreinterpretq_f32_u64(vtrn1q_u64(b_lo0, b_lo1)));
            vst1q_f32(p5.add(off), vreinterpretq_f32_u64(vtrn2q_u64(b_lo0, b_lo1)));
            vst1q_f32(p6.add(off), vreinterpretq_f32_u64(vtrn1q_u64(b_hi0, b_hi1)));
            vst1q_f32(p7.add(off), vreinterpretq_f32_u64(vtrn2q_u64(b_hi0, b_hi1)));
        }
        if (len & 1) != 0 {
            let k = pairs * 2;
            let base = k * 16;
            let sc = scale.unwrap_or(1.0);
            for r in 0..8 {
                let slot = if r < 4 { r } else { 4 + r };
                data[(row_start + r) * stride + k] =
                    Complex32::new(soa[base + slot] * sc, soa[base + slot + 4] * sc);
            }
        }
    }
}

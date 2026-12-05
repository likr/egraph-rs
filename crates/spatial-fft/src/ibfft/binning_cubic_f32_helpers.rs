use crate::Complex32;

#[cfg(target_arch = "aarch64")]
use super::binning_cubic_f32::cubic_weights_f32_neon;
#[cfg(target_arch = "aarch64")]
use super::config::CompactCubicParticleF32;

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(super) unsafe fn load_4_cubic_soa_neon(
    p: &[CompactCubicParticleF32],
) -> (
    std::arch::aarch64::float32x4_t,
    std::arch::aarch64::float32x4_t,
    std::arch::aarch64::float32x4_t,
    std::arch::aarch64::float32x4_t,
) {
    use std::arch::aarch64::*;
    unsafe {
        let v0 = vld1q_f32(&p.get_unchecked(0).qx);
        let v1 = vld1q_f32(&p.get_unchecked(1).qx);
        let v2 = vld1q_f32(&p.get_unchecked(2).qx);
        let v3 = vld1q_f32(&p.get_unchecked(3).qx);
        let t0 = vtrnq_f32(v0, v1);
        let t1 = vtrnq_f32(v2, v3);
        let qx4 = vreinterpretq_f32_f64(vtrn1q_f64(
            vreinterpretq_f64_f32(t0.0),
            vreinterpretq_f64_f32(t1.0),
        ));
        let tu4 = vreinterpretq_f32_f64(vtrn2q_f64(
            vreinterpretq_f64_f32(t0.0),
            vreinterpretq_f64_f32(t1.0),
        ));
        let qy4 = vreinterpretq_f32_f64(vtrn1q_f64(
            vreinterpretq_f64_f32(t0.1),
            vreinterpretq_f64_f32(t1.1),
        ));
        let tv4 = vreinterpretq_f32_f64(vtrn2q_f64(
            vreinterpretq_f64_f32(t0.1),
            vreinterpretq_f64_f32(t1.1),
        ));
        (qx4, qy4, tu4, tv4)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(super) unsafe fn eval_cubic_x4_dual_neon(
    wu: &[std::arch::aarch64::float32x4_t; 4],
    wv: &[std::arch::aarch64::float32x4_t; 4],
    rows: &[std::arch::aarch64::float32x4x2_t; 4],
) -> (
    std::arch::aarch64::float32x4_t,
    std::arch::aarch64::float32x4_t,
) {
    use std::arch::aarch64::*;
    unsafe {
        let mut az = vdupq_n_f32(0.0);
        let mut ak2 = vdupq_n_f32(0.0);
        for k in 0..4 {
            let r = rows[k];
            let rz = vfmaq_laneq_f32::<3>(
                vfmaq_laneq_f32::<2>(
                    vfmaq_laneq_f32::<1>(vmulq_laneq_f32::<0>(wu[0], r.0), wu[1], r.0),
                    wu[2],
                    r.0,
                ),
                wu[3],
                r.0,
            );
            let rk = vfmaq_laneq_f32::<3>(
                vfmaq_laneq_f32::<2>(
                    vfmaq_laneq_f32::<1>(vmulq_laneq_f32::<0>(wu[0], r.1), wu[1], r.1),
                    wu[2],
                    r.1,
                ),
                wu[3],
                r.1,
            );
            az = vfmaq_f32(az, wv[k], rz);
            ak2 = vfmaq_f32(ak2, wv[k], rk);
        }
        (az, ak2)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(super) unsafe fn self_z_cubic_x4_neon(
    wu: &[std::arch::aarch64::float32x4_t; 4],
    wv: &[std::arch::aarch64::float32x4_t; 4],
    k_rows: &[std::arch::aarch64::float32x4_t; 4],
) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    unsafe {
        let two = vdupq_n_f32(2.0);
        let au0 = vfmaq_f32(
            vfmaq_f32(
                vfmaq_f32(vmulq_f32(wu[0], wu[0]), wu[1], wu[1]),
                wu[2],
                wu[2],
            ),
            wu[3],
            wu[3],
        );
        let au1 = vmulq_f32(
            two,
            vfmaq_f32(
                vfmaq_f32(vmulq_f32(wu[0], wu[1]), wu[1], wu[2]),
                wu[2],
                wu[3],
            ),
        );
        let au2 = vmulq_f32(two, vfmaq_f32(vmulq_f32(wu[0], wu[2]), wu[1], wu[3]));
        let au3 = vmulq_f32(two, vmulq_f32(wu[0], wu[3]));

        let av0 = vfmaq_f32(
            vfmaq_f32(
                vfmaq_f32(vmulq_f32(wv[0], wv[0]), wv[1], wv[1]),
                wv[2],
                wv[2],
            ),
            wv[3],
            wv[3],
        );
        let av1 = vmulq_f32(
            two,
            vfmaq_f32(
                vfmaq_f32(vmulq_f32(wv[0], wv[1]), wv[1], wv[2]),
                wv[2],
                wv[3],
            ),
        );
        let av2 = vmulq_f32(two, vfmaq_f32(vmulq_f32(wv[0], wv[2]), wv[1], wv[3]));
        let av3 = vmulq_f32(two, vmulq_f32(wv[0], wv[3]));

        let mut sz = vdupq_n_f32(0.0);
        let au = [au0, au1, au2, au3];
        for r in 0..4 {
            let kr = k_rows[r];
            let rk = vfmaq_laneq_f32::<3>(
                vfmaq_laneq_f32::<2>(
                    vfmaq_laneq_f32::<1>(vmulq_laneq_f32::<0>(av0, kr), av1, kr),
                    av2,
                    kr,
                ),
                av3,
                kr,
            );
            sz = vfmaq_f32(sz, au[r], rk);
        }
        sz
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(super) unsafe fn self_z_cubic_neon(
    p: &CompactCubicParticleF32,
    k_rows: &[std::arch::aarch64::float32x4_t; 4],
) -> f64 {
    use std::arch::aarch64::*;
    unsafe {
        let wu = cubic_weights_f32_neon(p.tu);
        let wv = cubic_weights_f32_neon(p.tv);
        let z = vdupq_n_f32(0.0);
        let u1 = vextq_f32::<1>(wu, z);
        let u2 = vextq_f32::<2>(wu, z);
        let u3 = vextq_f32::<3>(wu, z);
        let v1 = vextq_f32::<1>(wv, z);
        let v2 = vextq_f32::<2>(wv, z);
        let v3 = vextq_f32::<3>(wv, z);

        let su0 = vaddvq_f32(vmulq_f32(wu, wu));
        let su1 = 2.0 * vaddvq_f32(vmulq_f32(wu, u1));
        let su2 = 2.0 * vaddvq_f32(vmulq_f32(wu, u2));
        let su3 = 2.0 * vaddvq_f32(vmulq_f32(wu, u3));
        let av = vld1q_f32(
            [
                vaddvq_f32(vmulq_f32(wv, wv)),
                2.0 * vaddvq_f32(vmulq_f32(wv, v1)),
                2.0 * vaddvq_f32(vmulq_f32(wv, v2)),
                2.0 * vaddvq_f32(vmulq_f32(wv, v3)),
            ]
            .as_ptr(),
        );
        let acc = vfmaq_f32(
            vfmaq_f32(
                vfmaq_f32(
                    vmulq_f32(vdupq_n_f32(su0), k_rows[0]),
                    vdupq_n_f32(su1),
                    k_rows[1],
                ),
                vdupq_n_f32(su2),
                k_rows[2],
            ),
            vdupq_n_f32(su3),
            k_rows[3],
        );
        f64::from(vaddvq_f32(vmulq_f32(acc, av)))
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
pub(super) fn self_z_cubic_f32(wu: &[f32; 4], wv: &[f32; 4], k1_rows: &[[f32; 4]; 4]) -> f64 {
    let au0 = wu[0] * wu[0] + wu[1] * wu[1] + wu[2] * wu[2] + wu[3] * wu[3];
    let au1 = 2.0 * (wu[0] * wu[1] + wu[1] * wu[2] + wu[2] * wu[3]);
    let au2 = 2.0 * (wu[0] * wu[2] + wu[1] * wu[3]);
    let au3 = 2.0 * (wu[0] * wu[3]);
    let av0 = wv[0] * wv[0] + wv[1] * wv[1] + wv[2] * wv[2] + wv[3] * wv[3];
    let av1 = 2.0 * (wv[0] * wv[1] + wv[1] * wv[2] + wv[2] * wv[3]);
    let av2 = 2.0 * (wv[0] * wv[2] + wv[1] * wv[3]);
    let av3 = 2.0 * (wv[0] * wv[3]);
    let r0 = k1_rows[0][0] * av0 + k1_rows[0][1] * av1 + k1_rows[0][2] * av2 + k1_rows[0][3] * av3;
    let r1 = k1_rows[1][0] * av0 + k1_rows[1][1] * av1 + k1_rows[1][2] * av2 + k1_rows[1][3] * av3;
    let r2 = k1_rows[2][0] * av0 + k1_rows[2][1] * av1 + k1_rows[2][2] * av2 + k1_rows[2][3] * av3;
    let r3 = k1_rows[3][0] * av0 + k1_rows[3][1] * av1 + k1_rows[3][2] * av2 + k1_rows[3][3] * av3;
    f64::from(au0 * r0 + au1 * r1 + au2 * r2 + au3 * r3)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(super) unsafe fn load_cubic_tile_dual_neon(
    grid: &[Complex32],
    v_start: usize,
    u_start: usize,
    pad_nx: usize,
) -> [std::arch::aarch64::float32x4x2_t; 4] {
    use std::arch::aarch64::vld2q_f32;
    let gp = grid.as_ptr();
    unsafe {
        [
            vld2q_f32(gp.add(v_start * pad_nx + u_start).cast::<f32>()),
            vld2q_f32(gp.add((v_start + 1) * pad_nx + u_start).cast::<f32>()),
            vld2q_f32(gp.add((v_start + 2) * pad_nx + u_start).cast::<f32>()),
            vld2q_f32(gp.add((v_start + 3) * pad_nx + u_start).cast::<f32>()),
        ]
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(super) unsafe fn eval_cubic_tile_dual_neon(
    p: &CompactCubicParticleF32,
    rows: &[std::arch::aarch64::float32x4x2_t; 4],
) -> std::arch::aarch64::float32x2_t {
    use std::arch::aarch64::*;
    unsafe {
        let wu = cubic_weights_f32_neon(p.tu);
        let wv = cubic_weights_f32_neon(p.tv);
        let w0 = vmulq_laneq_f32::<0>(wu, wv);
        let w1 = vmulq_laneq_f32::<1>(wu, wv);
        let w2 = vmulq_laneq_f32::<2>(wu, wv);
        let w3 = vmulq_laneq_f32::<3>(wu, wv);
        let ar = vfmaq_f32(
            vfmaq_f32(
                vfmaq_f32(vmulq_f32(w0, rows[0].0), w1, rows[1].0),
                w2,
                rows[2].0,
            ),
            w3,
            rows[3].0,
        );
        let ai = vfmaq_f32(
            vfmaq_f32(
                vfmaq_f32(vmulq_f32(w0, rows[0].1), w1, rows[1].1),
                w2,
                rows[2].1,
            ),
            w3,
            rows[3].1,
        );
        let s1 = vpaddq_f32(ar, ai);
        vpadd_f32(vget_low_f32(s1), vget_high_f32(s1))
    }
}

#[inline(always)]
pub(super) fn read_cubic_real_row(
    grid_r2c: &[Complex32],
    row: usize,
    u_start: usize,
    stride: usize,
) -> [f32; 4] {
    let base = row * stride;
    let c = base + (u_start >> 1);
    let s0 = grid_r2c[c];
    let s1 = grid_r2c[c + 1];
    if (u_start & 1) == 0 {
        [s0.re, s0.im, s1.re, s1.im]
    } else {
        let s2 = grid_r2c[c + 2];
        [s0.im, s1.re, s1.im, s2.re]
    }
}

use std::any::TypeId;
use std::arch::aarch64::{
    float64x2_t, uint64x2_t, vaddq_f64, vandq_u64, vbslq_f64, vceqq_f64, vcltq_f64, vcltq_u64,
    vcvt_f64_f32, vcvt_high_f64_f32, vdupq_n_f64, vdupq_n_u64, veorq_u64, vfmaq_f64, vfmsq_f64,
    vget_low_f32, vgetq_lane_f64, vld1q_f32, vld1q_f64, vmaxq_f64, vminvq_u32, vmulq_f64,
    vorrq_u64, vreinterpretq_u32_u64, vreinterpretq_u64_f64, vst1q_f64, vsubq_f64, vtstq_u64,
    vuzp1q_f32, vuzp2q_f32,
};

use egraph_core::{Layout2d, Scalar};

use super::config::TsNetStage;
use super::repulsion::TsNetCore;
use super::step2d_update_scalar::{ScalarUpdateParams, update_node_scalar};

#[derive(Clone, Copy)]
struct JacobsConsts {
    zero: float64x2_t,
    sign_bit: uint64x2_t,
    point_two: float64x2_t,
    point_eight: float64x2_t,
    min_gain: float64x2_t,
}

#[inline(always)]
unsafe fn jacobs_gain_step_neon(
    grad: float64x2_t,
    vel: float64x2_t,
    gain: float64x2_t,
    c: JacobsConsts,
) -> float64x2_t {
    // SAFETY: Caller runs on aarch64.
    unsafe {
        let has_zero = vorrq_u64(vceqq_f64(grad, c.zero), vceqq_f64(vel, c.zero));
        let sign_diff = veorq_u64(vreinterpretq_u64_f64(grad), vreinterpretq_u64_f64(vel));
        let opp_sign = vtstq_u64(sign_diff, c.sign_bit);
        let grown = vaddq_f64(gain, c.point_two);
        let shrunk = vmaxq_f64(vmulq_f64(gain, c.point_eight), c.min_gain);
        let next = vbslq_f64(opp_sign, grown, shrunk);
        vbslq_f64(has_zero, gain, next)
    }
}

#[inline(always)]
unsafe fn is_finite_f64x2(
    v: float64x2_t,
    abs_mask: uint64x2_t,
    inf_bits: uint64x2_t,
) -> uint64x2_t {
    // SAFETY: Caller runs on aarch64.
    unsafe { vcltq_u64(vandq_u64(vreinterpretq_u64_f64(v), abs_mask), inf_bits) }
}

#[allow(clippy::too_many_arguments)]
fn apply_2d_update_soa_f64_neon_inner<
    S: Scalar,
    const USE_JACOBI: bool,
    const ADAPTIVE_GAINS: bool,
    const FROM_P_ATTR: bool,
>(
    core: &TsNetCore,
    attr_x: &mut [f64],
    attr_y: &mut [f64],
    p_attr: &[[f32; 2]],
    vel_x: &mut [f64],
    vel_y: &mut [f64],
    gains_x: &mut [f64],
    gains_y: &mut [f64],
    layout: &mut Layout2d<S>,
    stage: &TsNetStage,
    effective_lr: f64,
    rep_x: &[f64],
    rep_y: &[f64],
    ent_x: &[f64],
    ent_y: &[f64],
) {
    let n = core.num_nodes;
    let n_f64 = n as f64;
    let n_sq_f64 = n_f64 * n_f64;
    let lambda_sum =
        (stage.lambda_kl + stage.lambda_c + stage.lambda_r).max(core.config.min_lambda_sum);
    let momentum = stage.momentum.unwrap_or(core.config.momentum);
    let compute_entropy = stage.lambda_r > 0.0;
    let inv_n = 1.0 / n_f64;
    let inv_n_sq = 1.0 / n_sq_f64;
    let inv_lambda_sum = 1.0 / lambda_sum;
    let kl_scale = 4.0 * stage.lambda_kl * inv_lambda_sum;
    let c_scale = stage.lambda_c * inv_n * inv_lambda_sum;
    let r_scale = -stage.lambda_r * inv_n_sq * inv_lambda_sum;
    let cap_opt = core.config.max_step_norm;
    let cap_sq_guard_opt = cap_opt.map(|cap| cap * cap * 0.999_999_999);
    let mut mean_x = 0.0_f64;
    let mut mean_y = 0.0_f64;
    let vec_end = n & !1usize;

    {
        let (xs, ys) = (layout.x(), layout.y());
        let sp = ScalarUpdateParams {
            kl_scale,
            c_scale,
            r_scale,
            compute_entropy,
            effective_lr,
            momentum,
            cap_opt,
            cap_sq_guard_opt,
            xs_ptr: xs.as_ptr().cast::<f64>(),
            ys_ptr: ys.as_ptr().cast::<f64>(),
            ax_ptr: attr_x.as_mut_ptr(),
            ay_ptr: attr_y.as_mut_ptr(),
            rx_ptr: rep_x.as_ptr(),
            ry_ptr: rep_y.as_ptr(),
            ex_ptr: ent_x.as_ptr(),
            ey_ptr: ent_y.as_ptr(),
            vx_ptr: vel_x.as_mut_ptr(),
            vy_ptr: vel_y.as_mut_ptr(),
            gx_ptr: gains_x.as_mut_ptr(),
            gy_ptr: gains_y.as_mut_ptr(),
            inv_j_ptr: core.inv_jacobi.as_ptr(),
        };
        // SAFETY: `TypeId::of::<S>() == TypeId::of::<f64>()` guarantees `S` is `f64`, and all
        // slice lengths `>= n` were verified by caller.
        unsafe {
            let (xs_ptr, ys_ptr, ax_ptr, ay_ptr) = (sp.xs_ptr, sp.ys_ptr, sp.ax_ptr, sp.ay_ptr);
            let pa_ptr = p_attr.as_ptr();
            let (rx_ptr, ry_ptr, ex_ptr, ey_ptr) = (sp.rx_ptr, sp.ry_ptr, sp.ex_ptr, sp.ey_ptr);
            let (vx_ptr, vy_ptr, gx_ptr, gy_ptr, inv_j_ptr) =
                (sp.vx_ptr, sp.vy_ptr, sp.gx_ptr, sp.gy_ptr, sp.inv_j_ptr);
            let (zero, abs_mask, inf_bits) = (
                vdupq_n_f64(0.0),
                vdupq_n_u64(0x7FFF_FFFF_FFFF_FFFF),
                vdupq_n_u64(0x7FF0_0000_0000_0000),
            );
            let jc = JacobsConsts {
                zero,
                sign_bit: vdupq_n_u64(1u64 << 63),
                point_two: vdupq_n_f64(0.2),
                point_eight: vdupq_n_f64(0.8),
                min_gain: vdupq_n_f64(0.01),
            };
            let (kl_v, c_v, r_v, lr_v, mom_v) = (
                vdupq_n_f64(kl_scale),
                vdupq_n_f64(c_scale),
                vdupq_n_f64(r_scale),
                vdupq_n_f64(effective_lr),
                vdupq_n_f64(momentum),
            );
            let (cap_sq_v, has_cap) = (
                vdupq_n_f64(cap_sq_guard_opt.unwrap_or(f64::INFINITY)),
                cap_sq_guard_opt.is_some(),
            );
            let (mut mean_xv0, mut mean_yv0, mut mean_xv1, mut mean_yv1) = (zero, zero, zero, zero);
            let vec4_end = n & !3usize;
            let mut i = 0usize;
            let mut fallback = |k: usize| {
                if FROM_P_ATTR {
                    let pa = *pa_ptr.add(k);
                    *ax_ptr.add(k) = pa[0] as f64;
                    *ay_ptr.add(k) = pa[1] as f64;
                }
                update_node_scalar::<USE_JACOBI, ADAPTIVE_GAINS>(k, &sp, &mut mean_x, &mut mean_y);
            };
            while i < vec4_end {
                let xi0 = vld1q_f64(xs_ptr.add(i));
                let yi0 = vld1q_f64(ys_ptr.add(i));
                let xi1 = vld1q_f64(xs_ptr.add(i + 2));
                let yi1 = vld1q_f64(ys_ptr.add(i + 2));

                let (att_x0, att_y0, att_x1, att_y1) = if FROM_P_ATTR {
                    let a01 = vld1q_f32(pa_ptr.add(i).cast::<f32>());
                    let a23 = vld1q_f32(pa_ptr.add(i + 2).cast::<f32>());
                    let ax = vuzp1q_f32(a01, a23);
                    let ay = vuzp2q_f32(a01, a23);
                    (
                        vcvt_f64_f32(vget_low_f32(ax)),
                        vcvt_f64_f32(vget_low_f32(ay)),
                        vcvt_high_f64_f32(ax),
                        vcvt_high_f64_f32(ay),
                    )
                } else {
                    (
                        vld1q_f64(ax_ptr.add(i)),
                        vld1q_f64(ay_ptr.add(i)),
                        vld1q_f64(ax_ptr.add(i + 2)),
                        vld1q_f64(ay_ptr.add(i + 2)),
                    )
                };
                let d_x0 = vsubq_f64(att_x0, vld1q_f64(rx_ptr.add(i)));
                let d_y0 = vsubq_f64(att_y0, vld1q_f64(ry_ptr.add(i)));
                let d_x1 = vsubq_f64(att_x1, vld1q_f64(rx_ptr.add(i + 2)));
                let d_y1 = vsubq_f64(att_y1, vld1q_f64(ry_ptr.add(i + 2)));

                let mut raw_gx0 = vfmaq_f64(vmulq_f64(c_v, xi0), kl_v, d_x0);
                let mut raw_gy0 = vfmaq_f64(vmulq_f64(c_v, yi0), kl_v, d_y0);
                let mut raw_gx1 = vfmaq_f64(vmulq_f64(c_v, xi1), kl_v, d_x1);
                let mut raw_gy1 = vfmaq_f64(vmulq_f64(c_v, yi1), kl_v, d_y1);
                if compute_entropy {
                    raw_gx0 = vfmaq_f64(raw_gx0, r_v, vld1q_f64(ex_ptr.add(i)));
                    raw_gy0 = vfmaq_f64(raw_gy0, r_v, vld1q_f64(ey_ptr.add(i)));
                    raw_gx1 = vfmaq_f64(raw_gx1, r_v, vld1q_f64(ex_ptr.add(i + 2)));
                    raw_gy1 = vfmaq_f64(raw_gy1, r_v, vld1q_f64(ey_ptr.add(i + 2)));
                }
                let gx0 = vbslq_f64(is_finite_f64x2(raw_gx0, abs_mask, inf_bits), raw_gx0, zero);
                let gy0 = vbslq_f64(is_finite_f64x2(raw_gy0, abs_mask, inf_bits), raw_gy0, zero);
                let gx1 = vbslq_f64(is_finite_f64x2(raw_gx1, abs_mask, inf_bits), raw_gx1, zero);
                let gy1 = vbslq_f64(is_finite_f64x2(raw_gy1, abs_mask, inf_bits), raw_gy1, zero);

                let (lr_0, lr_1) = if USE_JACOBI {
                    (
                        vmulq_f64(lr_v, vld1q_f64(inv_j_ptr.add(i))),
                        vmulq_f64(lr_v, vld1q_f64(inv_j_ptr.add(i + 2))),
                    )
                } else {
                    (lr_v, lr_v)
                };

                let vx_old0 = vld1q_f64(vx_ptr.add(i));
                let vy_old0 = vld1q_f64(vy_ptr.add(i));
                let vx_old1 = vld1q_f64(vx_ptr.add(i + 2));
                let vy_old1 = vld1q_f64(vy_ptr.add(i + 2));
                let (next_gx0, next_gy0, vx0, vy0, next_gx1, next_gy1, vx1, vy1) = if ADAPTIVE_GAINS
                {
                    let ngx0 = jacobs_gain_step_neon(gx0, vx_old0, vld1q_f64(gx_ptr.add(i)), jc);
                    let ngy0 = jacobs_gain_step_neon(gy0, vy_old0, vld1q_f64(gy_ptr.add(i)), jc);
                    let ngx1 =
                        jacobs_gain_step_neon(gx1, vx_old1, vld1q_f64(gx_ptr.add(i + 2)), jc);
                    let ngy1 =
                        jacobs_gain_step_neon(gy1, vy_old1, vld1q_f64(gy_ptr.add(i + 2)), jc);
                    let vx0 = vfmsq_f64(vmulq_f64(mom_v, vx_old0), lr_0, vmulq_f64(ngx0, gx0));
                    let vy0 = vfmsq_f64(vmulq_f64(mom_v, vy_old0), lr_0, vmulq_f64(ngy0, gy0));
                    let vx1 = vfmsq_f64(vmulq_f64(mom_v, vx_old1), lr_1, vmulq_f64(ngx1, gx1));
                    let vy1 = vfmsq_f64(vmulq_f64(mom_v, vy_old1), lr_1, vmulq_f64(ngy1, gy1));
                    (ngx0, ngy0, vx0, vy0, ngx1, ngy1, vx1, vy1)
                } else {
                    let vx0 = vfmsq_f64(vmulq_f64(mom_v, vx_old0), lr_0, gx0);
                    let vy0 = vfmsq_f64(vmulq_f64(mom_v, vy_old0), lr_0, gy0);
                    let vx1 = vfmsq_f64(vmulq_f64(mom_v, vx_old1), lr_1, gx1);
                    let vy1 = vfmsq_f64(vmulq_f64(mom_v, vy_old1), lr_1, gy1);
                    (zero, zero, vx0, vy0, zero, zero, vx1, vy1)
                };
                let cand_x0 = vaddq_f64(xi0, vx0);
                let cand_y0 = vaddq_f64(yi0, vy0);
                let cand_x1 = vaddq_f64(xi1, vx1);
                let cand_y1 = vaddq_f64(yi1, vy1);

                let ok0 = vandq_u64(
                    is_finite_f64x2(cand_x0, abs_mask, inf_bits),
                    is_finite_f64x2(cand_y0, abs_mask, inf_bits),
                );
                let ok1 = vandq_u64(
                    is_finite_f64x2(cand_x1, abs_mask, inf_bits),
                    is_finite_f64x2(cand_y1, abs_mask, inf_bits),
                );
                let mut ok = vandq_u64(ok0, ok1);
                if has_cap {
                    let n2_0 = vfmaq_f64(vmulq_f64(vx0, vx0), vy0, vy0);
                    let n2_1 = vfmaq_f64(vmulq_f64(vx1, vx1), vy1, vy1);
                    ok = vandq_u64(
                        ok,
                        vandq_u64(vcltq_f64(n2_0, cap_sq_v), vcltq_f64(n2_1, cap_sq_v)),
                    );
                }

                if vminvq_u32(vreinterpretq_u32_u64(ok)) != 0 {
                    if ADAPTIVE_GAINS {
                        vst1q_f64(gx_ptr.add(i), next_gx0);
                        vst1q_f64(gy_ptr.add(i), next_gy0);
                        vst1q_f64(gx_ptr.add(i + 2), next_gx1);
                        vst1q_f64(gy_ptr.add(i + 2), next_gy1);
                    }
                    vst1q_f64(vx_ptr.add(i), vx0);
                    vst1q_f64(vy_ptr.add(i), vy0);
                    vst1q_f64(vx_ptr.add(i + 2), vx1);
                    vst1q_f64(vy_ptr.add(i + 2), vy1);
                    vst1q_f64(ax_ptr.add(i), cand_x0);
                    vst1q_f64(ay_ptr.add(i), cand_y0);
                    vst1q_f64(ax_ptr.add(i + 2), cand_x1);
                    vst1q_f64(ay_ptr.add(i + 2), cand_y1);
                    mean_xv0 = vaddq_f64(mean_xv0, cand_x0);
                    mean_yv0 = vaddq_f64(mean_yv0, cand_y0);
                    mean_xv1 = vaddq_f64(mean_xv1, cand_x1);
                    mean_yv1 = vaddq_f64(mean_yv1, cand_y1);
                } else {
                    for k in i..(i + 4) {
                        fallback(k);
                    }
                }
                i += 4;
            }
            let mean_xv = vaddq_f64(mean_xv0, mean_xv1);
            let mean_yv = vaddq_f64(mean_yv0, mean_yv1);
            for k in vec4_end..n {
                fallback(k);
            }
            mean_x += vgetq_lane_f64::<0>(mean_xv) + vgetq_lane_f64::<1>(mean_xv);
            mean_y += vgetq_lane_f64::<0>(mean_yv) + vgetq_lane_f64::<1>(mean_yv);
        }
    }

    mean_x /= n_f64;
    mean_y /= n_f64;
    let shift_x = if mean_x.is_finite() { mean_x } else { 0.0 };
    let shift_y = if mean_y.is_finite() { mean_y } else { 0.0 };

    let (xs_mut, ys_mut) = layout.xy_mut();
    // SAFETY: `TypeId::of::<S>() == TypeId::of::<f64>()` guarantees `S` is `f64`, and all slice
    // lengths `>= n` were verified.
    unsafe {
        let xs_ptr = xs_mut.as_mut_ptr().cast::<f64>();
        let ys_ptr = ys_mut.as_mut_ptr().cast::<f64>();
        let ax_ptr = attr_x.as_ptr();
        let ay_ptr = attr_y.as_ptr();
        let shift_xv = vdupq_n_f64(shift_x);
        let shift_yv = vdupq_n_f64(shift_y);
        let abs_mask = vdupq_n_u64(0x7FFF_FFFF_FFFF_FFFF);
        let inf_bits = vdupq_n_u64(0x7FF0_0000_0000_0000);
        let vec4_end = n & !3usize;
        let mut i = 0usize;
        while i < vec4_end {
            let cx0 = vsubq_f64(vld1q_f64(ax_ptr.add(i)), shift_xv);
            let cy0 = vsubq_f64(vld1q_f64(ay_ptr.add(i)), shift_yv);
            let cx1 = vsubq_f64(vld1q_f64(ax_ptr.add(i + 2)), shift_xv);
            let cy1 = vsubq_f64(vld1q_f64(ay_ptr.add(i + 2)), shift_yv);
            let ok0 = vandq_u64(
                is_finite_f64x2(cx0, abs_mask, inf_bits),
                is_finite_f64x2(cy0, abs_mask, inf_bits),
            );
            let ok1 = vandq_u64(
                is_finite_f64x2(cx1, abs_mask, inf_bits),
                is_finite_f64x2(cy1, abs_mask, inf_bits),
            );
            if vminvq_u32(vreinterpretq_u32_u64(vandq_u64(ok0, ok1))) != 0 {
                vst1q_f64(xs_ptr.add(i), cx0);
                vst1q_f64(ys_ptr.add(i), cy0);
                vst1q_f64(xs_ptr.add(i + 2), cx1);
                vst1q_f64(ys_ptr.add(i + 2), cy1);
            } else {
                for j in [i, i + 2] {
                    let cx = vsubq_f64(vld1q_f64(ax_ptr.add(j)), shift_xv);
                    let cy = vsubq_f64(vld1q_f64(ay_ptr.add(j)), shift_yv);
                    let ok_x = is_finite_f64x2(cx, abs_mask, inf_bits);
                    let ok_y = is_finite_f64x2(cy, abs_mask, inf_bits);
                    vst1q_f64(xs_ptr.add(j), vbslq_f64(ok_x, cx, vld1q_f64(xs_ptr.add(j))));
                    vst1q_f64(ys_ptr.add(j), vbslq_f64(ok_y, cy, vld1q_f64(ys_ptr.add(j))));
                }
            }
            i += 4;
        }
        while i < vec_end {
            let cx = vsubq_f64(vld1q_f64(ax_ptr.add(i)), shift_xv);
            let cy = vsubq_f64(vld1q_f64(ay_ptr.add(i)), shift_yv);
            let ok_x = is_finite_f64x2(cx, abs_mask, inf_bits);
            let ok_y = is_finite_f64x2(cy, abs_mask, inf_bits);
            if vminvq_u32(vreinterpretq_u32_u64(vandq_u64(ok_x, ok_y))) != 0 {
                vst1q_f64(xs_ptr.add(i), cx);
                vst1q_f64(ys_ptr.add(i), cy);
            } else {
                let old_x = vld1q_f64(xs_ptr.add(i));
                let old_y = vld1q_f64(ys_ptr.add(i));
                vst1q_f64(xs_ptr.add(i), vbslq_f64(ok_x, cx, old_x));
                vst1q_f64(ys_ptr.add(i), vbslq_f64(ok_y, cy, old_y));
            }
            i += 2;
        }
        if vec_end < n {
            let cx = *ax_ptr.add(vec_end) - shift_x;
            let cy = *ay_ptr.add(vec_end) - shift_y;
            if cx.is_finite() {
                *xs_ptr.add(vec_end) = cx;
            }
            if cy.is_finite() {
                *ys_ptr.add(vec_end) = cy;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn apply_2d_update_soa_f64_neon<S: Scalar>(
    core: &TsNetCore,
    attr_x: &mut [f64],
    attr_y: &mut [f64],
    p_attr: Option<&[[f32; 2]]>,
    vel_x: &mut [f64],
    vel_y: &mut [f64],
    gains_x: &mut [f64],
    gains_y: &mut [f64],
    layout: &mut Layout2d<S>,
    stage: &TsNetStage,
    effective_lr: f64,
    rep_x: &[f64],
    rep_y: &[f64],
    ent_x: &[f64],
    ent_y: &[f64],
) -> bool {
    let n = core.num_nodes;
    if n < 256 || TypeId::of::<S>() != TypeId::of::<f64>() {
        return false;
    }
    if stage.lambda_metric > 0.0 && core.metric_anchor.is_some() {
        return false;
    }
    let from_p_attr = p_attr.is_some_and(|pa| pa.len() >= n);
    let pa_slice: &[[f32; 2]] = p_attr.unwrap_or(&[]);
    let use_jacobi = core.config.jacobi_precondition;
    let adaptive_gains = core.config.adaptive_gains;
    let compute_entropy = stage.lambda_r > 0.0;
    if attr_x.len() < n
        || attr_y.len() < n
        || vel_x.len() < n
        || vel_y.len() < n
        || rep_x.len() < n
        || rep_y.len() < n
        || layout.x().len() < n
        || layout.y().len() < n
        || (use_jacobi && core.inv_jacobi.len() < n)
        || (adaptive_gains && (gains_x.len() < n || gains_y.len() < n))
        || (compute_entropy && (ent_x.len() < n || ent_y.len() < n))
    {
        return false;
    }

    macro_rules! dispatch_update {
        ($j:expr, $a:expr, $p:expr) => {
            apply_2d_update_soa_f64_neon_inner::<S, $j, $a, $p>(
                core,
                attr_x,
                attr_y,
                pa_slice,
                vel_x,
                vel_y,
                gains_x,
                gains_y,
                layout,
                stage,
                effective_lr,
                rep_x,
                rep_y,
                ent_x,
                ent_y,
            )
        };
    }
    match (use_jacobi, adaptive_gains, from_p_attr) {
        (true, false, true) => dispatch_update!(true, false, true),
        (true, false, false) => dispatch_update!(true, false, false),
        (true, true, true) => dispatch_update!(true, true, true),
        (true, true, false) => dispatch_update!(true, true, false),
        (false, true, true) => dispatch_update!(false, true, true),
        (false, true, false) => dispatch_update!(false, true, false),
        (false, false, true) => dispatch_update!(false, false, true),
        (false, false, false) => dispatch_update!(false, false, false),
    }

    true
}

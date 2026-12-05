#[cfg(target_arch = "aarch64")]
use super::step2d_attraction_tiled_build::TILE_B;
use super::step2d_attraction_tiled_build::VTile;

#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn accumulate_pair_f32x2(
    l0: usize,
    l1: usize,
    vxy_u: std::arch::aarch64::float32x4_t,
    vs_ru_2: std::arch::aarch64::float32x2_t,
    vscale_2: std::arch::aarch64::float32x2_t,
    vone_2: std::arch::aarch64::float32x2_t,
    t_xyr: &[[f32; 4]],
    t_ptr: *mut [f32; 2],
) -> (f32, f32) {
    use std::arch::aarch64::*;
    // SAFETY: Caller verified `l0, l1 < t_xyr.len()` and valid `t_ptr` bounds.
    unsafe {
        let p0 = t_xyr.get_unchecked(l0).as_ptr();
        let p1 = t_xyr.get_unchecked(l1).as_ptr();
        let vxy = vcombine_f32(vld1_f32(p0), vld1_f32(p1));
        let dxy = vsubq_f32(vxy_u, vxy);
        let sq = vmulq_f32(dxy, dxy);
        let d2 = vadd_f32(vone_2, vpadd_f32(vget_low_f32(sq), vget_high_f32(sq)));
        let rv01 = vuzp1_f32(vld1_f32(p0.add(2)), vld1_f32(p1.add(2)));
        let m = vdiv_f32(vfma_f32(vs_ru_2, vscale_2, rv01), d2);
        let m_q = vcombine_f32(m, m);
        let f01 = vmulq_f32(vzip1q_f32(m_q, m_q), dxy);
        let f0 = vget_low_f32(f01);
        let f1 = vget_high_f32(f01);
        let pa0 = t_ptr.add(l0).cast::<f32>();
        vst1_f32(pa0, vsub_f32(vld1_f32(pa0), f0));
        let pa1 = t_ptr.add(l1).cast::<f32>();
        vst1_f32(pa1, vsub_f32(vld1_f32(pa1), f1));
        let fsum = vadd_f32(f0, f1);
        (vget_lane_f32::<0>(fsum), vget_lane_f32::<1>(fsum))
    }
}

#[cfg(target_arch = "aarch64")]
pub(super) fn accumulate_vtiles_multi_f32(
    layers: &[(&[VTile], f64)],
    p_xyr: &[[f32; 4]],
    p_attr: &mut [[f32; 2]],
    t_attr: &mut [[f32; 2]],
) {
    use std::arch::aarch64::*;
    let n = p_xyr.len();
    let num_tiles = n.div_ceil(TILE_B);
    // SAFETY: `aarch64` NEON is baseline on all 64-bit ARM targets; every tile index `l0..l7`
    // satisfies `l = bi - tb * TILE_B < len <= TILE_B`, and `ui < n`.
    unsafe {
        let ones = vdupq_n_f32(1.0);
        let vone_2 = vdup_n_f32(1.0);
        macro_rules! unpack4 {
            ($ptr_slice:expr, $i0:expr, $i1:expr, $i2:expr, $i3:expr) => {{
                let q0 = vld1q_f32($ptr_slice.get_unchecked($i0).as_ptr());
                let q1 = vld1q_f32($ptr_slice.get_unchecked($i1).as_ptr());
                let q2 = vld1q_f32($ptr_slice.get_unchecked($i2).as_ptr());
                let q3 = vld1q_f32($ptr_slice.get_unchecked($i3).as_ptr());
                let t01_lo = vtrn1q_f32(q0, q1);
                let t01_hi = vtrn2q_f32(q0, q1);
                let t23_lo = vtrn1q_f32(q2, q3);
                let t23_hi = vtrn2q_f32(q2, q3);
                (
                    vreinterpretq_f32_f64(vtrn1q_f64(
                        vreinterpretq_f64_f32(t01_lo),
                        vreinterpretq_f64_f32(t23_lo),
                    )),
                    vreinterpretq_f32_f64(vtrn1q_f64(
                        vreinterpretq_f64_f32(t01_hi),
                        vreinterpretq_f64_f32(t23_hi),
                    )),
                    vreinterpretq_f32_f64(vtrn2q_f64(
                        vreinterpretq_f64_f32(t01_lo),
                        vreinterpretq_f64_f32(t23_lo),
                    )),
                )
            }};
        }
        macro_rules! accum_triple {
            ($s:expr, $vxu:expr, $vyu:expr, $vs_ru:expr, $vscale:expr, $t_xyr:expr) => {{
                let (l0, l1, l2) = (
                    *$s.get_unchecked(0) as usize,
                    *$s.get_unchecked(1) as usize,
                    *$s.get_unchecked(2) as usize,
                );
                let (bx, by, br) = unpack4!($t_xyr, l0, l1, l2, l2);
                let dx = vsubq_f32($vxu, bx);
                let dy = vsubq_f32($vyu, by);
                let d2 = vfmaq_f32(vfmaq_f32(ones, dx, dx), dy, dy);
                let m = vdivq_f32(vfmaq_f32($vs_ru, $vscale, br), d2);
                let fx = vsetq_lane_f32::<3>(0.0, vmulq_f32(m, dx));
                let fy = vsetq_lane_f32::<3>(0.0, vmulq_f32(m, dy));
                let f_lo = vtrn1q_f32(fx, fy);
                let f_hi = vtrn2q_f32(fx, fy);
                sub_v!(l0, vget_low_f32(f_lo));
                sub_v!(l2, vget_high_f32(f_lo));
                sub_v!(l1, vget_low_f32(f_hi));
                (vaddvq_f32(fx), vaddvq_f32(fy))
            }};
        }
        let direct = num_tiles == 1;
        let t_ptr: *mut [f32; 2] = if direct {
            p_attr.as_mut_ptr()
        } else {
            t_attr.as_mut_ptr()
        };
        let p_ptr: *mut [f32; 2] = p_attr.as_mut_ptr();
        macro_rules! sub_v {
            ($li:expr, $fv:expr) => {
                let ptr = t_ptr.add($li).cast::<f32>();
                vst1_f32(ptr, vsub_f32(vld1_f32(ptr), $fv));
            };
        }
        macro_rules! scatter4 {
            ($fx:expr, $fy:expr, $l0:expr, $l1:expr, $l2:expr, $l3:expr) => {{
                let f_lo = vtrn1q_f32($fx, $fy);
                let f_hi = vtrn2q_f32($fx, $fy);
                sub_v!($l0, vget_low_f32(f_lo));
                sub_v!($l2, vget_high_f32(f_lo));
                sub_v!($l1, vget_low_f32(f_hi));
                sub_v!($l3, vget_high_f32(f_hi));
            }};
        }

        for tb in 0..num_tiles {
            let mut any_nonempty = false;
            for &(tiles, scale) in layers {
                if scale != 0.0 && tb < tiles.len() && !tiles[tb].is_empty() {
                    any_nonempty = true;
                    break;
                }
            }
            if !any_nonempty {
                continue;
            }
            let v_start = tb * TILE_B;
            let v_end = (v_start + TILE_B).min(n);
            let len = v_end - v_start;
            let t_xyr = &p_xyr[v_start..v_end];

            for &(tiles, scale) in layers {
                if scale == 0.0 || tb >= tiles.len() || tiles[tb].is_empty() {
                    continue;
                }
                let tile = &tiles[tb];
                let scale32 = scale as f32;
                let vscale = vdupq_n_f32(scale32);
                let vscale_2 = vdup_n_f32(scale32);

                let s_len = tile.single_u.len();
                if s_len > 0 {
                    let mut idx = 0usize;
                    while idx + 8 <= s_len {
                        let (u0, u1, u2, u3) = (
                            *tile.single_u.get_unchecked(idx) as usize,
                            *tile.single_u.get_unchecked(idx + 1) as usize,
                            *tile.single_u.get_unchecked(idx + 2) as usize,
                            *tile.single_u.get_unchecked(idx + 3) as usize,
                        );
                        let (u4, u5, u6, u7) = (
                            *tile.single_u.get_unchecked(idx + 4) as usize,
                            *tile.single_u.get_unchecked(idx + 5) as usize,
                            *tile.single_u.get_unchecked(idx + 6) as usize,
                            *tile.single_u.get_unchecked(idx + 7) as usize,
                        );
                        let (l0, l1, l2, l3) = (
                            *tile.single_v.get_unchecked(idx) as usize,
                            *tile.single_v.get_unchecked(idx + 1) as usize,
                            *tile.single_v.get_unchecked(idx + 2) as usize,
                            *tile.single_v.get_unchecked(idx + 3) as usize,
                        );
                        let (l4, l5, l6, l7) = (
                            *tile.single_v.get_unchecked(idx + 4) as usize,
                            *tile.single_v.get_unchecked(idx + 5) as usize,
                            *tile.single_v.get_unchecked(idx + 6) as usize,
                            *tile.single_v.get_unchecked(idx + 7) as usize,
                        );

                        let (ax_a, ay_a, ar_a) = unpack4!(p_xyr, u0, u1, u2, u3);
                        let (ax_b, ay_b, ar_b) = unpack4!(p_xyr, u4, u5, u6, u7);
                        // Overlap scattered `p_attr[u]` L2 loads with `t_xyr` unpack and `vdivq_f32`.
                        let (pu0, pu1, pu2, pu3) = (
                            p_ptr.add(u0).cast::<f32>(),
                            p_ptr.add(u1).cast::<f32>(),
                            p_ptr.add(u2).cast::<f32>(),
                            p_ptr.add(u3).cast::<f32>(),
                        );
                        let (pu4, pu5, pu6, pu7) = (
                            p_ptr.add(u4).cast::<f32>(),
                            p_ptr.add(u5).cast::<f32>(),
                            p_ptr.add(u6).cast::<f32>(),
                            p_ptr.add(u7).cast::<f32>(),
                        );
                        let (c0, c1, c2, c3) =
                            (vld1_f32(pu0), vld1_f32(pu1), vld1_f32(pu2), vld1_f32(pu3));
                        let (c4, c5, c6, c7) =
                            (vld1_f32(pu4), vld1_f32(pu5), vld1_f32(pu6), vld1_f32(pu7));
                        let (bx_a, by_a, br_a) = unpack4!(t_xyr, l0, l1, l2, l3);
                        let (bx_b, by_b, br_b) = unpack4!(t_xyr, l4, l5, l6, l7);

                        let dx_a = vsubq_f32(ax_a, bx_a);
                        let dy_a = vsubq_f32(ay_a, by_a);
                        let dx_b = vsubq_f32(ax_b, bx_b);
                        let dy_b = vsubq_f32(ay_b, by_b);
                        let d2_a = vfmaq_f32(vfmaq_f32(ones, dx_a, dx_a), dy_a, dy_a);
                        let d2_b = vfmaq_f32(vfmaq_f32(ones, dx_b, dx_b), dy_b, dy_b);
                        let num_a = vmulq_f32(vscale, vaddq_f32(ar_a, br_a));
                        let num_b = vmulq_f32(vscale, vaddq_f32(ar_b, br_b));
                        let m_a = vdivq_f32(num_a, d2_a);
                        let m_b = vdivq_f32(num_b, d2_b);
                        let fx_a = vmulq_f32(m_a, dx_a);
                        let fy_a = vmulq_f32(m_a, dy_a);
                        let fx_b = vmulq_f32(m_b, dx_b);
                        let fy_b = vmulq_f32(m_b, dy_b);

                        let fa_lo = vtrn1q_f32(fx_a, fy_a);
                        let fa_hi = vtrn2q_f32(fx_a, fy_a);
                        let fb_lo = vtrn1q_f32(fx_b, fy_b);
                        let fb_hi = vtrn2q_f32(fx_b, fy_b);

                        let (f0, f2) = (vget_low_f32(fa_lo), vget_high_f32(fa_lo));
                        let (f1, f3) = (vget_low_f32(fa_hi), vget_high_f32(fa_hi));
                        let (f4, f6) = (vget_low_f32(fb_lo), vget_high_f32(fb_lo));
                        let (f5, f7) = (vget_low_f32(fb_hi), vget_high_f32(fb_hi));

                        vst1_f32(pu0, vadd_f32(c0, f0));
                        vst1_f32(pu1, vadd_f32(c1, f1));
                        vst1_f32(pu2, vadd_f32(c2, f2));
                        vst1_f32(pu3, vadd_f32(c3, f3));
                        vst1_f32(pu4, vadd_f32(c4, f4));
                        vst1_f32(pu5, vadd_f32(c5, f5));
                        vst1_f32(pu6, vadd_f32(c6, f6));
                        vst1_f32(pu7, vadd_f32(c7, f7));

                        scatter4!(fx_a, fy_a, l0, l1, l2, l3);
                        scatter4!(fx_b, fy_b, l4, l5, l6, l7);
                        idx += 8;
                    }
                    while idx < s_len {
                        let ui = *tile.single_u.get_unchecked(idx) as usize;
                        let li = *tile.single_v.get_unchecked(idx) as usize;
                        let au = *p_xyr.get_unchecked(ui);
                        let bv = *t_xyr.get_unchecked(li);
                        let (dx, dy) = (au[0] - bv[0], au[1] - bv[1]);
                        let m = scale32 * (au[2] + bv[2]) / (1.0 + dx * dx + dy * dy);
                        let (fx, fy) = (m * dx, m * dy);
                        let u_dst = &mut *p_ptr.add(ui);
                        u_dst[0] += fx;
                        u_dst[1] += fy;
                        let v_dst = &mut *t_ptr.add(li);
                        v_dst[0] -= fx;
                        v_dst[1] -= fy;
                        idx += 1;
                    }
                }

                let p_len = tile.pair_u.len();
                if p_len > 0 {
                    let mut idx = 0usize;
                    while idx + 4 <= p_len {
                        let u0 = *tile.pair_u.get_unchecked(idx) as usize;
                        let u1 = *tile.pair_u.get_unchecked(idx + 1) as usize;
                        let u2 = *tile.pair_u.get_unchecked(idx + 2) as usize;
                        let u3 = *tile.pair_u.get_unchecked(idx + 3) as usize;
                        let [a0_u, b0_u] = *tile.pair_v.get_unchecked(idx);
                        let [a1_u, b1_u] = *tile.pair_v.get_unchecked(idx + 1);
                        let [a2_u, b2_u] = *tile.pair_v.get_unchecked(idx + 2);
                        let [a3_u, b3_u] = *tile.pair_v.get_unchecked(idx + 3);
                        let (a0, a1, a2, a3) =
                            (a0_u as usize, a1_u as usize, a2_u as usize, a3_u as usize);
                        let (b0, b1, b2, b3) =
                            (b0_u as usize, b1_u as usize, b2_u as usize, b3_u as usize);

                        let (ax, ay, ar) = unpack4!(p_xyr, u0, u1, u2, u3);
                        let (pu0, pu1, pu2, pu3) = (
                            p_ptr.add(u0).cast::<f32>(),
                            p_ptr.add(u1).cast::<f32>(),
                            p_ptr.add(u2).cast::<f32>(),
                            p_ptr.add(u3).cast::<f32>(),
                        );
                        let (cur0, cur1, cur2, cur3) =
                            (vld1_f32(pu0), vld1_f32(pu1), vld1_f32(pu2), vld1_f32(pu3));
                        let (bax, bay, bar) = unpack4!(t_xyr, a0, a1, a2, a3);
                        let (bbx, bby, bbr) = unpack4!(t_xyr, b0, b1, b2, b3);

                        let dx_a = vsubq_f32(ax, bax);
                        let dy_a = vsubq_f32(ay, bay);
                        let dx_b = vsubq_f32(ax, bbx);
                        let dy_b = vsubq_f32(ay, bby);
                        let d2_a = vfmaq_f32(vfmaq_f32(ones, dx_a, dx_a), dy_a, dy_a);
                        let d2_b = vfmaq_f32(vfmaq_f32(ones, dx_b, dx_b), dy_b, dy_b);
                        let m_a = vdivq_f32(vmulq_f32(vscale, vaddq_f32(ar, bar)), d2_a);
                        let m_b = vdivq_f32(vmulq_f32(vscale, vaddq_f32(ar, bbr)), d2_b);
                        let fx_a = vmulq_f32(m_a, dx_a);
                        let fy_a = vmulq_f32(m_a, dy_a);
                        let fx_b = vmulq_f32(m_b, dx_b);
                        let fy_b = vmulq_f32(m_b, dy_b);

                        let ufx = vaddq_f32(fx_a, fx_b);
                        let ufy = vaddq_f32(fy_a, fy_b);
                        let uf_lo = vtrn1q_f32(ufx, ufy);
                        let uf_hi = vtrn2q_f32(ufx, ufy);
                        vst1_f32(pu0, vadd_f32(cur0, vget_low_f32(uf_lo)));
                        vst1_f32(pu2, vadd_f32(cur2, vget_high_f32(uf_lo)));
                        vst1_f32(pu1, vadd_f32(cur1, vget_low_f32(uf_hi)));
                        vst1_f32(pu3, vadd_f32(cur3, vget_high_f32(uf_hi)));

                        scatter4!(fx_a, fy_a, a0, a1, a2, a3);
                        scatter4!(fx_b, fy_b, b0, b1, b2, b3);
                        idx += 4;
                    }
                    while idx < p_len {
                        let ui = *tile.pair_u.get_unchecked(idx) as usize;
                        let [l0_u, l1_u] = *tile.pair_v.get_unchecked(idx);
                        let xy_u2 = vld1_f32(p_xyr.get_unchecked(ui).as_ptr());
                        let ru = (*p_xyr.get_unchecked(ui))[2];
                        let (ax, ay) = accumulate_pair_f32x2(
                            l0_u as usize,
                            l1_u as usize,
                            vcombine_f32(xy_u2, xy_u2),
                            vdup_n_f32(scale32 * ru),
                            vscale_2,
                            vone_2,
                            t_xyr,
                            t_ptr,
                        );
                        let u_dst = &mut *p_ptr.add(ui);
                        u_dst[0] += ax;
                        u_dst[1] += ay;
                        idx += 1;
                    }
                }

                let mut start = 0usize;
                for &(u, end_u32) in &tile.u_runs {
                    let end = end_u32 as usize;
                    let ui = u as usize;
                    let au = *p_xyr.get_unchecked(ui);
                    let (xu, yu, ru) = (au[0], au[1], au[2]);
                    let vxu = vdupq_n_f32(xu);
                    let vyu = vdupq_n_f32(yu);
                    let vs_ru = vmulq_f32(vscale, vdupq_n_f32(ru));
                    let slice = &tile.v_local[start..end];
                    if slice.len() == 3 {
                        let (ax, ay) = accum_triple!(slice, vxu, vyu, vs_ru, vscale, t_xyr);
                        let u_dst = &mut *p_ptr.add(ui);
                        u_dst[0] += ax;
                        u_dst[1] += ay;
                        start = end;
                        continue;
                    }
                    let mut vax = vdupq_n_f32(0.0);
                    let mut vay = vdupq_n_f32(0.0);
                    let rem8 = if slice.len() >= 8 {
                        let (chunks8, rem8) = slice.as_chunks::<8>();
                        for ch in chunks8 {
                            let (l0, l1, l2, l3) = (
                                ch[0] as usize,
                                ch[1] as usize,
                                ch[2] as usize,
                                ch[3] as usize,
                            );
                            let (l4, l5, l6, l7) = (
                                ch[4] as usize,
                                ch[5] as usize,
                                ch[6] as usize,
                                ch[7] as usize,
                            );
                            let (bx_a, by_a, br_a) = unpack4!(t_xyr, l0, l1, l2, l3);
                            let (bx_b, by_b, br_b) = unpack4!(t_xyr, l4, l5, l6, l7);
                            let dx_a = vsubq_f32(vxu, bx_a);
                            let dy_a = vsubq_f32(vyu, by_a);
                            let dx_b = vsubq_f32(vxu, bx_b);
                            let dy_b = vsubq_f32(vyu, by_b);
                            let d2_a = vfmaq_f32(vfmaq_f32(ones, dx_a, dx_a), dy_a, dy_a);
                            let d2_b = vfmaq_f32(vfmaq_f32(ones, dx_b, dx_b), dy_b, dy_b);
                            let m_a = vdivq_f32(vfmaq_f32(vs_ru, vscale, br_a), d2_a);
                            let m_b = vdivq_f32(vfmaq_f32(vs_ru, vscale, br_b), d2_b);
                            let fx_a = vmulq_f32(m_a, dx_a);
                            let fy_a = vmulq_f32(m_a, dy_a);
                            let fx_b = vmulq_f32(m_b, dx_b);
                            let fy_b = vmulq_f32(m_b, dy_b);
                            vax = vaddq_f32(vax, vaddq_f32(fx_a, fx_b));
                            vay = vaddq_f32(vay, vaddq_f32(fy_a, fy_b));
                            scatter4!(fx_a, fy_a, l0, l1, l2, l3);
                            scatter4!(fx_b, fy_b, l4, l5, l6, l7);
                        }
                        rem8
                    } else {
                        slice
                    };
                    let (chunks4, rem) = rem8.as_chunks::<4>();
                    for ch in chunks4 {
                        let (l0, l1, l2, l3) = (
                            ch[0] as usize,
                            ch[1] as usize,
                            ch[2] as usize,
                            ch[3] as usize,
                        );
                        let (bx, by, br) = unpack4!(t_xyr, l0, l1, l2, l3);
                        let dx = vsubq_f32(vxu, bx);
                        let dy = vsubq_f32(vyu, by);
                        let d2 = vfmaq_f32(vfmaq_f32(ones, dx, dx), dy, dy);
                        let m = vdivq_f32(vfmaq_f32(vs_ru, vscale, br), d2);
                        let fx = vmulq_f32(m, dx);
                        let fy = vmulq_f32(m, dy);
                        vax = vaddq_f32(vax, fx);
                        vay = vaddq_f32(vay, fy);
                        scatter4!(fx, fy, l0, l1, l2, l3);
                    }
                    let mut ax = vaddvq_f32(vax);
                    let mut ay = vaddvq_f32(vay);
                    if rem.len() == 3 {
                        let (dfx, dfy) = accum_triple!(rem, vxu, vyu, vs_ru, vscale, t_xyr);
                        ax += dfx;
                        ay += dfy;
                    } else if rem.len() == 2 {
                        let xy_u2 = vld1_f32(au.as_ptr());
                        let (dfx, dfy) = accumulate_pair_f32x2(
                            *rem.get_unchecked(0) as usize,
                            *rem.get_unchecked(1) as usize,
                            vcombine_f32(xy_u2, xy_u2),
                            vget_low_f32(vs_ru),
                            vscale_2,
                            vone_2,
                            t_xyr,
                            t_ptr,
                        );
                        ax += dfx;
                        ay += dfy;
                    } else if let Some(&lv) = rem.first() {
                        let l = lv as usize;
                        let b = *t_xyr.get_unchecked(l);
                        let (dx, dy) = (xu - b[0], yu - b[1]);
                        let m = scale32 * (ru + b[2]) / (1.0 + dx * dx + dy * dy);
                        let (fx, fy) = (m * dx, m * dy);
                        ax += fx;
                        ay += fy;
                        let dst = &mut *t_ptr.add(l);
                        dst[0] -= fx;
                        dst[1] -= fy;
                    }
                    let u_dst = &mut *p_ptr.add(ui);
                    u_dst[0] += ax;
                    u_dst[1] += ay;
                    start = end;
                }
            }

            if !direct {
                let vzero = vdupq_n_f32(0.0);
                let len2 = len & !1usize;
                let mut i = 0usize;
                while i < len2 {
                    let tp = t_ptr.add(i).cast::<f32>();
                    let t01 = vld1q_f32(tp);
                    vst1q_f32(tp, vzero);
                    let p01 = p_ptr.add(v_start + i).cast::<f32>();
                    vst1q_f32(p01, vaddq_f32(vld1q_f32(p01), t01));
                    i += 2;
                }
                if i < len {
                    let tp = &mut *t_ptr.add(i);
                    let ta = *tp;
                    *tp = [0.0, 0.0];
                    let v_dst = &mut *p_ptr.add(v_start + i);
                    v_dst[0] += ta[0];
                    v_dst[1] += ta[1];
                }
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub(super) fn accumulate_vtiles_multi_f32(
    layers: &[(&[VTile], f64)],
    p_xyr: &[[f32; 4]],
    p_attr: &mut [[f32; 2]],
    t_attr: &mut [[f32; 2]],
) {
    super::step2d_attraction_tiled_scalar::accumulate_vtiles_multi_f32_scalar(
        layers, p_xyr, p_attr, t_attr,
    );
}

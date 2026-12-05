use super::step2d_attraction_tiled_build::{TILE_B, VTile};

#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn accumulate_pair_f64x2(
    l0: usize,
    l1: usize,
    xy_u: std::arch::aarch64::float64x2_t,
    r_u: f64,
    vscale: std::arch::aarch64::float64x2_t,
    vones: std::arch::aarch64::float64x2_t,
    t_xyr: &[[f64; 3]],
    t_ptr: *mut [f64; 2],
) -> std::arch::aarch64::float64x2_t {
    use std::arch::aarch64::*;
    // SAFETY: Caller verified `l0, l1 < t_xyr.len()` and `t_ptr` bounds.
    unsafe {
        let p0 = t_xyr.get_unchecked(l0).as_ptr();
        let p1 = t_xyr.get_unchecked(l1).as_ptr();
        let xy0 = vld1q_f64(p0);
        let xy1 = vld1q_f64(p1);
        let d0 = vsubq_f64(xy_u, xy0);
        let d1 = vsubq_f64(xy_u, xy1);
        let d2 = vaddq_f64(vones, vpaddq_f64(vmulq_f64(d0, d0), vmulq_f64(d1, d1)));
        let r_v = vcombine_f64(vld1_f64(p0.add(2)), vld1_f64(p1.add(2)));
        let m = vdivq_f64(vmulq_f64(vscale, vaddq_f64(vdupq_n_f64(r_u), r_v)), d2);
        let f0 = vmulq_laneq_f64::<0>(d0, m);
        let f1 = vmulq_laneq_f64::<1>(d1, m);
        let tp0 = t_ptr.add(l0).cast::<f64>();
        vst1q_f64(tp0, vsubq_f64(vld1q_f64(tp0), f0));
        let tp1 = t_ptr.add(l1).cast::<f64>();
        vst1q_f64(tp1, vsubq_f64(vld1q_f64(tp1), f1));
        vaddq_f64(f0, f1)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn accumulate_single_quad_f64(
    u: [usize; 4],
    l: [usize; 4],
    vscale: std::arch::aarch64::float64x2_t,
    vones: std::arch::aarch64::float64x2_t,
    p_xyr: &[[f64; 3]],
    t_xyr: &[[f64; 3]],
    p_ptr: *mut [f64; 2],
    t_ptr: *mut [f64; 2],
) {
    use std::arch::aarch64::*;
    // SAFETY: Caller verified `u[k] < p_xyr.len()` and `l[k] < t_xyr.len()` and valid pointers.
    unsafe {
        let au0 = p_xyr.get_unchecked(u[0]).as_ptr();
        let au1 = p_xyr.get_unchecked(u[1]).as_ptr();
        let au2 = p_xyr.get_unchecked(u[2]).as_ptr();
        let au3 = p_xyr.get_unchecked(u[3]).as_ptr();
        let bv0 = t_xyr.get_unchecked(l[0]).as_ptr();
        let bv1 = t_xyr.get_unchecked(l[1]).as_ptr();
        let bv2 = t_xyr.get_unchecked(l[2]).as_ptr();
        let bv3 = t_xyr.get_unchecked(l[3]).as_ptr();

        let d0 = vsubq_f64(vld1q_f64(au0), vld1q_f64(bv0));
        let d1 = vsubq_f64(vld1q_f64(au1), vld1q_f64(bv1));
        let d2 = vsubq_f64(vld1q_f64(au2), vld1q_f64(bv2));
        let d3 = vsubq_f64(vld1q_f64(au3), vld1q_f64(bv3));

        let d2_a = vaddq_f64(vones, vpaddq_f64(vmulq_f64(d0, d0), vmulq_f64(d1, d1)));
        let d2_b = vaddq_f64(vones, vpaddq_f64(vmulq_f64(d2, d2), vmulq_f64(d3, d3)));

        let r_ua = vcombine_f64(vld1_f64(au0.add(2)), vld1_f64(au1.add(2)));
        let r_ub = vcombine_f64(vld1_f64(au2.add(2)), vld1_f64(au3.add(2)));
        let r_va = vcombine_f64(vld1_f64(bv0.add(2)), vld1_f64(bv1.add(2)));
        let r_vb = vcombine_f64(vld1_f64(bv2.add(2)), vld1_f64(bv3.add(2)));

        let m_a = vdivq_f64(vmulq_f64(vscale, vaddq_f64(r_ua, r_va)), d2_a);
        let m_b = vdivq_f64(vmulq_f64(vscale, vaddq_f64(r_ub, r_vb)), d2_b);

        let f0 = vmulq_laneq_f64::<0>(d0, m_a);
        let f1 = vmulq_laneq_f64::<1>(d1, m_a);
        let f2 = vmulq_laneq_f64::<0>(d2, m_b);
        let f3 = vmulq_laneq_f64::<1>(d3, m_b);

        let pu0 = p_ptr.add(u[0]).cast::<f64>();
        vst1q_f64(pu0, vaddq_f64(vld1q_f64(pu0), f0));
        let pu1 = p_ptr.add(u[1]).cast::<f64>();
        vst1q_f64(pu1, vaddq_f64(vld1q_f64(pu1), f1));
        let pu2 = p_ptr.add(u[2]).cast::<f64>();
        vst1q_f64(pu2, vaddq_f64(vld1q_f64(pu2), f2));
        let pu3 = p_ptr.add(u[3]).cast::<f64>();
        vst1q_f64(pu3, vaddq_f64(vld1q_f64(pu3), f3));

        // Sequential updates to `t_ptr` prevent lost writes if any `l[k]` collides.
        let pt0 = t_ptr.add(l[0]).cast::<f64>();
        vst1q_f64(pt0, vsubq_f64(vld1q_f64(pt0), f0));
        let pt1 = t_ptr.add(l[1]).cast::<f64>();
        vst1q_f64(pt1, vsubq_f64(vld1q_f64(pt1), f1));
        let pt2 = t_ptr.add(l[2]).cast::<f64>();
        vst1q_f64(pt2, vsubq_f64(vld1q_f64(pt2), f2));
        let pt3 = t_ptr.add(l[3]).cast::<f64>();
        vst1q_f64(pt3, vsubq_f64(vld1q_f64(pt3), f3));
    }
}

#[cfg(target_arch = "aarch64")]
pub(super) fn accumulate_vtiles_multi_f64(
    layers: &[(&[VTile], f64)],
    p_xyr: &[[f64; 3]],
    p_attr: &mut [[f64; 2]],
    t_attr: &mut [[f64; 2]],
) {
    use std::arch::aarch64::*;
    let n = p_xyr.len();
    assert!(p_attr.len() >= n);
    let num_tiles = n.div_ceil(TILE_B);
    let direct = num_tiles <= 1;
    if !direct {
        assert!(t_attr.len() >= TILE_B.min(n));
    }

    // SAFETY: Bounds on `p_xyr`, `p_attr`, `t_attr` are verified above, and `VTile` vertex
    // indices satisfy `u < n` and local `lv < len <= TILE_B`.
    unsafe {
        let vones = vdupq_n_f64(1.0);
        let vzero = vdupq_n_f64(0.0);
        let t_ptr: *mut [f64; 2] = if direct {
            p_attr.as_mut_ptr()
        } else {
            t_attr.as_mut_ptr()
        };
        let p_ptr: *mut [f64; 2] = p_attr.as_mut_ptr();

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
                let vscale = vdupq_n_f64(scale);

                let s_len = tile.single_u.len();
                let mut idx = 0usize;
                while idx + 4 <= s_len {
                    accumulate_single_quad_f64(
                        [
                            *tile.single_u.get_unchecked(idx) as usize,
                            *tile.single_u.get_unchecked(idx + 1) as usize,
                            *tile.single_u.get_unchecked(idx + 2) as usize,
                            *tile.single_u.get_unchecked(idx + 3) as usize,
                        ],
                        [
                            *tile.single_v.get_unchecked(idx) as usize,
                            *tile.single_v.get_unchecked(idx + 1) as usize,
                            *tile.single_v.get_unchecked(idx + 2) as usize,
                            *tile.single_v.get_unchecked(idx + 3) as usize,
                        ],
                        vscale,
                        vones,
                        p_xyr,
                        t_xyr,
                        p_ptr,
                        t_ptr,
                    );
                    idx += 4;
                }
                while idx < s_len {
                    let ui = *tile.single_u.get_unchecked(idx) as usize;
                    let li = *tile.single_v.get_unchecked(idx) as usize;
                    let au = *p_xyr.get_unchecked(ui);
                    let bv = *t_xyr.get_unchecked(li);
                    let (dx, dy) = (au[0] - bv[0], au[1] - bv[1]);
                    let m = scale * (au[2] + bv[2]) / (1.0 + dx * dx + dy * dy);
                    let (fx, fy) = (m * dx, m * dy);
                    let u_dst = &mut *p_ptr.add(ui);
                    u_dst[0] += fx;
                    u_dst[1] += fy;
                    let v_dst = &mut *t_ptr.add(li);
                    v_dst[0] -= fx;
                    v_dst[1] -= fy;
                    idx += 1;
                }

                let p_len = tile.pair_u.len();
                for pidx in 0..p_len {
                    let ui = *tile.pair_u.get_unchecked(pidx) as usize;
                    let [l0_u, l1_u] = *tile.pair_v.get_unchecked(pidx);
                    let au_ptr = p_xyr.get_unchecked(ui).as_ptr();
                    let df = accumulate_pair_f64x2(
                        l0_u as usize,
                        l1_u as usize,
                        vld1q_f64(au_ptr),
                        *au_ptr.add(2),
                        vscale,
                        vones,
                        t_xyr,
                        t_ptr,
                    );
                    let pu = p_ptr.add(ui).cast::<f64>();
                    vst1q_f64(pu, vaddq_f64(vld1q_f64(pu), df));
                }

                let mut start = 0usize;
                for &(u, end_u32) in &tile.u_runs {
                    let end = end_u32 as usize;
                    let ui = u as usize;
                    let au_ptr = p_xyr.get_unchecked(ui).as_ptr();
                    let xy_u = vld1q_f64(au_ptr);
                    let r_u = *au_ptr.add(2);
                    let vr_u = vdupq_n_f64(r_u);
                    let (mut vacc0, mut vacc1) = (vzero, vzero);
                    let slice = &tile.v_local[start..end];
                    let (chunks4, rem4) = slice.as_chunks::<4>();
                    for ch in chunks4 {
                        let (l0, l1, l2, l3) = (
                            ch[0] as usize,
                            ch[1] as usize,
                            ch[2] as usize,
                            ch[3] as usize,
                        );
                        let (p0, p1, p2, p3) = (
                            t_xyr.get_unchecked(l0).as_ptr(),
                            t_xyr.get_unchecked(l1).as_ptr(),
                            t_xyr.get_unchecked(l2).as_ptr(),
                            t_xyr.get_unchecked(l3).as_ptr(),
                        );
                        let d0 = vsubq_f64(xy_u, vld1q_f64(p0));
                        let d1 = vsubq_f64(xy_u, vld1q_f64(p1));
                        let d2 = vsubq_f64(xy_u, vld1q_f64(p2));
                        let d3 = vsubq_f64(xy_u, vld1q_f64(p3));
                        let d2_a =
                            vaddq_f64(vones, vpaddq_f64(vmulq_f64(d0, d0), vmulq_f64(d1, d1)));
                        let d2_b =
                            vaddq_f64(vones, vpaddq_f64(vmulq_f64(d2, d2), vmulq_f64(d3, d3)));
                        let rv_a = vcombine_f64(vld1_f64(p0.add(2)), vld1_f64(p1.add(2)));
                        let rv_b = vcombine_f64(vld1_f64(p2.add(2)), vld1_f64(p3.add(2)));
                        let m_a = vdivq_f64(vmulq_f64(vscale, vaddq_f64(vr_u, rv_a)), d2_a);
                        let m_b = vdivq_f64(vmulq_f64(vscale, vaddq_f64(vr_u, rv_b)), d2_b);
                        let f0 = vmulq_laneq_f64::<0>(d0, m_a);
                        let f1 = vmulq_laneq_f64::<1>(d1, m_a);
                        let f2 = vmulq_laneq_f64::<0>(d2, m_b);
                        let f3 = vmulq_laneq_f64::<1>(d3, m_b);
                        vacc0 = vaddq_f64(vacc0, vaddq_f64(f0, f1));
                        vacc1 = vaddq_f64(vacc1, vaddq_f64(f2, f3));
                        // Edges inside a single half-CSR row have distinct targets `l0..l3`.
                        let tp0 = t_ptr.add(l0).cast::<f64>();
                        vst1q_f64(tp0, vsubq_f64(vld1q_f64(tp0), f0));
                        let tp1 = t_ptr.add(l1).cast::<f64>();
                        vst1q_f64(tp1, vsubq_f64(vld1q_f64(tp1), f1));
                        let tp2 = t_ptr.add(l2).cast::<f64>();
                        vst1q_f64(tp2, vsubq_f64(vld1q_f64(tp2), f2));
                        let tp3 = t_ptr.add(l3).cast::<f64>();
                        vst1q_f64(tp3, vsubq_f64(vld1q_f64(tp3), f3));
                    }
                    let mut vacc = vaddq_f64(vacc0, vacc1);
                    let mut r_idx = 0usize;
                    if rem4.len() >= 2 {
                        let df = accumulate_pair_f64x2(
                            *rem4.get_unchecked(0) as usize,
                            *rem4.get_unchecked(1) as usize,
                            xy_u,
                            r_u,
                            vscale,
                            vones,
                            t_xyr,
                            t_ptr,
                        );
                        vacc = vaddq_f64(vacc, df);
                        r_idx = 2;
                    }
                    if r_idx < rem4.len() {
                        let l = *rem4.get_unchecked(r_idx) as usize;
                        let bv = *t_xyr.get_unchecked(l);
                        let xu = vgetq_lane_f64::<0>(xy_u);
                        let yu = vgetq_lane_f64::<1>(xy_u);
                        let (dx, dy) = (xu - bv[0], yu - bv[1]);
                        let m = scale * (r_u + bv[2]) / (1.0 + dx * dx + dy * dy);
                        let f = vcombine_f64(vdup_n_f64(m * dx), vdup_n_f64(m * dy));
                        vacc = vaddq_f64(vacc, f);
                        let tp = t_ptr.add(l).cast::<f64>();
                        vst1q_f64(tp, vsubq_f64(vld1q_f64(tp), f));
                    }
                    let pu = p_ptr.add(ui).cast::<f64>();
                    vst1q_f64(pu, vaddq_f64(vld1q_f64(pu), vacc));
                    start = end;
                }
            }

            if !direct {
                for i in 0..len {
                    let tp = t_ptr.add(i).cast::<f64>();
                    let tv = vld1q_f64(tp);
                    vst1q_f64(tp, vzero);
                    let pp = p_ptr.add(v_start + i).cast::<f64>();
                    vst1q_f64(pp, vaddq_f64(vld1q_f64(pp), tv));
                }
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub(super) fn accumulate_vtiles_multi_f64(
    layers: &[(&[VTile], f64)],
    p_xyr: &[[f64; 3]],
    p_attr: &mut [[f64; 2]],
    t_attr: &mut [[f64; 2]],
) {
    let n = p_xyr.len();
    let num_tiles = n.div_ceil(TILE_B);
    let direct = num_tiles <= 1;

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
        if !direct {
            t_attr[..len].fill([0.0, 0.0]);
        }

        for &(tiles, scale) in layers {
            if scale == 0.0 || tb >= tiles.len() || tiles[tb].is_empty() {
                continue;
            }
            let tile = &tiles[tb];

            for (&u, &lv) in tile.single_u.iter().zip(tile.single_v.iter()) {
                let ui = u as usize;
                let li = lv as usize;
                let au = p_xyr[ui];
                let b = t_xyr[li];
                let (dx, dy) = (au[0] - b[0], au[1] - b[1]);
                let m = scale * (au[2] + b[2]) / (1.0 + dx * dx + dy * dy);
                let (fx, fy) = (m * dx, m * dy);
                p_attr[ui][0] += fx;
                p_attr[ui][1] += fy;
                if direct {
                    p_attr[li][0] -= fx;
                    p_attr[li][1] -= fy;
                } else {
                    t_attr[li][0] -= fx;
                    t_attr[li][1] -= fy;
                }
            }

            for (&u, &[l0_u, l1_u]) in tile.pair_u.iter().zip(tile.pair_v.iter()) {
                let ui = u as usize;
                let (l0, l1) = (l0_u as usize, l1_u as usize);
                let (au, b0, b1) = (p_xyr[ui], t_xyr[l0], t_xyr[l1]);
                let (dx0, dy0) = (au[0] - b0[0], au[1] - b0[1]);
                let (dx1, dy1) = (au[0] - b1[0], au[1] - b1[1]);
                let m0 = scale * (au[2] + b0[2]) / (1.0 + dx0 * dx0 + dy0 * dy0);
                let m1 = scale * (au[2] + b1[2]) / (1.0 + dx1 * dx1 + dy1 * dy1);
                let (fx0, fy0, fx1, fy1) = (m0 * dx0, m0 * dy0, m1 * dx1, m1 * dy1);
                p_attr[ui][0] += fx0 + fx1;
                p_attr[ui][1] += fy0 + fy1;
                if direct {
                    p_attr[l0][0] -= fx0;
                    p_attr[l0][1] -= fy0;
                    p_attr[l1][0] -= fx1;
                    p_attr[l1][1] -= fy1;
                } else {
                    t_attr[l0][0] -= fx0;
                    t_attr[l0][1] -= fy0;
                    t_attr[l1][0] -= fx1;
                    t_attr[l1][1] -= fy1;
                }
            }

            let mut start = 0usize;
            for &(u, end_u32) in &tile.u_runs {
                let end = end_u32 as usize;
                let ui = u as usize;
                let au = p_xyr[ui];
                let (xu, yu, ru) = (au[0], au[1], au[2]);
                let (mut ax0, mut ay0, mut ax1, mut ay1) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
                let slice = &tile.v_local[start..end];
                let (chunks, rem) = slice.as_chunks::<4>();
                for ch in chunks {
                    let (l0, l1, l2, l3) = (
                        ch[0] as usize,
                        ch[1] as usize,
                        ch[2] as usize,
                        ch[3] as usize,
                    );
                    let (b0, b1, b2, b3) = (t_xyr[l0], t_xyr[l1], t_xyr[l2], t_xyr[l3]);
                    let (dx0, dy0) = (xu - b0[0], yu - b0[1]);
                    let (dx1, dy1) = (xu - b1[0], yu - b1[1]);
                    let (dx2, dy2) = (xu - b2[0], yu - b2[1]);
                    let (dx3, dy3) = (xu - b3[0], yu - b3[1]);
                    let m0 = scale * (ru + b0[2]) / (1.0 + dx0 * dx0 + dy0 * dy0);
                    let m1 = scale * (ru + b1[2]) / (1.0 + dx1 * dx1 + dy1 * dy1);
                    let m2 = scale * (ru + b2[2]) / (1.0 + dx2 * dx2 + dy2 * dy2);
                    let m3 = scale * (ru + b3[2]) / (1.0 + dx3 * dx3 + dy3 * dy3);
                    let (fx0, fy0, fx1, fy1) = (m0 * dx0, m0 * dy0, m1 * dx1, m1 * dy1);
                    let (fx2, fy2, fx3, fy3) = (m2 * dx2, m2 * dy2, m3 * dx3, m3 * dy3);
                    ax0 += fx0 + fx2;
                    ay0 += fy0 + fy2;
                    ax1 += fx1 + fx3;
                    ay1 += fy1 + fy3;
                    let dst = if direct { &mut *p_attr } else { &mut *t_attr };
                    dst[l0][0] -= fx0;
                    dst[l0][1] -= fy0;
                    dst[l1][0] -= fx1;
                    dst[l1][1] -= fy1;
                    dst[l2][0] -= fx2;
                    dst[l2][1] -= fy2;
                    dst[l3][0] -= fx3;
                    dst[l3][1] -= fy3;
                }
                for &lv in rem {
                    let l = lv as usize;
                    let b = t_xyr[l];
                    let (dx, dy) = (xu - b[0], yu - b[1]);
                    let m = scale * (ru + b[2]) / (1.0 + dx * dx + dy * dy);
                    let (fx, fy) = (m * dx, m * dy);
                    ax0 += fx;
                    ay0 += fy;
                    let dst = if direct { &mut *p_attr } else { &mut *t_attr };
                    dst[l][0] -= fx;
                    dst[l][1] -= fy;
                }
                p_attr[ui][0] += ax0 + ax1;
                p_attr[ui][1] += ay0 + ay1;
                start = end;
            }
        }
        if !direct {
            for i in 0..len {
                p_attr[v_start + i][0] += t_attr[i][0];
                p_attr[v_start + i][1] += t_attr[i][1];
            }
        }
    }
}

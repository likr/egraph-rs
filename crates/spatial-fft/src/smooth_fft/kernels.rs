use super::plan::{SmoothComplex, SmoothPlan1d, StagePlan, ensure_smooth_plan_pair};

const TILE_W: usize = 8;
const SQRT_3_OVER_2: f64 = 0.866_025_403_784_438_6;
const COS_2PI_5: f64 = 0.309_016_994_374_947_45;
const COS_4PI_5: f64 = -0.809_016_994_374_947_5;
const SIN_2PI_5: f64 = 0.951_056_516_295_153_5;
const SIN_4PI_5: f64 = 0.587_785_252_292_473_1;

#[inline]
fn stockham_stage<C: SmoothComplex + 'static, const INVERSE: bool>(
    src: &[C],
    dst: &mut [C],
    stage: &StagePlan<C>,
) {
    #[cfg(target_arch = "aarch64")]
    if std::any::TypeId::of::<C>() == std::any::TypeId::of::<crate::Complex32>() && stage.p >= 2 {
        // SAFETY: `TypeId` guarantees `C` and `Complex32` are the identical concrete type.
        let (src_c32, dst_c32, stage_c32) = unsafe {
            (
                std::slice::from_raw_parts(src.as_ptr().cast::<crate::Complex32>(), src.len()),
                std::slice::from_raw_parts_mut(
                    dst.as_mut_ptr().cast::<crate::Complex32>(),
                    dst.len(),
                ),
                &*(stage as *const StagePlan<C>).cast::<StagePlan<crate::Complex32>>(),
            )
        };
        if super::kernels_neon::stockham_stage_c32_neon::<INVERSE>(src_c32, dst_c32, stage_c32) {
            return;
        }
    }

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

#[allow(clippy::too_many_arguments)]
fn transform_columns<C: SmoothComplex + 'static>(
    data: &mut [C],
    width: usize,
    height: usize,
    active_cols: usize,
    active_read_rows: usize,
    active_write_rows: usize,
    col_buf: &mut Vec<C>,
    scratch: &mut [C],
    col_plan: &SmoothPlan1d<C>,
    inverse: bool,
) {
    let needed = TILE_W * height;
    if col_buf.len() < needed {
        col_buf.resize(needed, C::ZERO);
    }

    let mut col = 0usize;
    while col < active_cols {
        let tile = (active_cols - col).min(TILE_W);
        for row in 0..active_read_rows {
            let src_row = row * width + col;
            for t in 0..tile {
                col_buf[t * height + row] = data[src_row + t];
            }
        }
        if active_read_rows < height {
            for t in 0..tile {
                col_buf[t * height + active_read_rows..(t + 1) * height].fill(C::ZERO);
            }
        }
        for t in 0..tile {
            let col_slice = &mut col_buf[t * height..(t + 1) * height];
            smooth_fft_1d_dispatched(col_slice, scratch, col_plan, inverse);
        }
        for row in 0..active_write_rows {
            let dst_row = row * width + col;
            for t in 0..tile {
                data[dst_row + t] = col_buf[t * height + row];
            }
        }
        col += tile;
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn smooth_fft_2d_pruned_inner<C: SmoothComplex + 'static>(
    plans: &mut [SmoothPlan1d<C>; 2],
    next_plan_slot: &mut usize,
    scratch: &mut Vec<C>,
    col_buf: &mut Vec<C>,
    data: &mut [C],
    width: usize,
    height: usize,
    active_cols: usize,
    active_read_rows: usize,
    active_write_rows: usize,
    inverse: bool,
) {
    let (row_slot, col_slot) = ensure_smooth_plan_pair(plans, next_plan_slot, width, height);
    let max_dim = width.max(height);
    if scratch.len() < max_dim {
        scratch.resize(max_dim, C::ZERO);
    }

    if width > 1 {
        let row_plan = &plans[row_slot];
        for row in 0..active_read_rows {
            let start = row * width;
            smooth_fft_1d_dispatched(&mut data[start..start + width], scratch, row_plan, inverse);
        }
    }

    if height > 1 {
        let col_plan = &plans[col_slot];
        transform_columns(
            data,
            width,
            height,
            active_cols,
            active_read_rows,
            active_write_rows,
            col_buf,
            scratch,
            col_plan,
            inverse,
        );
    }
}

use std::any::TypeId;

use egraph_core::Scalar;
use egraph_neighborhood::{Hop2Budget, RowNormalized12HopAffinities};

use super::space::TsNetCore;
use super::step2d::TsNet2dWorkspace;
pub(super) use super::step2d_attraction_perm::{enter_permuted_2d, exit_permuted_2d};
use super::step2d_attraction_tiled_build::VTile;
pub(super) use super::step2d_attraction_tiled_cache::Factorized2dCache;
use super::step2d_attraction_tiled_cache::FactorizedScratch;
use super::step2d_attraction_tiled_kernels::accumulate_vtiles_multi_f32;
use super::step2d_attraction_tiled_kernels_f64::accumulate_vtiles_multi_f64;

#[inline]
#[allow(clippy::too_many_arguments)]
fn run_2hop_tiles_f64(
    cache_tiles_coarse: &[VTile],
    cache_tiles_fine: &[VTile],
    has_coarse: bool,
    use_coarse: bool,
    scale2: f64,
    p_xyr: &[[f64; 3]],
    p_attr: &mut [[f64; 2]],
    t_attr: &mut [[f64; 2]],
) {
    if use_coarse {
        accumulate_vtiles_multi_f64(&[(cache_tiles_coarse, scale2)], p_xyr, p_attr, t_attr);
    } else if has_coarse {
        accumulate_vtiles_multi_f64(
            &[(cache_tiles_coarse, scale2), (cache_tiles_fine, scale2)],
            p_xyr,
            p_attr,
            t_attr,
        );
    } else {
        accumulate_vtiles_multi_f64(&[(cache_tiles_fine, scale2)], p_xyr, p_attr, t_attr);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn run_2hop_tiles_f32(
    cache_tiles_coarse: &[VTile],
    cache_tiles_fine: &[VTile],
    has_coarse: bool,
    use_coarse: bool,
    scale2: f64,
    p_xyr: &[[f32; 4]],
    p_attr: &mut [[f32; 2]],
    t_attr: &mut [[f32; 2]],
) {
    if use_coarse {
        accumulate_vtiles_multi_f32(&[(cache_tiles_coarse, scale2)], p_xyr, p_attr, t_attr);
    } else if has_coarse {
        accumulate_vtiles_multi_f32(
            &[(cache_tiles_coarse, scale2), (cache_tiles_fine, scale2)],
            p_xyr,
            p_attr,
            t_attr,
        );
    } else {
        accumulate_vtiles_multi_f32(&[(cache_tiles_fine, scale2)], p_xyr, p_attr, t_attr);
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_tiled_f64<S: Scalar>(
    ws: &mut TsNet2dWorkspace,
    n: usize,
    xs: &[S],
    ys: &[S],
    exaggeration: f64,
    attr_gamma: f64,
    eff_w2: f64,
    eff_budget: Hop2Budget,
    use_coarse: bool,
) {
    let cache = ws.factorized_cache.as_mut().expect("cache initialized");
    let stage_key = (eff_w2.to_bits(), eff_budget.to_bits_key(), use_coarse);
    let FactorizedScratch::F64 {
        p_r1,
        p_r2,
        p_xyr,
        p_attr,
        t_attr,
    } = &mut cache.scratch
    else {
        unreachable!("f64 cache variant mismatch");
    };
    assert!(
        xs.len() >= n
            && ys.len() >= n
            && p_r1.len() >= n
            && p_r2.len() >= n
            && cache.inv_perm.len() >= n
            && cache.perm.len() >= n
            && p_xyr.len() >= n
            && p_attr.len() >= n
            && ws.attr_x.len() >= n
            && ws.attr_y.len() >= n
    );

    let two_pass = !matches!(eff_budget, Hop2Budget::Uncapped);
    let reload_r1 = two_pass || cache.permuted_order || cache.cached_stage_key != Some(stage_key);
    // SAFETY: Slice lengths `>= n` and bijection bounds on `perm` / `inv_perm` verified above.
    unsafe {
        if cache.permuted_order {
            if TypeId::of::<S>() == TypeId::of::<f64>() {
                let x_ptr = xs.as_ptr().cast::<f64>();
                let y_ptr = ys.as_ptr().cast::<f64>();
                let r_ptr = p_r1.as_ptr();
                let dst_ptr = p_xyr.as_mut_ptr();
                for p in 0..n {
                    *dst_ptr.add(p) = [*x_ptr.add(p), *y_ptr.add(p), *r_ptr.add(p)];
                }
            } else {
                for p in 0..n {
                    *p_xyr.get_unchecked_mut(p) = [
                        xs.get_unchecked(p).to_f64(),
                        ys.get_unchecked(p).to_f64(),
                        *p_r1.get_unchecked(p),
                    ];
                }
            }
        } else {
            if reload_r1 {
                for (dst, &r) in p_xyr[..n].iter_mut().zip(p_r1[..n].iter()) {
                    dst[2] = r;
                }
            }
            let inv_ptr = cache.inv_perm.as_ptr();
            let dst_ptr = p_xyr.as_mut_ptr();
            if TypeId::of::<S>() == TypeId::of::<f64>() {
                let x_ptr = xs.as_ptr().cast::<f64>();
                let y_ptr = ys.as_ptr().cast::<f64>();
                for p in 0..n {
                    let orig = *inv_ptr.add(p) as usize;
                    *dst_ptr.add(p).cast::<[f64; 2]>() = [*x_ptr.add(orig), *y_ptr.add(orig)];
                }
            } else {
                for p in 0..n {
                    let orig = *inv_ptr.add(p) as usize;
                    *dst_ptr.add(p).cast::<[f64; 2]>() = [
                        xs.get_unchecked(orig).to_f64(),
                        ys.get_unchecked(orig).to_f64(),
                    ];
                }
            }
        }
    }
    cache.cached_stage_key = if two_pass { None } else { Some(stage_key) };
    p_attr.fill([0.0, 0.0]);

    let base_scale = exaggeration * attr_gamma;
    if two_pass {
        accumulate_vtiles_multi_f64(&[(&cache.tiles_1hop, base_scale)], p_xyr, p_attr, t_attr);
        if eff_w2 > 0.0 && cache.has_nonzero_r2 {
            for (dst, &r) in p_xyr[..n].iter_mut().zip(p_r2[..n].iter()) {
                dst[2] = r;
            }
            run_2hop_tiles_f64(
                &cache.tiles_2hop_coarse,
                &cache.tiles_2hop_fine,
                cache.has_coarse,
                use_coarse,
                base_scale,
                p_xyr,
                p_attr,
                t_attr,
            );
        }
    } else {
        let w2_scale = eff_w2 * base_scale;
        if w2_scale > 0.0 {
            if use_coarse {
                accumulate_vtiles_multi_f64(
                    &[
                        (&cache.tiles_1hop, base_scale),
                        (&cache.tiles_2hop_coarse, w2_scale),
                    ],
                    p_xyr,
                    p_attr,
                    t_attr,
                );
            } else if cache.has_coarse {
                accumulate_vtiles_multi_f64(
                    &[
                        (&cache.tiles_1hop, base_scale),
                        (&cache.tiles_2hop_coarse, w2_scale),
                        (&cache.tiles_2hop_fine, w2_scale),
                    ],
                    p_xyr,
                    p_attr,
                    t_attr,
                );
            } else {
                accumulate_vtiles_multi_f64(
                    &[
                        (&cache.tiles_1hop, base_scale),
                        (&cache.tiles_2hop_fine, w2_scale),
                    ],
                    p_xyr,
                    p_attr,
                    t_attr,
                );
            }
        } else {
            accumulate_vtiles_multi_f64(&[(&cache.tiles_1hop, base_scale)], p_xyr, p_attr, t_attr);
        }
    }

    // SAFETY: Bounds verified above.
    unsafe {
        if cache.permuted_order {
            let ax_ptr = ws.attr_x.as_mut_ptr();
            let ay_ptr = ws.attr_y.as_mut_ptr();
            #[cfg(target_arch = "aarch64")]
            {
                use std::arch::aarch64::{vld2q_f64, vst1q_f64};
                let pa_ptr = p_attr.as_ptr().cast::<f64>();
                let n2 = n & !1usize;
                let mut p = 0usize;
                while p < n2 {
                    let v = vld2q_f64(pa_ptr.add(p * 2));
                    vst1q_f64(ax_ptr.add(p), v.0);
                    vst1q_f64(ay_ptr.add(p), v.1);
                    p += 2;
                }
                if p < n {
                    let a = *p_attr.get_unchecked(p);
                    *ax_ptr.add(p) = a[0];
                    *ay_ptr.add(p) = a[1];
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            for p in 0..n {
                let a = *p_attr.get_unchecked(p);
                *ax_ptr.add(p) = a[0];
                *ay_ptr.add(p) = a[1];
            }
        } else {
            let perm_ptr = cache.perm.as_ptr();
            for orig in 0..n {
                let p = *perm_ptr.add(orig) as usize;
                let a = *p_attr.get_unchecked(p);
                *ws.attr_x.get_unchecked_mut(orig) = a[0];
                *ws.attr_y.get_unchecked_mut(orig) = a[1];
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_tiled_f32<S: Scalar>(
    ws: &mut TsNet2dWorkspace,
    n: usize,
    xs: &[S],
    ys: &[S],
    exaggeration: f64,
    attr_gamma: f64,
    eff_w2: f64,
    eff_budget: Hop2Budget,
    use_coarse: bool,
) {
    let cache = ws.factorized_cache.as_mut().expect("cache initialized");
    let stage_key = (eff_w2.to_bits(), eff_budget.to_bits_key(), use_coarse);
    let FactorizedScratch::F32 {
        p_r1,
        r_norm1,
        p_r2,
        r_norm2,
        p_xyr,
        p_attr,
        t_attr,
    } = &mut cache.scratch
    else {
        unreachable!("f32 cache variant mismatch");
    };
    assert!(
        xs.len() >= n
            && ys.len() >= n
            && p_r1.len() >= n
            && p_r2.len() >= n
            && cache.inv_perm.len() >= n
            && cache.perm.len() >= n
            && p_xyr.len() >= n
            && p_attr.len() >= n
            && ws.attr_x.len() >= n
            && ws.attr_y.len() >= n
    );

    let two_pass = !matches!(eff_budget, Hop2Budget::Uncapped);
    let reload_r1 = two_pass || cache.permuted_order || cache.cached_stage_key != Some(stage_key);
    // SAFETY: Slice lengths `>= n` and bijection bounds verified above.
    unsafe {
        if cache.permuted_order {
            for p in 0..n {
                *p_xyr.get_unchecked_mut(p) = [
                    xs.get_unchecked(p).to_f64() as f32,
                    ys.get_unchecked(p).to_f64() as f32,
                    *p_r1.get_unchecked(p),
                    0.0,
                ];
            }
        } else {
            if reload_r1 {
                for (dst, &r) in p_xyr[..n].iter_mut().zip(p_r1[..n].iter()) {
                    dst[2] = r;
                }
            }
            let inv_ptr = cache.inv_perm.as_ptr();
            let dst_ptr = p_xyr.as_mut_ptr();
            for p in 0..n {
                let orig = *inv_ptr.add(p) as usize;
                *dst_ptr.add(p).cast::<[f32; 2]>() = [
                    xs.get_unchecked(orig).to_f64() as f32,
                    ys.get_unchecked(orig).to_f64() as f32,
                ];
            }
        }
    }
    cache.cached_stage_key = if two_pass { None } else { Some(stage_key) };
    p_attr.fill([0.0, 0.0]);

    let exag_gamma = exaggeration * attr_gamma;
    let scale1 = exag_gamma * *r_norm1;
    if two_pass {
        accumulate_vtiles_multi_f32(&[(&cache.tiles_1hop, scale1)], p_xyr, p_attr, t_attr);
        if eff_w2 > 0.0 && cache.has_nonzero_r2 {
            for (dst, &r) in p_xyr[..n].iter_mut().zip(p_r2[..n].iter()) {
                dst[2] = r;
            }
            let scale2 = exag_gamma * *r_norm2;
            run_2hop_tiles_f32(
                &cache.tiles_2hop_coarse,
                &cache.tiles_2hop_fine,
                cache.has_coarse,
                use_coarse,
                scale2,
                p_xyr,
                p_attr,
                t_attr,
            );
        }
    } else {
        let w2_scale = eff_w2 * scale1;
        if w2_scale > 0.0 {
            if use_coarse {
                accumulate_vtiles_multi_f32(
                    &[
                        (&cache.tiles_1hop, scale1),
                        (&cache.tiles_2hop_coarse, w2_scale),
                    ],
                    p_xyr,
                    p_attr,
                    t_attr,
                );
            } else if cache.has_coarse {
                accumulate_vtiles_multi_f32(
                    &[
                        (&cache.tiles_1hop, scale1),
                        (&cache.tiles_2hop_coarse, w2_scale),
                        (&cache.tiles_2hop_fine, w2_scale),
                    ],
                    p_xyr,
                    p_attr,
                    t_attr,
                );
            } else {
                accumulate_vtiles_multi_f32(
                    &[
                        (&cache.tiles_1hop, scale1),
                        (&cache.tiles_2hop_fine, w2_scale),
                    ],
                    p_xyr,
                    p_attr,
                    t_attr,
                );
            }
        } else {
            accumulate_vtiles_multi_f32(&[(&cache.tiles_1hop, scale1)], p_xyr, p_attr, t_attr);
        }
    }

    // SAFETY: Bounds verified above.
    unsafe {
        if cache.permuted_order {
            ws.attr_from_p_attr = true;
        } else {
            for orig in 0..n {
                let p = *cache.perm.get_unchecked(orig) as usize;
                let a = *p_attr.get_unchecked(p);
                *ws.attr_x.get_unchecked_mut(orig) = a[0] as f64;
                *ws.attr_y.get_unchecked_mut(orig) = a[1] as f64;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compute_factorized_tiled_2d_with_params<S: Scalar>(
    ws: &mut TsNet2dWorkspace,
    aff: &RowNormalized12HopAffinities,
    active_r1: &[f64],
    active_r2: &[f64],
    eff_w2: f64,
    eff_budget: Hop2Budget,
    active_use_coarse: bool,
    xs: &[S],
    ys: &[S],
    exaggeration: f64,
    attr_gamma: f64,
) {
    let is_f32 = TypeId::of::<S>() == TypeId::of::<f32>();
    let n = aff.num_nodes();
    let use_coarse = {
        let cache = ws
            .factorized_cache
            .get_or_insert_with(|| Factorized2dCache::build(aff, active_r1, active_r2, is_f32));
        active_use_coarse && cache.has_coarse
    };
    if is_f32 {
        compute_tiled_f32(
            ws,
            n,
            xs,
            ys,
            exaggeration,
            attr_gamma,
            eff_w2,
            eff_budget,
            use_coarse,
        );
    } else {
        compute_tiled_f64(
            ws,
            n,
            xs,
            ys,
            exaggeration,
            attr_gamma,
            eff_w2,
            eff_budget,
            use_coarse,
        );
    }
}

pub(super) fn compute_factorized_tiled_2d<S: Scalar>(
    ws: &mut TsNet2dWorkspace,
    core: &TsNetCore,
    aff: &RowNormalized12HopAffinities,
    xs: &[S],
    ys: &[S],
    exaggeration: f64,
    attr_gamma: f64,
) {
    compute_factorized_tiled_2d_with_params(
        ws,
        aff,
        &core.active_row_scale_1hop,
        &core.active_row_scale_2hop,
        core.active_w2,
        core.active_hop2_budget,
        core.active_use_coarse,
        xs,
        ys,
        exaggeration,
        attr_gamma,
    );
}

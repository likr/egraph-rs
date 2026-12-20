use std::any::TypeId;

use egraph_core::Scalar;
use egraph_neighborhood::Hop2Budget;

use super::edge_shard::TwoHopShardOrdering;
use super::step2d_attraction_tiled_build::VTile;
pub(super) use super::step2d_attraction_tiled_cache::Factorized2dCache;
use super::step2d_attraction_tiled_cache::FactorizedScratch;
use super::step2d_attraction_tiled_kernels::accumulate_vtiles_multi_f32;
use super::step2d_attraction_tiled_kernels_f64::accumulate_vtiles_multi_f64;

#[allow(clippy::too_many_arguments)]
fn compute_tiled_f64<S: Scalar>(
    cache: &mut Factorized2dCache,
    n: usize,
    xs: &[S],
    ys: &[S],
    exaggeration: f64,
    attr_gamma: f64,
    w2: f64,
    hop2_budget: Hop2Budget,
    u2_len: usize,
    twohop_shard: Option<(usize, TwoHopShardOrdering, usize)>,
    attr_x: &mut [f64],
    attr_y: &mut [f64],
) {
    let shard_key = twohop_shard.map(|(k, ordering, _)| (k, ordering));
    let stage_key = (w2.to_bits(), hop2_budget.to_bits_key(), u2_len, shard_key);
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
            && attr_x.len() >= n
            && attr_y.len() >= n
    );

    let two_pass = !matches!(hop2_budget, Hop2Budget::Uncapped);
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
    let (tiles2, shard_scale): (&[VTile], f64) = match twohop_shard {
        Some((k, _, s)) => (&cache.tiles_2hop_shards[s], k as f64),
        None => (&cache.tiles_2hop, 1.0),
    };
    let has_u2 = u2_len > 0 && !tiles2.is_empty();
    if two_pass {
        accumulate_vtiles_multi_f64(&[(&cache.tiles_1hop, base_scale)], p_xyr, p_attr, t_attr);
        if w2 > 0.0 && has_u2 && cache.has_nonzero_r2 {
            for (dst, &r) in p_xyr[..n].iter_mut().zip(p_r2[..n].iter()) {
                dst[2] = r;
            }
            accumulate_vtiles_multi_f64(
                &[(tiles2, base_scale * shard_scale)],
                p_xyr,
                p_attr,
                t_attr,
            );
        }
    } else {
        let w2_scale = w2 * base_scale * shard_scale;
        if w2_scale > 0.0 && has_u2 {
            accumulate_vtiles_multi_f64(
                &[(&cache.tiles_1hop, base_scale), (tiles2, w2_scale)],
                p_xyr,
                p_attr,
                t_attr,
            );
        } else {
            accumulate_vtiles_multi_f64(&[(&cache.tiles_1hop, base_scale)], p_xyr, p_attr, t_attr);
        }
    }

    // SAFETY: Bounds verified above.
    unsafe {
        if cache.permuted_order {
            let ax_ptr = attr_x.as_mut_ptr();
            let ay_ptr = attr_y.as_mut_ptr();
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
                *attr_x.get_unchecked_mut(orig) = a[0];
                *attr_y.get_unchecked_mut(orig) = a[1];
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_tiled_f32<S: Scalar>(
    cache: &mut Factorized2dCache,
    n: usize,
    xs: &[S],
    ys: &[S],
    exaggeration: f64,
    attr_gamma: f64,
    w2: f64,
    hop2_budget: Hop2Budget,
    u2_len: usize,
    twohop_shard: Option<(usize, TwoHopShardOrdering, usize)>,
    attr_x: &mut [f64],
    attr_y: &mut [f64],
) {
    let shard_key = twohop_shard.map(|(k, ordering, _)| (k, ordering));
    let stage_key = (w2.to_bits(), hop2_budget.to_bits_key(), u2_len, shard_key);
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
            && attr_x.len() >= n
            && attr_y.len() >= n
    );

    let two_pass = !matches!(hop2_budget, Hop2Budget::Uncapped);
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
    let (tiles2, shard_scale): (&[VTile], f64) = match twohop_shard {
        Some((k, _, s)) => (&cache.tiles_2hop_shards[s], k as f64),
        None => (&cache.tiles_2hop, 1.0),
    };
    let has_u2 = u2_len > 0 && !tiles2.is_empty();
    if two_pass {
        accumulate_vtiles_multi_f32(&[(&cache.tiles_1hop, scale1)], p_xyr, p_attr, t_attr);
        if w2 > 0.0 && has_u2 && cache.has_nonzero_r2 {
            for (dst, &r) in p_xyr[..n].iter_mut().zip(p_r2[..n].iter()) {
                dst[2] = r;
            }
            let scale2 = exag_gamma * *r_norm2 * shard_scale;
            accumulate_vtiles_multi_f32(&[(tiles2, scale2)], p_xyr, p_attr, t_attr);
        }
    } else {
        let w2_scale = w2 * scale1 * shard_scale;
        if w2_scale > 0.0 && has_u2 {
            accumulate_vtiles_multi_f32(
                &[(&cache.tiles_1hop, scale1), (tiles2, w2_scale)],
                p_xyr,
                p_attr,
                t_attr,
            );
        } else {
            accumulate_vtiles_multi_f32(&[(&cache.tiles_1hop, scale1)], p_xyr, p_attr, t_attr);
        }
    }

    // SAFETY: Bounds verified above.
    unsafe {
        if cache.permuted_order {
            for p in 0..n {
                let a = *p_attr.get_unchecked(p);
                *attr_x.get_unchecked_mut(p) = a[0] as f64;
                *attr_y.get_unchecked_mut(p) = a[1] as f64;
            }
        } else {
            for orig in 0..n {
                let p = *cache.perm.get_unchecked(orig) as usize;
                let a = *p_attr.get_unchecked(p);
                *attr_x.get_unchecked_mut(orig) = a[0] as f64;
                *attr_y.get_unchecked_mut(orig) = a[1] as f64;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compute_factorized_tiled_2d<S: Scalar>(
    cache_slot: &mut Option<Factorized2dCache>,
    num_nodes: usize,
    u1: &[u32],
    v1: &[u32],
    u2: &[u32],
    v2: &[u32],
    w2: f64,
    row_scale: &[f64],
    row_scale_2hop: &[f64],
    hop2_budget: Hop2Budget,
    affinity_epoch: u64,
    permuted_2d: bool,
    twohop_shard: Option<(usize, TwoHopShardOrdering, usize)>,
    xs: &[S],
    ys: &[S],
    exaggeration: f64,
    attr_gamma: f64,
    attr_x: &mut [f64],
    attr_y: &mut [f64],
) {
    let is_f32 = TypeId::of::<S>() == TypeId::of::<f32>();
    let shard_spec = twohop_shard.map(|(k, ordering, _)| (k, ordering));
    let cache = cache_slot.get_or_insert_with(|| {
        Factorized2dCache::build(
            num_nodes,
            u1,
            v1,
            u2,
            v2,
            row_scale,
            row_scale_2hop,
            affinity_epoch,
            None,
            shard_spec,
            is_f32,
        )
    });
    cache.sync_inputs(
        num_nodes,
        u2,
        v2,
        row_scale,
        row_scale_2hop,
        affinity_epoch,
        permuted_2d,
        shard_spec,
    );
    let u2_len = u2.len();
    if is_f32 {
        compute_tiled_f32(
            cache,
            num_nodes,
            xs,
            ys,
            exaggeration,
            attr_gamma,
            w2,
            hop2_budget,
            u2_len,
            twohop_shard,
            attr_x,
            attr_y,
        );
    } else {
        compute_tiled_f64(
            cache,
            num_nodes,
            xs,
            ys,
            exaggeration,
            attr_gamma,
            w2,
            hop2_budget,
            u2_len,
            twohop_shard,
            attr_x,
            attr_y,
        );
    }
}

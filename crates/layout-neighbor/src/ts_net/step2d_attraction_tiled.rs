use std::any::TypeId;

use egraph_core::Scalar;
use egraph_neighborhood::RowNormalized12HopAffinities;

use super::config::TsNetStage;
use super::step2d::TsNet2dWorkspace;
pub(super) use super::step2d_attraction_perm::{enter_permuted_2d, exit_permuted_2d};
use super::step2d_attraction_tiled_build::{
    TILE_B, VTile, bfs_locality_perm, build_vtiles, normalize_row_scale, permute_row_scale_f64,
};
use super::step2d_attraction_tiled_kernels::accumulate_vtiles_multi_f32;
use super::step2d_attraction_tiled_kernels_f64::accumulate_vtiles_multi_f64;

#[derive(Debug, Clone)]
enum FactorizedScratch {
    F64 {
        p_row_scale_coarse: Vec<f64>,
        p_row_scale_fine: Vec<f64>,
        p_xyr: Vec<[f64; 3]>,
        p_attr: Vec<[f64; 2]>,
        t_attr: Vec<[f64; 2]>,
    },
    F32 {
        p_row_scale_coarse: Vec<f32>,
        r_norm_coarse: f64,
        p_row_scale_fine: Vec<f32>,
        r_norm_fine: f64,
        p_xyr: Vec<[f32; 4]>,
        p_attr: Vec<[f32; 2]>,
        t_attr: Vec<[f32; 2]>,
    },
}

/// Cache-blocked, BFS-permuted, `v`-tiled exact 1+2-hop attraction cache for
/// [`RowNormalized12HopAffinities`].
#[derive(Debug, Clone)]
pub(super) struct Factorized2dCache {
    pub(super) perm: Vec<u32>,
    pub(super) inv_perm: Vec<u32>,
    pub(super) permuted_order: bool,
    tiles_1hop: Vec<VTile>,
    tiles_2hop_coarse: Vec<VTile>,
    tiles_2hop_fine: Vec<VTile>,
    has_coarse: bool,
    cached_coarse_r: Option<bool>,
    scratch: FactorizedScratch,
}

impl Factorized2dCache {
    pub(super) fn build(aff: &RowNormalized12HopAffinities, is_f32: bool) -> Self {
        let n = aff.num_nodes();
        let (perm, inv_perm) = bfs_locality_perm(n, aff.u1(), aff.v1());
        let tiles_1hop = build_vtiles(n, aff.u1(), aff.v1(), &perm);

        let (has_coarse, tiles_2hop_coarse, tiles_2hop_fine) =
            if let Some(split) = aff.coarse_2hop_len() {
                let tc = build_vtiles(n, &aff.u2()[..split], &aff.v2()[..split], &perm);
                let tf = build_vtiles(n, &aff.u2()[split..], &aff.v2()[split..], &perm);
                (true, tc, tf)
            } else {
                let tf = build_vtiles(n, aff.u2(), aff.v2(), &perm);
                (false, Vec::new(), tf)
            };

        let scratch = if is_f32 {
            let (p_row_scale_fine, r_norm_fine) = normalize_row_scale(aff.row_scale(), &inv_perm);
            let (p_row_scale_coarse, r_norm_coarse) = if has_coarse {
                normalize_row_scale(aff.coarse_row_scale(), &inv_perm)
            } else {
                (Vec::new(), 1.0)
            };
            let t_attr = if cfg!(target_arch = "aarch64") && n <= TILE_B {
                Vec::new()
            } else {
                vec![[0.0_f32; 2]; TILE_B.min(n)]
            };
            FactorizedScratch::F32 {
                p_row_scale_coarse,
                r_norm_coarse,
                p_row_scale_fine,
                r_norm_fine,
                p_xyr: vec![[0.0_f32; 4]; n],
                p_attr: vec![[0.0_f32; 2]; n],
                t_attr,
            }
        } else {
            let p_row_scale_fine = permute_row_scale_f64(aff.row_scale(), &inv_perm);
            let p_row_scale_coarse = if has_coarse {
                permute_row_scale_f64(aff.coarse_row_scale(), &inv_perm)
            } else {
                Vec::new()
            };
            FactorizedScratch::F64 {
                p_row_scale_coarse,
                p_row_scale_fine,
                p_xyr: vec![[0.0_f64; 3]; n],
                p_attr: vec![[0.0_f64; 2]; n],
                t_attr: if n <= TILE_B {
                    Vec::new()
                } else {
                    vec![[0.0_f64; 2]; TILE_B]
                },
            }
        };

        Self {
            perm,
            inv_perm,
            permuted_order: false,
            tiles_1hop,
            tiles_2hop_coarse,
            tiles_2hop_fine,
            has_coarse,
            cached_coarse_r: None,
            scratch,
        }
    }

    #[inline]
    pub(super) fn p_attr_f32(&self) -> Option<&[[f32; 2]]> {
        match &self.scratch {
            FactorizedScratch::F32 { p_attr, .. } => Some(p_attr),
            FactorizedScratch::F64 { .. } => None,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_tiled_f64<S: Scalar>(
    ws: &mut TsNet2dWorkspace,
    aff: &RowNormalized12HopAffinities,
    xs: &[S],
    ys: &[S],
    stage: &TsNetStage,
    attr_gamma: f64,
    use_coarse: bool,
) {
    let cache = ws.factorized_cache.as_mut().expect("cache initialized");
    let n = aff.num_nodes();
    let FactorizedScratch::F64 {
        p_row_scale_coarse,
        p_row_scale_fine,
        p_xyr,
        p_attr,
        t_attr,
    } = &mut cache.scratch
    else {
        unreachable!("f64 cache variant mismatch");
    };
    let p_r = if use_coarse {
        p_row_scale_coarse
    } else {
        p_row_scale_fine
    };
    assert!(
        xs.len() >= n
            && ys.len() >= n
            && p_r.len() >= n
            && cache.inv_perm.len() >= n
            && cache.perm.len() >= n
            && p_xyr.len() >= n
            && p_attr.len() >= n
            && ws.attr_x.len() >= n
            && ws.attr_y.len() >= n
    );

    // SAFETY: Slice lengths `>= n` and bijection bounds on `perm` / `inv_perm` verified above.
    unsafe {
        if cache.permuted_order {
            if TypeId::of::<S>() == TypeId::of::<f64>() {
                let x_ptr = xs.as_ptr().cast::<f64>();
                let y_ptr = ys.as_ptr().cast::<f64>();
                let r_ptr = p_r.as_ptr();
                let dst_ptr = p_xyr.as_mut_ptr();
                for p in 0..n {
                    *dst_ptr.add(p) = [*x_ptr.add(p), *y_ptr.add(p), *r_ptr.add(p)];
                }
            } else {
                for p in 0..n {
                    *p_xyr.get_unchecked_mut(p) = [
                        xs.get_unchecked(p).to_f64(),
                        ys.get_unchecked(p).to_f64(),
                        *p_r.get_unchecked(p),
                    ];
                }
            }
            cache.cached_coarse_r = Some(use_coarse);
        } else {
            if cache.cached_coarse_r != Some(use_coarse) {
                for (dst, &r) in p_xyr[..n].iter_mut().zip(p_r[..n].iter()) {
                    dst[2] = r;
                }
                cache.cached_coarse_r = Some(use_coarse);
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
    p_attr.fill([0.0, 0.0]);

    let base_scale = stage.exaggeration * attr_gamma;
    let w2_scale = aff.w2() * base_scale;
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
    aff: &RowNormalized12HopAffinities,
    xs: &[S],
    ys: &[S],
    stage: &TsNetStage,
    attr_gamma: f64,
    use_coarse: bool,
) {
    let cache = ws.factorized_cache.as_mut().expect("cache initialized");
    let n = aff.num_nodes();
    let FactorizedScratch::F32 {
        p_row_scale_coarse,
        r_norm_coarse,
        p_row_scale_fine,
        r_norm_fine,
        p_xyr,
        p_attr,
        t_attr,
    } = &mut cache.scratch
    else {
        unreachable!("f32 cache variant mismatch");
    };
    let (p_r, r_norm) = if use_coarse {
        (p_row_scale_coarse, *r_norm_coarse)
    } else {
        (p_row_scale_fine, *r_norm_fine)
    };
    assert!(
        xs.len() >= n
            && ys.len() >= n
            && p_r.len() >= n
            && cache.inv_perm.len() >= n
            && cache.perm.len() >= n
            && p_xyr.len() >= n
            && p_attr.len() >= n
            && ws.attr_x.len() >= n
            && ws.attr_y.len() >= n
    );

    // SAFETY: Slice lengths `>= n` and bijection bounds verified above.
    unsafe {
        if cache.permuted_order {
            for p in 0..n {
                *p_xyr.get_unchecked_mut(p) = [
                    xs.get_unchecked(p).to_f64() as f32,
                    ys.get_unchecked(p).to_f64() as f32,
                    *p_r.get_unchecked(p),
                    0.0,
                ];
            }
            cache.cached_coarse_r = Some(use_coarse);
        } else {
            if cache.cached_coarse_r != Some(use_coarse) {
                for (dst, &r) in p_xyr[..n].iter_mut().zip(p_r[..n].iter()) {
                    dst[2] = r;
                }
                cache.cached_coarse_r = Some(use_coarse);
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
    p_attr.fill([0.0, 0.0]);

    let base_scale = stage.exaggeration * attr_gamma * r_norm;
    let w2_scale = aff.w2() * base_scale;
    if w2_scale > 0.0 {
        if use_coarse {
            accumulate_vtiles_multi_f32(
                &[
                    (&cache.tiles_1hop, base_scale),
                    (&cache.tiles_2hop_coarse, w2_scale),
                ],
                p_xyr,
                p_attr,
                t_attr,
            );
        } else if cache.has_coarse {
            accumulate_vtiles_multi_f32(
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
            accumulate_vtiles_multi_f32(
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
        accumulate_vtiles_multi_f32(&[(&cache.tiles_1hop, base_scale)], p_xyr, p_attr, t_attr);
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

pub(super) fn compute_factorized_tiled_2d<S: Scalar>(
    ws: &mut TsNet2dWorkspace,
    aff: &RowNormalized12HopAffinities,
    xs: &[S],
    ys: &[S],
    stage: &TsNetStage,
    attr_gamma: f64,
) {
    let is_f32 = TypeId::of::<S>() == TypeId::of::<f32>();
    let use_coarse = {
        let cache = ws
            .factorized_cache
            .get_or_insert_with(|| Factorized2dCache::build(aff, is_f32));
        stage.use_coarse_2hop && cache.has_coarse
    };
    if is_f32 {
        compute_tiled_f32(ws, aff, xs, ys, stage, attr_gamma, use_coarse);
    } else {
        compute_tiled_f64(ws, aff, xs, ys, stage, attr_gamma, use_coarse);
    }
}

use std::any::Any;

use egraph_core::{
    CoreResult, EuclideanLayout, EuclideanStorageRef, Layout2d, Layout3d, LayoutNd, MetricSpace,
    Scalar,
};
use egraph_spatial_trees::{KdQueryScratch, NearestNeighborIndex};

use crate::spatial_index::{build_spatial_index, copy_euclidean_coords_f64, dist_sq_f64};

use super::degree_metric::degree_proximity_edges_metric;
use super::degree_sectors::degree_proximity_edges_2d_with_index;
use super::sector_pruning::{ProximityMode, validate_num_sectors};

pub(super) fn dispatch_degree_proximity_edges<L: MetricSpace + 'static>(
    layout: &L,
    deg: &[usize],
    mode: ProximityMode,
    num_sectors: usize,
) -> CoreResult<Vec<(u32, u32)>> {
    validate_num_sectors(num_sectors)?;
    let any: &dyn Any = layout;
    if let Some(l) = any.downcast_ref::<Layout2d<f64>>() {
        return dispatch_euclidean_with_optional_rescale(l, deg, mode, num_sectors);
    }
    if let Some(l) = any.downcast_ref::<Layout2d<f32>>() {
        return dispatch_euclidean_with_optional_rescale(l, deg, mode, num_sectors);
    }
    if let Some(l) = any.downcast_ref::<Layout3d<f64>>() {
        return dispatch_euclidean_with_optional_rescale(l, deg, mode, num_sectors);
    }
    if let Some(l) = any.downcast_ref::<Layout3d<f32>>() {
        return dispatch_euclidean_with_optional_rescale(l, deg, mode, num_sectors);
    }
    if let Some(l) = any.downcast_ref::<LayoutNd<f64>>() {
        return dispatch_euclidean_with_optional_rescale(l, deg, mode, num_sectors);
    }
    if let Some(l) = any.downcast_ref::<LayoutNd<f32>>() {
        return dispatch_euclidean_with_optional_rescale(l, deg, mode, num_sectors);
    }
    degree_proximity_edges_metric(layout, deg, mode)
}

fn dispatch_euclidean_with_optional_rescale<L: EuclideanLayout + ?Sized>(
    layout: &L,
    deg: &[usize],
    mode: ProximityMode,
    num_sectors: usize,
) -> CoreResult<Vec<(u32, u32)>> {
    if let Some(scaled) = maybe_build_pow2_rescaled_layout(layout)? {
        let scaled_index = build_spatial_index(&scaled)?;
        return degree_proximity_edges_euclidean_with_index(
            &scaled,
            deg,
            scaled_index.as_ref(),
            mode,
            num_sectors,
        );
    }
    let index = build_spatial_index(layout)?;
    degree_proximity_edges_euclidean_with_index(layout, deg, index.as_ref(), mode, num_sectors)
}

pub(super) fn degree_proximity_edges_euclidean_checked<
    L: EuclideanLayout + ?Sized,
    I: NearestNeighborIndex + ?Sized,
>(
    layout: &L,
    deg: &[usize],
    index: &I,
    mode: ProximityMode,
    num_sectors: usize,
) -> CoreResult<Vec<(u32, u32)>> {
    validate_num_sectors(num_sectors)?;
    if layout.len() < 2 {
        return Ok(Vec::new());
    }
    if let Some(scaled) = maybe_build_pow2_rescaled_layout(layout)? {
        let scaled_index = build_spatial_index(&scaled)?;
        return degree_proximity_edges_euclidean_with_index(
            &scaled,
            deg,
            scaled_index.as_ref(),
            mode,
            num_sectors,
        );
    }
    degree_proximity_edges_euclidean_with_index(layout, deg, index, mode, num_sectors)
}

pub(super) fn maybe_build_pow2_rescaled_layout<L: EuclideanLayout + ?Sized>(
    layout: &L,
) -> CoreResult<Option<LayoutNd<f64>>> {
    let dims = layout.dims();
    let max_abs = euclidean_max_coord_abs(layout);
    if max_abs == 0.0 {
        return Ok(None);
    }
    let scaled_bound = max_abs * (dims as f64).sqrt();
    if scaled_bound <= 1e140 && max_abs >= 1e-140 {
        return Ok(None);
    }
    let shift = (-max_abs.log2().floor() as i32).clamp(-1020, 1020);
    if shift == 0 {
        return Ok(None);
    }
    let half1 = shift / 2;
    let half2 = shift - half1;
    let s1 = 2.0_f64.powi(half1);
    let s2 = 2.0_f64.powi(half2);
    let mut coords = copy_euclidean_coords_f64(layout);
    for c in &mut coords {
        *c = (*c * s1) * s2;
    }
    LayoutNd::from_flat(layout.len(), dims, &coords).map(Some)
}

fn euclidean_max_coord_abs<L: EuclideanLayout + ?Sized>(layout: &L) -> f64 {
    let mut max_abs = 0.0_f64;
    match layout.as_euclidean_storage() {
        EuclideanStorageRef::Soa2d { x, y } => {
            for &v in x {
                max_abs = max_abs.max(v.to_f64().abs());
            }
            for &v in y {
                max_abs = max_abs.max(v.to_f64().abs());
            }
        }
        EuclideanStorageRef::Soa3d { x, y, z } => {
            for &v in x {
                max_abs = max_abs.max(v.to_f64().abs());
            }
            for &v in y {
                max_abs = max_abs.max(v.to_f64().abs());
            }
            for &v in z {
                max_abs = max_abs.max(v.to_f64().abs());
            }
        }
        EuclideanStorageRef::FlatNd { coords, .. } => {
            for &v in coords {
                max_abs = max_abs.max(v.to_f64().abs());
            }
        }
    }
    max_abs
}

pub(super) fn extract_2d_points<L: EuclideanLayout + ?Sized>(layout: &L) -> Option<Vec<[f64; 2]>> {
    let n = layout.len();
    match layout.as_euclidean_storage() {
        EuclideanStorageRef::Soa2d { x, y } => {
            let mut pts = Vec::with_capacity(n);
            for i in 0..n {
                pts.push([x[i].to_f64(), y[i].to_f64()]);
            }
            Some(pts)
        }
        EuclideanStorageRef::FlatNd {
            coords, dims: 2, ..
        } => {
            let mut pts = Vec::with_capacity(n);
            for i in 0..n {
                pts.push([coords[2 * i].to_f64(), coords[2 * i + 1].to_f64()]);
            }
            Some(pts)
        }
        _ => None,
    }
}

fn degree_proximity_edges_euclidean_with_index<
    L: EuclideanLayout + ?Sized,
    I: NearestNeighborIndex + ?Sized,
>(
    layout: &L,
    deg: &[usize],
    index: &I,
    mode: ProximityMode,
    num_sectors: usize,
) -> CoreResult<Vec<(u32, u32)>> {
    validate_num_sectors(num_sectors)?;
    let n = layout.len();
    if n < 2 {
        return Ok(Vec::new());
    }
    if let Some(pts2) = extract_2d_points(layout) {
        return degree_proximity_edges_2d_with_index(&pts2, deg, index, mode, num_sectors);
    }

    let dims = layout.dims();
    let pts = copy_euclidean_coords_f64(layout);
    let k_witness = 32usize.min(n - 1);
    let mut knn_flat = Vec::with_capacity(n * k_witness);
    let mut kd_scratch = KdQueryScratch::with_capacity(k_witness);
    let mut knn_buf: Vec<(usize, f64)> = Vec::new();

    // Note: Unlike unweighted S_GG, coincident points only add 1 witness each and must NOT
    // trigger whole-vertex skipping because pairs with k_{uv} >= 1 can still be valid.
    for i in 0..n {
        index.query_knn_excluding_self_with_scratch(i, k_witness, &mut kd_scratch, &mut knn_buf)?;
        knn_flat.extend_from_slice(&knn_buf);
    }

    let mut edges = Vec::new();
    let mut mid = vec![0.0_f64; dims];
    let mut witness_buf: Vec<(usize, f64)> = Vec::new();

    for i in 0..n {
        let pi = &pts[i * dims..(i + 1) * dims];
        let wi = &knn_flat[i * k_witness..(i + 1) * k_witness];
        let deg_i = deg[i];

        for j in (i + 1)..n {
            let pj = &pts[j * dims..(j + 1) * dims];
            let d_ij_sq = dist_sq_f64(pi, pj);
            if d_ij_sq <= 0.0 {
                continue;
            }
            let k_uv = deg_i.min(deg[j]);
            if count_witnesses_in_knn(j, pj, d_ij_sq, wi, &pts, dims, mode, k_uv) > k_uv
                || count_witnesses_in_knn(
                    i,
                    pi,
                    d_ij_sq,
                    &knn_flat[j * k_witness..(j + 1) * k_witness],
                    &pts,
                    dims,
                    mode,
                    k_uv,
                ) > k_uv
            {
                continue;
            }
            if is_degree_proximity_edge_euclidean(
                i,
                j,
                d_ij_sq,
                k_uv,
                &pts,
                dims,
                index,
                mode,
                &mut mid,
                &mut kd_scratch,
                &mut witness_buf,
            )? {
                edges.push((i as u32, j as u32));
            }
        }
    }

    Ok(edges)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn count_witnesses_in_knn(
    other_endpoint: usize,
    p_other: &[f64],
    d_ij_sq: f64,
    witnesses: &[(usize, f64)],
    pts: &[f64],
    dims: usize,
    mode: ProximityMode,
    k_uv: usize,
) -> usize {
    let mut count = 0usize;
    match mode {
        ProximityMode::Gabriel => {
            let thresh = d_ij_sq * (1.0 + 1e-12);
            for &(r, d_cr_sq) in witnesses {
                if d_cr_sq > thresh {
                    break;
                }
                if r == other_endpoint {
                    continue;
                }
                let pr = &pts[r * dims..(r + 1) * dims];
                let d_or_sq = dist_sq_f64(p_other, pr);
                if d_cr_sq + d_or_sq <= thresh {
                    count += 1;
                    if count > k_uv {
                        return count;
                    }
                }
            }
        }
        ProximityMode::RelativeNeighborhood => {
            let thresh = d_ij_sq * (1.0 - 1e-12);
            for &(r, d_cr_sq) in witnesses {
                if d_cr_sq >= thresh {
                    break;
                }
                if r == other_endpoint {
                    continue;
                }
                let pr = &pts[r * dims..(r + 1) * dims];
                let d_or_sq = dist_sq_f64(p_other, pr);
                if d_or_sq < thresh {
                    count += 1;
                    if count > k_uv {
                        return count;
                    }
                }
            }
        }
    }
    count
}

#[allow(clippy::too_many_arguments)]
pub(super) fn is_degree_proximity_edge_euclidean<I: NearestNeighborIndex + ?Sized>(
    i: usize,
    j: usize,
    d_ij_sq: f64,
    k_uv: usize,
    pts: &[f64],
    dims: usize,
    index: &I,
    mode: ProximityMode,
    mid: &mut [f64],
    kd_scratch: &mut KdQueryScratch,
    witness_buf: &mut Vec<(usize, f64)>,
) -> CoreResult<bool> {
    let pi = &pts[i * dims..(i + 1) * dims];
    let pj = &pts[j * dims..(j + 1) * dims];
    let mut max_coord_abs = 0.0_f64;
    for d in 0..dims {
        mid[d] = pi[d] + 0.5 * (pj[d] - pi[d]);
        max_coord_abs = max_coord_abs.max(pi[d].abs()).max(pj[d].abs());
    }

    let base_r_sq = match mode {
        ProximityMode::Gabriel => 0.25 * d_ij_sq * (1.0 + 1e-11),
        ProximityMode::RelativeNeighborhood => 0.75 * d_ij_sq * (1.0 + 1e-11),
    };
    let eps_mid = 4.0 * (dims as f64).sqrt() * f64::EPSILON * max_coord_abs;
    let padded_r = base_r_sq.sqrt() + eps_mid;
    let query_r_sq = (padded_r * padded_r).min(f64::MAX);
    index.query_radius_sq_with_scratch(mid, query_r_sq, kd_scratch, witness_buf)?;

    let mut witnesses = 0usize;
    for &(r, _) in witness_buf.iter() {
        if r == i || r == j {
            continue;
        }
        let pr = &pts[r * dims..(r + 1) * dims];
        let d_ir_sq = dist_sq_f64(pi, pr);
        let d_jr_sq = dist_sq_f64(pj, pr);
        let is_witness = match mode {
            ProximityMode::Gabriel => d_ir_sq + d_jr_sq <= d_ij_sq * (1.0 + 1e-12),
            ProximityMode::RelativeNeighborhood => {
                let thresh = d_ij_sq * (1.0 - 1e-12);
                d_ir_sq < thresh && d_jr_sq < thresh
            }
        };
        if is_witness {
            witnesses += 1;
            if witnesses > k_uv {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// Applies Fang et al. (2025) canonical `(dist_sort(u, v), u, v)` sorting and greedy vertex
/// degree-capacity selection across any [`MetricSpace`].
pub(super) fn constrain_metric_candidates<L: MetricSpace + 'static>(
    layout: &L,
    deg: &[usize],
    candidates: Vec<(u32, u32)>,
) -> Vec<(u32, u32)> {
    if candidates.is_empty() {
        return Vec::new();
    }
    let any: &dyn Any = layout;
    if let Some(l) = any.downcast_ref::<Layout2d<f64>>() {
        return constrain_euclidean_candidates(l, deg, candidates);
    }
    if let Some(l) = any.downcast_ref::<Layout2d<f32>>() {
        return constrain_euclidean_candidates(l, deg, candidates);
    }
    if let Some(l) = any.downcast_ref::<Layout3d<f64>>() {
        return constrain_euclidean_candidates(l, deg, candidates);
    }
    if let Some(l) = any.downcast_ref::<Layout3d<f32>>() {
        return constrain_euclidean_candidates(l, deg, candidates);
    }
    if let Some(l) = any.downcast_ref::<LayoutNd<f64>>() {
        return constrain_euclidean_candidates(l, deg, candidates);
    }
    if let Some(l) = any.downcast_ref::<LayoutNd<f32>>() {
        return constrain_euclidean_candidates(l, deg, candidates);
    }

    let keyed: Vec<(f64, u32, u32)> = candidates
        .into_iter()
        .map(|(u, v)| (layout.distance(u as usize, v as usize), u, v))
        .collect();
    greedy_select_sorted_edges(deg, keyed)
}

/// Applies Fang et al. (2025) canonical `(dist_sort(u, v), u, v)` sorting and greedy vertex
/// degree-capacity selection on a [`EuclideanLayout`], falling back to overflow-safe
/// `layout.distance` for all candidate pairs if any squared distance overflows or underflows.
pub(super) fn constrain_euclidean_candidates<L: EuclideanLayout + ?Sized>(
    layout: &L,
    deg: &[usize],
    candidates: Vec<(u32, u32)>,
) -> Vec<(u32, u32)> {
    if candidates.is_empty() {
        return Vec::new();
    }
    let mut keyed: Vec<(f64, u32, u32)> = Vec::with_capacity(candidates.len());
    let mut needs_distance_fallback = false;

    match layout.as_euclidean_storage() {
        EuclideanStorageRef::Soa2d { x, y } => {
            for (u, v) in candidates {
                let ui = u as usize;
                let vi = v as usize;
                let dx = x[ui].to_f64() - x[vi].to_f64();
                let dy = y[ui].to_f64() - y[vi].to_f64();
                let d_sq = dx * dx + dy * dy;
                if !d_sq.is_finite() || d_sq <= 0.0 {
                    needs_distance_fallback = true;
                }
                keyed.push((d_sq, u, v));
            }
        }
        EuclideanStorageRef::Soa3d { x, y, z } => {
            for (u, v) in candidates {
                let ui = u as usize;
                let vi = v as usize;
                let dx = x[ui].to_f64() - x[vi].to_f64();
                let dy = y[ui].to_f64() - y[vi].to_f64();
                let dz = z[ui].to_f64() - z[vi].to_f64();
                let d_sq = dx * dx + dy * dy + dz * dz;
                if !d_sq.is_finite() || d_sq <= 0.0 {
                    needs_distance_fallback = true;
                }
                keyed.push((d_sq, u, v));
            }
        }
        EuclideanStorageRef::FlatNd { coords, dims, .. } => {
            for (u, v) in candidates {
                let ui = u as usize;
                let vi = v as usize;
                let pu = &coords[ui * dims..(ui + 1) * dims];
                let pv = &coords[vi * dims..(vi + 1) * dims];
                let mut d_sq = 0.0_f64;
                for d in 0..dims {
                    let diff = pu[d].to_f64() - pv[d].to_f64();
                    d_sq += diff * diff;
                }
                if !d_sq.is_finite() || d_sq <= 0.0 {
                    needs_distance_fallback = true;
                }
                keyed.push((d_sq, u, v));
            }
        }
    }

    if needs_distance_fallback {
        for (key, u, v) in &mut keyed {
            *key = layout.distance(*u as usize, *v as usize);
        }
    }
    greedy_select_sorted_edges(deg, keyed)
}

fn greedy_select_sorted_edges(deg: &[usize], mut keyed: Vec<(f64, u32, u32)>) -> Vec<(u32, u32)> {
    keyed.sort_unstable_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    let mut cap = deg.to_vec();
    let mut out = Vec::with_capacity(keyed.len());
    for (_, u, v) in keyed {
        let ui = u as usize;
        let vi = v as usize;
        if cap[ui] > 0 && cap[vi] > 0 {
            cap[ui] -= 1;
            cap[vi] -= 1;
            out.push((u, v));
        }
    }
    out.sort_unstable();
    out
}

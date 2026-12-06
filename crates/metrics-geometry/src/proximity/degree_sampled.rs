use std::any::Any;
use std::f64::consts::{FRAC_PI_3, TAU};

use egraph_core::{
    CoreError, CoreResult, EuclideanLayout, Graph, Layout2d, Layout3d, LayoutNd, MetricSpace,
    VisitStamp,
};
use egraph_spatial_trees::{KdQueryScratch, NearestNeighborIndex};

use crate::build_undirected_adjacency;
use crate::neighborhood::sample_distinct_vertices;
use crate::spatial_index::{
    build_spatial_index, copy_euclidean_coords_f64, dist_sq_f64, validate_graph_layout,
    validate_index_layout,
};

use super::degree_euclidean::{
    count_witnesses_in_knn, extract_2d_points, is_degree_proximity_edge_euclidean,
    maybe_build_pow2_rescaled_layout,
};
use super::degree_sectors::{
    is_degree_proximity_edge_2d, sector_index, update_degree_sector_bounds,
};
use super::sector_pruning::{ProximityMode, validate_num_sectors};

/// Computes deterministic vertex-sampled Hong et al. (2022) degree-aware Relative Neighborhood
/// Graph preservation (`Sampled Q_{dRNG}`) in `[0.0, 1.0]` across any [`MetricSpace`].
///
/// Samples `min(num_samples, n)` distinct vertices without replacement using `seed`, computes each
/// sampled vertex's exact incident `dRNG` neighborhood using `k_{uv} = min(deg_G(u), deg_G(v))`,
/// and averages per-vertex Jaccard similarity against undirected graph 1-hop neighborhoods.
/// When `num_samples >= n`, evaluates all `0..n` vertices for exact parity with
/// [`super::degree_relative_neighborhood_preservation`].
pub fn sampled_degree_relative_neighborhood_preservation<W, L: MetricSpace + 'static>(
    graph: &Graph<W>,
    layout: &L,
    num_samples: usize,
    seed: u64,
) -> CoreResult<f64> {
    sampled_degree_relative_neighborhood_preservation_with_sectors(
        graph,
        layout,
        num_samples,
        seed,
        16,
    )
}

/// Computes [`sampled_degree_relative_neighborhood_preservation`] using an explicit angular sector
/// count `num_sectors >= 1` for 2D spatial pruning.
pub fn sampled_degree_relative_neighborhood_preservation_with_sectors<
    W,
    L: MetricSpace + 'static,
>(
    graph: &Graph<W>,
    layout: &L,
    num_samples: usize,
    seed: u64,
    num_sectors: usize,
) -> CoreResult<f64> {
    if num_samples == 0 {
        return Err(CoreError::invalid_input("num_samples must be >= 1"));
    }
    validate_num_sectors(num_sectors)?;
    validate_graph_layout(
        graph,
        layout,
        "sampled_degree_relative_neighborhood_preservation",
    )?;
    let n = layout.len();
    if n == 0 {
        return Ok(0.0);
    }
    if n == 1 {
        return Ok(1.0);
    }
    let adj = build_undirected_adjacency(graph);
    let deg: Vec<usize> = adj.iter().map(Vec::len).collect();
    let sampled: Vec<usize> = if num_samples < n {
        sample_distinct_vertices(n, num_samples, seed)
    } else {
        (0..n).collect()
    };

    let any: &dyn Any = layout;
    if let Some(l) = any.downcast_ref::<Layout2d<f64>>() {
        return dispatch_sampled_drng_euclidean(l, &adj, &deg, &sampled, num_sectors);
    }
    if let Some(l) = any.downcast_ref::<Layout2d<f32>>() {
        return dispatch_sampled_drng_euclidean(l, &adj, &deg, &sampled, num_sectors);
    }
    if let Some(l) = any.downcast_ref::<Layout3d<f64>>() {
        return dispatch_sampled_drng_euclidean(l, &adj, &deg, &sampled, num_sectors);
    }
    if let Some(l) = any.downcast_ref::<Layout3d<f32>>() {
        return dispatch_sampled_drng_euclidean(l, &adj, &deg, &sampled, num_sectors);
    }
    if let Some(l) = any.downcast_ref::<LayoutNd<f64>>() {
        return dispatch_sampled_drng_euclidean(l, &adj, &deg, &sampled, num_sectors);
    }
    if let Some(l) = any.downcast_ref::<LayoutNd<f32>>() {
        return dispatch_sampled_drng_euclidean(l, &adj, &deg, &sampled, num_sectors);
    }
    Ok(sampled_drng_metric(layout, &adj, &deg, &sampled))
}

/// Computes [`sampled_degree_relative_neighborhood_preservation`] reusing a prebuilt
/// [`NearestNeighborIndex`].
pub fn sampled_degree_relative_neighborhood_preservation_with_index<
    W,
    L: EuclideanLayout + ?Sized,
    I: NearestNeighborIndex + ?Sized,
>(
    graph: &Graph<W>,
    layout: &L,
    index: &I,
    num_samples: usize,
    seed: u64,
) -> CoreResult<f64> {
    sampled_degree_relative_neighborhood_preservation_with_index_and_sectors(
        graph,
        layout,
        index,
        num_samples,
        seed,
        16,
    )
}

/// Computes [`sampled_degree_relative_neighborhood_preservation`] reusing a prebuilt
/// [`NearestNeighborIndex`] and an explicit angular sector count `num_sectors >= 1`.
pub fn sampled_degree_relative_neighborhood_preservation_with_index_and_sectors<
    W,
    L: EuclideanLayout + ?Sized,
    I: NearestNeighborIndex + ?Sized,
>(
    graph: &Graph<W>,
    layout: &L,
    index: &I,
    num_samples: usize,
    seed: u64,
    num_sectors: usize,
) -> CoreResult<f64> {
    if num_samples == 0 {
        return Err(CoreError::invalid_input("num_samples must be >= 1"));
    }
    validate_num_sectors(num_sectors)?;
    validate_graph_layout(
        graph,
        layout,
        "sampled_degree_relative_neighborhood_preservation_with_index",
    )?;
    validate_index_layout(
        index,
        layout,
        "sampled_degree_relative_neighborhood_preservation_with_index",
    )?;
    let n = layout.len();
    if n == 0 {
        return Ok(0.0);
    }
    if n == 1 {
        return Ok(1.0);
    }
    let adj = build_undirected_adjacency(graph);
    let deg: Vec<usize> = adj.iter().map(Vec::len).collect();
    let sampled: Vec<usize> = if num_samples < n {
        sample_distinct_vertices(n, num_samples, seed)
    } else {
        (0..n).collect()
    };
    if let Some(scaled) = maybe_build_pow2_rescaled_layout(layout)? {
        let scaled_index = build_spatial_index(&scaled)?;
        return sampled_drng_euclidean_with_index(
            &scaled,
            &adj,
            &deg,
            &sampled,
            scaled_index.as_ref(),
            num_sectors,
        );
    }
    sampled_drng_euclidean_with_index(layout, &adj, &deg, &sampled, index, num_sectors)
}

fn dispatch_sampled_drng_euclidean<L: EuclideanLayout + ?Sized>(
    layout: &L,
    adj: &[Vec<u32>],
    deg: &[usize],
    sampled: &[usize],
    num_sectors: usize,
) -> CoreResult<f64> {
    if let Some(scaled) = maybe_build_pow2_rescaled_layout(layout)? {
        let scaled_index = build_spatial_index(&scaled)?;
        return sampled_drng_euclidean_with_index(
            &scaled,
            adj,
            deg,
            sampled,
            scaled_index.as_ref(),
            num_sectors,
        );
    }
    let index = build_spatial_index(layout)?;
    sampled_drng_euclidean_with_index(layout, adj, deg, sampled, index.as_ref(), num_sectors)
}

#[inline]
fn vertex_jaccard(graph_nbrs: &[u32], spatial_nbrs: &[usize], stamp: &mut VisitStamp) -> f64 {
    if graph_nbrs.is_empty() && spatial_nbrs.is_empty() {
        return 1.0;
    }
    stamp.clear();
    for &v in graph_nbrs {
        stamp.mark(v as usize);
    }
    let mut inter = 0usize;
    for &v in spatial_nbrs {
        if stamp.is_visited(v) {
            inter += 1;
        }
    }
    let union = graph_nbrs.len() + spatial_nbrs.len() - inter;
    if union == 0 {
        1.0
    } else {
        (inter as f64) / (union as f64)
    }
}

fn sampled_drng_euclidean_with_index<
    L: EuclideanLayout + ?Sized,
    I: NearestNeighborIndex + ?Sized,
>(
    layout: &L,
    adj: &[Vec<u32>],
    deg: &[usize],
    sampled: &[usize],
    index: &I,
    num_sectors: usize,
) -> CoreResult<f64> {
    if let Some(pts2) = extract_2d_points(layout) {
        return sampled_drng_2d_with_index(&pts2, adj, deg, sampled, index, num_sectors);
    }
    let n = layout.len();
    let dims = layout.dims();
    let pts = copy_euclidean_coords_f64(layout);
    let k_witness = 32usize.min(n - 1);
    let mut kd_scratch = KdQueryScratch::with_capacity(k_witness.max(64));
    let mut knn_i: Vec<(usize, f64)> = Vec::new();
    let mut mid = vec![0.0_f64; dims];
    let mut witness_buf: Vec<(usize, f64)> = Vec::new();
    let mut spatial_nbrs: Vec<usize> = Vec::new();
    let mut stamp = VisitStamp::new(n);
    let mut sum_j = 0.0_f64;

    for &i in sampled {
        spatial_nbrs.clear();
        let pi = &pts[i * dims..(i + 1) * dims];
        let deg_i = deg[i];
        index.query_knn_excluding_self_with_scratch(i, k_witness, &mut kd_scratch, &mut knn_i)?;
        for j in 0..n {
            if j == i {
                continue;
            }
            let pj = &pts[j * dims..(j + 1) * dims];
            let d_ij_sq = dist_sq_f64(pi, pj);
            if d_ij_sq <= 0.0 {
                continue;
            }
            let k_uv = deg_i.min(deg[j]);
            if count_witnesses_in_knn(
                j,
                pj,
                d_ij_sq,
                &knn_i,
                &pts,
                dims,
                ProximityMode::RelativeNeighborhood,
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
                ProximityMode::RelativeNeighborhood,
                &mut mid,
                &mut kd_scratch,
                &mut witness_buf,
            )? {
                spatial_nbrs.push(j);
            }
        }
        sum_j += vertex_jaccard(&adj[i], &spatial_nbrs, &mut stamp);
    }
    Ok(sum_j / (sampled.len() as f64))
}

fn sampled_drng_2d_with_index<I: NearestNeighborIndex + ?Sized>(
    pts: &[[f64; 2]],
    adj: &[Vec<u32>],
    deg: &[usize],
    sampled: &[usize],
    index: &I,
    num_sectors: usize,
) -> CoreResult<f64> {
    let n = pts.len();
    let sector_width = TAU / (num_sectors as f64);
    let max_allow = FRAC_PI_3 - 1e-3;
    let sectors_can_close = sector_width < 2.0 * max_allow;

    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &[x, y] in pts {
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    let d_max_bound = (max_x - min_x).hypot(max_y - min_y) * (1.0 + 1e-9);

    let mut bounds_i = vec![f64::INFINITY; num_sectors];
    let mut sector_cands: Vec<Vec<f64>> = vec![Vec::new(); num_sectors];
    let mut kd_scratch = KdQueryScratch::with_capacity(128);
    let mut knn_buf: Vec<(usize, f64)> = Vec::new();
    let mut cand_buf: Vec<(usize, f64)> = Vec::new();
    let mut witness_buf: Vec<(usize, f64)> = Vec::new();
    let mut spatial_nbrs: Vec<usize> = Vec::new();
    let mut stamp = VisitStamp::new(n);
    let mut sum_j = 0.0_f64;

    for &i in sampled {
        spatial_nbrs.clear();
        bounds_i.fill(f64::INFINITY);
        let need = deg[i] + 1;
        let mut r_max_i = f64::INFINITY;

        if sectors_can_close && need < n {
            let mut k = (need.saturating_mul(4)).clamp(32, 256).min(n - 1);
            index.query_knn_excluding_self_with_scratch(i, k, &mut kd_scratch, &mut knn_buf)?;
            update_degree_sector_bounds(
                i,
                need,
                pts,
                &knn_buf,
                ProximityMode::RelativeNeighborhood,
                d_max_bound,
                sector_width,
                &mut sector_cands,
                &mut bounds_i,
            );
            r_max_i = bounds_i.iter().copied().fold(0.0_f64, f64::max);

            let k_retry = (need.saturating_mul(16)).clamp(128, 1024).min(n - 1);
            if !r_max_i.is_finite() && k < k_retry {
                k = k_retry;
                index.query_knn_excluding_self_with_scratch(i, k, &mut kd_scratch, &mut knn_buf)?;
                update_degree_sector_bounds(
                    i,
                    need,
                    pts,
                    &knn_buf,
                    ProximityMode::RelativeNeighborhood,
                    d_max_bound,
                    sector_width,
                    &mut sector_cands,
                    &mut bounds_i,
                );
                r_max_i = bounds_i.iter().copied().fold(0.0_f64, f64::max);
            }
        }

        if r_max_i.is_finite() {
            let query_r = (r_max_i * (1.0 + 1e-12)).min(f64::MAX);
            index.query_radius(&pts[i], query_r, &mut cand_buf)?;
            for &(j, d_ij_sq) in &cand_buf {
                if j == i || d_ij_sq <= 0.0 {
                    continue;
                }
                let dx = pts[j][0] - pts[i][0];
                let dy = pts[j][1] - pts[i][1];
                let s_j = sector_index(dx, dy, num_sectors, sector_width);
                if d_ij_sq.sqrt() > bounds_i[s_j] {
                    continue;
                }
                let k_uv = deg[i].min(deg[j]);
                if is_degree_proximity_edge_2d(
                    i,
                    j,
                    d_ij_sq,
                    k_uv,
                    pts,
                    index,
                    ProximityMode::RelativeNeighborhood,
                    &mut kd_scratch,
                    &mut witness_buf,
                )? {
                    spatial_nbrs.push(j);
                }
            }
        } else {
            for j in 0..n {
                if j == i {
                    continue;
                }
                let dx = pts[j][0] - pts[i][0];
                let dy = pts[j][1] - pts[i][1];
                let d_ij_sq = dx * dx + dy * dy;
                if d_ij_sq <= 0.0 {
                    continue;
                }
                let s_j = sector_index(dx, dy, num_sectors, sector_width);
                if d_ij_sq.sqrt() > bounds_i[s_j] {
                    continue;
                }
                let k_uv = deg[i].min(deg[j]);
                if is_degree_proximity_edge_2d(
                    i,
                    j,
                    d_ij_sq,
                    k_uv,
                    pts,
                    index,
                    ProximityMode::RelativeNeighborhood,
                    &mut kd_scratch,
                    &mut witness_buf,
                )? {
                    spatial_nbrs.push(j);
                }
            }
        }

        sum_j += vertex_jaccard(&adj[i], &spatial_nbrs, &mut stamp);
    }

    Ok(sum_j / (sampled.len() as f64))
}

fn sampled_drng_metric<L: MetricSpace + ?Sized>(
    layout: &L,
    adj: &[Vec<u32>],
    deg: &[usize],
    sampled: &[usize],
) -> f64 {
    let n = layout.len();
    let mut nbrs_i: Vec<(usize, f64)> = Vec::with_capacity(n.saturating_sub(1));
    let mut spatial_nbrs: Vec<usize> = Vec::new();
    let mut stamp = VisitStamp::new(n);
    let mut sum_j = 0.0_f64;

    for &i in sampled {
        nbrs_i.clear();
        for j in 0..n {
            if j != i {
                nbrs_i.push((j, layout.distance(i, j)));
            }
        }
        nbrs_i.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        spatial_nbrs.clear();
        let deg_i = deg[i];
        for &(j, d_ij) in &nbrs_i {
            if d_ij <= 0.0 {
                continue;
            }
            let k_uv = deg_i.min(deg[j]);
            let thresh = d_ij * (1.0 - 1e-12);
            let mut witnesses = 0usize;
            for &(r, d_ir) in &nbrs_i {
                if d_ir >= thresh {
                    break;
                }
                if r == j {
                    continue;
                }
                if layout.distance(j, r) < thresh {
                    witnesses += 1;
                    if witnesses > k_uv {
                        break;
                    }
                }
            }
            if witnesses <= k_uv {
                spatial_nbrs.push(j);
            }
        }
        sum_j += vertex_jaccard(&adj[i], &spatial_nbrs, &mut stamp);
    }

    sum_j / (sampled.len() as f64)
}

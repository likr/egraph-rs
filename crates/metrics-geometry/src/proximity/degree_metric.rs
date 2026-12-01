use std::any::Any;

use egraph_core::{CoreResult, ManifoldLayout2d, MetricSpace, Scalar};

use super::metric_fallback::{
    build_distance_matrix_and_sorted_neighbors, manifold_geodesic_interpolate_point,
    manifold_point_distance_to_node,
};
use super::sector_pruning::ProximityMode;

/// Extracts exact Hong et al. (2022) `dRNG` or `dGG` edges `(u, v)` (`u < v`) on an arbitrary
/// [`MetricSpace`] using per-vertex simple degrees `deg`.
pub(super) fn degree_proximity_edges_metric<L: MetricSpace + 'static>(
    layout: &L,
    deg: &[usize],
    mode: ProximityMode,
) -> CoreResult<Vec<(u32, u32)>> {
    match mode {
        ProximityMode::RelativeNeighborhood => {
            Ok(degree_relative_neighborhood_edges_metric(layout, deg))
        }
        ProximityMode::Gabriel => degree_gabriel_graph_edges_metric(layout, deg),
    }
}

fn degree_relative_neighborhood_edges_metric<L: MetricSpace + ?Sized>(
    layout: &L,
    deg: &[usize],
) -> Vec<(u32, u32)> {
    let n = layout.len();
    if n < 2 {
        return Vec::new();
    }
    let (dists, sorted) = build_distance_matrix_and_sorted_neighbors(layout);
    let mut edges = Vec::new();

    for i in 0..n {
        let row_i = &dists[i * n..(i + 1) * n];
        let nbrs_i = &sorted[i];
        let deg_i = deg[i];
        for j in (i + 1)..n {
            let d_ij = row_i[j];
            if d_ij <= 0.0 {
                continue;
            }
            let k_uv = deg_i.min(deg[j]);
            let thresh = d_ij * (1.0 - 1e-12);
            let row_j = &dists[j * n..(j + 1) * n];
            let mut witnesses = 0usize;
            for &(r, d_ir) in nbrs_i {
                if d_ir >= thresh {
                    break;
                }
                if r == j {
                    continue;
                }
                if row_j[r] < thresh {
                    witnesses += 1;
                    if witnesses > k_uv {
                        break;
                    }
                }
            }
            if witnesses <= k_uv {
                edges.push((i as u32, j as u32));
            }
        }
    }
    edges
}

fn degree_gabriel_graph_edges_metric<L: MetricSpace + 'static>(
    layout: &L,
    deg: &[usize],
) -> CoreResult<Vec<(u32, u32)>> {
    let any: &dyn Any = layout;
    if let Some(ml) = any.downcast_ref::<ManifoldLayout2d<f64>>() {
        return degree_gabriel_graph_edges_manifold_impl(ml, deg);
    }
    if let Some(ml) = any.downcast_ref::<ManifoldLayout2d<f32>>() {
        return degree_gabriel_graph_edges_manifold_impl(ml, deg);
    }

    let n = layout.len();
    if n < 2 {
        return Ok(Vec::new());
    }
    let (dists, sorted) = build_distance_matrix_and_sorted_neighbors(layout);

    // Note: Unlike unweighted S_GG, coincident points only contribute 1 witness each and
    // therefore must NOT trigger early whole-vertex blocking when k_uv >= 1.
    let mut edges = Vec::new();
    for i in 0..n {
        let row_i = &dists[i * n..(i + 1) * n];
        let nbrs_i = &sorted[i];
        let deg_i = deg[i];
        for j in (i + 1)..n {
            let d_ij = row_i[j];
            if d_ij <= 0.0 {
                continue;
            }
            let k_uv = deg_i.min(deg[j]);
            let row_j = &dists[j * n..(j + 1) * n];
            let mut witnesses = 0usize;
            if d_ij > 1e150 || d_ij < 1e-150 {
                let inv = 1.0 / d_ij;
                let thresh = 1.0 + 1e-12;
                for &(r_idx, d_ir) in nbrs_i {
                    let s_ir = d_ir * inv;
                    let s_ir_sq = s_ir * s_ir;
                    if s_ir_sq > thresh {
                        break;
                    }
                    if r_idx == j {
                        continue;
                    }
                    let s_jr = row_j[r_idx] * inv;
                    if s_ir_sq + s_jr * s_jr <= thresh {
                        witnesses += 1;
                        if witnesses > k_uv {
                            break;
                        }
                    }
                }
            } else {
                let thresh = d_ij * d_ij * (1.0 + 1e-12);
                for &(r_idx, d_ir) in nbrs_i {
                    let d_ir_sq = d_ir * d_ir;
                    if d_ir_sq > thresh {
                        break;
                    }
                    if r_idx == j {
                        continue;
                    }
                    let d_jr = row_j[r_idx];
                    if d_ir_sq + d_jr * d_jr <= thresh {
                        witnesses += 1;
                        if witnesses > k_uv {
                            break;
                        }
                    }
                }
            }
            if witnesses <= k_uv {
                edges.push((i as u32, j as u32));
            }
        }
    }
    Ok(edges)
}

fn degree_gabriel_graph_edges_manifold_impl<S: Scalar>(
    layout: &ManifoldLayout2d<S>,
    deg: &[usize],
) -> CoreResult<Vec<(u32, u32)>> {
    let n = layout.len();
    if n < 2 {
        return Ok(Vec::new());
    }
    let (dists, sorted) = build_distance_matrix_and_sorted_neighbors(layout);

    let mut edges = Vec::new();
    for i in 0..n {
        let row_i = &dists[i * n..(i + 1) * n];
        let nbrs_i = &sorted[i];
        let deg_i = deg[i];
        for j in (i + 1)..n {
            let d_ij = row_i[j];
            if d_ij <= 0.0 {
                continue;
            }
            let k_uv = deg_i.min(deg[j]);
            let mid = manifold_geodesic_interpolate_point(layout, i, j, 0.5)?;
            let d_im = manifold_point_distance_to_node(layout, mid, i)?;
            let r = 0.5 * d_ij;
            let block_thresh = r * (1.0 + 1e-12);
            let prune_thresh = d_im + r * (1.0 + 1e-11);
            let mut witnesses = 0usize;
            for &(r_idx, d_ir) in nbrs_i {
                if d_ir > prune_thresh {
                    break;
                }
                if r_idx == j {
                    continue;
                }
                let d_mr = manifold_point_distance_to_node(layout, mid, r_idx)?;
                if d_mr <= block_thresh {
                    witnesses += 1;
                    if witnesses > k_uv {
                        break;
                    }
                }
            }
            if witnesses <= k_uv {
                edges.push((i as u32, j as u32));
            }
        }
    }
    Ok(edges)
}

//! Euclidean, manifold, and general metric-space degeneracy evaluation cores.

use egraph_core::{CoreResult, EuclideanLayout, Graph, ManifoldLayout2d, MetricSpace, Scalar};
use egraph_spatial_trees::{KdQueryScratch, NearestNeighborIndex};

use crate::extract_unique_edges;
use crate::spatial_index::{build_spatial_index, copy_euclidean_coords_f64, metric_diameter};

use super::LayoutDegeneracy;
use super::duplicates::{canonical_f32, canonical_f64, count_row_duplicates};

pub(super) fn layout_degeneracy_euclidean_core<W, L: EuclideanLayout + ?Sized>(
    graph: &Graph<W>,
    layout: &L,
    prebuilt: Option<&dyn NearestNeighborIndex>,
) -> CoreResult<LayoutDegeneracy> {
    let n = layout.len();
    let dims = layout.dims();
    let edges = extract_unique_edges(graph);
    let m = edges.len();
    if n == 0 {
        return Ok(LayoutDegeneracy {
            num_nodes: 0,
            num_edges: m,
            ..LayoutDegeneracy::default()
        });
    }

    let raw_64 = copy_euclidean_coords_f64(layout);
    let mut coords_64 = Vec::with_capacity(n * dims);
    let mut coords_32 = Vec::with_capacity(n * dims);
    let mut mins = vec![f64::INFINITY; dims];
    let mut maxs = vec![f64::NEG_INFINITY; dims];

    for i in 0..n {
        let base = i * dims;
        for d in 0..dims {
            let v64 = canonical_f64(raw_64[base + d]);
            mins[d] = mins[d].min(v64);
            maxs[d] = maxs[d].max(v64);
            coords_64.push(v64);
            coords_32.push(canonical_f32(v64 as f32));
        }
    }

    let (dup_f32, dup_f64, excess_dup64) = count_row_duplicates(&coords_64, &coords_32, n, dims);

    let mut zero_edges = 0usize;
    for &(u, v) in &edges {
        if layout.distance(u as usize, v as usize) == 0.0 {
            zero_edges += 1;
        }
    }

    let bbox_width = (maxs[0] - mins[0]).max(0.0);
    let bbox_height = if dims >= 2 {
        (maxs[1] - mins[1]).max(0.0)
    } else {
        0.0
    };
    let mut is_bbox_degenerate = false;
    let mut max_span = 0.0_f64;
    for d in 0..dims {
        let span = (maxs[d] - mins[d]).max(0.0);
        if span <= 1e-12 {
            is_bbox_degenerate = true;
        }
        max_span = max_span.max(span);
    }

    let diag = if dims == 2 {
        bbox_width.hypot(bbox_height)
    } else if max_span == 0.0 {
        0.0
    } else {
        let scale = if max_span > 1e150 || max_span < 1e-150 {
            1.0 / max_span
        } else {
            1.0
        };
        let mut sum_sq = 0.0_f64;
        for d in 0..dims {
            let s = (maxs[d] - mins[d]).max(0.0) * scale;
            sum_sq += s * s;
        }
        sum_sq.sqrt() / scale
    };

    let near_collision_ratio = if n <= 1 {
        0.0
    } else if diag == 0.0 {
        1.0
    } else {
        let tau = 1e-7 * diag;
        let owned_index;
        let index: &dyn NearestNeighborIndex = match prebuilt {
            Some(idx) => idx,
            None => {
                owned_index = build_spatial_index(layout)?;
                owned_index.as_ref()
            }
        };
        let mut scratch = KdQueryScratch::with_capacity(1);
        let mut near_collisions = 0usize;
        for i in 0..n {
            if let Some((_, d2)) = index.nearest_excluding_self_with_scratch(i, &mut scratch)?
                && d2.sqrt() <= tau
            {
                near_collisions += 1;
            }
        }
        near_collisions as f64 / n as f64
    };

    Ok(LayoutDegeneracy {
        num_nodes: n,
        num_edges: m,
        duplicate_nodes_f32: dup_f32,
        duplicate_ratio_f32: dup_f32 as f64 / n as f64,
        duplicate_nodes_f64: dup_f64,
        duplicate_ratio_f64: dup_f64 as f64 / n as f64,
        excess_duplicate_ratio: excess_dup64 as f64 / n as f64,
        near_collision_ratio,
        zero_length_edges: zero_edges,
        zero_length_edge_ratio: if m == 0 {
            0.0
        } else {
            zero_edges as f64 / m as f64
        },
        bbox_width,
        bbox_height,
        is_bbox_degenerate,
    })
}

pub(super) fn layout_degeneracy_manifold_core<W, S: Scalar>(
    graph: &Graph<W>,
    layout: &ManifoldLayout2d<S>,
) -> LayoutDegeneracy {
    let n = layout.len();
    let edges = extract_unique_edges(graph);
    let m = edges.len();
    if n == 0 {
        return LayoutDegeneracy {
            num_nodes: 0,
            num_edges: m,
            ..LayoutDegeneracy::default()
        };
    }

    let xs = layout.x();
    let ys = layout.y();
    let mut coords_64 = Vec::with_capacity(n * 2);
    let mut coords_32 = Vec::with_capacity(n * 2);
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;

    for i in 0..n {
        let x64 = canonical_f64(xs[i].to_f64());
        let y64 = canonical_f64(ys[i].to_f64());
        min_x = min_x.min(x64);
        max_x = max_x.max(x64);
        min_y = min_y.min(y64);
        max_y = max_y.max(y64);
        coords_64.push(x64);
        coords_64.push(y64);
        coords_32.push(canonical_f32(x64 as f32));
        coords_32.push(canonical_f32(y64 as f32));
    }

    let (dup_f32, dup_f64, excess_dup64) = count_row_duplicates(&coords_64, &coords_32, n, 2);

    let mut zero_edges = 0usize;
    for &(u, v) in &edges {
        if layout.distance(u as usize, v as usize) == 0.0 {
            zero_edges += 1;
        }
    }

    let bbox_width = (max_x - min_x).max(0.0);
    let bbox_height = (max_y - min_y).max(0.0);
    let is_bbox_degenerate = bbox_width <= 1e-12 || bbox_height <= 1e-12;

    let d_max = metric_diameter(layout);
    let near_collision_ratio = if n <= 1 {
        0.0
    } else if d_max == 0.0 {
        1.0
    } else {
        let tau = 1e-7 * d_max;
        let mut near_collisions = 0usize;
        for i in 0..n {
            for j in 0..n {
                if i != j && layout.distance(i, j) <= tau {
                    near_collisions += 1;
                    break;
                }
            }
        }
        near_collisions as f64 / n as f64
    };

    LayoutDegeneracy {
        num_nodes: n,
        num_edges: m,
        duplicate_nodes_f32: dup_f32,
        duplicate_ratio_f32: dup_f32 as f64 / n as f64,
        duplicate_nodes_f64: dup_f64,
        duplicate_ratio_f64: dup_f64 as f64 / n as f64,
        excess_duplicate_ratio: excess_dup64 as f64 / n as f64,
        near_collision_ratio,
        zero_length_edges: zero_edges,
        zero_length_edge_ratio: if m == 0 {
            0.0
        } else {
            zero_edges as f64 / m as f64
        },
        bbox_width,
        bbox_height,
        is_bbox_degenerate,
    }
}

pub(super) fn layout_degeneracy_metric_core<W, L: MetricSpace + ?Sized>(
    graph: &Graph<W>,
    layout: &L,
) -> LayoutDegeneracy {
    let n = layout.len();
    let edges = extract_unique_edges(graph);
    let m = edges.len();
    if n == 0 {
        return LayoutDegeneracy {
            num_nodes: 0,
            num_edges: m,
            ..LayoutDegeneracy::default()
        };
    }

    let mut dup_f32 = 0usize;
    let mut dup_f64 = 0usize;
    let mut seen_uniq = vec![false; n];
    let mut n_uniq = 0usize;
    for i in 0..n {
        let mut has_dup64 = false;
        let mut has_dup32 = false;
        if !seen_uniq[i] {
            n_uniq += 1;
            seen_uniq[i] = true;
        }
        for (j, seen_j) in seen_uniq.iter_mut().enumerate().take(n) {
            if i == j {
                continue;
            }
            let d = layout.distance(i, j);
            if d == 0.0 {
                has_dup64 = true;
                *seen_j = true;
            }
            if (d as f32) == 0.0 {
                has_dup32 = true;
            }
        }
        if has_dup64 {
            dup_f64 += 1;
        }
        if has_dup32 {
            dup_f32 += 1;
        }
    }
    let excess_dup64 = n - n_uniq;

    let mut zero_edges = 0usize;
    for &(u, v) in &edges {
        if layout.distance(u as usize, v as usize) == 0.0 {
            zero_edges += 1;
        }
    }

    let d_max = metric_diameter(layout);
    let near_collision_ratio = if n <= 1 {
        0.0
    } else if d_max == 0.0 {
        1.0
    } else {
        let tau = 1e-7 * d_max;
        let mut near_collisions = 0usize;
        for i in 0..n {
            for j in 0..n {
                if i != j && layout.distance(i, j) <= tau {
                    near_collisions += 1;
                    break;
                }
            }
        }
        near_collisions as f64 / n as f64
    };

    LayoutDegeneracy {
        num_nodes: n,
        num_edges: m,
        duplicate_nodes_f32: dup_f32,
        duplicate_ratio_f32: dup_f32 as f64 / n as f64,
        duplicate_nodes_f64: dup_f64,
        duplicate_ratio_f64: dup_f64 as f64 / n as f64,
        excess_duplicate_ratio: excess_dup64 as f64 / n as f64,
        near_collision_ratio,
        zero_length_edges: zero_edges,
        zero_length_edge_ratio: if m == 0 {
            0.0
        } else {
            zero_edges as f64 / m as f64
        },
        bbox_width: 0.0,
        bbox_height: 0.0,
        is_bbox_degenerate: d_max <= 1e-12,
    }
}

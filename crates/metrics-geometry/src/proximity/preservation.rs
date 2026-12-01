//! Eades et al. (2017) unweighted shape-based `S_RNG` / `S_GG` proximity preservation metrics.

use egraph_core::{CoreResult, EuclideanLayout, Graph, MetricSpace, VisitStamp};
use egraph_spatial_trees::NearestNeighborIndex;

use crate::build_undirected_adjacency;
use crate::spatial_index::{validate_graph_layout, validate_index_layout};

use super::dispatch_proximity_edges;
use super::euclidean_pruning::proximity_edges_euclidean_with_index;
use super::sector_pruning::{ProximityMode, validate_num_sectors};

/// Computes Eades et al. (2017) unweighted shape-based Relative Neighborhood Graph preservation
/// (`S_RNG`) in `[0.0, 1.0]` as Mean Jaccard Similarity (`MJS`) between undirected graph
/// 1-hop neighborhoods and spatial `RNG(layout)` across any [`MetricSpace`].
///
/// Note: This implements the classical unweighted `S_RNG` metric of Eades et al. (JGAA 2017);
/// see [`super::degree_relative_neighborhood_preservation`] for Hong et al. (PacificVis 2022)
/// `dRNG` and [`super::degree_constrained_relative_neighborhood_preservation`] for Fang et al.
/// (PacificVis 2025) `dcRNG`. Input graphs are deduplicated as undirected simple neighborhoods.
/// Returns `0.0` for `N == 0`, and scores `N == 1` or mutually isolated vertices as `1.0`.
pub fn relative_neighborhood_preservation<W, L: MetricSpace + 'static>(
    graph: &Graph<W>,
    layout: &L,
) -> CoreResult<f64> {
    relative_neighborhood_preservation_with_sectors(graph, layout, 16)
}

/// Computes [`relative_neighborhood_preservation`] using an explicit angular sector count
/// `num_sectors >= 1` for 2D spatial pruning.
pub fn relative_neighborhood_preservation_with_sectors<W, L: MetricSpace + 'static>(
    graph: &Graph<W>,
    layout: &L,
    num_sectors: usize,
) -> CoreResult<f64> {
    validate_num_sectors(num_sectors)?;
    validate_graph_layout(graph, layout, "relative_neighborhood_preservation")?;
    if layout.is_empty() {
        return Ok(0.0);
    }
    let rng_edges =
        dispatch_proximity_edges(layout, ProximityMode::RelativeNeighborhood, num_sectors)?;
    Ok(mean_jaccard_graph_vs_edges(graph, &rng_edges))
}

/// Computes [`relative_neighborhood_preservation`] reusing a prebuilt [`NearestNeighborIndex`].
pub fn relative_neighborhood_preservation_with_index<
    W,
    L: EuclideanLayout + ?Sized,
    I: NearestNeighborIndex + ?Sized,
>(
    graph: &Graph<W>,
    layout: &L,
    index: &I,
) -> CoreResult<f64> {
    relative_neighborhood_preservation_with_index_and_sectors(graph, layout, index, 16)
}

/// Computes [`relative_neighborhood_preservation`] reusing a prebuilt [`NearestNeighborIndex`]
/// and an explicit angular sector count `num_sectors >= 1`.
pub fn relative_neighborhood_preservation_with_index_and_sectors<
    W,
    L: EuclideanLayout + ?Sized,
    I: NearestNeighborIndex + ?Sized,
>(
    graph: &Graph<W>,
    layout: &L,
    index: &I,
    num_sectors: usize,
) -> CoreResult<f64> {
    validate_num_sectors(num_sectors)?;
    validate_graph_layout(
        graph,
        layout,
        "relative_neighborhood_preservation_with_index",
    )?;
    validate_index_layout(
        index,
        layout,
        "relative_neighborhood_preservation_with_index",
    )?;
    if layout.is_empty() {
        return Ok(0.0);
    }
    let rng_edges = proximity_edges_euclidean_with_index(
        layout,
        index,
        ProximityMode::RelativeNeighborhood,
        num_sectors,
    )?;
    Ok(mean_jaccard_graph_vs_edges(graph, &rng_edges))
}

/// Computes Eades et al. (2017) unweighted shape-based Gabriel Graph preservation (`S_GG`)
/// in `[0.0, 1.0]` as Mean Jaccard Similarity (`MJS`) between undirected graph 1-hop
/// neighborhoods and spatial `GG(layout)` across any [`MetricSpace`].
///
/// Note: This implements the classical unweighted `S_GG` metric of Eades et al. (JGAA 2017);
/// see [`super::degree_gabriel_graph_preservation`] for Hong et al. (PacificVis 2022) `dGG` and
/// [`super::degree_constrained_gabriel_graph_preservation`] for Fang et al. (PacificVis 2025)
/// `dcGG`. Input graphs are deduplicated as undirected simple neighborhoods.
/// Returns `0.0` for `N == 0`, and scores `N == 1` or mutually isolated vertices as `1.0`.
pub fn gabriel_graph_preservation<W, L: MetricSpace + 'static>(
    graph: &Graph<W>,
    layout: &L,
) -> CoreResult<f64> {
    gabriel_graph_preservation_with_sectors(graph, layout, 16)
}

/// Computes [`gabriel_graph_preservation`] using an explicit angular sector count
/// `num_sectors >= 1` for 2D spatial pruning.
pub fn gabriel_graph_preservation_with_sectors<W, L: MetricSpace + 'static>(
    graph: &Graph<W>,
    layout: &L,
    num_sectors: usize,
) -> CoreResult<f64> {
    validate_num_sectors(num_sectors)?;
    validate_graph_layout(graph, layout, "gabriel_graph_preservation")?;
    if layout.is_empty() {
        return Ok(0.0);
    }
    let gg_edges = dispatch_proximity_edges(layout, ProximityMode::Gabriel, num_sectors)?;
    Ok(mean_jaccard_graph_vs_edges(graph, &gg_edges))
}

/// Computes [`gabriel_graph_preservation`] reusing a prebuilt [`NearestNeighborIndex`].
pub fn gabriel_graph_preservation_with_index<
    W,
    L: EuclideanLayout + ?Sized,
    I: NearestNeighborIndex + ?Sized,
>(
    graph: &Graph<W>,
    layout: &L,
    index: &I,
) -> CoreResult<f64> {
    gabriel_graph_preservation_with_index_and_sectors(graph, layout, index, 16)
}

/// Computes [`gabriel_graph_preservation`] reusing a prebuilt [`NearestNeighborIndex`]
/// and an explicit angular sector count `num_sectors >= 1`.
pub fn gabriel_graph_preservation_with_index_and_sectors<
    W,
    L: EuclideanLayout + ?Sized,
    I: NearestNeighborIndex + ?Sized,
>(
    graph: &Graph<W>,
    layout: &L,
    index: &I,
    num_sectors: usize,
) -> CoreResult<f64> {
    validate_num_sectors(num_sectors)?;
    validate_graph_layout(graph, layout, "gabriel_graph_preservation_with_index")?;
    validate_index_layout(index, layout, "gabriel_graph_preservation_with_index")?;
    if layout.is_empty() {
        return Ok(0.0);
    }
    let gg_edges =
        proximity_edges_euclidean_with_index(layout, index, ProximityMode::Gabriel, num_sectors)?;
    Ok(mean_jaccard_graph_vs_edges(graph, &gg_edges))
}

/// Eades et al. (2017) Eq. (2) unweighted Mean Jaccard Similarity (`MJS`) between graph 1-hop
/// and proximity edges.
pub(super) fn mean_jaccard_graph_vs_edges<W>(graph: &Graph<W>, prox_edges: &[(u32, u32)]) -> f64 {
    let n = graph.num_nodes();
    if n == 0 {
        return 0.0;
    }

    let mut prox_adj = vec![Vec::new(); n];
    for &(u, v) in prox_edges {
        prox_adj[u as usize].push(v);
        prox_adj[v as usize].push(u);
    }

    let directed_adj = if graph.is_directed() {
        Some(build_undirected_adjacency(graph))
    } else {
        None
    };

    let mut in_ng = VisitStamp::new(n);
    let mut sum_jaccard = 0.0_f64;

    for i in 0..n {
        in_ng.clear();
        in_ng.mark(i);
        let row: &[u32] = match &directed_adj {
            Some(adj) => &adj[i],
            None => graph.neighbors(i),
        };
        let mut deg_g = 0usize;
        for &v in row {
            if in_ng.visit(v as usize) {
                deg_g += 1;
            }
        }
        let prox_row = &prox_adj[i];
        let deg_p = prox_row.len();
        if deg_g == 0 && deg_p == 0 {
            sum_jaccard += 1.0;
            continue;
        }
        let mut intersection = 0usize;
        for &v in prox_row {
            if in_ng.is_visited(v as usize) {
                intersection += 1;
            }
        }
        let union = deg_g + deg_p - intersection;
        sum_jaccard += intersection as f64 / union as f64;
    }

    sum_jaccard / n as f64
}

/// Evaluates Mean Jaccard Similarity (`MJS`) between precomputed simple undirected adjacency
/// lists `adj` (sorted, deduplicated, self-loop-free) and spatial proximity edges `prox_edges`.
pub(super) fn mean_jaccard_adj_vs_edges(adj: &[Vec<u32>], prox_edges: &[(u32, u32)]) -> f64 {
    let n = adj.len();
    if n == 0 {
        return 0.0;
    }

    let mut prox_adj = vec![Vec::new(); n];
    for &(u, v) in prox_edges {
        prox_adj[u as usize].push(v);
        prox_adj[v as usize].push(u);
    }

    let mut in_ng = VisitStamp::new(n);
    let mut sum_jaccard = 0.0_f64;

    for i in 0..n {
        in_ng.clear();
        in_ng.mark(i);
        let row = &adj[i];
        let deg_g = row.len();
        for &v in row {
            in_ng.mark(v as usize);
        }
        let prox_row = &prox_adj[i];
        let deg_p = prox_row.len();
        if deg_g == 0 && deg_p == 0 {
            sum_jaccard += 1.0;
            continue;
        }
        let mut intersection = 0usize;
        for &v in prox_row {
            if in_ng.is_visited(v as usize) {
                intersection += 1;
            }
        }
        let union = deg_g + deg_p - intersection;
        sum_jaccard += intersection as f64 / union as f64;
    }

    sum_jaccard / n as f64
}

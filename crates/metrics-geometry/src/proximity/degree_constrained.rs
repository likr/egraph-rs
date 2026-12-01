use egraph_core::{CoreResult, EuclideanLayout, Graph, MetricSpace};
use egraph_spatial_trees::NearestNeighborIndex;

use crate::build_undirected_adjacency;
use crate::spatial_index::{validate_graph_layout, validate_index_layout};

use super::degree_euclidean::{
    constrain_euclidean_candidates, constrain_metric_candidates,
    degree_proximity_edges_euclidean_checked, dispatch_degree_proximity_edges,
};
use super::preservation::mean_jaccard_adj_vs_edges;
use super::sector_pruning::{ProximityMode, validate_num_sectors};

/// Extracts Fang et al. (2025) degree-constrained Relative Neighborhood Graph (`dcRNG`) edges
/// `(u, v)` (`u < v`) across any [`MetricSpace`], sorting passing `dRNG` candidates by canonical
/// ascending `(dist_sort(u, v), u, v)` and greedily admitting edges subject to `deg_S(v) <= deg_G(v)`.
pub fn degree_constrained_relative_neighborhood_edges<W, L: MetricSpace + 'static>(
    graph: &Graph<W>,
    layout: &L,
) -> CoreResult<Vec<(u32, u32)>> {
    degree_constrained_relative_neighborhood_edges_with_sectors(graph, layout, 16)
}

/// Extracts [`degree_constrained_relative_neighborhood_edges`] using an explicit angular sector
/// count `num_sectors >= 1` for 2D spatial pruning.
pub fn degree_constrained_relative_neighborhood_edges_with_sectors<W, L: MetricSpace + 'static>(
    graph: &Graph<W>,
    layout: &L,
    num_sectors: usize,
) -> CoreResult<Vec<(u32, u32)>> {
    validate_num_sectors(num_sectors)?;
    validate_graph_layout(
        graph,
        layout,
        "degree_constrained_relative_neighborhood_edges",
    )?;
    if layout.len() < 2 {
        return Ok(Vec::new());
    }
    let adj = build_undirected_adjacency(graph);
    let deg: Vec<usize> = adj.iter().map(Vec::len).collect();
    let candidates = dispatch_degree_proximity_edges(
        layout,
        &deg,
        ProximityMode::RelativeNeighborhood,
        num_sectors,
    )?;
    Ok(constrain_metric_candidates(layout, &deg, candidates))
}

/// Extracts [`degree_constrained_relative_neighborhood_edges`] reusing a prebuilt
/// [`NearestNeighborIndex`].
pub fn degree_constrained_relative_neighborhood_edges_with_index<
    W,
    L: EuclideanLayout + ?Sized,
    I: NearestNeighborIndex + ?Sized,
>(
    graph: &Graph<W>,
    layout: &L,
    index: &I,
) -> CoreResult<Vec<(u32, u32)>> {
    degree_constrained_relative_neighborhood_edges_with_index_and_sectors(graph, layout, index, 16)
}

/// Extracts [`degree_constrained_relative_neighborhood_edges`] reusing a prebuilt
/// [`NearestNeighborIndex`] and an explicit angular sector count `num_sectors >= 1`.
pub fn degree_constrained_relative_neighborhood_edges_with_index_and_sectors<
    W,
    L: EuclideanLayout + ?Sized,
    I: NearestNeighborIndex + ?Sized,
>(
    graph: &Graph<W>,
    layout: &L,
    index: &I,
    num_sectors: usize,
) -> CoreResult<Vec<(u32, u32)>> {
    validate_num_sectors(num_sectors)?;
    validate_graph_layout(
        graph,
        layout,
        "degree_constrained_relative_neighborhood_edges_with_index",
    )?;
    validate_index_layout(
        index,
        layout,
        "degree_constrained_relative_neighborhood_edges_with_index",
    )?;
    if layout.len() < 2 {
        return Ok(Vec::new());
    }
    let adj = build_undirected_adjacency(graph);
    let deg: Vec<usize> = adj.iter().map(Vec::len).collect();
    let candidates = degree_proximity_edges_euclidean_checked(
        layout,
        &deg,
        index,
        ProximityMode::RelativeNeighborhood,
        num_sectors,
    )?;
    Ok(constrain_euclidean_candidates(layout, &deg, candidates))
}

/// Computes Fang et al. (2025) degree-constrained Relative Neighborhood Graph preservation
/// (`Q_{dcRNG}`) in `[0.0, 1.0]` as Mean Jaccard Similarity (`MJS`) between undirected graph
/// 1-hop neighborhoods and `dcRNG(graph, layout)`.
pub fn degree_constrained_relative_neighborhood_preservation<W, L: MetricSpace + 'static>(
    graph: &Graph<W>,
    layout: &L,
) -> CoreResult<f64> {
    degree_constrained_relative_neighborhood_preservation_with_sectors(graph, layout, 16)
}

/// Computes [`degree_constrained_relative_neighborhood_preservation`] using an explicit angular
/// sector count `num_sectors >= 1` for 2D spatial pruning.
pub fn degree_constrained_relative_neighborhood_preservation_with_sectors<
    W,
    L: MetricSpace + 'static,
>(
    graph: &Graph<W>,
    layout: &L,
    num_sectors: usize,
) -> CoreResult<f64> {
    validate_num_sectors(num_sectors)?;
    validate_graph_layout(
        graph,
        layout,
        "degree_constrained_relative_neighborhood_preservation",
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
    let candidates = dispatch_degree_proximity_edges(
        layout,
        &deg,
        ProximityMode::RelativeNeighborhood,
        num_sectors,
    )?;
    let edges = constrain_metric_candidates(layout, &deg, candidates);
    Ok(mean_jaccard_adj_vs_edges(&adj, &edges))
}

/// Computes [`degree_constrained_relative_neighborhood_preservation`] reusing a prebuilt
/// [`NearestNeighborIndex`].
pub fn degree_constrained_relative_neighborhood_preservation_with_index<
    W,
    L: EuclideanLayout + ?Sized,
    I: NearestNeighborIndex + ?Sized,
>(
    graph: &Graph<W>,
    layout: &L,
    index: &I,
) -> CoreResult<f64> {
    degree_constrained_relative_neighborhood_preservation_with_index_and_sectors(
        graph, layout, index, 16,
    )
}

/// Computes [`degree_constrained_relative_neighborhood_preservation`] reusing a prebuilt
/// [`NearestNeighborIndex`] and an explicit angular sector count `num_sectors >= 1`.
pub fn degree_constrained_relative_neighborhood_preservation_with_index_and_sectors<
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
        "degree_constrained_relative_neighborhood_preservation_with_index",
    )?;
    validate_index_layout(
        index,
        layout,
        "degree_constrained_relative_neighborhood_preservation_with_index",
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
    let candidates = degree_proximity_edges_euclidean_checked(
        layout,
        &deg,
        index,
        ProximityMode::RelativeNeighborhood,
        num_sectors,
    )?;
    let edges = constrain_euclidean_candidates(layout, &deg, candidates);
    Ok(mean_jaccard_adj_vs_edges(&adj, &edges))
}

/// Extracts Fang et al. (2025) degree-constrained Gabriel Graph (`dcGG`) edges `(u, v)` (`u < v`)
/// across any [`MetricSpace`], sorting passing `dGG` candidates by canonical ascending
/// `(dist_sort(u, v), u, v)` and greedily admitting edges subject to `deg_S(v) <= deg_G(v)`.
pub fn degree_constrained_gabriel_graph_edges<W, L: MetricSpace + 'static>(
    graph: &Graph<W>,
    layout: &L,
) -> CoreResult<Vec<(u32, u32)>> {
    degree_constrained_gabriel_graph_edges_with_sectors(graph, layout, 16)
}

/// Extracts [`degree_constrained_gabriel_graph_edges`] using an explicit angular sector count
/// `num_sectors >= 1` for 2D spatial pruning.
pub fn degree_constrained_gabriel_graph_edges_with_sectors<W, L: MetricSpace + 'static>(
    graph: &Graph<W>,
    layout: &L,
    num_sectors: usize,
) -> CoreResult<Vec<(u32, u32)>> {
    validate_num_sectors(num_sectors)?;
    validate_graph_layout(graph, layout, "degree_constrained_gabriel_graph_edges")?;
    if layout.len() < 2 {
        return Ok(Vec::new());
    }
    let adj = build_undirected_adjacency(graph);
    let deg: Vec<usize> = adj.iter().map(Vec::len).collect();
    let candidates =
        dispatch_degree_proximity_edges(layout, &deg, ProximityMode::Gabriel, num_sectors)?;
    Ok(constrain_metric_candidates(layout, &deg, candidates))
}

/// Extracts [`degree_constrained_gabriel_graph_edges`] reusing a prebuilt
/// [`NearestNeighborIndex`].
pub fn degree_constrained_gabriel_graph_edges_with_index<
    W,
    L: EuclideanLayout + ?Sized,
    I: NearestNeighborIndex + ?Sized,
>(
    graph: &Graph<W>,
    layout: &L,
    index: &I,
) -> CoreResult<Vec<(u32, u32)>> {
    degree_constrained_gabriel_graph_edges_with_index_and_sectors(graph, layout, index, 16)
}

/// Extracts [`degree_constrained_gabriel_graph_edges`] reusing a prebuilt
/// [`NearestNeighborIndex`] and an explicit angular sector count `num_sectors >= 1`.
pub fn degree_constrained_gabriel_graph_edges_with_index_and_sectors<
    W,
    L: EuclideanLayout + ?Sized,
    I: NearestNeighborIndex + ?Sized,
>(
    graph: &Graph<W>,
    layout: &L,
    index: &I,
    num_sectors: usize,
) -> CoreResult<Vec<(u32, u32)>> {
    validate_num_sectors(num_sectors)?;
    validate_graph_layout(
        graph,
        layout,
        "degree_constrained_gabriel_graph_edges_with_index",
    )?;
    validate_index_layout(
        index,
        layout,
        "degree_constrained_gabriel_graph_edges_with_index",
    )?;
    if layout.len() < 2 {
        return Ok(Vec::new());
    }
    let adj = build_undirected_adjacency(graph);
    let deg: Vec<usize> = adj.iter().map(Vec::len).collect();
    let candidates = degree_proximity_edges_euclidean_checked(
        layout,
        &deg,
        index,
        ProximityMode::Gabriel,
        num_sectors,
    )?;
    Ok(constrain_euclidean_candidates(layout, &deg, candidates))
}

/// Computes Fang et al. (2025) degree-constrained Gabriel Graph preservation (`Q_{dcGG}`) in
/// `[0.0, 1.0]` as Mean Jaccard Similarity (`MJS`) between undirected graph 1-hop neighborhoods
/// and `dcGG(graph, layout)`.
pub fn degree_constrained_gabriel_graph_preservation<W, L: MetricSpace + 'static>(
    graph: &Graph<W>,
    layout: &L,
) -> CoreResult<f64> {
    degree_constrained_gabriel_graph_preservation_with_sectors(graph, layout, 16)
}

/// Computes [`degree_constrained_gabriel_graph_preservation`] using an explicit angular sector
/// count `num_sectors >= 1` for 2D spatial pruning.
pub fn degree_constrained_gabriel_graph_preservation_with_sectors<W, L: MetricSpace + 'static>(
    graph: &Graph<W>,
    layout: &L,
    num_sectors: usize,
) -> CoreResult<f64> {
    validate_num_sectors(num_sectors)?;
    validate_graph_layout(
        graph,
        layout,
        "degree_constrained_gabriel_graph_preservation",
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
    let candidates =
        dispatch_degree_proximity_edges(layout, &deg, ProximityMode::Gabriel, num_sectors)?;
    let edges = constrain_metric_candidates(layout, &deg, candidates);
    Ok(mean_jaccard_adj_vs_edges(&adj, &edges))
}

/// Computes [`degree_constrained_gabriel_graph_preservation`] reusing a prebuilt
/// [`NearestNeighborIndex`].
pub fn degree_constrained_gabriel_graph_preservation_with_index<
    W,
    L: EuclideanLayout + ?Sized,
    I: NearestNeighborIndex + ?Sized,
>(
    graph: &Graph<W>,
    layout: &L,
    index: &I,
) -> CoreResult<f64> {
    degree_constrained_gabriel_graph_preservation_with_index_and_sectors(graph, layout, index, 16)
}

/// Computes [`degree_constrained_gabriel_graph_preservation`] reusing a prebuilt
/// [`NearestNeighborIndex`] and an explicit angular sector count `num_sectors >= 1`.
pub fn degree_constrained_gabriel_graph_preservation_with_index_and_sectors<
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
        "degree_constrained_gabriel_graph_preservation_with_index",
    )?;
    validate_index_layout(
        index,
        layout,
        "degree_constrained_gabriel_graph_preservation_with_index",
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
    let candidates = degree_proximity_edges_euclidean_checked(
        layout,
        &deg,
        index,
        ProximityMode::Gabriel,
        num_sectors,
    )?;
    let edges = constrain_euclidean_candidates(layout, &deg, candidates);
    Ok(mean_jaccard_adj_vs_edges(&adj, &edges))
}

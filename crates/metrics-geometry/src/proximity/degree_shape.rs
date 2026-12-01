use egraph_core::{CoreResult, EuclideanLayout, Graph, MetricSpace};
use egraph_spatial_trees::NearestNeighborIndex;

use crate::build_undirected_adjacency;
use crate::spatial_index::{validate_graph_layout, validate_index_layout};

use super::degree_euclidean::{
    degree_proximity_edges_euclidean_checked, dispatch_degree_proximity_edges,
};
use super::preservation::mean_jaccard_adj_vs_edges;
use super::sector_pruning::{ProximityMode, validate_num_sectors};

/// Extracts Hong et al. (2022) degree-aware Relative Neighborhood Graph (`dRNG`) edges
/// `(u, v)` (`u < v`) across any [`MetricSpace`], using `k_{uv} = min(deg_G(u), deg_G(v))`
/// on deduplicated simple undirected degrees.
pub fn degree_relative_neighborhood_edges<W, L: MetricSpace + 'static>(
    graph: &Graph<W>,
    layout: &L,
) -> CoreResult<Vec<(u32, u32)>> {
    degree_relative_neighborhood_edges_with_sectors(graph, layout, 16)
}

/// Extracts [`degree_relative_neighborhood_edges`] using an explicit angular sector count
/// `num_sectors >= 1` for 2D spatial pruning.
pub fn degree_relative_neighborhood_edges_with_sectors<W, L: MetricSpace + 'static>(
    graph: &Graph<W>,
    layout: &L,
    num_sectors: usize,
) -> CoreResult<Vec<(u32, u32)>> {
    validate_num_sectors(num_sectors)?;
    validate_graph_layout(graph, layout, "degree_relative_neighborhood_edges")?;
    if layout.len() < 2 {
        return Ok(Vec::new());
    }
    let adj = build_undirected_adjacency(graph);
    let deg: Vec<usize> = adj.iter().map(Vec::len).collect();
    dispatch_degree_proximity_edges(
        layout,
        &deg,
        ProximityMode::RelativeNeighborhood,
        num_sectors,
    )
}

/// Extracts [`degree_relative_neighborhood_edges`] reusing a prebuilt [`NearestNeighborIndex`].
pub fn degree_relative_neighborhood_edges_with_index<
    W,
    L: EuclideanLayout + ?Sized,
    I: NearestNeighborIndex + ?Sized,
>(
    graph: &Graph<W>,
    layout: &L,
    index: &I,
) -> CoreResult<Vec<(u32, u32)>> {
    degree_relative_neighborhood_edges_with_index_and_sectors(graph, layout, index, 16)
}

/// Extracts [`degree_relative_neighborhood_edges`] reusing a prebuilt [`NearestNeighborIndex`]
/// and an explicit angular sector count `num_sectors >= 1`.
pub fn degree_relative_neighborhood_edges_with_index_and_sectors<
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
        "degree_relative_neighborhood_edges_with_index",
    )?;
    validate_index_layout(
        index,
        layout,
        "degree_relative_neighborhood_edges_with_index",
    )?;
    if layout.len() < 2 {
        return Ok(Vec::new());
    }
    let adj = build_undirected_adjacency(graph);
    let deg: Vec<usize> = adj.iter().map(Vec::len).collect();
    degree_proximity_edges_euclidean_checked(
        layout,
        &deg,
        index,
        ProximityMode::RelativeNeighborhood,
        num_sectors,
    )
}

/// Computes Hong et al. (2022) degree-aware Relative Neighborhood Graph preservation (`Q_{dRNG}`)
/// in `[0.0, 1.0]` as Mean Jaccard Similarity (`MJS`) between undirected graph 1-hop
/// neighborhoods and `dRNG(graph, layout)`.
pub fn degree_relative_neighborhood_preservation<W, L: MetricSpace + 'static>(
    graph: &Graph<W>,
    layout: &L,
) -> CoreResult<f64> {
    degree_relative_neighborhood_preservation_with_sectors(graph, layout, 16)
}

/// Computes [`degree_relative_neighborhood_preservation`] using an explicit angular sector count
/// `num_sectors >= 1` for 2D spatial pruning.
pub fn degree_relative_neighborhood_preservation_with_sectors<W, L: MetricSpace + 'static>(
    graph: &Graph<W>,
    layout: &L,
    num_sectors: usize,
) -> CoreResult<f64> {
    validate_num_sectors(num_sectors)?;
    validate_graph_layout(graph, layout, "degree_relative_neighborhood_preservation")?;
    let n = layout.len();
    if n == 0 {
        return Ok(0.0);
    }
    if n == 1 {
        return Ok(1.0);
    }
    let adj = build_undirected_adjacency(graph);
    let deg: Vec<usize> = adj.iter().map(Vec::len).collect();
    let edges = dispatch_degree_proximity_edges(
        layout,
        &deg,
        ProximityMode::RelativeNeighborhood,
        num_sectors,
    )?;
    Ok(mean_jaccard_adj_vs_edges(&adj, &edges))
}

/// Computes [`degree_relative_neighborhood_preservation`] reusing a prebuilt
/// [`NearestNeighborIndex`].
pub fn degree_relative_neighborhood_preservation_with_index<
    W,
    L: EuclideanLayout + ?Sized,
    I: NearestNeighborIndex + ?Sized,
>(
    graph: &Graph<W>,
    layout: &L,
    index: &I,
) -> CoreResult<f64> {
    degree_relative_neighborhood_preservation_with_index_and_sectors(graph, layout, index, 16)
}

/// Computes [`degree_relative_neighborhood_preservation`] reusing a prebuilt
/// [`NearestNeighborIndex`] and an explicit angular sector count `num_sectors >= 1`.
pub fn degree_relative_neighborhood_preservation_with_index_and_sectors<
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
        "degree_relative_neighborhood_preservation_with_index",
    )?;
    validate_index_layout(
        index,
        layout,
        "degree_relative_neighborhood_preservation_with_index",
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
    let edges = degree_proximity_edges_euclidean_checked(
        layout,
        &deg,
        index,
        ProximityMode::RelativeNeighborhood,
        num_sectors,
    )?;
    Ok(mean_jaccard_adj_vs_edges(&adj, &edges))
}

/// Extracts Hong et al. (2022) degree-aware Gabriel Graph (`dGG`) edges `(u, v)` (`u < v`)
/// across any [`MetricSpace`], using `k_{uv} = min(deg_G(u), deg_G(v))` on deduplicated simple
/// undirected degrees.
pub fn degree_gabriel_graph_edges<W, L: MetricSpace + 'static>(
    graph: &Graph<W>,
    layout: &L,
) -> CoreResult<Vec<(u32, u32)>> {
    degree_gabriel_graph_edges_with_sectors(graph, layout, 16)
}

/// Extracts [`degree_gabriel_graph_edges`] using an explicit angular sector count
/// `num_sectors >= 1` for 2D spatial pruning.
pub fn degree_gabriel_graph_edges_with_sectors<W, L: MetricSpace + 'static>(
    graph: &Graph<W>,
    layout: &L,
    num_sectors: usize,
) -> CoreResult<Vec<(u32, u32)>> {
    validate_num_sectors(num_sectors)?;
    validate_graph_layout(graph, layout, "degree_gabriel_graph_edges")?;
    if layout.len() < 2 {
        return Ok(Vec::new());
    }
    let adj = build_undirected_adjacency(graph);
    let deg: Vec<usize> = adj.iter().map(Vec::len).collect();
    dispatch_degree_proximity_edges(layout, &deg, ProximityMode::Gabriel, num_sectors)
}

/// Extracts [`degree_gabriel_graph_edges`] reusing a prebuilt [`NearestNeighborIndex`].
pub fn degree_gabriel_graph_edges_with_index<
    W,
    L: EuclideanLayout + ?Sized,
    I: NearestNeighborIndex + ?Sized,
>(
    graph: &Graph<W>,
    layout: &L,
    index: &I,
) -> CoreResult<Vec<(u32, u32)>> {
    degree_gabriel_graph_edges_with_index_and_sectors(graph, layout, index, 16)
}

/// Extracts [`degree_gabriel_graph_edges`] reusing a prebuilt [`NearestNeighborIndex`] and an
/// explicit angular sector count `num_sectors >= 1`.
pub fn degree_gabriel_graph_edges_with_index_and_sectors<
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
    validate_graph_layout(graph, layout, "degree_gabriel_graph_edges_with_index")?;
    validate_index_layout(index, layout, "degree_gabriel_graph_edges_with_index")?;
    if layout.len() < 2 {
        return Ok(Vec::new());
    }
    let adj = build_undirected_adjacency(graph);
    let deg: Vec<usize> = adj.iter().map(Vec::len).collect();
    degree_proximity_edges_euclidean_checked(
        layout,
        &deg,
        index,
        ProximityMode::Gabriel,
        num_sectors,
    )
}

/// Computes Hong et al. (2022) degree-aware Gabriel Graph preservation (`Q_{dGG}`) in
/// `[0.0, 1.0]` as Mean Jaccard Similarity (`MJS`) between undirected graph 1-hop neighborhoods
/// and `dGG(graph, layout)`.
pub fn degree_gabriel_graph_preservation<W, L: MetricSpace + 'static>(
    graph: &Graph<W>,
    layout: &L,
) -> CoreResult<f64> {
    degree_gabriel_graph_preservation_with_sectors(graph, layout, 16)
}

/// Computes [`degree_gabriel_graph_preservation`] using an explicit angular sector count
/// `num_sectors >= 1` for 2D spatial pruning.
pub fn degree_gabriel_graph_preservation_with_sectors<W, L: MetricSpace + 'static>(
    graph: &Graph<W>,
    layout: &L,
    num_sectors: usize,
) -> CoreResult<f64> {
    validate_num_sectors(num_sectors)?;
    validate_graph_layout(graph, layout, "degree_gabriel_graph_preservation")?;
    let n = layout.len();
    if n == 0 {
        return Ok(0.0);
    }
    if n == 1 {
        return Ok(1.0);
    }
    let adj = build_undirected_adjacency(graph);
    let deg: Vec<usize> = adj.iter().map(Vec::len).collect();
    let edges = dispatch_degree_proximity_edges(layout, &deg, ProximityMode::Gabriel, num_sectors)?;
    Ok(mean_jaccard_adj_vs_edges(&adj, &edges))
}

/// Computes [`degree_gabriel_graph_preservation`] reusing a prebuilt [`NearestNeighborIndex`].
pub fn degree_gabriel_graph_preservation_with_index<
    W,
    L: EuclideanLayout + ?Sized,
    I: NearestNeighborIndex + ?Sized,
>(
    graph: &Graph<W>,
    layout: &L,
    index: &I,
) -> CoreResult<f64> {
    degree_gabriel_graph_preservation_with_index_and_sectors(graph, layout, index, 16)
}

/// Computes [`degree_gabriel_graph_preservation`] reusing a prebuilt [`NearestNeighborIndex`]
/// and an explicit angular sector count `num_sectors >= 1`.
pub fn degree_gabriel_graph_preservation_with_index_and_sectors<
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
        "degree_gabriel_graph_preservation_with_index",
    )?;
    validate_index_layout(
        index,
        layout,
        "degree_gabriel_graph_preservation_with_index",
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
    let edges = degree_proximity_edges_euclidean_checked(
        layout,
        &deg,
        index,
        ProximityMode::Gabriel,
        num_sectors,
    )?;
    Ok(mean_jaccard_adj_vs_edges(&adj, &edges))
}

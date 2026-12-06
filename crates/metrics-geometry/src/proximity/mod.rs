//! Spatial proximity metrics (`gabriel_graph_property`, `node_resolution`, Eades et al.
//! 2017 unweighted `S_RNG` / `S_GG`, Hong et al. 2022 degree-aware `dRNG` / `dGG`, and Fang et al.
//! 2025 degree-constrained `dcRNG` / `dcGG`) across arbitrary [`MetricSpace`] layouts, accelerated
//! via [`NearestNeighborIndex`] for Euclidean spaces.

mod degree_constrained;
mod degree_euclidean;
mod degree_metric;
mod degree_sampled;
mod degree_sectors;
mod degree_shape;
mod euclidean_pruning;
pub(crate) mod exact_predicates;
mod metric_fallback;
mod preservation;
mod sector_pruning;
#[cfg(test)]
mod tests;

use egraph_core::{CoreResult, EuclideanLayout, Graph, MetricSpace};
use egraph_spatial_trees::NearestNeighborIndex;

use crate::spatial_index::{try_build_spatial_index, validate_graph_layout, validate_index_layout};

pub use degree_constrained::{
    degree_constrained_gabriel_graph_edges, degree_constrained_gabriel_graph_edges_with_index,
    degree_constrained_gabriel_graph_edges_with_index_and_sectors,
    degree_constrained_gabriel_graph_edges_with_sectors,
    degree_constrained_gabriel_graph_preservation,
    degree_constrained_gabriel_graph_preservation_with_index,
    degree_constrained_gabriel_graph_preservation_with_index_and_sectors,
    degree_constrained_gabriel_graph_preservation_with_sectors,
    degree_constrained_relative_neighborhood_edges,
    degree_constrained_relative_neighborhood_edges_with_index,
    degree_constrained_relative_neighborhood_edges_with_index_and_sectors,
    degree_constrained_relative_neighborhood_edges_with_sectors,
    degree_constrained_relative_neighborhood_preservation,
    degree_constrained_relative_neighborhood_preservation_with_index,
    degree_constrained_relative_neighborhood_preservation_with_index_and_sectors,
    degree_constrained_relative_neighborhood_preservation_with_sectors,
};
pub use degree_sampled::{
    sampled_degree_relative_neighborhood_preservation,
    sampled_degree_relative_neighborhood_preservation_with_index,
    sampled_degree_relative_neighborhood_preservation_with_index_and_sectors,
    sampled_degree_relative_neighborhood_preservation_with_sectors,
};
pub use degree_shape::{
    degree_gabriel_graph_edges, degree_gabriel_graph_edges_with_index,
    degree_gabriel_graph_edges_with_index_and_sectors, degree_gabriel_graph_edges_with_sectors,
    degree_gabriel_graph_preservation, degree_gabriel_graph_preservation_with_index,
    degree_gabriel_graph_preservation_with_index_and_sectors,
    degree_gabriel_graph_preservation_with_sectors, degree_relative_neighborhood_edges,
    degree_relative_neighborhood_edges_with_index,
    degree_relative_neighborhood_edges_with_index_and_sectors,
    degree_relative_neighborhood_edges_with_sectors, degree_relative_neighborhood_preservation,
    degree_relative_neighborhood_preservation_with_index,
    degree_relative_neighborhood_preservation_with_index_and_sectors,
    degree_relative_neighborhood_preservation_with_sectors,
};

use euclidean_pruning::{
    gabriel_graph_property_euclidean_with_index, node_resolution_euclidean_with_index,
    proximity_edges_euclidean_with_index,
};
use metric_fallback::{
    gabriel_graph_edges_metric, gabriel_graph_property_metric, node_resolution_metric,
    relative_neighborhood_edges_metric,
};
use sector_pruning::{ProximityMode, validate_num_sectors};

#[cfg(test)]
use preservation::mean_jaccard_graph_vs_edges;
pub use preservation::{
    gabriel_graph_preservation, gabriel_graph_preservation_with_index,
    gabriel_graph_preservation_with_index_and_sectors, gabriel_graph_preservation_with_sectors,
    relative_neighborhood_preservation, relative_neighborhood_preservation_with_index,
    relative_neighborhood_preservation_with_index_and_sectors,
    relative_neighborhood_preservation_with_sectors,
};

/// Evaluates violations of the Gabriel graph condition across all unique edges yielded by
/// `extract_unique_edges(graph)` on any [`MetricSpace`].
///
/// For Euclidean layouts, accelerates diametral-ball queries via [`NearestNeighborIndex`]. For
/// `ManifoldLayout2d`, uses exact geodesic midpoints and manifold distances. On directed graphs,
/// every stored directed edge `(u, v)` is evaluated independently, and zero-length edges are
/// skipped.
pub fn gabriel_graph_property<W, L: MetricSpace + 'static>(
    graph: &Graph<W>,
    layout: &L,
) -> CoreResult<f64> {
    validate_graph_layout(graph, layout, "gabriel_graph_property")?;
    if layout.len() <= 2 || graph.num_edges() == 0 {
        return Ok(0.0);
    }
    if let Some(index) = try_build_spatial_index(layout)? {
        return gabriel_graph_property_metric_or_euclidean(graph, layout, index.as_ref());
    }
    gabriel_graph_property_metric(graph, layout)
}

fn gabriel_graph_property_metric_or_euclidean<W, L: MetricSpace + 'static>(
    graph: &Graph<W>,
    layout: &L,
    index: &dyn NearestNeighborIndex,
) -> CoreResult<f64> {
    let any: &dyn std::any::Any = layout;
    if let Some(l) = any.downcast_ref::<egraph_core::Layout2d<f64>>() {
        return gabriel_graph_property_euclidean_with_index(graph, l, index);
    }
    if let Some(l) = any.downcast_ref::<egraph_core::Layout2d<f32>>() {
        return gabriel_graph_property_euclidean_with_index(graph, l, index);
    }
    if let Some(l) = any.downcast_ref::<egraph_core::Layout3d<f64>>() {
        return gabriel_graph_property_euclidean_with_index(graph, l, index);
    }
    if let Some(l) = any.downcast_ref::<egraph_core::Layout3d<f32>>() {
        return gabriel_graph_property_euclidean_with_index(graph, l, index);
    }
    if let Some(l) = any.downcast_ref::<egraph_core::LayoutNd<f64>>() {
        return gabriel_graph_property_euclidean_with_index(graph, l, index);
    }
    if let Some(l) = any.downcast_ref::<egraph_core::LayoutNd<f32>>() {
        return gabriel_graph_property_euclidean_with_index(graph, l, index);
    }
    gabriel_graph_property_metric(graph, layout)
}

/// Computes [`gabriel_graph_property`] reusing a prebuilt [`NearestNeighborIndex`].
pub fn gabriel_graph_property_with_index<
    W,
    L: EuclideanLayout + ?Sized,
    I: NearestNeighborIndex + ?Sized,
>(
    graph: &Graph<W>,
    layout: &L,
    index: &I,
) -> CoreResult<f64> {
    validate_graph_layout(graph, layout, "gabriel_graph_property_with_index")?;
    validate_index_layout(index, layout, "gabriel_graph_property_with_index")?;
    if layout.len() <= 2 || graph.num_edges() == 0 {
        return Ok(0.0);
    }
    gabriel_graph_property_euclidean_with_index(graph, layout, index)
}

/// Computes the one-sided hinge node-resolution violation penalty across any [`MetricSpace`]:
/// $\sum_{0 \le i < j < N} \max\left(0, 1 - \frac{d(x_i, x_j)}{r \cdot d_{\max}}\right)^2$,
/// where $r = 1 / \sqrt{N}$ and $d_{\max}$ is the exact diameter of `layout`.
pub fn node_resolution<L: MetricSpace + 'static>(layout: &L) -> CoreResult<f64> {
    layout.validate_finite()?;
    let n = layout.len();
    if n <= 1 {
        return Ok(0.0);
    }
    if let Some(index) = try_build_spatial_index(layout)? {
        let any: &dyn std::any::Any = layout;
        if let Some(l) = any.downcast_ref::<egraph_core::Layout2d<f64>>() {
            return node_resolution_euclidean_with_index(l, index.as_ref());
        }
        if let Some(l) = any.downcast_ref::<egraph_core::Layout2d<f32>>() {
            return node_resolution_euclidean_with_index(l, index.as_ref());
        }
        if let Some(l) = any.downcast_ref::<egraph_core::Layout3d<f64>>() {
            return node_resolution_euclidean_with_index(l, index.as_ref());
        }
        if let Some(l) = any.downcast_ref::<egraph_core::Layout3d<f32>>() {
            return node_resolution_euclidean_with_index(l, index.as_ref());
        }
        if let Some(l) = any.downcast_ref::<egraph_core::LayoutNd<f64>>() {
            return node_resolution_euclidean_with_index(l, index.as_ref());
        }
        if let Some(l) = any.downcast_ref::<egraph_core::LayoutNd<f32>>() {
            return node_resolution_euclidean_with_index(l, index.as_ref());
        }
    }
    Ok(node_resolution_metric(layout))
}

/// Computes [`node_resolution`] reusing a prebuilt [`NearestNeighborIndex`].
pub fn node_resolution_with_index<L: EuclideanLayout + ?Sized, I: NearestNeighborIndex + ?Sized>(
    layout: &L,
    index: &I,
) -> CoreResult<f64> {
    layout.validate_finite()?;
    validate_index_layout(index, layout, "node_resolution_with_index")?;
    if layout.len() <= 1 {
        return Ok(0.0);
    }
    node_resolution_euclidean_with_index(layout, index)
}

fn dispatch_proximity_edges<L: MetricSpace + 'static>(
    layout: &L,
    mode: ProximityMode,
    num_sectors: usize,
) -> CoreResult<Vec<(u32, u32)>> {
    validate_num_sectors(num_sectors)?;
    if let Some(index) = try_build_spatial_index(layout)? {
        let any: &dyn std::any::Any = layout;
        if let Some(l) = any.downcast_ref::<egraph_core::Layout2d<f64>>() {
            return proximity_edges_euclidean_with_index(l, index.as_ref(), mode, num_sectors);
        }
        if let Some(l) = any.downcast_ref::<egraph_core::Layout2d<f32>>() {
            return proximity_edges_euclidean_with_index(l, index.as_ref(), mode, num_sectors);
        }
        if let Some(l) = any.downcast_ref::<egraph_core::Layout3d<f64>>() {
            return proximity_edges_euclidean_with_index(l, index.as_ref(), mode, num_sectors);
        }
        if let Some(l) = any.downcast_ref::<egraph_core::Layout3d<f32>>() {
            return proximity_edges_euclidean_with_index(l, index.as_ref(), mode, num_sectors);
        }
        if let Some(l) = any.downcast_ref::<egraph_core::LayoutNd<f64>>() {
            return proximity_edges_euclidean_with_index(l, index.as_ref(), mode, num_sectors);
        }
        if let Some(l) = any.downcast_ref::<egraph_core::LayoutNd<f32>>() {
            return proximity_edges_euclidean_with_index(l, index.as_ref(), mode, num_sectors);
        }
    }
    match mode {
        ProximityMode::RelativeNeighborhood => Ok(relative_neighborhood_edges_metric(layout)),
        ProximityMode::Gabriel => gabriel_graph_edges_metric(layout),
    }
}

/// Extracts exact undirected Relative Neighborhood Graph (`RNG`) edges `(u, v)` (`u < v`)
/// across any [`MetricSpace`].
pub fn relative_neighborhood_edges<L: MetricSpace + 'static>(
    layout: &L,
) -> CoreResult<Vec<(u32, u32)>> {
    relative_neighborhood_edges_with_sectors(layout, 16)
}

/// Extracts [`relative_neighborhood_edges`] using an explicit angular sector count
/// `num_sectors >= 1` for 2D spatial pruning.
pub fn relative_neighborhood_edges_with_sectors<L: MetricSpace + 'static>(
    layout: &L,
    num_sectors: usize,
) -> CoreResult<Vec<(u32, u32)>> {
    validate_num_sectors(num_sectors)?;
    layout.validate_finite()?;
    dispatch_proximity_edges(layout, ProximityMode::RelativeNeighborhood, num_sectors)
}

/// Extracts [`relative_neighborhood_edges`] reusing a prebuilt [`NearestNeighborIndex`].
pub fn relative_neighborhood_edges_with_index<
    L: EuclideanLayout + ?Sized,
    I: NearestNeighborIndex + ?Sized,
>(
    layout: &L,
    index: &I,
) -> CoreResult<Vec<(u32, u32)>> {
    relative_neighborhood_edges_with_index_and_sectors(layout, index, 16)
}

/// Extracts [`relative_neighborhood_edges`] reusing a prebuilt [`NearestNeighborIndex`]
/// and an explicit angular sector count `num_sectors >= 1`.
pub fn relative_neighborhood_edges_with_index_and_sectors<
    L: EuclideanLayout + ?Sized,
    I: NearestNeighborIndex + ?Sized,
>(
    layout: &L,
    index: &I,
    num_sectors: usize,
) -> CoreResult<Vec<(u32, u32)>> {
    validate_num_sectors(num_sectors)?;
    layout.validate_finite()?;
    validate_index_layout(index, layout, "relative_neighborhood_edges_with_index")?;
    proximity_edges_euclidean_with_index(
        layout,
        index,
        ProximityMode::RelativeNeighborhood,
        num_sectors,
    )
}

/// Extracts exact undirected Gabriel Graph (`GG`) edges `(u, v)` (`u < v`)
/// across any [`MetricSpace`].
pub fn gabriel_graph_edges<L: MetricSpace + 'static>(layout: &L) -> CoreResult<Vec<(u32, u32)>> {
    gabriel_graph_edges_with_sectors(layout, 16)
}

/// Extracts [`gabriel_graph_edges`] using an explicit angular sector count
/// `num_sectors >= 1` for 2D spatial pruning.
pub fn gabriel_graph_edges_with_sectors<L: MetricSpace + 'static>(
    layout: &L,
    num_sectors: usize,
) -> CoreResult<Vec<(u32, u32)>> {
    validate_num_sectors(num_sectors)?;
    layout.validate_finite()?;
    dispatch_proximity_edges(layout, ProximityMode::Gabriel, num_sectors)
}

/// Extracts [`gabriel_graph_edges`] reusing a prebuilt [`NearestNeighborIndex`].
pub fn gabriel_graph_edges_with_index<
    L: EuclideanLayout + ?Sized,
    I: NearestNeighborIndex + ?Sized,
>(
    layout: &L,
    index: &I,
) -> CoreResult<Vec<(u32, u32)>> {
    gabriel_graph_edges_with_index_and_sectors(layout, index, 16)
}

/// Extracts [`gabriel_graph_edges`] reusing a prebuilt [`NearestNeighborIndex`]
/// and an explicit angular sector count `num_sectors >= 1`.
pub fn gabriel_graph_edges_with_index_and_sectors<
    L: EuclideanLayout + ?Sized,
    I: NearestNeighborIndex + ?Sized,
>(
    layout: &L,
    index: &I,
    num_sectors: usize,
) -> CoreResult<Vec<(u32, u32)>> {
    validate_num_sectors(num_sectors)?;
    layout.validate_finite()?;
    validate_index_layout(index, layout, "gabriel_graph_edges_with_index")?;
    proximity_edges_euclidean_with_index(layout, index, ProximityMode::Gabriel, num_sectors)
}

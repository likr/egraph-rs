//! Coordinate-collapse and zero-length edge degeneracy diagnostics for layouts.

mod backends;
mod duplicates;

use std::any::Any;

use egraph_core::{
    CoreResult, EuclideanLayout, Graph, Layout2d, Layout3d, LayoutNd, ManifoldLayout2d, MetricSpace,
};
use egraph_spatial_trees::NearestNeighborIndex;

use crate::spatial_index::{validate_graph_layout, validate_index_layout};

use backends::{
    layout_degeneracy_euclidean_core, layout_degeneracy_manifold_core,
    layout_degeneracy_metric_core,
};

/// Coordinate-collapse and zero-length edge degeneracy diagnostics for a layout.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Default)]
pub struct LayoutDegeneracy {
    /// Total number of vertices $N$.
    pub num_nodes: usize,
    /// Total number of unique non-self-loop edges $M$.
    pub num_edges: usize,
    /// Number of vertices sharing an exact `f32` coordinate with at least one other vertex.
    pub duplicate_nodes_f32: usize,
    /// Fraction `duplicate_nodes_f32 / num_nodes` (`0.0` when `num_nodes == 0`).
    pub duplicate_ratio_f32: f64,
    /// Number of vertices sharing an exact `f64` coordinate with at least one other vertex.
    pub duplicate_nodes_f64: usize,
    /// Fraction `duplicate_nodes_f64 / num_nodes` (`0.0` when `num_nodes == 0`).
    pub duplicate_ratio_f64: f64,
    /// Excess duplicate fraction $1 - n_{\mathrm{uniq}} / N$ using exact `f64` coordinates (`0.0` when `num_nodes == 0`).
    pub excess_duplicate_ratio: f64,
    /// Fraction of vertices with at least one other distinct vertex within distance
    /// $\tau = 10^{-7} \cdot \mathrm{diag}$ (`0.0` when `num_nodes <= 1`, `1.0` when `num_nodes >= 2`
    /// and `diag == 0.0`).
    pub near_collision_ratio: f64,
    /// Number of unique non-self-loop edges whose endpoints have distance `0.0`.
    pub zero_length_edges: usize,
    /// Fraction `zero_length_edges / num_edges` (`0.0` when `num_edges == 0`).
    pub zero_length_edge_ratio: f64,
    /// Axis-aligned bounding-box width `max_x - min_x` (or `0.0` for non-coordinate spaces).
    pub bbox_width: f64,
    /// Axis-aligned bounding-box height `max_y - min_y` (or `0.0` when `dims < 2` or non-coordinate).
    pub bbox_height: f64,
    /// `true` when `num_nodes > 0` and any coordinate axis span `<= 1e-12` (or metric diameter `<= 1e-12`).
    pub is_bbox_degenerate: bool,
}

/// Evaluates duplicate-node (`f32`/`f64`), near-collision, zero-length edge, and bounding-box
/// degeneracies across any [`MetricSpace`].
///
/// Canonicalizes `-0.0` to `+0.0` before bitwise key comparison on coordinate spaces.
pub fn layout_degeneracy<W, L: MetricSpace + 'static>(
    graph: &Graph<W>,
    layout: &L,
) -> CoreResult<LayoutDegeneracy> {
    validate_graph_layout(graph, layout, "layout_degeneracy")?;
    let any: &dyn Any = layout;
    if let Some(l) = any.downcast_ref::<Layout2d<f64>>() {
        return layout_degeneracy_euclidean_core(graph, l, None);
    }
    if let Some(l) = any.downcast_ref::<Layout2d<f32>>() {
        return layout_degeneracy_euclidean_core(graph, l, None);
    }
    if let Some(l) = any.downcast_ref::<Layout3d<f64>>() {
        return layout_degeneracy_euclidean_core(graph, l, None);
    }
    if let Some(l) = any.downcast_ref::<Layout3d<f32>>() {
        return layout_degeneracy_euclidean_core(graph, l, None);
    }
    if let Some(l) = any.downcast_ref::<LayoutNd<f64>>() {
        return layout_degeneracy_euclidean_core(graph, l, None);
    }
    if let Some(l) = any.downcast_ref::<LayoutNd<f32>>() {
        return layout_degeneracy_euclidean_core(graph, l, None);
    }
    if let Some(ml) = any.downcast_ref::<ManifoldLayout2d<f64>>() {
        return Ok(layout_degeneracy_manifold_core(graph, ml));
    }
    if let Some(ml) = any.downcast_ref::<ManifoldLayout2d<f32>>() {
        return Ok(layout_degeneracy_manifold_core(graph, ml));
    }
    Ok(layout_degeneracy_metric_core(graph, layout))
}

/// Computes [`layout_degeneracy`] reusing a prebuilt [`NearestNeighborIndex`].
pub fn layout_degeneracy_with_index<
    W,
    L: EuclideanLayout + ?Sized,
    I: NearestNeighborIndex + ?Sized,
>(
    graph: &Graph<W>,
    layout: &L,
    index: &I,
) -> CoreResult<LayoutDegeneracy> {
    validate_graph_layout(graph, layout, "layout_degeneracy_with_index")?;
    validate_index_layout(index, layout, "layout_degeneracy_with_index")?;
    layout_degeneracy_euclidean_core(graph, layout, Some(&index))
}

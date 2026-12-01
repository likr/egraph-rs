//! WebAssembly bindings for N-D (`LayoutNd`) and Manifold (`ManifoldLayout2d`) geometry,
//! stress, neighborhood, and proximity metrics.

use crate::csr_graph::JsGraph;
use crate::js_convert::core_err_to_js;
use crate::layout_buffers::JsLayoutNd;
use crate::manifold::JsManifoldLayout2d;
use crate::metrics_crossings::JsLayoutDegeneracy;
use crate::metrics_geometry::{
    flatten_edges, parse_pivots_and_seed, parse_proximity_num_sectors, parse_samples_and_seed,
};
use crate::metrics_summaries::JsStressEvaluation;
use egraph::metrics::{
    degree_constrained_gabriel_graph_edges_with_sectors,
    degree_constrained_gabriel_graph_preservation_with_sectors,
    degree_constrained_relative_neighborhood_edges_with_sectors,
    degree_constrained_relative_neighborhood_preservation_with_sectors,
    degree_gabriel_graph_edges_with_sectors, degree_gabriel_graph_preservation_with_sectors,
    degree_relative_neighborhood_edges_with_sectors,
    degree_relative_neighborhood_preservation_with_sectors, gabriel_graph_edges,
    gabriel_graph_preservation_with_sectors, gabriel_graph_property, ideal_edge_lengths,
    ideal_edge_lengths_with_unit, layout_degeneracy, neighborhood_preservation_1hop,
    neighborhood_preservation_2hop, node_resolution, relative_neighborhood_edges,
    relative_neighborhood_preservation_with_sectors, sampled_neighborhood_preservation_1hop,
    sampled_neighborhood_preservation_2hop, sampled_scale_normalized_stress,
    scale_normalized_stress, scale_normalized_stress_detail,
    scale_normalized_stress_from_distances,
};
use wasm_bindgen::prelude::*;

#[wasm_bindgen(js_name = _scaleNormalizedStressNd)]
pub fn js_sns_nd(graph: &JsGraph, layout: &JsLayoutNd) -> Result<f64, JsValue> {
    scale_normalized_stress(graph.inner(), layout.inner()).map_err(core_err_to_js)
}

#[wasm_bindgen(js_name = _scaleNormalizedStressManifold)]
pub fn js_sns_manifold(graph: &JsGraph, layout: &JsManifoldLayout2d) -> Result<f64, JsValue> {
    scale_normalized_stress(graph.inner(), layout.inner()).map_err(core_err_to_js)
}

#[wasm_bindgen(js_name = _scaleNormalizedStressDetailNd)]
pub fn js_sns_detail_nd(
    graph: &JsGraph,
    layout: &JsLayoutNd,
) -> Result<JsStressEvaluation, JsValue> {
    let eval =
        scale_normalized_stress_detail(graph.inner(), layout.inner()).map_err(core_err_to_js)?;
    Ok(JsStressEvaluation::from_inner(eval))
}

#[wasm_bindgen(js_name = _scaleNormalizedStressDetailManifold)]
pub fn js_sns_detail_manifold(
    graph: &JsGraph,
    layout: &JsManifoldLayout2d,
) -> Result<JsStressEvaluation, JsValue> {
    let eval =
        scale_normalized_stress_detail(graph.inner(), layout.inner()).map_err(core_err_to_js)?;
    Ok(JsStressEvaluation::from_inner(eval))
}

#[wasm_bindgen(js_name = _sampledScaleNormalizedStressNd)]
pub fn js_sampled_sns_nd(
    graph: &JsGraph,
    layout: &JsLayoutNd,
    options: &JsValue,
) -> Result<f64, JsValue> {
    let (pivots, seed_u64) = parse_pivots_and_seed(options, "sampledScaleNormalizedStress")?;
    sampled_scale_normalized_stress(graph.inner(), layout.inner(), pivots, seed_u64)
        .map_err(core_err_to_js)
}

#[wasm_bindgen(js_name = _sampledScaleNormalizedStressManifold)]
pub fn js_sampled_sns_manifold(
    graph: &JsGraph,
    layout: &JsManifoldLayout2d,
    options: &JsValue,
) -> Result<f64, JsValue> {
    let (pivots, seed_u64) = parse_pivots_and_seed(options, "sampledScaleNormalizedStress")?;
    sampled_scale_normalized_stress(graph.inner(), layout.inner(), pivots, seed_u64)
        .map_err(core_err_to_js)
}

#[wasm_bindgen(js_name = _scaleNormalizedStressFromDistancesNd)]
pub fn js_sns_from_distances_nd(
    layout: &JsLayoutNd,
    distances: &[f64],
    weights: Option<Vec<f64>>,
) -> Result<f64, JsValue> {
    scale_normalized_stress_from_distances(layout.inner(), distances, weights.as_deref())
        .map_err(core_err_to_js)
}

#[wasm_bindgen(js_name = _scaleNormalizedStressFromDistancesManifold)]
pub fn js_sns_from_distances_manifold(
    layout: &JsManifoldLayout2d,
    distances: &[f64],
    weights: Option<Vec<f64>>,
) -> Result<f64, JsValue> {
    scale_normalized_stress_from_distances(layout.inner(), distances, weights.as_deref())
        .map_err(core_err_to_js)
}

#[wasm_bindgen(js_name = _neighborhoodPreservation1HopNd)]
pub fn js_np1_nd(graph: &JsGraph, layout: &JsLayoutNd) -> Result<f64, JsValue> {
    neighborhood_preservation_1hop(graph.inner(), layout.inner()).map_err(core_err_to_js)
}

#[wasm_bindgen(js_name = _neighborhoodPreservation1HopManifold)]
pub fn js_np1_manifold(graph: &JsGraph, layout: &JsManifoldLayout2d) -> Result<f64, JsValue> {
    neighborhood_preservation_1hop(graph.inner(), layout.inner()).map_err(core_err_to_js)
}

#[wasm_bindgen(js_name = _neighborhoodPreservation2HopNd)]
pub fn js_np2_nd(graph: &JsGraph, layout: &JsLayoutNd) -> Result<f64, JsValue> {
    neighborhood_preservation_2hop(graph.inner(), layout.inner()).map_err(core_err_to_js)
}

#[wasm_bindgen(js_name = _neighborhoodPreservation2HopManifold)]
pub fn js_np2_manifold(graph: &JsGraph, layout: &JsManifoldLayout2d) -> Result<f64, JsValue> {
    neighborhood_preservation_2hop(graph.inner(), layout.inner()).map_err(core_err_to_js)
}

#[wasm_bindgen(js_name = _sampledNp1Nd)]
pub fn js_sampled_np1_nd(
    graph: &JsGraph,
    layout: &JsLayoutNd,
    options: &JsValue,
) -> Result<f64, JsValue> {
    let (samples, seed_u64) = parse_samples_and_seed(options, "sampledNp1")?;
    sampled_neighborhood_preservation_1hop(graph.inner(), layout.inner(), samples, seed_u64)
        .map_err(core_err_to_js)
}

#[wasm_bindgen(js_name = _sampledNp1Manifold)]
pub fn js_sampled_np1_manifold(
    graph: &JsGraph,
    layout: &JsManifoldLayout2d,
    options: &JsValue,
) -> Result<f64, JsValue> {
    let (samples, seed_u64) = parse_samples_and_seed(options, "sampledNp1")?;
    sampled_neighborhood_preservation_1hop(graph.inner(), layout.inner(), samples, seed_u64)
        .map_err(core_err_to_js)
}

#[wasm_bindgen(js_name = _sampledNp2Nd)]
pub fn js_sampled_np2_nd(
    graph: &JsGraph,
    layout: &JsLayoutNd,
    options: &JsValue,
) -> Result<f64, JsValue> {
    let (samples, seed_u64) = parse_samples_and_seed(options, "sampledNp2")?;
    sampled_neighborhood_preservation_2hop(graph.inner(), layout.inner(), samples, seed_u64)
        .map_err(core_err_to_js)
}

#[wasm_bindgen(js_name = _sampledNp2Manifold)]
pub fn js_sampled_np2_manifold(
    graph: &JsGraph,
    layout: &JsManifoldLayout2d,
    options: &JsValue,
) -> Result<f64, JsValue> {
    let (samples, seed_u64) = parse_samples_and_seed(options, "sampledNp2")?;
    sampled_neighborhood_preservation_2hop(graph.inner(), layout.inner(), samples, seed_u64)
        .map_err(core_err_to_js)
}

#[wasm_bindgen(js_name = _gabrielGraphPropertyNd)]
pub fn js_gabriel_property_nd(graph: &JsGraph, layout: &JsLayoutNd) -> Result<f64, JsValue> {
    gabriel_graph_property(graph.inner(), layout.inner()).map_err(core_err_to_js)
}

#[wasm_bindgen(js_name = _gabrielGraphPropertyManifold)]
pub fn js_gabriel_property_manifold(
    graph: &JsGraph,
    layout: &JsManifoldLayout2d,
) -> Result<f64, JsValue> {
    gabriel_graph_property(graph.inner(), layout.inner()).map_err(core_err_to_js)
}

#[wasm_bindgen(js_name = _nodeResolutionNd)]
pub fn js_node_resolution_nd(layout: &JsLayoutNd) -> Result<f64, JsValue> {
    node_resolution(layout.inner()).map_err(core_err_to_js)
}

#[wasm_bindgen(js_name = _nodeResolutionManifold)]
pub fn js_node_resolution_manifold(layout: &JsManifoldLayout2d) -> Result<f64, JsValue> {
    node_resolution(layout.inner()).map_err(core_err_to_js)
}

#[wasm_bindgen(js_name = _relativeNeighborhoodPreservationNd)]
pub fn js_relative_neighborhood_preservation_nd(
    graph: &JsGraph,
    layout: &JsLayoutNd,
    proximity_num_sectors: &JsValue,
) -> Result<f64, JsValue> {
    let sectors =
        parse_proximity_num_sectors(proximity_num_sectors, "relativeNeighborhoodPreservation")?;
    relative_neighborhood_preservation_with_sectors(graph.inner(), layout.inner(), sectors)
        .map_err(core_err_to_js)
}

#[wasm_bindgen(js_name = _relativeNeighborhoodPreservationManifold)]
pub fn js_relative_neighborhood_preservation_manifold(
    graph: &JsGraph,
    layout: &JsManifoldLayout2d,
    proximity_num_sectors: &JsValue,
) -> Result<f64, JsValue> {
    let sectors =
        parse_proximity_num_sectors(proximity_num_sectors, "relativeNeighborhoodPreservation")?;
    relative_neighborhood_preservation_with_sectors(graph.inner(), layout.inner(), sectors)
        .map_err(core_err_to_js)
}

#[wasm_bindgen(js_name = _gabrielGraphPreservationNd)]
pub fn js_gabriel_graph_preservation_nd(
    graph: &JsGraph,
    layout: &JsLayoutNd,
    proximity_num_sectors: &JsValue,
) -> Result<f64, JsValue> {
    let sectors = parse_proximity_num_sectors(proximity_num_sectors, "gabrielGraphPreservation")?;
    gabriel_graph_preservation_with_sectors(graph.inner(), layout.inner(), sectors)
        .map_err(core_err_to_js)
}

#[wasm_bindgen(js_name = _gabrielGraphPreservationManifold)]
pub fn js_gabriel_graph_preservation_manifold(
    graph: &JsGraph,
    layout: &JsManifoldLayout2d,
    proximity_num_sectors: &JsValue,
) -> Result<f64, JsValue> {
    let sectors = parse_proximity_num_sectors(proximity_num_sectors, "gabrielGraphPreservation")?;
    gabriel_graph_preservation_with_sectors(graph.inner(), layout.inner(), sectors)
        .map_err(core_err_to_js)
}

#[wasm_bindgen(js_name = _idealEdgeLengthsNd)]
pub fn js_ideal_edge_lengths_nd(graph: &JsGraph, layout: &JsLayoutNd) -> Result<f64, JsValue> {
    ideal_edge_lengths(graph.inner(), layout.inner()).map_err(core_err_to_js)
}

#[wasm_bindgen(js_name = _idealEdgeLengthsManifold)]
pub fn js_ideal_edge_lengths_manifold(
    graph: &JsGraph,
    layout: &JsManifoldLayout2d,
) -> Result<f64, JsValue> {
    ideal_edge_lengths(graph.inner(), layout.inner()).map_err(core_err_to_js)
}

#[wasm_bindgen(js_name = _idealEdgeLengthsWithUnitNd)]
pub fn js_ideal_edge_lengths_with_unit_nd(
    graph: &JsGraph,
    layout: &JsLayoutNd,
    unit_edge_length: f64,
) -> Result<f64, JsValue> {
    ideal_edge_lengths_with_unit(graph.inner(), layout.inner(), unit_edge_length)
        .map_err(core_err_to_js)
}

#[wasm_bindgen(js_name = _idealEdgeLengthsWithUnitManifold)]
pub fn js_ideal_edge_lengths_with_unit_manifold(
    graph: &JsGraph,
    layout: &JsManifoldLayout2d,
    unit_edge_length: f64,
) -> Result<f64, JsValue> {
    ideal_edge_lengths_with_unit(graph.inner(), layout.inner(), unit_edge_length)
        .map_err(core_err_to_js)
}

#[wasm_bindgen(js_name = _layoutDegeneracyNd)]
pub fn js_layout_degeneracy_nd(
    graph: &JsGraph,
    layout: &JsLayoutNd,
) -> Result<JsLayoutDegeneracy, JsValue> {
    let inner = layout_degeneracy(graph.inner(), layout.inner()).map_err(core_err_to_js)?;
    Ok(JsLayoutDegeneracy::from_inner(inner))
}

#[wasm_bindgen(js_name = _layoutDegeneracyManifold)]
pub fn js_layout_degeneracy_manifold(
    graph: &JsGraph,
    layout: &JsManifoldLayout2d,
) -> Result<JsLayoutDegeneracy, JsValue> {
    let inner = layout_degeneracy(graph.inner(), layout.inner()).map_err(core_err_to_js)?;
    Ok(JsLayoutDegeneracy::from_inner(inner))
}

#[wasm_bindgen(js_name = _gabrielGraphEdgesNd)]
pub fn js_gabriel_graph_edges_nd(layout: &JsLayoutNd) -> Result<Vec<u32>, JsValue> {
    let edges = gabriel_graph_edges(layout.inner()).map_err(core_err_to_js)?;
    let mut flat = Vec::with_capacity(edges.len() * 2);
    for (u, v) in edges {
        flat.push(u);
        flat.push(v);
    }
    Ok(flat)
}

#[wasm_bindgen(js_name = _gabrielGraphEdgesManifold)]
pub fn js_gabriel_graph_edges_manifold(layout: &JsManifoldLayout2d) -> Result<Vec<u32>, JsValue> {
    let edges = gabriel_graph_edges(layout.inner()).map_err(core_err_to_js)?;
    let mut flat = Vec::with_capacity(edges.len() * 2);
    for (u, v) in edges {
        flat.push(u);
        flat.push(v);
    }
    Ok(flat)
}

#[wasm_bindgen(js_name = _relativeNeighborhoodEdgesNd)]
pub fn js_relative_neighborhood_edges_nd(layout: &JsLayoutNd) -> Result<Vec<u32>, JsValue> {
    let edges = relative_neighborhood_edges(layout.inner()).map_err(core_err_to_js)?;
    let mut flat = Vec::with_capacity(edges.len() * 2);
    for (u, v) in edges {
        flat.push(u);
        flat.push(v);
    }
    Ok(flat)
}

#[wasm_bindgen(js_name = _relativeNeighborhoodEdgesManifold)]
pub fn js_relative_neighborhood_edges_manifold(
    layout: &JsManifoldLayout2d,
) -> Result<Vec<u32>, JsValue> {
    let edges = relative_neighborhood_edges(layout.inner()).map_err(core_err_to_js)?;
    let mut flat = Vec::with_capacity(edges.len() * 2);
    for (u, v) in edges {
        flat.push(u);
        flat.push(v);
    }
    Ok(flat)
}

macro_rules! impl_degree_metric_nd_manifold {
    ($fn_nd:ident, $js_nd:literal, $fn_m:ident, $js_m:literal, $ctx:literal, $core:ident, $ret:ty, $map:expr) => {
        #[wasm_bindgen(js_name = $js_nd)]
        pub fn $fn_nd(g: &JsGraph, l: &JsLayoutNd, s: &JsValue) -> Result<$ret, JsValue> {
            let k = parse_proximity_num_sectors(s, $ctx)?;
            $core(g.inner(), l.inner(), k)
                .map($map)
                .map_err(core_err_to_js)
        }
        #[wasm_bindgen(js_name = $js_m)]
        pub fn $fn_m(g: &JsGraph, l: &JsManifoldLayout2d, s: &JsValue) -> Result<$ret, JsValue> {
            let k = parse_proximity_num_sectors(s, $ctx)?;
            $core(g.inner(), l.inner(), k)
                .map($map)
                .map_err(core_err_to_js)
        }
    };
}

impl_degree_metric_nd_manifold!(
    js_degree_gabriel_pres_nd,
    "_degreeGabrielGraphPreservationNd",
    js_degree_gabriel_pres_manifold,
    "_degreeGabrielGraphPreservationManifold",
    "degreeGabrielGraphPreservation",
    degree_gabriel_graph_preservation_with_sectors,
    f64,
    |v| v
);
impl_degree_metric_nd_manifold!(
    js_degree_gabriel_edges_nd,
    "_degreeGabrielGraphEdgesNd",
    js_degree_gabriel_edges_manifold,
    "_degreeGabrielGraphEdgesManifold",
    "degreeGabrielGraphEdges",
    degree_gabriel_graph_edges_with_sectors,
    Vec<u32>,
    flatten_edges
);
impl_degree_metric_nd_manifold!(
    js_degree_rng_pres_nd,
    "_degreeRelativeNeighborhoodPreservationNd",
    js_degree_rng_pres_manifold,
    "_degreeRelativeNeighborhoodPreservationManifold",
    "degreeRelativeNeighborhoodPreservation",
    degree_relative_neighborhood_preservation_with_sectors,
    f64,
    |v| v
);
impl_degree_metric_nd_manifold!(
    js_degree_rng_edges_nd,
    "_degreeRelativeNeighborhoodEdgesNd",
    js_degree_rng_edges_manifold,
    "_degreeRelativeNeighborhoodEdgesManifold",
    "degreeRelativeNeighborhoodEdges",
    degree_relative_neighborhood_edges_with_sectors,
    Vec<u32>,
    flatten_edges
);
impl_degree_metric_nd_manifold!(
    js_dc_gabriel_pres_nd,
    "_degreeConstrainedGabrielGraphPreservationNd",
    js_dc_gabriel_pres_manifold,
    "_degreeConstrainedGabrielGraphPreservationManifold",
    "degreeConstrainedGabrielGraphPreservation",
    degree_constrained_gabriel_graph_preservation_with_sectors,
    f64,
    |v| v
);
impl_degree_metric_nd_manifold!(
    js_dc_gabriel_edges_nd,
    "_degreeConstrainedGabrielGraphEdgesNd",
    js_dc_gabriel_edges_manifold,
    "_degreeConstrainedGabrielGraphEdgesManifold",
    "degreeConstrainedGabrielGraphEdges",
    degree_constrained_gabriel_graph_edges_with_sectors,
    Vec<u32>,
    flatten_edges
);
impl_degree_metric_nd_manifold!(
    js_dc_rng_pres_nd,
    "_degreeConstrainedRelativeNeighborhoodPreservationNd",
    js_dc_rng_pres_manifold,
    "_degreeConstrainedRelativeNeighborhoodPreservationManifold",
    "degreeConstrainedRelativeNeighborhoodPreservation",
    degree_constrained_relative_neighborhood_preservation_with_sectors,
    f64,
    |v| v
);
impl_degree_metric_nd_manifold!(
    js_dc_rng_edges_nd,
    "_degreeConstrainedRelativeNeighborhoodEdgesNd",
    js_dc_rng_edges_manifold,
    "_degreeConstrainedRelativeNeighborhoodEdgesManifold",
    "degreeConstrainedRelativeNeighborhoodEdges",
    degree_constrained_relative_neighborhood_edges_with_sectors,
    Vec<u32>,
    flatten_edges
);

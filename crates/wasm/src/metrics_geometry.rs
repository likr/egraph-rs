//! WebAssembly bindings for 2D stress, geodesic distortion, neighborhood preservation,
//! proximity preservation, and BFS shortest-path metrics.

use crate::csr_graph::JsGraph;
use crate::js_convert::{core_err_to_js, invalid_input_err, parse_non_negative_usize};
use crate::js_options::{
    check_options_arg, is_plain_js_object, opt_seed_prop_with_default, opt_usize_prop,
};
use crate::layout_buffers::JsLayout2d;
use crate::manifold::JsManifoldLayout2d;
use crate::metrics_summaries::JsStressEvaluation;
use egraph::metrics::{
    BfsScratch, MetricConfig, all_pairs_bfs, bfs_single_source,
    degree_constrained_gabriel_graph_edges_with_sectors,
    degree_constrained_gabriel_graph_preservation_with_sectors,
    degree_constrained_relative_neighborhood_edges_with_sectors,
    degree_constrained_relative_neighborhood_preservation_with_sectors,
    degree_gabriel_graph_edges_with_sectors, degree_gabriel_graph_preservation_with_sectors,
    degree_relative_neighborhood_edges_with_sectors,
    degree_relative_neighborhood_preservation_with_sectors,
    gabriel_graph_preservation_with_sectors, gabriel_graph_property, geodesic_distortion,
    neighborhood_preservation_1hop, neighborhood_preservation_1hop_macro,
    neighborhood_preservation_2hop, relative_neighborhood_preservation_with_sectors,
    sampled_degree_relative_neighborhood_preservation_with_sectors,
    sampled_neighborhood_preservation_1hop, sampled_neighborhood_preservation_1hop_macro,
    sampled_neighborhood_preservation_2hop, sampled_scale_normalized_stress,
    scale_normalized_stress, scale_normalized_stress_detail,
    scale_normalized_stress_from_distances,
};
use wasm_bindgen::prelude::*;

pub(crate) fn parse_proximity_num_sectors(val: &JsValue, ctx: &str) -> Result<usize, JsValue> {
    if val.is_undefined() || val.is_null() {
        return Ok(MetricConfig::default().proximity_num_sectors);
    }
    if let Some(num) = val.as_f64() {
        return parse_non_negative_usize(num, "proximityNumSectors");
    }
    if is_plain_js_object(val) {
        return opt_usize_prop(
            val,
            "proximityNumSectors",
            MetricConfig::default().proximity_num_sectors,
        );
    }
    Err(invalid_input_err(format!(
        "{ctx}: proximityNumSectors must be a positive integer, options object, null, or undefined"
    )))
}

pub(crate) fn flatten_edges(edges: Vec<(u32, u32)>) -> Vec<u32> {
    let mut flat = Vec::with_capacity(edges.len() * 2);
    for (u, v) in edges {
        flat.push(u);
        flat.push(v);
    }
    flat
}

pub(crate) fn parse_pivots_and_seed(options: &JsValue, ctx: &str) -> Result<(usize, u64), JsValue> {
    let m_def = MetricConfig::default();
    let mut num_pivots = m_def.sns_num_pivots;
    let mut seed = m_def.sns_seed;
    if check_options_arg(options, ctx)? {
        num_pivots = opt_usize_prop(options, "numPivots", num_pivots)?;
        seed = opt_seed_prop_with_default(options, seed)?;
    }
    Ok((num_pivots, seed))
}

pub(crate) fn parse_samples_and_seed(
    options: &JsValue,
    ctx: &str,
) -> Result<(usize, u64), JsValue> {
    let m_def = MetricConfig::default();
    let mut num_samples = m_def.np_num_samples;
    let mut seed = m_def.np_seed;
    if check_options_arg(options, ctx)? {
        num_samples = opt_usize_prop(options, "numSamples", num_samples)?;
        seed = opt_seed_prop_with_default(options, seed)?;
    }
    Ok((num_samples, seed))
}

/// Computes closed-form Scale-Normalized Stress (`SNS`) in `[0.0, 1.0]` for `graph` and `layout`.
#[wasm_bindgen(js_name = _scaleNormalizedStress2d)]
pub fn js_scale_normalized_stress(graph: &JsGraph, layout: &JsLayout2d) -> Result<f64, JsValue> {
    let soa = layout.inner().to_layout2d();
    scale_normalized_stress(graph.inner(), &soa).map_err(core_err_to_js)
}

/// Computes detailed closed-form Scale-Normalized Stress (`SNS`) diagnostics for `graph` and `layout`.
#[wasm_bindgen(js_name = _scaleNormalizedStressDetail2d)]
pub fn js_scale_normalized_stress_detail(
    graph: &JsGraph,
    layout: &JsLayout2d,
) -> Result<JsStressEvaluation, JsValue> {
    let soa = layout.inner().to_layout2d();
    let eval = scale_normalized_stress_detail(graph.inner(), &soa).map_err(core_err_to_js)?;
    Ok(JsStressEvaluation::from_inner(eval))
}

/// Computes $O(kN)$ pivot-sampled Scale-Normalized Stress (`SNS`) (`options?: { numPivots?, seed? }`).
#[wasm_bindgen(js_name = _sampledScaleNormalizedStress2d)]
pub fn js_sampled_scale_normalized_stress(
    graph: &JsGraph,
    layout: &JsLayout2d,
    options: &JsValue,
) -> Result<f64, JsValue> {
    let (pivots, seed_u64) = parse_pivots_and_seed(options, "sampledScaleNormalizedStress")?;
    let soa = layout.inner().to_layout2d();
    sampled_scale_normalized_stress(graph.inner(), &soa, pivots, seed_u64).map_err(core_err_to_js)
}

/// Computes closed-form Scale-Normalized Stress (`SNS`) from a flat row-major `N * N` `distances`
/// matrix and optional `weights` matrix (`w_ij = 1 / d_ij^2` when omitted).
#[wasm_bindgen(js_name = _scaleNormalizedStressFromDistances2d)]
pub fn js_scale_normalized_stress_from_distances(
    layout: &JsLayout2d,
    distances: &[f64],
    weights: Option<Vec<f64>>,
) -> Result<f64, JsValue> {
    let soa = layout.inner().to_layout2d();
    scale_normalized_stress_from_distances(&soa, distances, weights.as_deref())
        .map_err(core_err_to_js)
}

/// Computes Miller et al. (2024) Eq. (2) Geodesic Distortion without post-hoc rescaling
/// on a `ManifoldLayout2d`.
#[wasm_bindgen(js_name = geodesicDistortion)]
pub fn js_geodesic_distortion(
    graph: &JsGraph,
    layout: &JsManifoldLayout2d,
) -> Result<f64, JsValue> {
    geodesic_distortion(graph.inner(), layout.inner()).map_err(core_err_to_js)
}

/// Computes `StaticKdTree`-accelerated 1-hop neighborhood preservation (`NP1`) in `[0.0, 1.0]`.
#[wasm_bindgen(js_name = _neighborhoodPreservation1Hop2d)]
pub fn js_neighborhood_preservation_1hop(
    graph: &JsGraph,
    layout: &JsLayout2d,
) -> Result<f64, JsValue> {
    let soa = layout.inner().to_layout2d();
    neighborhood_preservation_1hop(graph.inner(), &soa).map_err(core_err_to_js)
}

/// Computes macro-averaged 1-hop neighborhood preservation (`NP1_macro`) in `[0.0, 1.0]`.
#[wasm_bindgen(js_name = neighborhoodPreservation1HopMacro)]
pub fn js_neighborhood_preservation_1hop_macro(
    graph: &JsGraph,
    layout: &JsLayout2d,
) -> Result<f64, JsValue> {
    let soa = layout.inner().to_layout2d();
    neighborhood_preservation_1hop_macro(graph.inner(), &soa).map_err(core_err_to_js)
}

/// Computes `StaticKdTree`-accelerated 2-hop neighborhood preservation (`NP2`) in `[0.0, 1.0]`.
#[wasm_bindgen(js_name = _neighborhoodPreservation2Hop2d)]
pub fn js_neighborhood_preservation_2hop(
    graph: &JsGraph,
    layout: &JsLayout2d,
) -> Result<f64, JsValue> {
    let soa = layout.inner().to_layout2d();
    neighborhood_preservation_2hop(graph.inner(), &soa).map_err(core_err_to_js)
}

/// Estimates 1-hop neighborhood preservation (`NP1`) via vertex sampling (`options?: { numSamples?, seed? }`).
#[wasm_bindgen(js_name = _sampledNp12d)]
pub fn js_sampled_np1(
    graph: &JsGraph,
    layout: &JsLayout2d,
    options: &JsValue,
) -> Result<f64, JsValue> {
    let (samples, seed_u64) = parse_samples_and_seed(options, "sampledNp1")?;
    let soa = layout.inner().to_layout2d();
    sampled_neighborhood_preservation_1hop(graph.inner(), &soa, samples, seed_u64)
        .map_err(core_err_to_js)
}

/// Estimates macro-averaged 1-hop neighborhood preservation (`NP1_macro`) via vertex sampling.
#[wasm_bindgen(js_name = sampledNp1Macro)]
pub fn js_sampled_np1_macro(
    graph: &JsGraph,
    layout: &JsLayout2d,
    options: &JsValue,
) -> Result<f64, JsValue> {
    let (samples, seed_u64) = parse_samples_and_seed(options, "sampledNp1Macro")?;
    let soa = layout.inner().to_layout2d();
    sampled_neighborhood_preservation_1hop_macro(graph.inner(), &soa, samples, seed_u64)
        .map_err(core_err_to_js)
}

/// Estimates Hong et al. (2022) degree-aware Relative Neighborhood Graph preservation (`Q_{dRNG}`) via vertex sampling.
#[wasm_bindgen(js_name = sampledDegreeRelativeNeighborhoodPreservation)]
pub fn js_sampled_degree_relative_neighborhood_preservation(
    graph: &JsGraph,
    layout: &JsLayout2d,
    options: &JsValue,
) -> Result<f64, JsValue> {
    let (samples, seed_u64) =
        parse_samples_and_seed(options, "sampledDegreeRelativeNeighborhoodPreservation")?;
    let sectors =
        parse_proximity_num_sectors(options, "sampledDegreeRelativeNeighborhoodPreservation")?;
    let soa = layout.inner().to_layout2d();
    sampled_degree_relative_neighborhood_preservation_with_sectors(
        graph.inner(),
        &soa,
        samples,
        seed_u64,
        sectors,
    )
    .map_err(core_err_to_js)
}

/// Estimates 2-hop neighborhood preservation (`NP2`) via vertex sampling (`options?: { numSamples?, seed? }`).
#[wasm_bindgen(js_name = _sampledNp22d)]
pub fn js_sampled_np2(
    graph: &JsGraph,
    layout: &JsLayout2d,
    options: &JsValue,
) -> Result<f64, JsValue> {
    let (samples, seed_u64) = parse_samples_and_seed(options, "sampledNp2")?;
    let soa = layout.inner().to_layout2d();
    sampled_neighborhood_preservation_2hop(graph.inner(), &soa, samples, seed_u64)
        .map_err(core_err_to_js)
}

/// Computes Gabriel graph condition violations across `graph` edges under `layout`.
#[wasm_bindgen(js_name = _gabrielGraphProperty2d)]
pub fn js_gabriel_graph_property(graph: &JsGraph, layout: &JsLayout2d) -> Result<f64, JsValue> {
    let soa = layout.inner().to_layout2d();
    gabriel_graph_property(graph.inner(), &soa).map_err(core_err_to_js)
}

/// Computes Eades et al. (2017) unweighted shape-based Relative Neighborhood Graph preservation (`S_RNG`).
#[wasm_bindgen(js_name = _relativeNeighborhoodPreservation2d)]
pub fn js_relative_neighborhood_preservation(
    graph: &JsGraph,
    layout: &JsLayout2d,
    proximity_num_sectors: &JsValue,
) -> Result<f64, JsValue> {
    let sectors =
        parse_proximity_num_sectors(proximity_num_sectors, "relativeNeighborhoodPreservation")?;
    let soa = layout.inner().to_layout2d();
    relative_neighborhood_preservation_with_sectors(graph.inner(), &soa, sectors)
        .map_err(core_err_to_js)
}

/// Computes Eades et al. (2017) unweighted shape-based Gabriel Graph preservation (`S_GG`).
#[wasm_bindgen(js_name = _gabrielGraphPreservation2d)]
pub fn js_gabriel_graph_preservation(
    graph: &JsGraph,
    layout: &JsLayout2d,
    proximity_num_sectors: &JsValue,
) -> Result<f64, JsValue> {
    let sectors = parse_proximity_num_sectors(proximity_num_sectors, "gabrielGraphPreservation")?;
    let soa = layout.inner().to_layout2d();
    gabriel_graph_preservation_with_sectors(graph.inner(), &soa, sectors).map_err(core_err_to_js)
}

/// Computes an all-pairs shortest-path flat row-major `N * N` distance matrix via BFS.
#[wasm_bindgen(js_name = allPairsBfs)]
pub fn js_all_pairs_bfs(
    graph: &JsGraph,
    unit_edge_length: Option<f64>,
) -> Result<Vec<f64>, JsValue> {
    all_pairs_bfs(
        graph.inner(),
        unit_edge_length.unwrap_or(MetricConfig::default().ideal_edge_length),
    )
    .map_err(core_err_to_js)
}

/// Runs single-source unweighted BFS from `source`, scaling each hop by `unitEdgeLength` (default `1.0`).
#[wasm_bindgen(js_name = bfsSingleSource)]
pub fn js_bfs_single_source(
    graph: &JsGraph,
    source: f64,
    unit_edge_length: Option<f64>,
) -> Result<Vec<f64>, JsValue> {
    let src = parse_non_negative_usize(source, "source")?;
    let mut scratch = BfsScratch::new(graph.inner().num_nodes());
    let dists = bfs_single_source(
        graph.inner(),
        src,
        unit_edge_length.unwrap_or(MetricConfig::default().ideal_edge_length),
        &mut scratch,
    )
    .map_err(core_err_to_js)?;
    Ok(dists.to_vec())
}

/// Computes Hong et al. (2022) degree-aware Gabriel Graph preservation (`Q_{dGG}`) on `Layout2d`.
#[wasm_bindgen(js_name = _degreeGabrielGraphPreservation2d)]
pub fn js_degree_gabriel_graph_preservation_2d(
    graph: &JsGraph,
    layout: &JsLayout2d,
    proximity_num_sectors: &JsValue,
) -> Result<f64, JsValue> {
    let sectors =
        parse_proximity_num_sectors(proximity_num_sectors, "degreeGabrielGraphPreservation")?;
    let soa = layout.inner().to_layout2d();
    degree_gabriel_graph_preservation_with_sectors(graph.inner(), &soa, sectors)
        .map_err(core_err_to_js)
}

/// Extracts Hong et al. (2022) degree-aware Gabriel Graph (`dGG`) edges on `Layout2d`.
#[wasm_bindgen(js_name = _degreeGabrielGraphEdges2d)]
pub fn js_degree_gabriel_graph_edges_2d(
    graph: &JsGraph,
    layout: &JsLayout2d,
    proximity_num_sectors: &JsValue,
) -> Result<Vec<u32>, JsValue> {
    let sectors = parse_proximity_num_sectors(proximity_num_sectors, "degreeGabrielGraphEdges")?;
    let soa = layout.inner().to_layout2d();
    degree_gabriel_graph_edges_with_sectors(graph.inner(), &soa, sectors)
        .map(flatten_edges)
        .map_err(core_err_to_js)
}

/// Computes Hong et al. (2022) degree-aware Relative Neighborhood Graph preservation (`Q_{dRNG}`) on `Layout2d`.
#[wasm_bindgen(js_name = _degreeRelativeNeighborhoodPreservation2d)]
pub fn js_degree_relative_neighborhood_preservation_2d(
    graph: &JsGraph,
    layout: &JsLayout2d,
    proximity_num_sectors: &JsValue,
) -> Result<f64, JsValue> {
    let sectors = parse_proximity_num_sectors(
        proximity_num_sectors,
        "degreeRelativeNeighborhoodPreservation",
    )?;
    let soa = layout.inner().to_layout2d();
    degree_relative_neighborhood_preservation_with_sectors(graph.inner(), &soa, sectors)
        .map_err(core_err_to_js)
}

/// Extracts Hong et al. (2022) degree-aware Relative Neighborhood Graph (`dRNG`) edges on `Layout2d`.
#[wasm_bindgen(js_name = _degreeRelativeNeighborhoodEdges2d)]
pub fn js_degree_relative_neighborhood_edges_2d(
    graph: &JsGraph,
    layout: &JsLayout2d,
    proximity_num_sectors: &JsValue,
) -> Result<Vec<u32>, JsValue> {
    let sectors =
        parse_proximity_num_sectors(proximity_num_sectors, "degreeRelativeNeighborhoodEdges")?;
    let soa = layout.inner().to_layout2d();
    degree_relative_neighborhood_edges_with_sectors(graph.inner(), &soa, sectors)
        .map(flatten_edges)
        .map_err(core_err_to_js)
}

/// Computes Fang et al. (2025) degree-constrained Gabriel Graph preservation (`Q_{dcGG}`) on `Layout2d`.
#[wasm_bindgen(js_name = _degreeConstrainedGabrielGraphPreservation2d)]
pub fn js_degree_constrained_gabriel_graph_preservation_2d(
    graph: &JsGraph,
    layout: &JsLayout2d,
    proximity_num_sectors: &JsValue,
) -> Result<f64, JsValue> {
    let sectors = parse_proximity_num_sectors(
        proximity_num_sectors,
        "degreeConstrainedGabrielGraphPreservation",
    )?;
    let soa = layout.inner().to_layout2d();
    degree_constrained_gabriel_graph_preservation_with_sectors(graph.inner(), &soa, sectors)
        .map_err(core_err_to_js)
}

/// Extracts Fang et al. (2025) degree-constrained Gabriel Graph (`dcGG`) edges on `Layout2d`.
#[wasm_bindgen(js_name = _degreeConstrainedGabrielGraphEdges2d)]
pub fn js_degree_constrained_gabriel_graph_edges_2d(
    graph: &JsGraph,
    layout: &JsLayout2d,
    proximity_num_sectors: &JsValue,
) -> Result<Vec<u32>, JsValue> {
    let sectors =
        parse_proximity_num_sectors(proximity_num_sectors, "degreeConstrainedGabrielGraphEdges")?;
    let soa = layout.inner().to_layout2d();
    degree_constrained_gabriel_graph_edges_with_sectors(graph.inner(), &soa, sectors)
        .map(flatten_edges)
        .map_err(core_err_to_js)
}

/// Computes Fang et al. (2025) degree-constrained Relative Neighborhood Graph preservation (`Q_{dcRNG}`) on `Layout2d`.
#[wasm_bindgen(js_name = _degreeConstrainedRelativeNeighborhoodPreservation2d)]
pub fn js_degree_constrained_relative_neighborhood_preservation_2d(
    graph: &JsGraph,
    layout: &JsLayout2d,
    proximity_num_sectors: &JsValue,
) -> Result<f64, JsValue> {
    let sectors = parse_proximity_num_sectors(
        proximity_num_sectors,
        "degreeConstrainedRelativeNeighborhoodPreservation",
    )?;
    let soa = layout.inner().to_layout2d();
    degree_constrained_relative_neighborhood_preservation_with_sectors(graph.inner(), &soa, sectors)
        .map_err(core_err_to_js)
}

/// Extracts Fang et al. (2025) degree-constrained Relative Neighborhood Graph (`dcRNG`) edges on `Layout2d`.
#[wasm_bindgen(js_name = _degreeConstrainedRelativeNeighborhoodEdges2d)]
pub fn js_degree_constrained_relative_neighborhood_edges_2d(
    graph: &JsGraph,
    layout: &JsLayout2d,
    proximity_num_sectors: &JsValue,
) -> Result<Vec<u32>, JsValue> {
    let sectors = parse_proximity_num_sectors(
        proximity_num_sectors,
        "degreeConstrainedRelativeNeighborhoodEdges",
    )?;
    let soa = layout.inner().to_layout2d();
    degree_constrained_relative_neighborhood_edges_with_sectors(graph.inner(), &soa, sectors)
        .map(flatten_edges)
        .map_err(core_err_to_js)
}

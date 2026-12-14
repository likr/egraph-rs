//! WebAssembly bindings for row-normalized 1+2-hop joint probabilities, GuMap priority CSR
//! construction, and relative distance floor helpers.

use crate::csr_graph::JsGraph;
use crate::enums::{
    TwoHopSamplingMode as JsTwoHopSamplingMode, TwoHopWeightingMode as JsTwoHopWeightingMode,
};
use crate::js_convert::{
    core_err_to_js, invalid_input_err, parse_f64_sequence, parse_non_negative_usize,
    parse_seed_u64, parse_u32_sequence,
};
use crate::js_options::{
    check_options_arg, get_prop, is_plain_js_object, opt_enum_prop, opt_f64_prop,
    opt_maybe_usize_prop, opt_seed_prop,
};
use crate::neighborhood_types::{JsKnnGraph, JsSparseProbabilities};
use crate::tsnet_options::opt_override_usize_prop;
use egraph::layout::GuMapConfig;
use egraph::neighborhood::{
    RowNormalized12HopConfig, TwoHopSamplingMode, TwoHopWeightingMode,
    apply_relative_distance_floor, build_gumap_12hop_priority_csr,
    build_row_normalized_12hop_probabilities,
    graph_12hop_row_normalized_probabilities_with_degree_decay,
    graph_12hop_row_normalized_probabilities_with_options, graph_row_normalized_probabilities,
    symmetrize_row_normalized,
};
use wasm_bindgen::prelude::*;

fn req_u32_prop(obj: &JsValue, key: &str, ctx: &str) -> Result<Vec<u32>, JsValue> {
    let val = get_prop(obj, key)?;
    if val.is_undefined() || val.is_null() {
        return Err(invalid_input_err(format!(
            "{ctx}: options.{key} is required"
        )));
    }
    parse_u32_sequence(&val, &format!("options.{key}"))
}

fn req_f64_prop(obj: &JsValue, key: &str, ctx: &str) -> Result<Vec<f64>, JsValue> {
    let val = get_prop(obj, key)?;
    if val.is_undefined() || val.is_null() {
        return Err(invalid_input_err(format!(
            "{ctx}: options.{key} is required"
        )));
    }
    parse_f64_sequence(&val, &format!("options.{key}"))
}

/// Computes row-normalized symmetrized graph probabilities from a `Graph`.
#[wasm_bindgen(js_name = graphRowNormalizedProbabilities)]
pub fn js_graph_row_normalized_probabilities(
    graph: &JsGraph,
) -> Result<JsSparseProbabilities, JsValue> {
    let inner = graph_row_normalized_probabilities(graph.inner()).map_err(core_err_to_js)?;
    Ok(JsSparseProbabilities::from_inner(inner))
}

/// Computes row-normalized symmetrized 1+2-hop probabilities with optional capping,
/// `twoHopWeighting`, and `(d_i d_j)^(-degreeBeta)` decay.
#[wasm_bindgen(js_name = graph12hopRowNormalizedProbabilities)]
pub fn js_graph_12hop_row_normalized_probabilities(
    graph: &JsGraph,
    options: &JsValue,
) -> Result<JsSparseProbabilities, JsValue> {
    let ctx = "graph12hopRowNormalizedProbabilities";
    let mut w2_val = 0.5;
    let mut cap_opt = Some(256_usize);
    let mut beta_val = 0.0;
    let mut twohop_weighting = TwoHopWeightingMode::Uniform;
    let mut seed_u64 = parse_seed_u64(&JsValue::UNDEFINED)?;
    if check_options_arg(options, ctx)? {
        w2_val = opt_f64_prop(options, "w2", w2_val)?;
        cap_opt = opt_override_usize_prop(options, "max2hopPerNode", cap_opt)?;
        beta_val = opt_f64_prop(options, "degreeBeta", beta_val)?;
        if let Some(tw) = opt_enum_prop::<JsTwoHopWeightingMode>(options, "twoHopWeighting", ctx)? {
            twohop_weighting = tw.into();
        }
        seed_u64 = opt_seed_prop(options)?;
    }
    let inner = if twohop_weighting == TwoHopWeightingMode::Uniform {
        graph_12hop_row_normalized_probabilities_with_degree_decay(
            graph.inner(),
            w2_val,
            cap_opt,
            beta_val,
            seed_u64,
        )
    } else {
        let rn_cfg = RowNormalized12HopConfig::new()
            .with_w2(w2_val)
            .with_max_2hop_per_node(cap_opt)
            .with_degree_beta(beta_val)
            .with_twohop_weighting(twohop_weighting)
            .with_seed(seed_u64);
        build_row_normalized_12hop_probabilities(graph.inner(), &rn_cfg)
    }
    .map_err(core_err_to_js)?;
    Ok(JsSparseProbabilities::from_inner(inner))
}

/// Computes row-normalized symmetrized 1+2-hop probabilities with explicit `TwoHopSamplingMode`,
/// `TwoHopWeightingMode`, and `maxBridgeDegree`.
#[wasm_bindgen(js_name = graph12hopRowNormalizedProbabilitiesWithOptions)]
pub fn js_graph_12hop_row_normalized_probabilities_with_options(
    graph: &JsGraph,
    options: &JsValue,
) -> Result<JsSparseProbabilities, JsValue> {
    let ctx = "graph12hopRowNormalizedProbabilitiesWithOptions";
    let mut w2_val = 0.5;
    let mut cap_opt = Some(256_usize);
    let mut beta_val = 0.0;
    let mut mode = TwoHopSamplingMode::TwoStepRandomWalk;
    let mut twohop_weighting = TwoHopWeightingMode::Uniform;
    let mut bridge = None;
    let mut seed_u64 = parse_seed_u64(&JsValue::UNDEFINED)?;
    if check_options_arg(options, ctx)? {
        w2_val = opt_f64_prop(options, "w2", w2_val)?;
        cap_opt = opt_override_usize_prop(options, "max2hopPerNode", cap_opt)?;
        beta_val = opt_f64_prop(options, "degreeBeta", beta_val)?;
        if let Some(m) = opt_enum_prop::<JsTwoHopSamplingMode>(options, "mode", ctx)? {
            mode = m.into();
        }
        if let Some(tw) = opt_enum_prop::<JsTwoHopWeightingMode>(options, "twoHopWeighting", ctx)? {
            twohop_weighting = tw.into();
        }
        bridge = opt_maybe_usize_prop(options, "maxBridgeDegree")?;
        seed_u64 = opt_seed_prop(options)?;
    }
    let inner = if twohop_weighting == TwoHopWeightingMode::Uniform {
        graph_12hop_row_normalized_probabilities_with_options(
            graph.inner(),
            w2_val,
            cap_opt,
            beta_val,
            mode,
            bridge,
            seed_u64,
        )
    } else {
        let rn_cfg = RowNormalized12HopConfig::new()
            .with_w2(w2_val)
            .with_max_2hop_per_node(cap_opt)
            .with_sampling_mode(mode)
            .with_max_bridge_degree(bridge)
            .with_degree_beta(beta_val)
            .with_twohop_weighting(twohop_weighting)
            .with_seed(seed_u64);
        build_row_normalized_12hop_probabilities(graph.inner(), &rn_cfg)
    }
    .map_err(core_err_to_js)?;
    Ok(JsSparseProbabilities::from_inner(inner))
}

/// Computes row-normalized symmetrized joint probabilities from arbitrary CSR directed affinities.
#[wasm_bindgen(js_name = symmetrizeRowNormalized)]
pub fn js_symmetrize_row_normalized(
    num_nodes: f64,
    indptr: &[u32],
    indices: &[u32],
    weights: &[f64],
) -> Result<JsSparseProbabilities, JsValue> {
    let n = parse_non_negative_usize(num_nodes, "numNodes")?;
    let inner = symmetrize_row_normalized(n, indptr, indices, weights).map_err(core_err_to_js)?;
    Ok(JsSparseProbabilities::from_inner(inner))
}

/// Builds a sorted symmetric CSR `KnnGraph` from 1-hop and 2-hop pair distances enforcing
/// strict 1-hop priority ($d_1 < \mathrm{tier2Margin} \cdot d_2$ and $d_1 < d_2$).
///
/// `options` requires `{ u1, v1, d1, u2, v2, d2 }` and optionally `{ tier2Margin? }`.
#[wasm_bindgen(js_name = buildGumap12hopPriorityCsr)]
pub fn js_build_gumap_12hop_priority_csr(
    num_nodes: f64,
    options: &JsValue,
) -> Result<JsKnnGraph, JsValue> {
    let ctx = "buildGumap12hopPriorityCsr";
    let n = parse_non_negative_usize(num_nodes, "numNodes")?;
    if !is_plain_js_object(options) {
        return Err(invalid_input_err(format!(
            "{ctx}: options must be a plain object with u1, v1, d1, u2, v2, d2"
        )));
    }
    let u1 = req_u32_prop(options, "u1", ctx)?;
    let v1 = req_u32_prop(options, "v1", ctx)?;
    let d1 = req_f64_prop(options, "d1", ctx)?;
    let u2 = req_u32_prop(options, "u2", ctx)?;
    let v2 = req_u32_prop(options, "v2", ctx)?;
    let d2 = req_f64_prop(options, "d2", ctx)?;
    let def_margin = GuMapConfig::default().tier2_margin;
    let margin = opt_f64_prop(options, "tier2Margin", def_margin)?;
    let inner = build_gumap_12hop_priority_csr(n, &u1, &v1, &d1, &u2, &v2, &d2, margin)
        .map_err(core_err_to_js)?;
    Ok(JsKnnGraph::from_inner(inner))
}

/// Clamps pair distances `d1`, `d2`, and `d3` in place using `max(epsDist, minRatio * median_pos)`,
/// returning the applied distance floor.
#[wasm_bindgen(js_name = applyRelativeDistanceFloor)]
pub fn js_apply_relative_distance_floor(
    d1: &mut [f64],
    d2: &mut [f64],
    d3: &mut [f64],
    options: &JsValue,
) -> Result<f64, JsValue> {
    let mut eps_dist = 1e-6;
    let mut min_ratio = 0.5;
    if check_options_arg(options, "applyRelativeDistanceFloor")? {
        eps_dist = opt_f64_prop(options, "epsDist", eps_dist)?;
        min_ratio = opt_f64_prop(options, "minRatio", min_ratio)?;
    }
    apply_relative_distance_floor(d1, d2, d3, eps_dist, min_ratio).map_err(core_err_to_js)
}

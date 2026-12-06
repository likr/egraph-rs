//! WebAssembly bindings for 1+2-hop neighborhood extraction, adaptive perplexity, $k$-NN graphs,
//! and sparse probability symmetrization from `egraph-neighborhood`.

use crate::csr_graph::JsGraph;
use crate::enums::TwoHopSamplingMode as JsTwoHopSamplingMode;
use crate::js_convert::{
    core_err_to_js, invalid_input_err, parse_non_negative_usize, parse_optional_usize,
    parse_seed_u64, parse_seed_u64_with_default,
};
use crate::js_options::{
    check_options_arg, is_plain_js_object, opt_bool_prop, opt_enum_prop, opt_f64_prop,
    opt_maybe_usize_prop, opt_seed_prop, opt_usize_prop,
};
use crate::neighborhood_types::{
    JsHybridKnnResult, JsKnnGraph, JsSparse12HopPairs, JsSparseProbabilities, JsTwoHopCsr,
    JsTwoHopKnnResult,
};
use crate::tsnet_options::opt_override_usize_prop;
use egraph::core::Graph;
use egraph::layout::{GuMapConfig, IbUmapConfig};
use egraph::neighborhood::{
    HybridKnnConfig, PerplexityConfig, SymmetrizationMode, TwoHopSamplingMode,
    apply_relative_distance_floor, build_capped_12hop_knn, build_gumap_12hop_priority_csr,
    build_hybrid_adaptive_knn, build_pure_2hop_knn, build_rerank_knn,
    compute_2hop_neighborhood_sizes, compute_fuzzy_simplicial_set_with_config,
    compute_horvitz_thompson_gamma, compute_knn_probabilities, extract_1hop_2hop_csr,
    extract_sparse_1hop_2hop_pairs, extract_sparse_1hop_2hop_pairs_with_mode,
    find_ab_params_with_config, graph_12hop_row_normalized_probabilities_with_degree_decay,
    graph_12hop_row_normalized_probabilities_with_options, graph_row_normalized_probabilities,
    partial_bfs_knn, symmetrize_row_normalized,
};
use wasm_bindgen::prelude::*;

fn unweighted_f64_csr_to_f32(graph: &Graph<f64>) -> Result<Graph<f32>, JsValue> {
    Graph::<f32>::from_csr(
        graph.indptr(),
        graph.indices(),
        None,
        graph.is_directed(),
        false,
    )
    .map_err(core_err_to_js)
}

/// Extracts canonical unweighted 1-hop and disjoint pure 2-hop CSR graphs.
#[wasm_bindgen(js_name = extract1hop2hopCsr)]
pub fn js_extract_1hop_2hop_csr(graph: &JsGraph) -> Result<JsTwoHopCsr, JsValue> {
    let (adj1, adj2) = extract_1hop_2hop_csr(graph.inner()).map_err(core_err_to_js)?;
    let hop1 = unweighted_f64_csr_to_f32(&adj1)?;
    let hop2 = unweighted_f64_csr_to_f32(&adj2)?;
    Ok(JsTwoHopCsr::from_parts(hop1, hop2))
}

/// Extracts canonical undirected 1-hop and capped 2-hop vertex pair arrays `Sparse12HopPairs`
/// using `TwoHopSamplingMode::TwoStepRandomWalk` (`maxBridgeDegree = None`).
#[wasm_bindgen(js_name = extractSparse1hop2hopPairs)]
pub fn js_extract_sparse_1hop_2hop_pairs(
    graph: &JsGraph,
    max_2hop_per_node: Option<f64>,
    seed: &JsValue,
) -> Result<JsSparse12HopPairs, JsValue> {
    let ib_def = IbUmapConfig::default();
    let cap = parse_optional_usize(
        max_2hop_per_node,
        ib_def.max_2hop_per_node,
        "max2hopPerNode",
    )?;
    let seed_u64 = parse_seed_u64_with_default(seed, ib_def.seed)?;
    let inner =
        extract_sparse_1hop_2hop_pairs(graph.inner(), cap, seed_u64).map_err(core_err_to_js)?;
    Ok(JsSparse12HopPairs::from_inner(inner))
}

/// Extracts canonical 1-hop and 2-hop pairs using an explicit `TwoHopSamplingMode`
/// (default `TwoStepRandomWalk`) and optional `maxBridgeDegree`.
#[wasm_bindgen(js_name = extractSparse1hop2hopPairsWithMode)]
pub fn js_extract_sparse_1hop_2hop_pairs_with_mode(
    graph: &JsGraph,
    options: &JsValue,
) -> Result<JsSparse12HopPairs, JsValue> {
    let ib_def = IbUmapConfig::default();
    let mut cap = ib_def.max_2hop_per_node;
    let mut mode = TwoHopSamplingMode::default();
    let mut bridge = None;
    let mut seed_u64 = ib_def.seed;
    if check_options_arg(options, "extractSparse1hop2hopPairsWithMode")? {
        cap = opt_usize_prop(options, "max2hopPerNode", cap)?;
        if let Some(m) = opt_enum_prop::<JsTwoHopSamplingMode>(
            options,
            "mode",
            "extractSparse1hop2hopPairsWithMode",
        )? {
            mode = m.into();
        }
        bridge = opt_maybe_usize_prop(options, "maxBridgeDegree")?;
        seed_u64 = opt_seed_prop(options)?;
    }
    let inner =
        extract_sparse_1hop_2hop_pairs_with_mode(graph.inner(), cap, mode, bridge, seed_u64)
            .map_err(core_err_to_js)?;
    Ok(JsSparse12HopPairs::from_inner(inner))
}

/// Builds a pure 1+2-hop CSR `KnnGraph` with `{1.0, 2.0}` distances and degree statistics.
#[wasm_bindgen(js_name = buildPure2hopKnn)]
pub fn js_build_pure_2hop_knn(graph: &JsGraph) -> Result<JsTwoHopKnnResult, JsValue> {
    let (knn, k2_deg, stats) = build_pure_2hop_knn(graph.inner()).map_err(core_err_to_js)?;
    Ok(JsTwoHopKnnResult::from_parts(knn, k2_deg, stats))
}

/// Builds a capped 1+2-hop CSR `KnnGraph` with `{1.0, 2.0}` distances and degree statistics
/// using `TwoHopSamplingMode::TwoStepRandomWalk` (`maxBridgeDegree = None`).
#[wasm_bindgen(js_name = buildCapped12hopKnn)]
pub fn js_build_capped_12hop_knn(
    graph: &JsGraph,
    max_2hop_per_node: Option<f64>,
    seed: &JsValue,
) -> Result<JsTwoHopKnnResult, JsValue> {
    let ib_def = IbUmapConfig::default();
    let cap = parse_optional_usize(
        max_2hop_per_node,
        ib_def.max_2hop_per_node,
        "max2hopPerNode",
    )?;
    let seed_u64 = parse_seed_u64_with_default(seed, ib_def.seed)?;
    let (knn, k2_deg, stats) =
        build_capped_12hop_knn(graph.inner(), cap, seed_u64).map_err(core_err_to_js)?;
    Ok(JsTwoHopKnnResult::from_parts(knn, k2_deg, stats))
}

/// Computes exact distinct 1-hop + 2-hop neighborhood sizes $|B_2(u) \setminus \{u\}|$.
#[wasm_bindgen(js_name = compute2hopNeighborhoodSizes)]
pub fn js_compute_2hop_neighborhood_sizes(graph: &JsGraph) -> Vec<u32> {
    compute_2hop_neighborhood_sizes(graph.inner())
}

/// Computes per-node 2-hop adaptive perplexities.
#[wasm_bindgen(js_name = computeNodewise2hopPerplexities)]
pub fn js_compute_nodewise_2hop_perplexities(
    graph: &JsGraph,
    options: &JsValue,
) -> Result<Vec<f64>, JsValue> {
    let mut p_cfg = PerplexityConfig::default();
    if check_options_arg(options, "computeNodewise2hopPerplexities")? {
        p_cfg.nodewise_c = opt_f64_prop(options, "c", p_cfg.nodewise_c)?;
        p_cfg.nodewise_min_perplexity =
            opt_f64_prop(options, "minPerplexity", p_cfg.nodewise_min_perplexity)?;
        p_cfg.max_perplexity = opt_f64_prop(options, "maxPerplexity", p_cfg.max_perplexity)?;
    }
    p_cfg.validate().map_err(core_err_to_js)?;
    p_cfg
        .compute_nodewise_2hop_perplexities(graph.inner())
        .map_err(core_err_to_js)
}

/// Computes scalar median 2-hop adaptive perplexity.
#[wasm_bindgen(js_name = computeMedian2hopPerplexity)]
pub fn js_compute_median_2hop_perplexity(
    graph: &JsGraph,
    options: &JsValue,
) -> Result<f64, JsValue> {
    let mut p_cfg = PerplexityConfig::default();
    if check_options_arg(options, "computeMedian2hopPerplexity")? {
        p_cfg.median_c = opt_f64_prop(options, "c", p_cfg.median_c)?;
        p_cfg.median_min_perplexity =
            opt_f64_prop(options, "minPerplexity", p_cfg.median_min_perplexity)?;
        p_cfg.max_perplexity = opt_f64_prop(options, "maxPerplexity", p_cfg.max_perplexity)?;
    }
    p_cfg.validate().map_err(core_err_to_js)?;
    p_cfg
        .compute_median_2hop_perplexity(graph.inner())
        .map_err(core_err_to_js)
}

/// Builds a hybrid 1+2-hop + two-step coarse `StaticKdTree` + full-$D$ reranked `KnnGraph`.
#[wasm_bindgen(js_name = buildHybridAdaptiveKnn)]
pub fn js_build_hybrid_adaptive_knn(
    graph: &JsGraph,
    coords: &[f64],
    dim: f64,
    perplexities: &[f64],
    options: &JsValue,
) -> Result<JsHybridKnnResult, JsValue> {
    let dim_val = parse_non_negative_usize(dim, "dim")?;
    let mut cfg = HybridKnnConfig::default();
    if check_options_arg(options, "buildHybridAdaptiveKnn")? {
        cfg.k_factor = opt_f64_prop(options, "kFactor", cfg.k_factor)?;
        cfg.margin_gap = opt_f64_prop(options, "marginGap", cfg.margin_gap)?;
        let sm_val = crate::js_options::get_prop(options, "searchMode")?;
        if !sm_val.is_undefined() && !sm_val.is_null() {
            cfg.search_mode = crate::pluggable_policies::parse_rerank_search_mode(&sm_val)?;
        }
        cfg.k_override = opt_maybe_usize_prop(options, "k")?;
        cfg.max_row_k = opt_maybe_usize_prop(options, "maxRowK")?;
    }
    cfg.validate().map_err(core_err_to_js)?;
    let (knn, stats) =
        build_hybrid_adaptive_knn(graph.inner(), coords, dim_val, perplexities, &cfg)
            .map_err(core_err_to_js)?;
    Ok(JsHybridKnnResult::from_parts(knn, stats))
}

/// Computes a $k$-NN graph via Partial BFS with deterministic Fisher-Yates tie-breaking.
#[wasm_bindgen(js_name = partialBfsKnn)]
pub fn js_partial_bfs_knn(
    graph: &JsGraph,
    k: Option<f64>,
    seed: &JsValue,
) -> Result<JsKnnGraph, JsValue> {
    let k_val = parse_optional_usize(k, 30, "k")?;
    let seed_u64 = parse_seed_u64(seed)?;
    let inner = partial_bfs_knn(graph.inner(), k_val, seed_u64).map_err(core_err_to_js)?;
    Ok(JsKnnGraph::from_inner(inner))
}

/// Computes sparse symmetric joint probabilities from a `KnnGraph` and per-node perplexities.
#[wasm_bindgen(js_name = computeKnnProbabilities)]
pub fn js_compute_knn_probabilities(
    knn: &JsKnnGraph,
    perplexities: &[f64],
    options: &JsValue,
) -> Result<JsSparseProbabilities, JsValue> {
    let mut cfg = PerplexityConfig::default();
    if check_options_arg(options, "computeKnnProbabilities")? {
        cfg.power = opt_f64_prop(options, "power", cfg.power)?;
        cfg.sigma_iters = opt_usize_prop(options, "sigmaIters", cfg.sigma_iters)?;
        cfg.sigma_tolerance = opt_f64_prop(options, "sigmaTolerance", cfg.sigma_tolerance)?;
        cfg.min_prob_sum = opt_f64_prop(options, "minProbSum", cfg.min_prob_sum)?;
        cfg.perplexity_margin = opt_f64_prop(options, "perplexityMargin", cfg.perplexity_margin)?;
        if opt_bool_prop(options, "rowNormalize", false)? {
            cfg.symmetrization = SymmetrizationMode::RowNormalized;
        }
    }
    cfg.validate().map_err(core_err_to_js)?;
    let inner =
        compute_knn_probabilities(knn.inner(), perplexities, &cfg).map_err(core_err_to_js)?;
    Ok(JsSparseProbabilities::from_inner(inner))
}

/// Computes the UMAP / GuMap fuzzy simplicial set probabilities from a `KnnGraph`.
#[wasm_bindgen(js_name = computeFuzzySimplicialSet)]
pub fn js_compute_fuzzy_simplicial_set(
    knn: &JsKnnGraph,
    sigma_iters_or_options: &JsValue,
    sigma_tolerance: Option<f64>,
    fuzzy_threshold: Option<f64>,
) -> Result<JsSparseProbabilities, JsValue> {
    let ib_def = IbUmapConfig::default();
    let mut cfg = PerplexityConfig::default()
        .with_sigma_iters(ib_def.sigma_iters)
        .with_sigma_tolerance(ib_def.sigma_tolerance);
    if is_plain_js_object(sigma_iters_or_options) {
        if sigma_tolerance.is_some() || fuzzy_threshold.is_some() {
            return Err(invalid_input_err(
                "computeFuzzySimplicialSet: unexpected trailing arguments after options object",
            ));
        }
        cfg.sigma_iters = opt_usize_prop(sigma_iters_or_options, "sigmaIters", cfg.sigma_iters)?;
        cfg.sigma_tolerance = opt_f64_prop(
            sigma_iters_or_options,
            "sigmaTolerance",
            cfg.sigma_tolerance,
        )?;
        cfg.fuzzy_threshold = opt_f64_prop(
            sigma_iters_or_options,
            "fuzzyThreshold",
            cfg.fuzzy_threshold,
        )?;
    } else {
        if !sigma_iters_or_options.is_undefined() && !sigma_iters_or_options.is_null() {
            let v = sigma_iters_or_options.as_f64().ok_or_else(|| {
                invalid_input_err(
                    "sigmaIters must be a non-negative integer, options object, null, or undefined",
                )
            })?;
            cfg.sigma_iters = parse_non_negative_usize(v, "sigmaIters")?;
        }
        if let Some(tol) = sigma_tolerance {
            cfg.sigma_tolerance = tol;
        }
        if let Some(ft) = fuzzy_threshold {
            cfg.fuzzy_threshold = ft;
        }
    }
    cfg.validate().map_err(core_err_to_js)?;
    let inner =
        compute_fuzzy_simplicial_set_with_config(knn.inner(), &cfg).map_err(core_err_to_js)?;
    Ok(JsSparseProbabilities::from_inner(inner))
}

/// Fits low-dimensional UMAP parameters `[a, b]` from `minDist` and `spread`.
#[wasm_bindgen(js_name = findAbParams)]
pub fn js_find_ab_params(
    min_dist: Option<f64>,
    spread: Option<f64>,
    options: &JsValue,
) -> Result<Vec<f64>, JsValue> {
    let um_def = GuMapConfig::default();
    let mut cfg = PerplexityConfig::default();
    if check_options_arg(options, "findAbParams")? {
        cfg.ab_fit_num_samples =
            opt_usize_prop(options, "abFitNumSamples", cfg.ab_fit_num_samples)?;
    }
    cfg.validate().map_err(core_err_to_js)?;
    let (a, b) = find_ab_params_with_config(
        min_dist.unwrap_or(um_def.min_dist),
        spread.unwrap_or(um_def.spread),
        &cfg,
    )
    .map_err(core_err_to_js)?;
    Ok(vec![a, b])
}

/// Computes parameter-free Horvitz-Thompson repulsion scaling $\gamma_{\mathrm{eff}}$.
#[wasm_bindgen(js_name = computeHorvitzThompsonGamma)]
pub fn js_compute_horvitz_thompson_gamma(
    gamma_non2: f64,
    num_nodes: f64,
    neg_per_node: f64,
) -> Result<f64, JsValue> {
    let n = parse_non_negative_usize(num_nodes, "numNodes")?;
    let neg = parse_non_negative_usize(neg_per_node, "negPerNode")?;
    compute_horvitz_thompson_gamma(gamma_non2, n, neg).map_err(core_err_to_js)
}

/// Constructs a Euclidean `KnnGraph` using an explicit `searchMode` (`Exact` or `KdTree`).
#[wasm_bindgen(js_name = buildRerankKnn)]
pub fn js_build_rerank_knn(
    coords: &[f64],
    num_nodes: f64,
    dim: f64,
    k: f64,
    options: &JsValue,
) -> Result<JsKnnGraph, JsValue> {
    let n = parse_non_negative_usize(num_nodes, "numNodes")?;
    let d = parse_non_negative_usize(dim, "dim")?;
    let k_val = parse_non_negative_usize(k, "k")?;
    let mut mode = egraph::neighborhood::RerankSearchMode::default();
    if check_options_arg(options, "buildRerankKnn")? {
        let sm_val = crate::js_options::get_prop(options, "searchMode")?;
        if !sm_val.is_undefined() && !sm_val.is_null() {
            mode = crate::pluggable_policies::parse_rerank_search_mode(&sm_val)?;
        }
    }
    let inner = build_rerank_knn(coords, n, d, k_val, mode).map_err(core_err_to_js)?;
    Ok(JsKnnGraph::from_inner(inner))
}

/// Pure application-side helper returning the default hub-bridge degree cap for `numNodes`.
#[wasm_bindgen(js_name = defaultHubBridgeDegreeCap)]
pub fn js_default_hub_bridge_degree_cap(num_nodes: f64) -> Result<usize, JsValue> {
    let n = parse_non_negative_usize(num_nodes, "numNodes")?;
    Ok(egraph::neighborhood::default_hub_bridge_degree_cap(n))
}

/// Computes row-normalized symmetrized graph probabilities from a `Graph`.
#[wasm_bindgen(js_name = graphRowNormalizedProbabilities)]
pub fn js_graph_row_normalized_probabilities(
    graph: &JsGraph,
) -> Result<JsSparseProbabilities, JsValue> {
    let inner = graph_row_normalized_probabilities(graph.inner()).map_err(core_err_to_js)?;
    Ok(JsSparseProbabilities::from_inner(inner))
}

/// Computes row-normalized symmetrized 1+2-hop probabilities with optional capping and `(d_i d_j)^(-degreeBeta)` decay.
#[wasm_bindgen(js_name = graph12hopRowNormalizedProbabilities)]
pub fn js_graph_12hop_row_normalized_probabilities(
    graph: &JsGraph,
    options: &JsValue,
) -> Result<JsSparseProbabilities, JsValue> {
    let mut w2_val = 0.5;
    let mut cap_opt = Some(256_usize);
    let mut beta_val = 0.0;
    let mut seed_u64 = parse_seed_u64(&JsValue::UNDEFINED)?;
    if check_options_arg(options, "graph12hopRowNormalizedProbabilities")? {
        w2_val = opt_f64_prop(options, "w2", w2_val)?;
        cap_opt = opt_override_usize_prop(options, "max2hopPerNode", cap_opt)?;
        beta_val = opt_f64_prop(options, "degreeBeta", beta_val)?;
        seed_u64 = opt_seed_prop(options)?;
    }
    let inner = graph_12hop_row_normalized_probabilities_with_degree_decay(
        graph.inner(),
        w2_val,
        cap_opt,
        beta_val,
        seed_u64,
    )
    .map_err(core_err_to_js)?;
    Ok(JsSparseProbabilities::from_inner(inner))
}

/// Computes row-normalized symmetrized 1+2-hop probabilities with explicit `TwoHopSamplingMode` and `maxBridgeDegree`.
#[wasm_bindgen(js_name = graph12hopRowNormalizedProbabilitiesWithOptions)]
pub fn js_graph_12hop_row_normalized_probabilities_with_options(
    graph: &JsGraph,
    options: &JsValue,
) -> Result<JsSparseProbabilities, JsValue> {
    let mut w2_val = 0.5;
    let mut cap_opt = Some(256_usize);
    let mut beta_val = 0.0;
    let mut mode = TwoHopSamplingMode::TwoStepRandomWalk;
    let mut bridge = None;
    let mut seed_u64 = parse_seed_u64(&JsValue::UNDEFINED)?;
    if check_options_arg(options, "graph12hopRowNormalizedProbabilitiesWithOptions")? {
        w2_val = opt_f64_prop(options, "w2", w2_val)?;
        cap_opt = opt_override_usize_prop(options, "max2hopPerNode", cap_opt)?;
        beta_val = opt_f64_prop(options, "degreeBeta", beta_val)?;
        if let Some(m) = opt_enum_prop::<JsTwoHopSamplingMode>(
            options,
            "mode",
            "graph12hopRowNormalizedProbabilitiesWithOptions",
        )? {
            mode = m.into();
        }
        bridge = opt_maybe_usize_prop(options, "maxBridgeDegree")?;
        seed_u64 = opt_seed_prop(options)?;
    }
    let inner = graph_12hop_row_normalized_probabilities_with_options(
        graph.inner(),
        w2_val,
        cap_opt,
        beta_val,
        mode,
        bridge,
        seed_u64,
    )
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
#[allow(clippy::too_many_arguments)]
#[wasm_bindgen(js_name = buildGumap12hopPriorityCsr)]
pub fn js_build_gumap_12hop_priority_csr(
    num_nodes: f64,
    u1: &[u32],
    v1: &[u32],
    d1: &[f64],
    u2: &[u32],
    v2: &[u32],
    d2: &[f64],
    options: &JsValue,
) -> Result<JsKnnGraph, JsValue> {
    let n = parse_non_negative_usize(num_nodes, "numNodes")?;
    let def_margin = GuMapConfig::default().tier2_margin;
    let margin = if check_options_arg(options, "buildGumap12hopPriorityCsr")? {
        opt_f64_prop(options, "tier2Margin", def_margin)?
    } else {
        def_margin
    };
    let inner = build_gumap_12hop_priority_csr(n, u1, v1, d1, u2, v2, d2, margin)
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

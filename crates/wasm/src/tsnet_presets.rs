//! Canonical paper preset constructors (`rnTsnet`, `rnTsnetFast`, `rnTsnetBalanced`,
//! `rnTsnetDrng`, `graphTsne`, `lTsnet`), pure LR/kNN helpers, and coarse-to-fine
//! `stageTwoHopCaps` validation for `TsNetSolver`.

use egraph::core::{Layout2d, Layout3d, LayoutNd, ManifoldLayout2d};
use egraph::layout::{
    TsNetConfig, TsNetSolver, l_tsnet_knn_params as layout_l_tsnet_knn_params,
    neighbor::{Exact as NeighborExact, TsNetBackend2d, TsNetBackend3d},
    tsnet_linear_lr as layout_tsnet_linear_lr,
};
use egraph::neighborhood::{
    Hop2Budget, OneHopWeightingMode, RowNormalized12HopConfig, TwoHopSamplingMode,
    TwoHopScoringMode, TwoHopWeightingMode,
};
use wasm_bindgen::prelude::*;

use crate::csr_graph::JsGraph;
use crate::enums::{
    TwoHopScoringMode as JsTwoHopScoringMode, TwoHopWeightingMode as JsTwoHopWeightingMode,
};
use crate::js_convert::{core_err_to_js, invalid_input_err, parse_non_negative_usize};
use crate::js_options::{
    check_options_arg, get_prop, opt_bool_prop, opt_enum_prop, opt_f64_prop, opt_usize_prop,
};
use crate::pluggable_policies::{parse_hop2_budget, parse_one_hop_weighting_mode};
use crate::tsnet::{JsTsNetSolver, TsNetInner};
use crate::tsnet_options::{
    TsNetBackendChoice, apply_stage_annealing_options, opt_override_usize_prop,
    parse_tsnet_options_with_base,
};

fn cap_rank(cap: Option<usize>) -> usize {
    cap.unwrap_or(usize::MAX)
}

pub(crate) fn apply_stage_two_hop_caps(
    options: &JsValue,
    cfg: &mut TsNetConfig,
    max_2hop: &mut Option<usize>,
) -> Result<(), JsValue> {
    if options.is_undefined() || options.is_null() {
        return Ok(());
    }
    let caps_val = get_prop(options, "stageTwoHopCaps")?;
    if caps_val.is_undefined() || caps_val.is_null() {
        return Ok(());
    }
    if caps_val.is_string()
        || !caps_val.is_object()
        || caps_val.is_instance_of::<js_sys::Set>()
        || caps_val.is_instance_of::<js_sys::Map>()
    {
        return Err(invalid_input_err(
            "stageTwoHopCaps must be an array or iterable of (number | null)",
        ));
    }
    let iter = js_sys::try_iter(&caps_val)
        .map_err(|err| invalid_input_err(format!("failed to iterate stageTwoHopCaps: {err:?}")))?
        .ok_or_else(|| {
            invalid_input_err("stageTwoHopCaps must be an array or iterable of (number | null)")
        })?;
    let mut caps: Vec<Option<usize>> = Vec::with_capacity(cfg.stages.len());
    for item_res in iter {
        let item = item_res
            .map_err(|err| invalid_input_err(format!("failed to read stageTwoHopCaps: {err:?}")))?;
        if item.is_null() {
            caps.push(None);
        } else if item.is_undefined() {
            return Err(invalid_input_err(
                "stageTwoHopCaps entries must be non-negative integers or null",
            ));
        } else {
            let num = item.as_f64().ok_or_else(|| {
                invalid_input_err("stageTwoHopCaps entries must be non-negative integers or null")
            })?;
            caps.push(Some(parse_non_negative_usize(num, "stageTwoHopCaps")?));
        }
    }
    if caps.len() != cfg.stages.len() {
        return Err(invalid_input_err(format!(
            "stageTwoHopCaps length ({}) must match stages length ({})",
            caps.len(),
            cfg.stages.len()
        )));
    }
    if caps.is_empty() {
        return Ok(());
    }
    for pair in caps.windows(2) {
        if cap_rank(pair[0]) > cap_rank(pair[1]) {
            return Err(invalid_input_err(
                "stageTwoHopCaps must be monotonically non-decreasing (coarse <= fine)",
            ));
        }
    }

    let mut distinct: Vec<Option<usize>> = Vec::with_capacity(3);
    for &c in &caps {
        if distinct.last() != Some(&c) {
            distinct.push(c);
        }
    }
    if distinct.len() > 2 {
        return Err(invalid_input_err(
            "stageTwoHopCaps supports at most 2 distinct cap levels (coarse and fine)",
        ));
    }

    let (coarse_cap, fine_cap) = if distinct.len() == 1 {
        (None, distinct[0])
    } else {
        (distinct[0], distinct[1])
    };

    let explicit_max_2hop = !get_prop(options, "max2hopPerNode")?.is_undefined();
    let explicit_coarse_max_2hop = !get_prop(options, "coarseMax2hopPerNode")?.is_undefined();
    if explicit_max_2hop && *max_2hop != fine_cap {
        return Err(invalid_input_err(format!(
            "max2hopPerNode ({max_2hop:?}) conflicts with final stageTwoHopCaps entry ({fine_cap:?})"
        )));
    }
    if explicit_coarse_max_2hop && cfg.coarse_max_2hop_per_node != coarse_cap {
        return Err(invalid_input_err(format!(
            "coarseMax2hopPerNode ({:?}) conflicts with coarse stageTwoHopCaps entry ({coarse_cap:?})",
            cfg.coarse_max_2hop_per_node
        )));
    }

    *max_2hop = fine_cap;
    cfg.coarse_max_2hop_per_node = coarse_cap;
    for (stage, cap) in cfg.stages.iter_mut().zip(caps) {
        stage.use_coarse_2hop = coarse_cap.is_some() && cap == coarse_cap;
    }
    cfg.validate().map_err(core_err_to_js)?;
    Ok(())
}

fn build_rn_tsnet_inner(
    graph: &JsGraph,
    options: &JsValue,
    ctx: &str,
    base_cfg: TsNetConfig,
    default_budget: Hop2Budget,
    allow_variable_stages: bool,
) -> Result<JsTsNetSolver, JsValue> {
    let (mut cfg, _, backend) =
        parse_tsnet_options_with_base(options, ctx, base_cfg, allow_variable_stages)?;
    let mut w2 = 0.5_f64;
    let mut max_2hop = Some(256_usize);
    let mut hop2_budget = default_budget;
    let mut one_hop_weighting = OneHopWeightingMode::Uniform;
    let mut two_hop_scoring = TwoHopScoringMode::UnnormalizedLogDegree;
    let mut two_hop_weighting = TwoHopWeightingMode::Uniform;
    let mut use_2hop_path_scores = false;
    let mut bridge_comp = None;
    let mut has_explicit_w2 = false;
    let mut has_explicit_hop2_budget = false;
    let mut has_explicit_stage_w2 = false;
    let mut has_explicit_stage_hop2_budgets = false;
    if check_options_arg(options, ctx)? {
        let w2_val = get_prop(options, "w2")?;
        if !w2_val.is_undefined() && !w2_val.is_null() {
            has_explicit_w2 = true;
            w2 = opt_f64_prop(options, "w2", w2)?;
        }
        max_2hop = opt_override_usize_prop(options, "max2hopPerNode", max_2hop)?;
        let hb_val = get_prop(options, "hop2Budget")?;
        if !hb_val.is_undefined() && !hb_val.is_null() {
            has_explicit_hop2_budget = true;
            hop2_budget = parse_hop2_budget(&hb_val)?;
        }
        let ohw_val = get_prop(options, "oneHopWeighting")?;
        if !ohw_val.is_undefined() && !ohw_val.is_null() {
            one_hop_weighting = parse_one_hop_weighting_mode(&ohw_val)?;
        }
        if let Some(sc) = opt_enum_prop::<JsTwoHopScoringMode>(options, "twoHopScoring", ctx)? {
            two_hop_scoring = sc.into();
        }
        if let Some(tw) = opt_enum_prop::<JsTwoHopWeightingMode>(options, "twoHopWeighting", ctx)? {
            two_hop_weighting = tw.into();
        }
        use_2hop_path_scores = opt_bool_prop(options, "use2hopPathScores", false)?;
        bridge_comp = crate::neighborhood_bridge_comp::parse_opt_bridge_comp_config(options)?;
        let sw2_val = get_prop(options, "stageW2")?;
        has_explicit_stage_w2 = !sw2_val.is_undefined() && !sw2_val.is_null();
        let shb_val = get_prop(options, "stageHop2Budgets")?;
        has_explicit_stage_hop2_budgets = !shb_val.is_undefined() && !shb_val.is_null();
    }
    apply_stage_two_hop_caps(options, &mut cfg, &mut max_2hop)?;
    if has_explicit_w2 && !has_explicit_stage_w2 {
        for stage in &mut cfg.stages {
            stage.w2 = None;
        }
    }
    if has_explicit_hop2_budget && !has_explicit_stage_hop2_budgets {
        for stage in &mut cfg.stages {
            stage.hop2_budget = None;
        }
    }
    apply_stage_annealing_options(options, &mut cfg)?;
    let rn_cfg = RowNormalized12HopConfig::new()
        .with_w2(w2)
        .with_max_2hop_per_node(max_2hop)
        .with_coarse_max_2hop_per_node(cfg.coarse_max_2hop_per_node)
        .with_sampling_mode(TwoHopSamplingMode::TwoStepRandomWalk)
        .with_hop2_budget(hop2_budget)
        .with_onehop_weighting(one_hop_weighting)
        .with_twohop_scoring(two_hop_scoring)
        .with_twohop_weighting(two_hop_weighting)
        .with_use_2hop_path_scores(use_2hop_path_scores)
        .with_bridge_comp(bridge_comp)
        .with_seed(cfg.seed);
    let inner = JsTsNetSolver::build_row_normalized_config(graph, &rn_cfg, cfg, backend)?;
    Ok(JsTsNetSolver::from_parts(
        inner,
        Some(TwoHopSamplingMode::TwoStepRandomWalk),
    ))
}

#[wasm_bindgen(js_class = TsNetSolver)]
impl JsTsNetSolver {
    /// Constructs a canonical `RN-tsNET` solver using row-normalized 1+2-hop probabilities.
    #[wasm_bindgen(js_name = rnTsnet)]
    pub fn rn_tsnet(graph: &JsGraph, options: &JsValue) -> Result<JsTsNetSolver, JsValue> {
        let n = graph.inner().num_nodes();
        build_rn_tsnet_inner(
            graph,
            options,
            "TsNetSolver.rnTsnet",
            TsNetConfig::rn_tsnet(n),
            Hop2Budget::Uncapped,
            true,
        )
    }

    /// Constructs a fast coarse-to-fine `RN-tsNET` solver (`500` iterations).
    #[wasm_bindgen(js_name = rnTsnetFast)]
    pub fn rn_tsnet_fast(graph: &JsGraph, options: &JsValue) -> Result<JsTsNetSolver, JsValue> {
        let n = graph.inner().num_nodes();
        build_rn_tsnet_inner(
            graph,
            options,
            "TsNetSolver.rnTsnetFast",
            TsNetConfig::rn_tsnet_fast(n),
            Hop2Budget::Uncapped,
            false,
        )
    }

    /// Constructs the balanced `RN-tsNET` preset (`c12_cap_a075_b060_s075`, 4 stages
    /// `(250, 250, 425, 75)`, `w2 = 0.50`, `Hop2Budget.capped(0.75)` tightening to `capped(0.60)`).
    #[wasm_bindgen(js_name = rnTsnetBalanced)]
    pub fn rn_tsnet_balanced(graph: &JsGraph, options: &JsValue) -> Result<JsTsNetSolver, JsValue> {
        let n = graph.inner().num_nodes();
        build_rn_tsnet_inner(
            graph,
            options,
            "TsNetSolver.rnTsnetBalanced",
            TsNetConfig::rn_tsnet_balanced(n),
            Hop2Budget::Capped { alpha: 0.75 },
            false,
        )
    }

    /// Constructs the `dRNG`-oriented `RN-tsNET` preset (`c1_cap_a050`, 3 canonical stages
    /// `(250, 250, 500)`, `w2 = 0.50`, `Hop2Budget.capped(0.50)`).
    #[wasm_bindgen(js_name = rnTsnetDrng)]
    pub fn rn_tsnet_drng(graph: &JsGraph, options: &JsValue) -> Result<JsTsNetSolver, JsValue> {
        let n = graph.inner().num_nodes();
        build_rn_tsnet_inner(
            graph,
            options,
            "TsNetSolver.rnTsnetDrng",
            TsNetConfig::rn_tsnet_drng(n),
            Hop2Budget::Capped { alpha: 0.50 },
            false,
        )
    }

    /// Constructs a `graph t-SNE` ($w_2 = 0$) solver using exact 1-hop row-normalized affinities.
    #[wasm_bindgen(js_name = graphTsne)]
    pub fn graph_tsne(graph: &JsGraph, options: &JsValue) -> Result<JsTsNetSolver, JsValue> {
        let n = graph.inner().num_nodes();
        let (cfg, _, backend) = parse_tsnet_options_with_base(
            options,
            "TsNetSolver.graphTsne",
            TsNetConfig::graph_tsne(n),
            false,
        )?;
        let g = graph.inner();
        let inner = match backend {
            TsNetBackendChoice::Dim2(b) => {
                TsNetSolver::<Layout2d<f32>, TsNetBackend2d>::graph_tsne_with_backend(g, cfg, b)
                    .map(TsNetInner::Dim2)
            }
            TsNetBackendChoice::Dim3(b) => {
                TsNetSolver::<Layout3d<f32>, TsNetBackend3d>::graph_tsne_with_backend(g, cfg, b)
                    .map(TsNetInner::Dim3)
            }
            TsNetBackendChoice::DimN(b) => {
                TsNetSolver::<LayoutNd<f32>, NeighborExact>::graph_tsne_with_backend(g, cfg, b)
                    .map(TsNetInner::DimN)
            }
            TsNetBackendChoice::Manifold(b) => {
                TsNetSolver::<ManifoldLayout2d<f32>, NeighborExact>::graph_tsne_with_backend(
                    g, cfg, b,
                )
                .map(TsNetInner::Manifold)
            }
        }
        .map_err(core_err_to_js)?;
        Ok(Self::from_parts(inner, None))
    }

    /// Constructs an `L-tsNET` V1 solver using Partial BFS $k$-NN with strictly explicit `(k, uniformPerplexity)`.
    #[wasm_bindgen(js_name = lTsnet)]
    pub fn l_tsnet(graph: &JsGraph, options: &JsValue) -> Result<JsTsNetSolver, JsValue> {
        let (cfg, _, backend) = parse_tsnet_options_with_base(
            options,
            "TsNetSolver.lTsnet",
            TsNetConfig::l_tsnet(),
            false,
        )?;
        let has_opts = check_options_arg(options, "TsNetSolver.lTsnet")?;
        let k_val = if has_opts {
            opt_usize_prop(options, "k", 30)?
        } else {
            30
        };
        let uniform_perplexity = if has_opts {
            opt_f64_prop(options, "uniformPerplexity", 30.0)?
        } else {
            30.0
        };
        let g = graph.inner();
        let inner =
            match backend {
                TsNetBackendChoice::Dim2(b) => {
                    TsNetSolver::<Layout2d<f32>, TsNetBackend2d>::l_tsnet_with_backend(
                        g,
                        k_val,
                        uniform_perplexity,
                        cfg,
                        b,
                    )
                    .map(TsNetInner::Dim2)
                }
                TsNetBackendChoice::Dim3(b) => {
                    TsNetSolver::<Layout3d<f32>, TsNetBackend3d>::l_tsnet_with_backend(
                        g,
                        k_val,
                        uniform_perplexity,
                        cfg,
                        b,
                    )
                    .map(TsNetInner::Dim3)
                }
                TsNetBackendChoice::DimN(b) => {
                    TsNetSolver::<LayoutNd<f32>, NeighborExact>::l_tsnet_with_backend(
                        g,
                        k_val,
                        uniform_perplexity,
                        cfg,
                        b,
                    )
                    .map(TsNetInner::DimN)
                }
                TsNetBackendChoice::Manifold(b) => TsNetSolver::<
                    ManifoldLayout2d<f32>,
                    NeighborExact,
                >::l_tsnet_with_backend(
                    g, k_val, uniform_perplexity, cfg, b
                )
                .map(TsNetInner::Manifold),
            }
            .map_err(core_err_to_js)?;
        Ok(Self::from_parts(inner, None))
    }
}

/// Pure application-side helper computing node-scaled tsNET learning rate `max(minLr, numNodes / divisor)`.
#[wasm_bindgen(js_name = tsnetLinearLr)]
pub fn js_tsnet_linear_lr(
    num_nodes: f64,
    divisor: Option<f64>,
    min_lr: Option<f64>,
) -> Result<f64, JsValue> {
    let n = parse_non_negative_usize(num_nodes, "numNodes")?;
    let div = divisor.unwrap_or(3.0);
    let min = min_lr.unwrap_or(10.0);
    if !div.is_finite() || div <= 0.0 {
        return Err(invalid_input_err("divisor must be finite and > 0.0"));
    }
    if !min.is_finite() || min <= 0.0 {
        return Err(invalid_input_err("minLr must be finite and > 0.0"));
    }
    Ok(layout_tsnet_linear_lr(n, div, min))
}

/// Pure application-side helper returning canonical `[k, uniformPerplexity]` for `L-tsNET` on `numNodes`.
#[wasm_bindgen(js_name = lTsnetKnnParams)]
pub fn js_l_tsnet_knn_params(num_nodes: f64) -> Result<Vec<f64>, JsValue> {
    let n = parse_non_negative_usize(num_nodes, "numNodes")?;
    let (k, perp) = layout_l_tsnet_knn_params(n).map_err(core_err_to_js)?;
    Ok(vec![k as f64, perp])
}

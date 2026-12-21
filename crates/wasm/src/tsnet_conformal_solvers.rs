//! Conformal and row-normalized 1+2-hop `TsNetSolver` constructors supporting `UnifiedMetricAnchor`,
//! `TwoHopWeightingMode`, and per-edge 1-hop tether weights.

use egraph::neighborhood::TwoHopSamplingMode;
use wasm_bindgen::prelude::*;

use crate::csr_graph::JsGraph;
use crate::js_convert::parse_f32_sequence;
use crate::js_options::{check_options_arg, opt_bool_prop, opt_f64_prop, opt_maybe_usize_prop};
use crate::neighborhood_types::JsSparseProbabilities;
use crate::tsnet::JsTsNetSolver;
use crate::tsnet_conformal::JsUnifiedMetricAnchor;
use crate::tsnet_options::{
    opt_override_usize_prop, parse_sampling_mode_from_options, parse_stages_array,
    parse_tsnet_options,
};

#[wasm_bindgen(js_class = TsNetSolver)]
impl JsTsNetSolver {
    #[wasm_bindgen(js_name = _fromProbabilitiesWithConformalNoAnchor)]
    pub fn from_probabilities_with_conformal_no_anchor(
        probs: &JsSparseProbabilities,
        stages: &JsValue,
        edge_tether: &JsValue,
        options: &JsValue,
    ) -> Result<JsTsNetSolver, JsValue> {
        Self::from_probabilities_with_conformal(probs, stages, edge_tether, None, options)
    }

    #[wasm_bindgen(js_name = _fromProbabilitiesWithConformalWithAnchor)]
    pub fn from_probabilities_with_conformal_with_anchor(
        probs: &JsSparseProbabilities,
        stages: &JsValue,
        edge_tether: &JsValue,
        metric_anchor: &JsUnifiedMetricAnchor,
        options: &JsValue,
    ) -> Result<JsTsNetSolver, JsValue> {
        Self::from_probabilities_with_conformal(
            probs,
            stages,
            edge_tether,
            Some(metric_anchor),
            options,
        )
    }

    #[wasm_bindgen(js_name = _fromGraphRowNormalizedNoAnchor)]
    pub fn from_graph_row_normalized_no_anchor(
        graph: &JsGraph,
        options: &JsValue,
    ) -> Result<JsTsNetSolver, JsValue> {
        Self::from_graph_row_normalized_with_conformal(graph, None, options)
    }

    #[wasm_bindgen(js_name = _fromGraphRowNormalizedWithAnchor)]
    pub fn from_graph_row_normalized_with_anchor(
        graph: &JsGraph,
        metric_anchor: &JsUnifiedMetricAnchor,
        options: &JsValue,
    ) -> Result<JsTsNetSolver, JsValue> {
        Self::from_graph_row_normalized_with_conformal(graph, Some(metric_anchor), options)
    }
}

impl JsTsNetSolver {
    /// Constructs a conformal `TsNetSolver` from precomputed `probs`, explicit `stages`,
    /// optional per-edge 1-hop `edgeTether` weights, optional persistent `metricAnchor`, and `options`.
    pub fn from_probabilities_with_conformal(
        probs: &JsSparseProbabilities,
        stages: &JsValue,
        edge_tether: &JsValue,
        metric_anchor: Option<&JsUnifiedMetricAnchor>,
        options: &JsValue,
    ) -> Result<JsTsNetSolver, JsValue> {
        let parsed_stages = parse_stages_array(stages)?;
        let tether_vec = if edge_tether.is_undefined() || edge_tether.is_null() {
            None
        } else {
            Some(parse_f32_sequence(edge_tether, "edgeTether")?)
        };
        let anchor_opt = metric_anchor.map(|a| a.inner_arc());
        let (mut cfg, _, backend) =
            parse_tsnet_options(options, "TsNetSolver.fromProbabilitiesWithConformal")?;
        cfg = cfg.with_stages(parsed_stages);
        let inner =
            Self::build_probabilities_with_conformal(probs, tether_vec, anchor_opt, cfg, backend)?;
        Ok(Self::from_parts(inner, None))
    }

    /// Constructs a `TsNetSolver` from `graph` using direct row-normalized `A1 + w2 * A2`
    /// affinity with optional `TwoHopWeightingMode`, `TwoHopSamplingMode`, `maxBridgeDegree`,
    /// and persistent `UnifiedMetricAnchor`.
    pub fn from_graph_row_normalized_with_conformal(
        graph: &JsGraph,
        metric_anchor: Option<&JsUnifiedMetricAnchor>,
        options: &JsValue,
    ) -> Result<JsTsNetSolver, JsValue> {
        let ctx = if metric_anchor.is_some() {
            "TsNetSolver.fromGraphRowNormalizedWithConformal"
        } else {
            "TsNetSolver.fromGraphRowNormalizedWithOptions"
        };
        let mut w2 = 0.5_f64;
        let mut max_2hop = Some(256_usize);
        let mut degree_beta = 0.0_f64;
        let mut deg_decay = 0.0_f64;
        let mut mode = TwoHopSamplingMode::TwoStepRandomWalk;
        let mut max_bridge_degree = None;
        let mut hop2_budget = egraph::neighborhood::Hop2Budget::Uncapped;
        let mut one_hop_weighting = egraph::neighborhood::OneHopWeightingMode::Uniform;
        let mut two_hop_scoring = egraph::neighborhood::TwoHopScoringMode::UnnormalizedLogDegree;
        let mut two_hop_weighting = egraph::neighborhood::TwoHopWeightingMode::Uniform;
        let mut use_2hop_path_scores = false;
        let mut bridge_comp = None;
        if check_options_arg(options, ctx)? {
            w2 = opt_f64_prop(options, "w2", w2)?;
            max_2hop = opt_override_usize_prop(options, "max2hopPerNode", max_2hop)?;
            degree_beta = opt_f64_prop(options, "degreeBeta", degree_beta)?;
            deg_decay = opt_f64_prop(options, "degDecay", deg_decay)?;
            mode = parse_sampling_mode_from_options(options, mode)?;
            max_bridge_degree = opt_maybe_usize_prop(options, "maxBridgeDegree")?;
            let hb_val = crate::js_options::get_prop(options, "hop2Budget")?;
            if !hb_val.is_undefined() && !hb_val.is_null() {
                hop2_budget = crate::pluggable_policies::parse_hop2_budget(&hb_val)?;
            }
            let ohw_val = crate::js_options::get_prop(options, "oneHopWeighting")?;
            if !ohw_val.is_undefined() && !ohw_val.is_null() {
                one_hop_weighting =
                    crate::pluggable_policies::parse_one_hop_weighting_mode(&ohw_val)?;
            }
            if let Some(sc) = crate::js_options::opt_enum_prop::<crate::enums::TwoHopScoringMode>(
                options,
                "twoHopScoring",
                ctx,
            )? {
                two_hop_scoring = sc.into();
            }
            if let Some(tw) = crate::js_options::opt_enum_prop::<crate::enums::TwoHopWeightingMode>(
                options,
                "twoHopWeighting",
                ctx,
            )? {
                two_hop_weighting = tw.into();
            }
            use_2hop_path_scores = opt_bool_prop(options, "use2hopPathScores", false)?;
            bridge_comp = crate::neighborhood_bridge_comp::parse_opt_bridge_comp_config(options)?;
        }
        let (mut cfg, _, backend) = crate::tsnet_options::parse_tsnet_options_with_base(
            options,
            ctx,
            egraph::layout::TsNetConfig::pure_2hop(),
            true,
        )?;
        crate::tsnet_presets::apply_stage_two_hop_caps(options, &mut cfg, &mut max_2hop)?;
        crate::tsnet_options::apply_stage_annealing_options(options, &mut cfg)?;
        let rn_cfg = egraph::neighborhood::RowNormalized12HopConfig::new()
            .with_w2(w2)
            .with_max_2hop_per_node(max_2hop)
            .with_coarse_max_2hop_per_node(cfg.coarse_max_2hop_per_node)
            .with_sampling_mode(mode)
            .with_max_bridge_degree(max_bridge_degree)
            .with_degree_beta(degree_beta)
            .with_deg_decay(deg_decay)
            .with_hop2_budget(hop2_budget)
            .with_onehop_weighting(one_hop_weighting)
            .with_twohop_scoring(two_hop_scoring)
            .with_twohop_weighting(two_hop_weighting)
            .with_use_2hop_path_scores(use_2hop_path_scores)
            .with_bridge_comp(bridge_comp)
            .with_seed(cfg.seed);
        let inner = match metric_anchor {
            Some(anchor) => Self::build_row_normalized_config_conformal(
                graph,
                &rn_cfg,
                anchor.inner_arc(),
                cfg,
                backend,
            )?,
            None => Self::build_row_normalized_config(graph, &rn_cfg, cfg, backend)?,
        };
        Ok(Self::from_parts(inner, Some(mode)))
    }

    /// Constructs a `TsNetSolver` from `graph` using direct row-normalized `A1 + w2 * A2` affinity.
    pub fn from_graph_row_normalized_with_options(
        graph: &JsGraph,
        options: &JsValue,
    ) -> Result<JsTsNetSolver, JsValue> {
        Self::from_graph_row_normalized_with_conformal(graph, None, options)
    }

    /// Constructs a `TsNetSolver` from `graph` using direct row-normalized `A1 + w2 * A2` affinity.
    pub fn from_graph_row_normalized(
        graph: &JsGraph,
        options: &JsValue,
    ) -> Result<JsTsNetSolver, JsValue> {
        Self::from_graph_row_normalized_with_conformal(graph, None, options)
    }
}

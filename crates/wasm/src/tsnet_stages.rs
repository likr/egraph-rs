//! Custom stage definitions, row-normalized sampling options, and polymorphic steppers
//! for `TsNetSolver`.

use egraph::layout::TsNetStage;
use egraph::neighborhood::TwoHopSamplingMode;
use wasm_bindgen::prelude::*;

use crate::csr_graph::JsGraph;
use crate::enums::SolverStatus;
use crate::js_convert::{
    core_err_to_js, invalid_input_err, parse_f32_sequence, parse_non_negative_usize,
    unsupported_err,
};
use crate::js_options::{
    check_options_arg, is_plain_js_object, opt_bool_prop, opt_f64_prop, opt_maybe_usize_prop,
    opt_usize_prop,
};
use crate::layout_buffers::{JsLayout2d, JsLayoutNd};
use crate::layout3d::JsLayout3d;
use crate::manifold::JsManifoldLayout2d;
use crate::neighborhood_types::JsSparseProbabilities;
use crate::solver_runner::{
    run_layout_in_place, run_layout3d_in_place, run_manifold_in_place, run_nd_in_place,
    run_steps_layout_in_place, run_steps_layout3d_in_place, run_steps_manifold_in_place,
    run_steps_nd_in_place, step_layout_in_place, step_layout3d_in_place, step_manifold_in_place,
    step_nd_in_place,
};
use crate::tsnet::{JsTsNetSolver, TsNetInner};
use crate::tsnet_conformal::JsUnifiedMetricAnchor;
use crate::tsnet_options::{
    opt_override_f64_prop, opt_override_usize_prop, parse_sampling_mode_from_options,
    parse_stages_array, parse_tsnet_options,
};

/// Hyperparameters governing a single optimization stage of `TsNetSolver`.
#[wasm_bindgen(js_name = TsNetStage)]
#[derive(Debug, Clone, PartialEq)]
pub struct JsTsNetStage {
    inner: TsNetStage,
}

#[wasm_bindgen(js_class = TsNetStage)]
impl JsTsNetStage {
    /// Constructs a validated `TsNetStage` from `(iterations, options?)` or `{ iterations, ... }`.
    #[wasm_bindgen(constructor)]
    pub fn new(
        iterations_or_options: &JsValue,
        options: &JsValue,
    ) -> Result<JsTsNetStage, JsValue> {
        let stage = if is_plain_js_object(iterations_or_options) {
            if !options.is_undefined() && !options.is_null() {
                return Err(invalid_input_err(
                    "TsNetStage(options): unexpected second argument after options object",
                ));
            }
            let iters = opt_usize_prop(iterations_or_options, "iterations", 250)?;
            let exagg = opt_f64_prop(iterations_or_options, "exaggeration", 1.0)?;
            let l_kl = opt_f64_prop(iterations_or_options, "lambdaKl", 1.0)?;
            let l_c = opt_f64_prop(iterations_or_options, "lambdaC", 0.0)?;
            let l_r = opt_f64_prop(iterations_or_options, "lambdaR", 0.0)?;
            let l_m = opt_f64_prop(iterations_or_options, "lambdaMetric", 0.0)?;
            let c_1h = opt_f64_prop(iterations_or_options, "coercive1hop", 0.0)?;
            let s_1h = opt_f64_prop(iterations_or_options, "spring1hop", 0.0)?;
            let s_dz = opt_f64_prop(iterations_or_options, "springDeadzone", 0.0)?;
            let mom = opt_override_f64_prop(iterations_or_options, "momentum", None)?;
            let lr = opt_override_f64_prop(iterations_or_options, "learningRate", None)?;
            let use_coarse = opt_bool_prop(iterations_or_options, "useCoarse2hop", false)?;
            let w2 = opt_override_f64_prop(iterations_or_options, "w2", None)?;
            let hb_val = crate::js_options::get_prop(iterations_or_options, "hop2Budget")?;
            let hb = if hb_val.is_undefined() || hb_val.is_null() {
                None
            } else {
                Some(crate::pluggable_policies::parse_hop2_budget(&hb_val)?)
            };
            TsNetStage::new()
                .with_iterations(iters)
                .with_exaggeration(exagg)
                .with_lambda_kl(l_kl)
                .with_lambda_c(l_c)
                .with_lambda_r(l_r)
                .with_lambda_metric(l_m)
                .with_coercive_1hop(c_1h)
                .with_spring_1hop(s_1h)
                .with_spring_deadzone(s_dz)
                .with_learning_rate(lr)
                .with_momentum(mom)
                .with_coarse_2hop(use_coarse)
                .with_w2(w2)
                .with_hop2_budget(hb)
        } else {
            let iters_f = iterations_or_options.as_f64().ok_or_else(|| {
                invalid_input_err(
                    "TsNetStage: iterations must be a non-negative integer or options object",
                )
            })?;
            let iters = parse_non_negative_usize(iters_f, "iterations")?;
            let mut st = TsNetStage::new().with_iterations(iters);
            if check_options_arg(options, "TsNetStage")? {
                st = st
                    .with_exaggeration(opt_f64_prop(options, "exaggeration", 1.0)?)
                    .with_lambda_kl(opt_f64_prop(options, "lambdaKl", 1.0)?)
                    .with_lambda_c(opt_f64_prop(options, "lambdaC", 0.0)?)
                    .with_lambda_r(opt_f64_prop(options, "lambdaR", 0.0)?)
                    .with_lambda_metric(opt_f64_prop(options, "lambdaMetric", 0.0)?)
                    .with_coercive_1hop(opt_f64_prop(options, "coercive1hop", 0.0)?)
                    .with_spring_1hop(opt_f64_prop(options, "spring1hop", 0.0)?)
                    .with_spring_deadzone(opt_f64_prop(options, "springDeadzone", 0.0)?)
                    .with_learning_rate(opt_override_f64_prop(options, "learningRate", None)?)
                    .with_momentum(opt_override_f64_prop(options, "momentum", None)?)
                    .with_coarse_2hop(opt_bool_prop(options, "useCoarse2hop", false)?)
                    .with_w2(opt_override_f64_prop(options, "w2", None)?);
                let hb_val = crate::js_options::get_prop(options, "hop2Budget")?;
                if !hb_val.is_undefined() && !hb_val.is_null() {
                    st = st.with_hop2_budget(Some(crate::pluggable_policies::parse_hop2_budget(
                        &hb_val,
                    )?));
                }
            }
            st
        };
        stage.validate().map_err(core_err_to_js)?;
        Ok(Self { inner: stage })
    }

    #[wasm_bindgen(getter)]
    pub fn iterations(&self) -> usize {
        self.inner.iterations
    }

    #[wasm_bindgen(getter)]
    pub fn exaggeration(&self) -> f64 {
        self.inner.exaggeration
    }

    #[wasm_bindgen(getter, js_name = lambdaKl)]
    pub fn lambda_kl(&self) -> f64 {
        self.inner.lambda_kl
    }

    #[wasm_bindgen(getter, js_name = lambdaC)]
    pub fn lambda_c(&self) -> f64 {
        self.inner.lambda_c
    }

    #[wasm_bindgen(getter, js_name = lambdaR)]
    pub fn lambda_r(&self) -> f64 {
        self.inner.lambda_r
    }

    #[wasm_bindgen(getter, js_name = lambdaMetric)]
    pub fn lambda_metric(&self) -> f64 {
        self.inner.lambda_metric
    }

    #[wasm_bindgen(getter, js_name = coercive1hop)]
    pub fn coercive_1hop(&self) -> f64 {
        self.inner.coercive_1hop
    }

    #[wasm_bindgen(getter, js_name = spring1hop)]
    pub fn spring_1hop(&self) -> f64 {
        self.inner.spring_1hop
    }

    #[wasm_bindgen(getter, js_name = springDeadzone)]
    pub fn spring_deadzone(&self) -> f64 {
        self.inner.spring_deadzone
    }

    #[wasm_bindgen(getter, js_name = learningRate)]
    pub fn learning_rate(&self) -> Option<f64> {
        self.inner.learning_rate
    }

    #[wasm_bindgen(getter)]
    pub fn momentum(&self) -> Option<f64> {
        self.inner.momentum
    }

    #[wasm_bindgen(getter, js_name = useCoarse2hop)]
    pub fn use_coarse_2hop(&self) -> bool {
        self.inner.use_coarse_2hop
    }

    #[wasm_bindgen(getter)]
    pub fn w2(&self) -> Option<f64> {
        self.inner.w2
    }

    #[wasm_bindgen(getter, js_name = hop2Budget)]
    pub fn hop2_budget(&self) -> Option<crate::pluggable_policies::JsHop2Budget> {
        self.inner
            .hop2_budget
            .map(|inner| crate::pluggable_policies::JsHop2Budget { inner })
    }
}

#[wasm_bindgen(js_class = TsNetSolver)]
impl JsTsNetSolver {
    /// Constructs a `TsNetSolver` from precomputed symmetric `SparseProbabilities` and explicit `stages`.
    #[wasm_bindgen(js_name = fromProbabilitiesWithStages)]
    pub fn from_probabilities_with_stages(
        probs: &JsSparseProbabilities,
        stages: &JsValue,
        options: &JsValue,
    ) -> Result<JsTsNetSolver, JsValue> {
        let parsed_stages = parse_stages_array(stages)?;
        let (mut cfg, _, backend) =
            parse_tsnet_options(options, "TsNetSolver.fromProbabilitiesWithStages")?;
        cfg = cfg.with_stages(parsed_stages);
        let inner = Self::build_probabilities(probs, cfg, backend)?;
        Ok(Self::from_parts(inner, None))
    }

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
        let anchor_opt = metric_anchor.map(|a| a.inner().clone());
        let (mut cfg, _, backend) =
            parse_tsnet_options(options, "TsNetSolver.fromProbabilitiesWithConformal")?;
        cfg = cfg.with_stages(parsed_stages);
        let inner =
            Self::build_probabilities_with_conformal(probs, tether_vec, anchor_opt, cfg, backend)?;
        Ok(Self::from_parts(inner, None))
    }
}

#[wasm_bindgen(js_class = TsNetSolver)]
impl JsTsNetSolver {
    /// Constructs a `TsNetSolver` from `graph` using direct row-normalized `A1 + w2 * A2`
    /// affinity with configurable 2-hop sampling `mode` and optional `maxBridgeDegree`.
    #[wasm_bindgen(js_name = fromGraphRowNormalizedWithOptions)]
    pub fn from_graph_row_normalized_with_options(
        graph: &JsGraph,
        options: &JsValue,
    ) -> Result<JsTsNetSolver, JsValue> {
        let mut w2 = 0.5_f64;
        let mut max_2hop = Some(256_usize);
        let mut degree_beta = 0.0_f64;
        let mut deg_decay = 0.0_f64;
        let mut mode = TwoHopSamplingMode::TwoStepRandomWalk;
        let mut max_bridge_degree = None;
        let mut hop2_budget = egraph::neighborhood::Hop2Budget::Uncapped;
        let mut one_hop_weighting = egraph::neighborhood::OneHopWeightingMode::Uniform;
        let mut two_hop_scoring = egraph::neighborhood::TwoHopScoringMode::UnnormalizedLogDegree;
        let mut use_2hop_path_scores = false;
        let ctx = "TsNetSolver.fromGraphRowNormalizedWithOptions";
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
            use_2hop_path_scores = opt_bool_prop(options, "use2hopPathScores", false)?;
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
            .with_use_2hop_path_scores(use_2hop_path_scores)
            .with_seed(cfg.seed);
        let inner = Self::build_row_normalized_config(graph, &rn_cfg, cfg, backend)?;
        Ok(Self::from_parts(inner, Some(mode)))
    }

    #[wasm_bindgen(js_name = _step2d)]
    pub fn step_2d(&mut self, layout: &mut JsLayout2d) -> Result<SolverStatus, JsValue> {
        match self.inner_mut() {
            TsNetInner::Dim2(s) => step_layout_in_place(s, layout),
            _ => Err(unsupported_err(
                "TsNetSolver was not configured for target 'layout2d'",
            )),
        }
    }

    #[wasm_bindgen(js_name = _runSteps2d)]
    pub fn run_steps_2d(
        &mut self,
        layout: &mut JsLayout2d,
        steps: f64,
    ) -> Result<SolverStatus, JsValue> {
        match self.inner_mut() {
            TsNetInner::Dim2(s) => {
                run_steps_layout_in_place(s.num_nodes(), s, layout, steps, "TsNetSolver::run_steps")
            }
            _ => Err(unsupported_err(
                "TsNetSolver was not configured for target 'layout2d'",
            )),
        }
    }

    #[wasm_bindgen(js_name = _run2d)]
    pub fn run_2d(&mut self, layout: &mut JsLayout2d) -> Result<SolverStatus, JsValue> {
        match self.inner_mut() {
            TsNetInner::Dim2(s) => {
                run_layout_in_place(s.num_nodes(), s, layout, "TsNetSolver::run")
            }
            _ => Err(unsupported_err(
                "TsNetSolver was not configured for target 'layout2d'",
            )),
        }
    }

    #[wasm_bindgen(js_name = _step3d)]
    pub fn step_3d(&mut self, layout: &mut JsLayout3d) -> Result<SolverStatus, JsValue> {
        match self.inner_mut() {
            TsNetInner::Dim3(s) => step_layout3d_in_place(s, layout),
            _ => Err(unsupported_err(
                "TsNetSolver was not configured for target 'layout3d'",
            )),
        }
    }

    #[wasm_bindgen(js_name = _runSteps3d)]
    pub fn run_steps_3d(
        &mut self,
        layout: &mut JsLayout3d,
        steps: f64,
    ) -> Result<SolverStatus, JsValue> {
        match self.inner_mut() {
            TsNetInner::Dim3(s) => run_steps_layout3d_in_place(
                s.num_nodes(),
                s,
                layout,
                steps,
                "TsNetSolver::run_steps_3d",
            ),
            _ => Err(unsupported_err(
                "TsNetSolver was not configured for target 'layout3d'",
            )),
        }
    }

    #[wasm_bindgen(js_name = _run3d)]
    pub fn run_3d(&mut self, layout: &mut JsLayout3d) -> Result<SolverStatus, JsValue> {
        match self.inner_mut() {
            TsNetInner::Dim3(s) => {
                run_layout3d_in_place(s.num_nodes(), s, layout, "TsNetSolver::run_3d")
            }
            _ => Err(unsupported_err(
                "TsNetSolver was not configured for target 'layout3d'",
            )),
        }
    }

    #[wasm_bindgen(js_name = _stepNd)]
    pub fn step_nd(&mut self, layout: &mut JsLayoutNd) -> Result<SolverStatus, JsValue> {
        match self.inner_mut() {
            TsNetInner::DimN(s) => step_nd_in_place(s, layout),
            _ => Err(unsupported_err(
                "TsNetSolver was not configured for target 'layoutNd'",
            )),
        }
    }

    #[wasm_bindgen(js_name = _runStepsNd)]
    pub fn run_steps_nd(
        &mut self,
        layout: &mut JsLayoutNd,
        steps: f64,
    ) -> Result<SolverStatus, JsValue> {
        match self.inner_mut() {
            TsNetInner::DimN(s) => {
                run_steps_nd_in_place(s.num_nodes(), s, layout, steps, "TsNetSolver::run_steps_nd")
            }
            _ => Err(unsupported_err(
                "TsNetSolver was not configured for target 'layoutNd'",
            )),
        }
    }

    #[wasm_bindgen(js_name = _runNd)]
    pub fn run_nd(&mut self, layout: &mut JsLayoutNd) -> Result<SolverStatus, JsValue> {
        match self.inner_mut() {
            TsNetInner::DimN(s) => run_nd_in_place(s.num_nodes(), s, layout, "TsNetSolver::run_nd"),
            _ => Err(unsupported_err(
                "TsNetSolver was not configured for target 'layoutNd'",
            )),
        }
    }

    #[wasm_bindgen(js_name = _stepManifold)]
    pub fn step_manifold(
        &mut self,
        layout: &mut JsManifoldLayout2d,
    ) -> Result<SolverStatus, JsValue> {
        let mut locked = *self.locked_manifold_mut();
        let res = match self.inner_mut() {
            TsNetInner::Manifold(s) => {
                let n = s.num_nodes();
                step_manifold_in_place(s, layout, &mut locked, n, "TsNetSolver::step_manifold")
            }
            _ => Err(unsupported_err(
                "TsNetSolver was not configured for target 'manifold2d'",
            )),
        };
        *self.locked_manifold_mut() = locked;
        res
    }

    #[wasm_bindgen(js_name = _runStepsManifold)]
    pub fn run_steps_manifold(
        &mut self,
        layout: &mut JsManifoldLayout2d,
        steps: f64,
    ) -> Result<SolverStatus, JsValue> {
        let mut locked = *self.locked_manifold_mut();
        let res = match self.inner_mut() {
            TsNetInner::Manifold(s) => run_steps_manifold_in_place(
                s.num_nodes(),
                s,
                layout,
                steps,
                &mut locked,
                "TsNetSolver::run_steps_manifold",
            ),
            _ => Err(unsupported_err(
                "TsNetSolver was not configured for target 'manifold2d'",
            )),
        };
        *self.locked_manifold_mut() = locked;
        res
    }

    #[wasm_bindgen(js_name = _runManifold)]
    pub fn run_manifold(
        &mut self,
        layout: &mut JsManifoldLayout2d,
    ) -> Result<SolverStatus, JsValue> {
        let mut locked = *self.locked_manifold_mut();
        let res = match self.inner_mut() {
            TsNetInner::Manifold(s) => run_manifold_in_place(
                s.num_nodes(),
                s,
                layout,
                &mut locked,
                "TsNetSolver::run_manifold",
            ),
            _ => Err(unsupported_err(
                "TsNetSolver was not configured for target 'manifold2d'",
            )),
        };
        *self.locked_manifold_mut() = locked;
        res
    }
}

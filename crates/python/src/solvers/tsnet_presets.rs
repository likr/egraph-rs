//! Preset constructor builders and pure LR/kNN helpers for `TsNetSolver`.

use egraph::core::{Layout2d, Layout3d, LayoutNd, ManifoldLayout2d};
use egraph::layout::{
    TsNetConfig, TsNetSolver, l_tsnet_knn_params as layout_l_tsnet_knn_params,
    tsnet_linear_lr as layout_tsnet_linear_lr,
    tsnet_stability_capped_stage_lr as layout_tsnet_stability_capped_stage_lr,
};
use egraph::neighborhood::{
    Hop2Budget, OneHopWeightingMode, RowNormalized12HopConfig, TwoHopSamplingMode,
    TwoHopScoringMode, TwoHopWeightingMode,
};
use pyo3::prelude::*;

use crate::csr_graph::PyGraph;
use crate::enums::{PyTargetKind, PyTsNetBackend, PyTwoHopScoringMode, PyTwoHopWeightingMode};
use crate::errors::core_error_to_py;
use crate::ffi_convert::{ScalarDtype, StrictF64, StrictUsize};
use crate::neighborhood::PyBridgeCompConfig;
use crate::pluggable_policies::{PyHop2Budget, PyOneHopWeightingMode};

use super::tsnet::PyTsNetSolver;
use super::tsnet_config::{
    ResolvedTsNetBackend, TsNetStageOpts, apply_stage_annealing_overrides,
    build_tsnet_config_and_backend, resolve_stage_two_hop_caps,
};
use super::tsnet_inner::TsNetInner;

macro_rules! tsnet_preset_opts {
    ($si:expr, $var_stages:expr, $ex:expr, $lc1:expr, $lc2:expr, $lr2:expr, $lc3:expr, $lr3:expr, $lr:expr, $jp:expr, $mom:expr, $eps:expr, $flf:expr, $th:expr, $iv:expr, $ord:expr, $ming:expr, $maxg:expr, $gp:expr, $sp:expr, $kc:expr, $mls:expr, $lws:expr, $msn:expr, $ag:expr, $ek:expr, $kct:expr, $cec:expr, $s3d:expr, $ap:expr, $pol:expr, $aa:expr, $es:expr, $rd:expr, $bo:expr, $seed:expr) => {
        super::tsnet_config::TsNetStageOpts {
            stage_iterations: $si,
            allow_variable_stages: $var_stages,
            exaggeration: $ex.map(|v| v.0),
            lambda_c_stage1: $lc1.map(|v| v.0),
            lambda_c_stage2: $lc2.map(|v| v.0),
            lambda_r_stage2: $lr2.map(|v| v.0),
            lambda_c_stage3: $lc3.map(|v| v.0),
            lambda_r_stage3: $lr3.map(|v| v.0),
            learning_rate: $lr.map(|v| v.0),
            jacobi_precondition: $jp,
            momentum: $mom.map(|v| v.0),
            epsilon_r: $eps.map(|v| v.0),
            final_lr_floor: $flf.map(|v| v.0),
            theta: $th.0,
            intervals: $iv.0,
            interpolation_order: $ord.map(|v| v.0),
            min_grid_dim: $ming.0,
            max_grid_dim: $maxg.0,
            grid_policy: $gp.map(|p| p.inner),
            softening_policy: $sp.map(|p| p.inner),
            kernel_compensation: $kc.map(|p| p.inner),
            min_lambda_sum: $mls.map(|v| v.0),
            lr_warmup_steps: $lws.map(|v| v.0),
            max_step_norm: Some($msn.map(|v| v.0)),
            adaptive_gains: Some($ag),
            entropy_kernel: $ek.map(|k| k.to_core()),
            kernel_cache_tolerance: $kct.0,
            continuous_exag_cosine: $cec,
            stage3_decay_tether_to_zero: $s3d,
            accel_policy: $ap.map(|p| p.inner),
            polish_config: $pol.map(|p| p.inner),
            amari_alpha: $aa.map(|v| v.0),
            exaggeration_schedule: $es.map(|p| p.inner),
            release_damping: $rd.map(|p| p.inner),
            backend_opts: $bo,
            seed: $seed.0,
        }
    };
}

#[allow(clippy::too_many_arguments)]
fn build_rn_preset_common(
    py: Python<'_>,
    graph: &PyGraph,
    base_cfg: TsNetConfig,
    default_hop2_budget: Hop2Budget,
    w2: Option<StrictF64>,
    max_2hop_per_node: Option<StrictUsize>,
    stage_two_hop_caps: Option<&Bound<'_, PyAny>>,
    hop2_budget: Option<PyHop2Budget>,
    one_hop_weighting: Option<PyOneHopWeightingMode>,
    two_hop_scoring: Option<PyTwoHopScoringMode>,
    two_hop_weighting: Option<PyTwoHopWeightingMode>,
    use_2hop_path_scores: bool,
    bridge_comp: Option<PyBridgeCompConfig>,
    stage_w2: Option<&Bound<'_, PyAny>>,
    stage_hop2_budgets: Option<&Bound<'_, PyAny>>,
    target: PyTargetKind,
    backend: Option<PyTsNetBackend>,
    opts: TsNetStageOpts<'_, '_>,
    dtype: ScalarDtype,
) -> PyResult<PyTsNetSolver> {
    let (mut cfg, resolved) = build_tsnet_config_and_backend(
        base_cfg, target, backend, None, None, None, None, None, None, None, opts,
    )?;
    let max_2hop_val =
        resolve_stage_two_hop_caps(&mut cfg, max_2hop_per_node.map(|v| v.0), stage_two_hop_caps)?;
    if w2.is_some() && stage_w2.is_none_or(|obj| obj.is_none()) {
        for stage in &mut cfg.stages {
            stage.w2 = None;
        }
    }
    if hop2_budget.is_some() && stage_hop2_budgets.is_none_or(|obj| obj.is_none()) {
        for stage in &mut cfg.stages {
            stage.hop2_budget = None;
        }
    }
    apply_stage_annealing_overrides(&mut cfg, stage_w2, stage_hop2_budgets)?;
    cfg.validate().map_err(core_error_to_py)?;
    let rn_cfg = RowNormalized12HopConfig::new()
        .with_w2(w2.map_or(0.5, |v| v.0))
        .with_max_2hop_per_node(max_2hop_val)
        .with_coarse_max_2hop_per_node(cfg.coarse_max_2hop_per_node)
        .with_sampling_mode(TwoHopSamplingMode::TwoStepRandomWalk)
        .with_hop2_budget(hop2_budget.map_or(default_hop2_budget, |b| b.inner))
        .with_onehop_weighting(one_hop_weighting.map_or(OneHopWeightingMode::Uniform, |m| m.inner))
        .with_twohop_scoring(
            two_hop_scoring.map_or(TwoHopScoringMode::UnnormalizedLogDegree, |m| m.to_core()),
        )
        .with_twohop_weighting(
            two_hop_weighting.map_or(TwoHopWeightingMode::Uniform, |m| m.to_core()),
        )
        .with_use_2hop_path_scores(use_2hop_path_scores)
        .with_bridge_comp(bridge_comp.map(|b| b.inner))
        .with_seed(cfg.seed);
    let g = graph.inner();
    let inner = dispatch_tsnet_ctor!(py, resolved, dtype, |b, S| {
        S::from_graph_row_normalized_with_config_and_backend(&*g, &rn_cfg, cfg, b)
    })?;
    Ok(PyTsNetSolver::from_inner(inner))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_rn_tsnet(
    py: Python<'_>,
    graph: &PyGraph,
    w2: StrictF64,
    max_2hop_per_node: Option<StrictUsize>,
    stage_two_hop_caps: Option<&Bound<'_, PyAny>>,
    hop2_budget: Option<PyHop2Budget>,
    one_hop_weighting: Option<PyOneHopWeightingMode>,
    two_hop_scoring: Option<PyTwoHopScoringMode>,
    two_hop_weighting: Option<PyTwoHopWeightingMode>,
    use_2hop_path_scores: bool,
    bridge_comp: Option<PyBridgeCompConfig>,
    stage_w2: Option<&Bound<'_, PyAny>>,
    stage_hop2_budgets: Option<&Bound<'_, PyAny>>,
    target: PyTargetKind,
    backend: Option<PyTsNetBackend>,
    opts: TsNetStageOpts<'_, '_>,
    dtype: ScalarDtype,
) -> PyResult<PyTsNetSolver> {
    let n = graph.inner().num_nodes();
    build_rn_preset_common(
        py,
        graph,
        TsNetConfig::rn_tsnet(n),
        Hop2Budget::Uncapped,
        Some(w2),
        max_2hop_per_node,
        stage_two_hop_caps,
        hop2_budget,
        one_hop_weighting,
        two_hop_scoring,
        two_hop_weighting,
        use_2hop_path_scores,
        bridge_comp,
        stage_w2,
        stage_hop2_budgets,
        target,
        backend,
        opts,
        dtype,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_rn_tsnet_fast(
    py: Python<'_>,
    graph: &PyGraph,
    w2: StrictF64,
    max_2hop_per_node: Option<StrictUsize>,
    stage_two_hop_caps: Option<&Bound<'_, PyAny>>,
    hop2_budget: Option<PyHop2Budget>,
    two_hop_weighting: Option<PyTwoHopWeightingMode>,
    bridge_comp: Option<PyBridgeCompConfig>,
    stage_w2: Option<&Bound<'_, PyAny>>,
    stage_hop2_budgets: Option<&Bound<'_, PyAny>>,
    target: PyTargetKind,
    backend: Option<PyTsNetBackend>,
    opts: TsNetStageOpts<'_, '_>,
    dtype: ScalarDtype,
) -> PyResult<PyTsNetSolver> {
    let n = graph.inner().num_nodes();
    build_rn_preset_common(
        py,
        graph,
        TsNetConfig::rn_tsnet_fast(n),
        Hop2Budget::Uncapped,
        Some(w2),
        max_2hop_per_node,
        stage_two_hop_caps,
        hop2_budget,
        None,
        None,
        two_hop_weighting,
        false,
        bridge_comp,
        stage_w2,
        stage_hop2_budgets,
        target,
        backend,
        opts,
        dtype,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_rn_tsnet_balanced(
    py: Python<'_>,
    graph: &PyGraph,
    w2: Option<StrictF64>,
    max_2hop_per_node: Option<StrictUsize>,
    stage_two_hop_caps: Option<&Bound<'_, PyAny>>,
    hop2_budget: Option<PyHop2Budget>,
    two_hop_weighting: Option<PyTwoHopWeightingMode>,
    bridge_comp: Option<PyBridgeCompConfig>,
    stage_w2: Option<&Bound<'_, PyAny>>,
    stage_hop2_budgets: Option<&Bound<'_, PyAny>>,
    target: PyTargetKind,
    backend: Option<PyTsNetBackend>,
    opts: TsNetStageOpts<'_, '_>,
    dtype: ScalarDtype,
) -> PyResult<PyTsNetSolver> {
    let n = graph.inner().num_nodes();
    build_rn_preset_common(
        py,
        graph,
        TsNetConfig::rn_tsnet_balanced(n),
        Hop2Budget::Capped { alpha: 0.75 },
        w2,
        max_2hop_per_node,
        stage_two_hop_caps,
        hop2_budget,
        None,
        None,
        two_hop_weighting,
        false,
        bridge_comp,
        stage_w2,
        stage_hop2_budgets,
        target,
        backend,
        opts,
        dtype,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_rn_tsnet_drng(
    py: Python<'_>,
    graph: &PyGraph,
    w2: Option<StrictF64>,
    max_2hop_per_node: Option<StrictUsize>,
    stage_two_hop_caps: Option<&Bound<'_, PyAny>>,
    hop2_budget: Option<PyHop2Budget>,
    two_hop_weighting: Option<PyTwoHopWeightingMode>,
    bridge_comp: Option<PyBridgeCompConfig>,
    stage_w2: Option<&Bound<'_, PyAny>>,
    stage_hop2_budgets: Option<&Bound<'_, PyAny>>,
    target: PyTargetKind,
    backend: Option<PyTsNetBackend>,
    opts: TsNetStageOpts<'_, '_>,
    dtype: ScalarDtype,
) -> PyResult<PyTsNetSolver> {
    let n = graph.inner().num_nodes();
    build_rn_preset_common(
        py,
        graph,
        TsNetConfig::rn_tsnet_drng(n),
        Hop2Budget::Capped { alpha: 0.50 },
        w2,
        max_2hop_per_node,
        stage_two_hop_caps,
        hop2_budget,
        None,
        None,
        two_hop_weighting,
        false,
        bridge_comp,
        stage_w2,
        stage_hop2_budgets,
        target,
        backend,
        opts,
        dtype,
    )
}

pub(super) fn build_graph_tsne(
    py: Python<'_>,
    graph: &PyGraph,
    target: PyTargetKind,
    backend: Option<PyTsNetBackend>,
    opts: TsNetStageOpts<'_, '_>,
    dtype: ScalarDtype,
) -> PyResult<PyTsNetSolver> {
    let n = graph.inner().num_nodes();
    let (cfg, resolved) = build_tsnet_config_and_backend(
        TsNetConfig::graph_tsne(n),
        target,
        backend,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        opts,
    )?;
    let g = graph.inner();
    let inner = dispatch_tsnet_ctor!(py, resolved, dtype, |b, S| {
        S::graph_tsne_with_backend(&*g, cfg, b)
    })?;
    Ok(PyTsNetSolver::from_inner(inner))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_l_tsnet(
    py: Python<'_>,
    graph: &PyGraph,
    k: StrictUsize,
    uniform_perplexity: StrictF64,
    target: PyTargetKind,
    backend: Option<PyTsNetBackend>,
    opts: TsNetStageOpts<'_, '_>,
    dtype: ScalarDtype,
) -> PyResult<PyTsNetSolver> {
    let (cfg, resolved) = build_tsnet_config_and_backend(
        TsNetConfig::l_tsnet(),
        target,
        backend,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        opts,
    )?;
    let g = graph.inner();
    let (k_val, u_perp) = (k.0, uniform_perplexity.0);
    let inner = dispatch_tsnet_ctor!(py, resolved, dtype, |b, S| {
        S::l_tsnet_with_backend(&*g, k_val, u_perp, cfg, b)
    })?;
    Ok(PyTsNetSolver::from_inner(inner))
}

/// Pure application-side helper computing node-scaled tsNET learning rate `max(min_lr, num_nodes / divisor)`.
#[pyfunction]
#[pyo3(
    signature = (num_nodes, *, divisor = StrictF64(3.0), min_lr = StrictF64(10.0)),
    text_signature = "(num_nodes, *, divisor=3.0, min_lr=10.0)"
)]
fn tsnet_linear_lr(num_nodes: StrictUsize, divisor: StrictF64, min_lr: StrictF64) -> PyResult<f64> {
    if !divisor.0.is_finite() || divisor.0 <= 0.0 {
        return Err(crate::errors::invalid_input_err(
            "divisor must be finite and > 0.0",
        ));
    }
    if !min_lr.0.is_finite() || min_lr.0 <= 0.0 {
        return Err(crate::errors::invalid_input_err(
            "min_lr must be finite and > 0.0",
        ));
    }
    Ok(layout_tsnet_linear_lr(num_nodes.0, divisor.0, min_lr.0))
}

/// Pure application-side helper computing stability-capped learning rate for a `TsNetStage`.
#[pyfunction]
#[pyo3(
    signature = (stage, num_nodes, base_lr, *, default_momentum = StrictF64(0.8), min_lambda_sum = StrictF64(1e-12)),
    text_signature = "(stage, num_nodes, base_lr, *, default_momentum=0.8, min_lambda_sum=1e-12)"
)]
fn tsnet_stability_capped_stage_lr(
    stage: &super::fit_field_stats::PyTsNetStage,
    num_nodes: StrictUsize,
    base_lr: StrictF64,
    default_momentum: StrictF64,
    min_lambda_sum: StrictF64,
) -> PyResult<f64> {
    if !base_lr.0.is_finite() || base_lr.0 <= 0.0 {
        return Err(crate::errors::invalid_input_err(
            "base_lr must be finite and > 0.0",
        ));
    }
    if !default_momentum.0.is_finite() || !(0.0..1.0).contains(&default_momentum.0) {
        return Err(crate::errors::invalid_input_err(
            "default_momentum must be finite and in [0.0, 1.0)",
        ));
    }
    if !min_lambda_sum.0.is_finite() || min_lambda_sum.0 <= 0.0 {
        return Err(crate::errors::invalid_input_err(
            "min_lambda_sum must be finite and > 0.0",
        ));
    }
    Ok(layout_tsnet_stability_capped_stage_lr(
        &stage.inner,
        num_nodes.0,
        base_lr.0,
        default_momentum.0,
        min_lambda_sum.0,
    ))
}

/// Pure application-side helper returning canonical `(k, uniform_perplexity)` for `L-tsNET` on `num_nodes`.
#[pyfunction]
#[pyo3(signature = (num_nodes), text_signature = "(num_nodes)")]
fn l_tsnet_knn_params(num_nodes: StrictUsize) -> PyResult<(usize, f64)> {
    layout_l_tsnet_knn_params(num_nodes.0).map_err(core_error_to_py)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(tsnet_linear_lr, m)?)?;
    m.add_function(wrap_pyfunction!(tsnet_stability_capped_stage_lr, m)?)?;
    m.add_function(wrap_pyfunction!(l_tsnet_knn_params, m)?)?;
    Ok(())
}

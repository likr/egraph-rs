//! Row-normalized and conformal `TsNetSolver` constructor builders.

use std::sync::Arc;

use egraph::core::{Layout2d, Layout3d, LayoutNd, ManifoldLayout2d};
use egraph::layout::{TsNetConfig, TsNetSolver, TsNetStage};
use egraph::neighborhood::{
    Hop2Budget, OneHopWeightingMode, RowNormalized12HopConfig, TwoHopScoringMode,
    TwoHopWeightingMode,
};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

use crate::csr_graph::PyGraph;
use crate::enums::{
    PyTargetKind, PyTsNetBackend, PyTwoHopSamplingMode, PyTwoHopScoringMode, PyTwoHopWeightingMode,
};
use crate::errors::{core_error_to_py, invalid_input_err};
use crate::ffi_convert::{ScalarDtype, StrictF64, StrictUsize, is_non_sequence_container};
use crate::neighborhood::PyBridgeCompConfig;
use crate::pluggable_policies::{PyHop2Budget, PyOneHopWeightingMode};

use super::fit_field_stats::PyTsNetStage;
use super::tsnet::PyTsNetSolver;
use super::tsnet_config::{
    ResolvedTsNetBackend, TsNetStageOpts, apply_stage_annealing_overrides,
    build_tsnet_config_and_backend, resolve_stage_two_hop_caps,
};
use super::tsnet_conformal::{PyFieldRepulsionKernel, PyUnifiedMetricAnchor};
use super::tsnet_inner::TsNetInner;

pub(super) fn parse_tsnet_stages(stages: &Bound<'_, PyAny>) -> PyResult<Vec<TsNetStage>> {
    if is_non_sequence_container(stages) {
        return Err(PyTypeError::new_err(
            "stages must be a sequence or iterable of TsNetStage",
        ));
    }
    let iter = stages
        .try_iter()
        .map_err(|_| PyTypeError::new_err("stages must be a sequence or iterable of TsNetStage"))?;
    let mut stage_vec: Vec<TsNetStage> = Vec::new();
    for item_res in iter {
        let item = item_res?;
        let st = item
            .extract::<PyTsNetStage>()
            .map_err(|_| PyTypeError::new_err("stages entries must be TsNetStage instances"))?;
        stage_vec.push(st.inner);
    }
    Ok(stage_vec)
}

#[allow(clippy::too_many_arguments)]
fn build_rn_12hop_config(
    w2: f64,
    max_2hop_val: Option<usize>,
    coarse_max_2hop_per_node: Option<usize>,
    mode: PyTwoHopSamplingMode,
    max_bridge_degree: Option<StrictUsize>,
    degree_beta: f64,
    deg_decay: f64,
    hop2_budget: Option<PyHop2Budget>,
    one_hop_weighting: Option<PyOneHopWeightingMode>,
    two_hop_scoring: Option<PyTwoHopScoringMode>,
    two_hop_weighting: Option<PyTwoHopWeightingMode>,
    use_2hop_path_scores: bool,
    bridge_comp: Option<PyBridgeCompConfig>,
    seed: u64,
) -> RowNormalized12HopConfig {
    RowNormalized12HopConfig::new()
        .with_w2(w2)
        .with_max_2hop_per_node(max_2hop_val)
        .with_coarse_max_2hop_per_node(coarse_max_2hop_per_node)
        .with_sampling_mode(mode.to_core())
        .with_max_bridge_degree(max_bridge_degree.map(|v| v.0))
        .with_degree_beta(degree_beta)
        .with_deg_decay(deg_decay)
        .with_hop2_budget(hop2_budget.map_or(Hop2Budget::Uncapped, |b| b.inner))
        .with_onehop_weighting(one_hop_weighting.map_or(OneHopWeightingMode::Uniform, |m| m.inner))
        .with_twohop_scoring(
            two_hop_scoring.map_or(TwoHopScoringMode::UnnormalizedLogDegree, |m| m.to_core()),
        )
        .with_twohop_weighting(
            two_hop_weighting.map_or(TwoHopWeightingMode::Uniform, |m| m.to_core()),
        )
        .with_use_2hop_path_scores(use_2hop_path_scores)
        .with_bridge_comp(bridge_comp.map(|b| b.inner))
        .with_seed(seed)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_from_graph_row_normalized(
    py: Python<'_>,
    graph: &PyGraph,
    w2: StrictF64,
    max_2hop_per_node: Option<StrictUsize>,
    stage_two_hop_caps: Option<&Bound<'_, PyAny>>,
    degree_beta: StrictF64,
    deg_decay: StrictF64,
    mode: PyTwoHopSamplingMode,
    max_bridge_degree: Option<StrictUsize>,
    hop2_budget: Option<PyHop2Budget>,
    one_hop_weighting: Option<PyOneHopWeightingMode>,
    two_hop_scoring: Option<PyTwoHopScoringMode>,
    two_hop_weighting: Option<PyTwoHopWeightingMode>,
    use_2hop_path_scores: bool,
    bridge_comp: Option<PyBridgeCompConfig>,
    stage_w2: Option<&Bound<'_, PyAny>>,
    stage_hop2_budgets: Option<&Bound<'_, PyAny>>,
    metric_anchor: Option<&PyUnifiedMetricAnchor>,
    target: PyTargetKind,
    backend: Option<PyTsNetBackend>,
    opts: TsNetStageOpts<'_, '_>,
    dtype: ScalarDtype,
) -> PyResult<PyTsNetSolver> {
    let (mut cfg, resolved) = build_tsnet_config_and_backend(
        TsNetConfig::default(),
        target,
        backend,
        None,
        None,
        None,
        None,
        None,
        None,
        Some(false),
        opts,
    )?;
    let max_2hop_val =
        resolve_stage_two_hop_caps(&mut cfg, max_2hop_per_node.map(|v| v.0), stage_two_hop_caps)?;
    apply_stage_annealing_overrides(&mut cfg, stage_w2, stage_hop2_budgets)?;
    cfg.validate().map_err(core_error_to_py)?;
    let rn_cfg = build_rn_12hop_config(
        w2.0,
        max_2hop_val,
        cfg.coarse_max_2hop_per_node,
        mode,
        max_bridge_degree,
        degree_beta.0,
        deg_decay.0,
        hop2_budget,
        one_hop_weighting,
        two_hop_scoring,
        two_hop_weighting,
        use_2hop_path_scores,
        bridge_comp,
        cfg.seed,
    );
    let g = graph.inner();
    let anchor_opt = metric_anchor.map(|a| Arc::clone(&a.inner));
    let inner = dispatch_tsnet_ctor!(py, resolved, dtype, |b, S| {
        if let Some(anchor) = anchor_opt {
            S::from_graph_row_normalized_with_config_shared_conformal_and_backend(
                &*g, &rn_cfg, cfg, anchor, b,
            )
        } else {
            S::from_graph_row_normalized_with_config_and_backend(&*g, &rn_cfg, cfg, b)
        }
    })?;
    Ok(PyTsNetSolver::from_inner(inner))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_from_graph_row_normalized_conformal(
    py: Python<'_>,
    graph: &PyGraph,
    metric_anchor: &PyUnifiedMetricAnchor,
    stages: Option<&Bound<'_, PyAny>>,
    w2: StrictF64,
    max_2hop_per_node: Option<StrictUsize>,
    stage_two_hop_caps: Option<&Bound<'_, PyAny>>,
    degree_beta: StrictF64,
    deg_decay: StrictF64,
    mode: PyTwoHopSamplingMode,
    max_bridge_degree: Option<StrictUsize>,
    hop2_budget: Option<PyHop2Budget>,
    one_hop_weighting: Option<PyOneHopWeightingMode>,
    two_hop_scoring: Option<PyTwoHopScoringMode>,
    two_hop_weighting: Option<PyTwoHopWeightingMode>,
    use_2hop_path_scores: bool,
    bridge_comp: Option<PyBridgeCompConfig>,
    stage_w2: Option<&Bound<'_, PyAny>>,
    stage_hop2_budgets: Option<&Bound<'_, PyAny>>,
    repulsion_kernel: Option<&PyFieldRepulsionKernel>,
    final_lr_floor: StrictF64,
    alpha_update_interval: StrictUsize,
    target: PyTargetKind,
    backend: Option<PyTsNetBackend>,
    mut opts: TsNetStageOpts<'_, '_>,
    dtype: ScalarDtype,
) -> PyResult<PyTsNetSolver> {
    let stage_vec = match stages {
        Some(obj) if !obj.is_none() => {
            if opts.stage_iterations.is_some_and(|si| !si.is_none()) {
                return Err(invalid_input_err(
                    "pass either stages or stage_iterations, not both",
                ));
            }
            if opts.exaggeration.is_some()
                || opts.lambda_c_stage1.is_some()
                || opts.lambda_c_stage2.is_some()
                || opts.lambda_c_stage3.is_some()
                || opts.lambda_r_stage3.is_some()
            {
                return Err(invalid_input_err(
                    "pass either stages or per-stage exaggeration/lambda overrides, not both",
                ));
            }
            Some(parse_tsnet_stages(obj)?)
        }
        _ => None,
    };
    opts.final_lr_floor = Some(final_lr_floor.0);
    let (mut cfg, resolved) = build_tsnet_config_and_backend(
        TsNetConfig::default(),
        target,
        backend,
        None,
        None,
        None,
        None,
        None,
        None,
        Some(false),
        opts,
    )?;
    if let Some(sv) = stage_vec {
        cfg = cfg.with_stages(sv);
    }
    cfg = cfg.with_alpha_update_interval(alpha_update_interval.0);
    if let Some(kernel) = repulsion_kernel {
        cfg = cfg.with_repulsion_kernel(kernel.inner);
    }
    let max_2hop_val =
        resolve_stage_two_hop_caps(&mut cfg, max_2hop_per_node.map(|v| v.0), stage_two_hop_caps)?;
    apply_stage_annealing_overrides(&mut cfg, stage_w2, stage_hop2_budgets)?;
    cfg.validate().map_err(core_error_to_py)?;
    let rn_cfg = build_rn_12hop_config(
        w2.0,
        max_2hop_val,
        cfg.coarse_max_2hop_per_node,
        mode,
        max_bridge_degree,
        degree_beta.0,
        deg_decay.0,
        hop2_budget,
        one_hop_weighting,
        two_hop_scoring,
        two_hop_weighting,
        use_2hop_path_scores,
        bridge_comp,
        cfg.seed,
    );
    let g = graph.inner();
    let anchor = Arc::clone(&metric_anchor.inner);
    let inner = dispatch_tsnet_ctor!(py, resolved, dtype, |b, S| {
        S::from_graph_row_normalized_with_config_shared_conformal_and_backend(
            &*g, &rn_cfg, cfg, anchor, b,
        )
    })?;
    Ok(PyTsNetSolver::from_inner(inner))
}

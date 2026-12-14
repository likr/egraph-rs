//! Constructor builders for `TsNetSolver` enforcing explicit target, backend, and pluggable affinity policies.

use egraph::core::{Layout2d, Layout3d, LayoutNd, ManifoldLayout2d};
use egraph::layout::{TsNetConfig, TsNetSolver, TsNetStage};
use egraph::neighborhood::{
    Hop2Budget, OneHopWeightingMode, RowNormalized12HopConfig, TwoHopScoringMode,
};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

use crate::array_extract::extract_perplexities;
use crate::csr_graph::PyGraph;
use crate::enums::{
    PyEntropyKernel, PyTargetKind, PyTsNetBackend, PyTwoHopSamplingMode, PyTwoHopScoringMode,
};
use crate::errors::core_error_to_py;
use crate::ffi_convert::{
    ScalarDtype, StrictF64, StrictU64, StrictUsize, is_non_sequence_container,
};
use crate::neighborhood::{PyKnnGraph, PySparseProbabilities};
use crate::pivot_distance_extract::extract_f32_1d;
use crate::pluggable_policies::{
    PyHop2Budget, PyIbFftGridPolicy, PyKernelSofteningPolicy, PyOneHopWeightingMode,
};

use super::fit_field_stats::PyTsNetStage;
use super::tsnet::PyTsNetSolver;
use super::tsnet_config::{
    ResolvedTsNetBackend, TsNetBackendOpts, TsNetStageOpts, apply_stage_annealing_overrides,
    build_tsnet_config_and_backend, resolve_stage_two_hop_caps,
};
use super::tsnet_conformal::{PyFieldRepulsionKernel, PyUnifiedMetricAnchor};
use super::tsnet_inner::TsNetInner;

macro_rules! tsnet_backend_opts {
    ($mz:expr, $emd:expr, $qmd:expr, $cds:expr) => {
        super::tsnet_config::TsNetBackendOpts {
            min_total_z: $mz.0,
            entropy_min_dist: $emd.0,
            quadtree_max_depth: $qmd.0,
            coincident_dist_sq: $cds.0,
        }
    };
}

macro_rules! tsnet_stage_opts {
    ($si:expr, $var_stages:expr, $ex:expr, $lc1:expr, $lc2:expr, $lc3:expr, $lr3:expr, $lr:expr, $jp:expr, $mom:expr, $eps:expr, $th:expr, $iv:expr, $ord:expr, $ming:expr, $maxg:expr, $gp:expr, $sp:expr, $mls:expr, $lws:expr, $msn:expr, $ag:expr, $ek:expr, $kct:expr, $cec:expr, $s3d:expr, $bo:expr, $seed:expr) => {
        super::tsnet_config::TsNetStageOpts {
            stage_iterations: $si,
            allow_variable_stages: $var_stages,
            exaggeration: Some($ex.0),
            lambda_c_stage1: Some($lc1.0),
            lambda_c_stage2: Some($lc2.0),
            lambda_r_stage2: None,
            lambda_c_stage3: Some($lc3.0),
            lambda_r_stage3: Some($lr3.0),
            learning_rate: Some($lr.0),
            jacobi_precondition: Some($jp),
            momentum: Some($mom.0),
            epsilon_r: Some($eps.0),
            final_lr_floor: None,
            theta: $th.0,
            intervals: $iv.0,
            interpolation_order: $ord.map(|v| v.0),
            min_grid_dim: $ming.0,
            max_grid_dim: $maxg.0,
            grid_policy: $gp.map(|p| p.inner),
            softening_policy: $sp.map(|p| p.inner),
            min_lambda_sum: Some($mls.0),
            lr_warmup_steps: $lws.map(|v| v.0),
            max_step_norm: Some($msn.map(|v| v.0)),
            adaptive_gains: Some($ag),
            entropy_kernel: $ek.map(|k| k.to_core()),
            kernel_cache_tolerance: $kct.0,
            continuous_exag_cosine: Some($cec),
            stage3_decay_tether_to_zero: Some($s3d),
            backend_opts: $bo,
            seed: $seed.0,
        }
    };
}

macro_rules! tsnet_call {
    ($f:ident $(, $arg:expr)*) => {
        $f($($arg),*)
    };
}

macro_rules! dispatch_tsnet_ctor {
    ($py:expr, $resolved:expr, $dtype:expr, |$b:ident, $solver_ty:ident| $call:expr) => {
        $py.detach(|| match ($resolved, $dtype) {
            (ResolvedTsNetBackend::L2($b), ScalarDtype::F64) => {
                type $solver_ty = TsNetSolver<Layout2d<f64>, egraph::layout::TsNetBackend2d>;
                $call.map(TsNetInner::L2F64)
            }
            (ResolvedTsNetBackend::L2($b), ScalarDtype::F32) => {
                type $solver_ty = TsNetSolver<Layout2d<f32>, egraph::layout::TsNetBackend2d>;
                $call.map(TsNetInner::L2F32)
            }
            (ResolvedTsNetBackend::L3($b), ScalarDtype::F64) => {
                type $solver_ty = TsNetSolver<Layout3d<f64>, egraph::layout::TsNetBackend3d>;
                $call.map(TsNetInner::L3F64)
            }
            (ResolvedTsNetBackend::L3($b), ScalarDtype::F32) => {
                type $solver_ty = TsNetSolver<Layout3d<f32>, egraph::layout::TsNetBackend3d>;
                $call.map(TsNetInner::L3F32)
            }
            (ResolvedTsNetBackend::Nd($b), ScalarDtype::F64) => {
                type $solver_ty = TsNetSolver<LayoutNd<f64>, egraph::layout::neighbor::Exact>;
                $call.map(TsNetInner::NdF64)
            }
            (ResolvedTsNetBackend::Nd($b), ScalarDtype::F32) => {
                type $solver_ty = TsNetSolver<LayoutNd<f32>, egraph::layout::neighbor::Exact>;
                $call.map(TsNetInner::NdF32)
            }
            (ResolvedTsNetBackend::M2($b), ScalarDtype::F64) => {
                type $solver_ty =
                    TsNetSolver<ManifoldLayout2d<f64>, egraph::layout::neighbor::Exact>;
                $call.map(TsNetInner::M2F64)
            }
            (ResolvedTsNetBackend::M2($b), ScalarDtype::F32) => {
                type $solver_ty =
                    TsNetSolver<ManifoldLayout2d<f32>, egraph::layout::neighbor::Exact>;
                $call.map(TsNetInner::M2F32)
            }
        })
        .map_err(core_error_to_py)
    };
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_pure_2hop(
    py: Python<'_>,
    graph: &PyGraph,
    target: PyTargetKind,
    backend: Option<PyTsNetBackend>,
    perplexity_c: StrictF64,
    min_perplexity: StrictF64,
    max_perplexity: StrictF64,
    power: StrictF64,
    sigma_iters: StrictUsize,
    sigma_tolerance: StrictF64,
    row_normalize: bool,
    opts: TsNetStageOpts<'_, '_>,
    dtype: ScalarDtype,
) -> PyResult<PyTsNetSolver> {
    let (cfg, resolved) = build_tsnet_config_and_backend(
        TsNetConfig::pure_2hop(),
        target,
        backend,
        Some(perplexity_c.0),
        Some(min_perplexity.0),
        Some(max_perplexity.0),
        Some(power.0),
        Some(sigma_iters.0),
        Some(sigma_tolerance.0),
        Some(row_normalize),
        opts,
    )?;
    let g = graph.inner();
    let inner = dispatch_tsnet_ctor!(py, resolved, dtype, |b, S| {
        S::from_graph_pure_2hop_with_backend(&*g, cfg, b)
    })?;
    Ok(PyTsNetSolver::from_inner(inner))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_from_knn(
    py: Python<'_>,
    knn: &PyKnnGraph,
    perplexities: Option<&Bound<'_, PyAny>>,
    uniform_perplexity: StrictF64,
    target: PyTargetKind,
    backend: Option<PyTsNetBackend>,
    power: StrictF64,
    sigma_iters: StrictUsize,
    sigma_tolerance: StrictF64,
    row_normalize: bool,
    opts: TsNetStageOpts<'_, '_>,
    dtype: ScalarDtype,
) -> PyResult<PyTsNetSolver> {
    let (cfg, resolved) = build_tsnet_config_and_backend(
        TsNetConfig::default(),
        target,
        backend,
        None,
        None,
        None,
        Some(power.0),
        Some(sigma_iters.0),
        Some(sigma_tolerance.0),
        Some(row_normalize),
        opts,
    )?;
    let knn_ref = knn.inner();
    let perps_opt = match perplexities {
        Some(obj) if !obj.is_none() => Some(extract_perplexities(obj, knn_ref.num_nodes())?),
        _ => None,
    };
    let u_perp = uniform_perplexity.0;
    let inner = dispatch_tsnet_ctor!(py, resolved, dtype, |b, S| {
        S::from_knn_with_backend(knn_ref, perps_opt.as_deref(), u_perp, cfg, b)
    })?;
    Ok(PyTsNetSolver::from_inner(inner))
}

pub(super) fn build_from_probabilities(
    py: Python<'_>,
    probs: &PySparseProbabilities,
    target: PyTargetKind,
    backend: Option<PyTsNetBackend>,
    opts: TsNetStageOpts<'_, '_>,
    dtype: ScalarDtype,
) -> PyResult<PyTsNetSolver> {
    let (cfg, resolved) = build_tsnet_config_and_backend(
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
    let probs_owned = probs.inner().clone();
    let inner = dispatch_tsnet_ctor!(py, resolved, dtype, |b, S| {
        S::from_probabilities_with_backend(probs_owned, cfg, b)
    })?;
    Ok(PyTsNetSolver::from_inner(inner))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_from_probabilities_with_stages(
    py: Python<'_>,
    probs: &PySparseProbabilities,
    stages: &Bound<'_, PyAny>,
    edge_tether: Option<&Bound<'_, PyAny>>,
    metric_anchor: Option<&PyUnifiedMetricAnchor>,
    repulsion_kernel: Option<&PyFieldRepulsionKernel>,
    final_lr_floor: StrictF64,
    alpha_update_interval: StrictUsize,
    target: PyTargetKind,
    backend: Option<PyTsNetBackend>,
    learning_rate: StrictF64,
    jacobi_precondition: bool,
    momentum: StrictF64,
    epsilon_r: StrictF64,
    theta: StrictF64,
    intervals: StrictUsize,
    interpolation_order: Option<usize>,
    min_grid_dim: StrictUsize,
    max_grid_dim: StrictUsize,
    grid_policy: Option<PyIbFftGridPolicy>,
    softening_policy: Option<PyKernelSofteningPolicy>,
    min_lambda_sum: StrictF64,
    lr_warmup_steps: Option<StrictUsize>,
    max_step_norm: Option<StrictF64>,
    adaptive_gains: bool,
    entropy_kernel: Option<PyEntropyKernel>,
    kernel_cache_tolerance: StrictF64,
    continuous_exag_cosine: bool,
    stage3_decay_tether_to_zero: bool,
    backend_opts: TsNetBackendOpts,
    seed: StrictU64,
    dtype: ScalarDtype,
) -> PyResult<PyTsNetSolver> {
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
    let tether_vec = match edge_tether {
        Some(obj) if !obj.is_none() => Some(extract_f32_1d(obj, "edge_tether")?),
        _ => None,
    };
    let anchor_opt = metric_anchor.map(|a| a.inner.clone());
    let opts = TsNetStageOpts {
        stage_iterations: None,
        allow_variable_stages: false,
        exaggeration: None,
        lambda_c_stage1: None,
        lambda_c_stage2: None,
        lambda_r_stage2: None,
        lambda_c_stage3: None,
        lambda_r_stage3: None,
        learning_rate: Some(learning_rate.0),
        jacobi_precondition: Some(jacobi_precondition),
        momentum: Some(momentum.0),
        epsilon_r: Some(epsilon_r.0),
        final_lr_floor: Some(final_lr_floor.0),
        theta: theta.0,
        intervals: intervals.0,
        interpolation_order,
        min_grid_dim: min_grid_dim.0,
        max_grid_dim: max_grid_dim.0,
        grid_policy: grid_policy.map(|p| p.inner),
        softening_policy: softening_policy.map(|p| p.inner),
        min_lambda_sum: Some(min_lambda_sum.0),
        lr_warmup_steps: lr_warmup_steps.map(|v| v.0),
        max_step_norm: Some(max_step_norm.map(|v| v.0)),
        adaptive_gains: Some(adaptive_gains),
        entropy_kernel: entropy_kernel.map(|k| k.to_core()),
        kernel_cache_tolerance: kernel_cache_tolerance.0,
        continuous_exag_cosine: Some(continuous_exag_cosine),
        stage3_decay_tether_to_zero: Some(stage3_decay_tether_to_zero),
        backend_opts,
        seed: seed.0,
    };
    let (cfg, resolved) = build_tsnet_config_and_backend(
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
    let mut cfg = cfg
        .with_stages(stage_vec)
        .with_alpha_update_interval(alpha_update_interval.0);
    if let Some(kernel) = repulsion_kernel {
        cfg = cfg.with_repulsion_kernel(kernel.inner);
    }
    cfg.validate().map_err(core_error_to_py)?;
    let probs_owned = probs.inner().clone();
    let inner = dispatch_tsnet_ctor!(py, resolved, dtype, |b, S| {
        S::from_probabilities_with_conformal_and_backend(
            probs_owned,
            tether_vec,
            anchor_opt,
            cfg,
            b,
        )
    })?;
    Ok(PyTsNetSolver::from_inner(inner))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_from_graph_partial_bfs(
    py: Python<'_>,
    graph: &PyGraph,
    k: StrictUsize,
    uniform_perplexity: StrictF64,
    target: PyTargetKind,
    backend: Option<PyTsNetBackend>,
    power: StrictF64,
    sigma_iters: StrictUsize,
    sigma_tolerance: StrictF64,
    row_normalize: bool,
    opts: TsNetStageOpts<'_, '_>,
    dtype: ScalarDtype,
) -> PyResult<PyTsNetSolver> {
    let (cfg, resolved) = build_tsnet_config_and_backend(
        TsNetConfig::default(),
        target,
        backend,
        None,
        None,
        None,
        Some(power.0),
        Some(sigma_iters.0),
        Some(sigma_tolerance.0),
        Some(row_normalize),
        opts,
    )?;
    let g = graph.inner();
    let (k_val, u_perp) = (k.0, uniform_perplexity.0);
    let inner = dispatch_tsnet_ctor!(py, resolved, dtype, |b, S| {
        S::from_graph_partial_bfs_with_backend(&*g, k_val, u_perp, cfg, b)
    })?;
    Ok(PyTsNetSolver::from_inner(inner))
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
    use_2hop_path_scores: bool,
    stage_w2: Option<&Bound<'_, PyAny>>,
    stage_hop2_budgets: Option<&Bound<'_, PyAny>>,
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
    let rn_cfg = RowNormalized12HopConfig::new()
        .with_w2(w2.0)
        .with_max_2hop_per_node(max_2hop_val)
        .with_coarse_max_2hop_per_node(cfg.coarse_max_2hop_per_node)
        .with_sampling_mode(mode.to_core())
        .with_max_bridge_degree(max_bridge_degree.map(|v| v.0))
        .with_degree_beta(degree_beta.0)
        .with_deg_decay(deg_decay.0)
        .with_hop2_budget(hop2_budget.map_or(Hop2Budget::Uncapped, |b| b.inner))
        .with_onehop_weighting(one_hop_weighting.map_or(OneHopWeightingMode::Uniform, |m| m.inner))
        .with_twohop_scoring(
            two_hop_scoring.map_or(TwoHopScoringMode::UnnormalizedLogDegree, |m| m.to_core()),
        )
        .with_use_2hop_path_scores(use_2hop_path_scores)
        .with_seed(cfg.seed);
    let g = graph.inner();
    let inner = dispatch_tsnet_ctor!(py, resolved, dtype, |b, S| {
        S::from_graph_row_normalized_with_config_and_backend(&*g, &rn_cfg, cfg, b)
    })?;
    Ok(PyTsNetSolver::from_inner(inner))
}

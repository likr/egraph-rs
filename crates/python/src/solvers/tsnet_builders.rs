//! Constructor builders for `TsNetSolver` enforcing Policy 1A target & Option 1 backend rules.

use egraph::core::{Layout2d, Layout3d, LayoutNd, ManifoldLayout2d};
use egraph::layout::{TsNetConfig, TsNetSolver, TsNetStage};
use numpy::{PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

use crate::array_extract::extract_perplexities;
use crate::csr_graph::PyGraph;
use crate::enums::{PyTargetKind, PyTsNetBackend, PyTwoHopSamplingMode};
use crate::errors::{core_error_to_py, dimension_mismatch_err, invalid_input_err};
use crate::ffi_convert::{
    ScalarDtype, StrictF64, StrictU64, StrictUsize, extract_non_negative_usize,
    is_non_sequence_container,
};
use crate::neighborhood::{PyKnnGraph, PySparseProbabilities};
use crate::pivot_distance_extract::extract_f32_1d;

use super::fit_field_stats::PyTsNetStage;
use super::tsnet::PyTsNetSolver;
use super::tsnet_config::{
    ResolvedTsNetBackend, TsNetBackendOpts, TsNetInner, TsNetStageOpts,
    build_tsnet_config_and_backend,
};
use super::tsnet_conformal::{PyFieldRepulsionKernel, PyUnifiedMetricAnchor};

macro_rules! tsnet_backend_opts {
    ($et:expr, $mz:expr, $emd:expr, $qmd:expr, $cds:expr) => {
        super::tsnet_config::TsNetBackendOpts {
            exact_threshold: $et.0,
            min_total_z: $mz.0,
            entropy_min_dist: $emd.0,
            quadtree_max_depth: $qmd.0,
            coincident_dist_sq: $cds.0,
        }
    };
}

macro_rules! tsnet_stage_opts {
    ($si:expr, $ex:expr, $lc1:expr, $lc2:expr, $lc3:expr, $lr3:expr, $lr:expr, $lrd:expr, $jp:expr, $mom:expr, $eps:expr, $th:expr, $iv:expr, $ord:expr, $ming:expr, $maxg:expr, $mls:expr, $lws:expr, $msn:expr, $bo:expr, $seed:expr) => {
        super::tsnet_config::TsNetStageOpts {
            stage_iterations: $si,
            exaggeration: Some($ex.0),
            lambda_c_stage1: Some($lc1.0),
            lambda_c_stage2: Some($lc2.0),
            lambda_r_stage2: None,
            lambda_c_stage3: Some($lc3.0),
            lambda_r_stage3: Some($lr3.0),
            learning_rate: $lr.map(|v| v.0),
            learning_rate_divisor: Some($lrd.0),
            jacobi_precondition: Some($jp),
            momentum: Some($mom.0),
            epsilon_r: Some($eps.0),
            theta: $th.0,
            intervals: $iv.0,
            interpolation_order: $ord.map(|v| v.0),
            min_grid_dim: $ming.0,
            max_grid_dim: $maxg.0,
            min_lambda_sum: Some($mls.0),
            lr_warmup_steps: $lws.map(|v| v.0),
            max_step_norm: $msn.map(|v| v.0),
            rn_w2: None,
            rn_max_2hop: None,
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

pub(super) fn parse_stage_iterations_len(
    obj: &Bound<'_, PyAny>,
    expected_len: usize,
) -> PyResult<Vec<usize>> {
    if is_non_sequence_container(obj) {
        return Err(PyTypeError::new_err(format!(
            "stage_iterations must be a sequence of {expected_len} positive integers"
        )));
    }
    if let Ok(arr) = obj.cast::<PyUntypedArray>()
        && arr.ndim() != 1
    {
        return Err(dimension_mismatch_err(format!(
            "stage_iterations must be a 1D sequence of {expected_len} positive integers, got {}D",
            arr.ndim()
        )));
    }
    let iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err(format!(
            "stage_iterations must be a sequence of {expected_len} positive integers"
        ))
    })?;
    let mut vals = Vec::with_capacity(expected_len);
    for item_res in iter {
        let item = item_res?;
        let val = extract_non_negative_usize(&item, "stage_iterations entry")?;
        if val == 0 {
            return Err(invalid_input_err(
                "stage_iterations entries must be positive (>= 1)",
            ));
        }
        vals.push(val);
    }
    if vals.len() != expected_len {
        return Err(dimension_mismatch_err(format!(
            "stage_iterations must have length {expected_len}, got {}",
            vals.len()
        )));
    }
    Ok(vals)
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
    backend: PyTsNetBackend,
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
    backend: PyTsNetBackend,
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
    backend: PyTsNetBackend,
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
    backend: PyTsNetBackend,
    learning_rate: Option<StrictF64>,
    learning_rate_divisor: StrictF64,
    jacobi_precondition: bool,
    momentum: StrictF64,
    epsilon_r: StrictF64,
    theta: StrictF64,
    intervals: StrictUsize,
    interpolation_order: Option<usize>,
    min_grid_dim: StrictUsize,
    max_grid_dim: StrictUsize,
    min_lambda_sum: StrictF64,
    lr_warmup_steps: Option<StrictUsize>,
    max_step_norm: Option<StrictF64>,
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
        exaggeration: None,
        lambda_c_stage1: None,
        lambda_c_stage2: None,
        lambda_r_stage2: None,
        lambda_c_stage3: None,
        lambda_r_stage3: None,
        learning_rate: learning_rate.map(|v| v.0),
        learning_rate_divisor: Some(learning_rate_divisor.0),
        jacobi_precondition: Some(jacobi_precondition),
        momentum: Some(momentum.0),
        epsilon_r: Some(epsilon_r.0),
        theta: theta.0,
        intervals: intervals.0,
        interpolation_order,
        min_grid_dim: min_grid_dim.0,
        max_grid_dim: max_grid_dim.0,
        min_lambda_sum: Some(min_lambda_sum.0),
        lr_warmup_steps: lr_warmup_steps.map(|v| v.0),
        max_step_norm: max_step_norm.map(|v| v.0),
        rn_w2: None,
        rn_max_2hop: None,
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
        .with_final_lr_floor(final_lr_floor.0)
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
    backend: PyTsNetBackend,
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
    degree_beta: StrictF64,
    mode: PyTwoHopSamplingMode,
    max_bridge_degree: Option<StrictUsize>,
    target: PyTargetKind,
    backend: PyTsNetBackend,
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
    let g = graph.inner();
    let (w2_val, max_2hop_val, beta_val, bridge_val) = (
        w2.0,
        max_2hop_per_node.map(|v| v.0),
        degree_beta.0,
        max_bridge_degree.map(|v| v.0),
    );
    let inner = dispatch_tsnet_ctor!(py, resolved, dtype, |b, S| {
        S::from_graph_row_normalized_with_options_with_backend(
            &*g,
            w2_val,
            max_2hop_val,
            beta_val,
            mode.to_core(),
            bridge_val,
            cfg,
            b,
        )
    })?;
    Ok(PyTsNetSolver::from_inner(inner))
}

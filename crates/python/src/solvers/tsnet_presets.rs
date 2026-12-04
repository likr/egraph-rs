//! Preset constructor builders for `TsNetSolver` (`rn_tsnet`, `rn_tsnet_fast`, `graph_tsne`, `l_tsnet`).

use egraph::core::{Layout2d, Layout3d, LayoutNd, ManifoldLayout2d};
use egraph::layout::{TsNetConfig, TsNetSolver};
use pyo3::prelude::*;

use crate::csr_graph::PyGraph;
use crate::enums::{PyTargetKind, PyTsNetBackend};
use crate::errors::core_error_to_py;
use crate::ffi_convert::{ScalarDtype, StrictF64, StrictUsize};

use super::tsnet::PyTsNetSolver;
use super::tsnet_config::{
    ResolvedTsNetBackend, TsNetStageOpts, build_tsnet_config_and_backend,
    resolve_stage_two_hop_caps,
};
use super::tsnet_inner::TsNetInner;

macro_rules! tsnet_preset_opts {
    ($si:expr, $ex:expr, $lc1:expr, $lc2:expr, $lr2:expr, $lc3:expr, $lr3:expr, $lr:expr, $lrd:expr, $jp:expr, $mom:expr, $eps:expr, $flf:expr, $th:expr, $iv:expr, $ord:expr, $ming:expr, $maxg:expr, $mls:expr, $lws:expr, $msn:expr, $ag:expr, $ek:expr, $kct:expr, $bo:expr, $seed:expr) => {
        super::tsnet_config::TsNetStageOpts {
            stage_iterations: $si,
            exaggeration: $ex.map(|v| v.0),
            lambda_c_stage1: $lc1.map(|v| v.0),
            lambda_c_stage2: $lc2.map(|v| v.0),
            lambda_r_stage2: $lr2.map(|v| v.0),
            lambda_c_stage3: $lc3.map(|v| v.0),
            lambda_r_stage3: $lr3.map(|v| v.0),
            learning_rate: $lr.map(|v| v.0),
            learning_rate_divisor: $lrd.map(|v| v.0),
            jacobi_precondition: $jp,
            momentum: $mom.map(|v| v.0),
            epsilon_r: $eps.map(|v| v.0),
            final_lr_floor: $flf.map(|v| v.0),
            theta: $th.0,
            intervals: $iv.0,
            interpolation_order: $ord.map(|v| v.0),
            min_grid_dim: $ming.0,
            max_grid_dim: $maxg.0,
            min_lambda_sum: $mls.map(|v| v.0),
            lr_warmup_steps: $lws.map(|v| v.0),
            max_step_norm: Some($msn.map(|v| v.0)),
            adaptive_gains: Some($ag),
            entropy_kernel: $ek.map(|k| k.to_core()),
            kernel_cache_tolerance: Some($kct.0),
            backend_opts: $bo,
            seed: $seed.0,
        }
    };
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_rn_tsnet(
    py: Python<'_>,
    graph: &PyGraph,
    w2: StrictF64,
    max_2hop_per_node: Option<StrictUsize>,
    stage_two_hop_caps: Option<&Bound<'_, PyAny>>,
    target: PyTargetKind,
    backend: PyTsNetBackend,
    opts: TsNetStageOpts<'_, '_>,
    dtype: ScalarDtype,
) -> PyResult<PyTsNetSolver> {
    let (mut cfg, resolved) = build_tsnet_config_and_backend(
        TsNetConfig::rn_tsnet(),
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
    let max_2hop_val =
        resolve_stage_two_hop_caps(&mut cfg, max_2hop_per_node.map(|v| v.0), stage_two_hop_caps)?;
    cfg.validate().map_err(core_error_to_py)?;
    let g = graph.inner();
    let w2_val = w2.0;
    let inner = dispatch_tsnet_ctor!(py, resolved, dtype, |b, S| {
        S::rn_tsnet_with_options_and_backend(&*g, w2_val, max_2hop_val, cfg, b)
    })?;
    Ok(PyTsNetSolver::from_inner(inner))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_rn_tsnet_fast(
    py: Python<'_>,
    graph: &PyGraph,
    w2: StrictF64,
    max_2hop_per_node: Option<StrictUsize>,
    stage_two_hop_caps: Option<&Bound<'_, PyAny>>,
    target: PyTargetKind,
    backend: PyTsNetBackend,
    opts: TsNetStageOpts<'_, '_>,
    dtype: ScalarDtype,
) -> PyResult<PyTsNetSolver> {
    let (mut cfg, resolved) = build_tsnet_config_and_backend(
        TsNetConfig::rn_tsnet_fast(),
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
    let max_2hop_val =
        resolve_stage_two_hop_caps(&mut cfg, max_2hop_per_node.map(|v| v.0), stage_two_hop_caps)?;
    cfg.validate().map_err(core_error_to_py)?;
    let g = graph.inner();
    let w2_val = w2.0;
    let inner = dispatch_tsnet_ctor!(py, resolved, dtype, |b, S| {
        if w2_val == 0.5 && max_2hop_val == Some(256) {
            S::rn_tsnet_fast_with_backend(&*g, cfg, b)
        } else {
            S::rn_tsnet_with_options_and_backend(&*g, w2_val, max_2hop_val, cfg, b)
        }
    })?;
    Ok(PyTsNetSolver::from_inner(inner))
}

pub(super) fn build_graph_tsne(
    py: Python<'_>,
    graph: &PyGraph,
    target: PyTargetKind,
    backend: PyTsNetBackend,
    opts: TsNetStageOpts<'_, '_>,
    dtype: ScalarDtype,
) -> PyResult<PyTsNetSolver> {
    let (cfg, resolved) = build_tsnet_config_and_backend(
        TsNetConfig::graph_tsne(),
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

pub(super) fn build_l_tsnet(
    py: Python<'_>,
    graph: &PyGraph,
    target: PyTargetKind,
    backend: PyTsNetBackend,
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
    let inner = dispatch_tsnet_ctor!(py, resolved, dtype, |b, S| {
        S::l_tsnet_with_backend(&*g, cfg, b)
    })?;
    Ok(PyTsNetSolver::from_inner(inner))
}

//! Ortmann et al. (2016) Sparse Stress SGD builder for `SgdSolver`.

use egraph::layout::{OrtmannSparseStressConfig, SgdSolver};
use pyo3::prelude::*;

use crate::csr_graph::PyCsrGraph;
use crate::enums::{PyOrtmannPivotStrategy, PyTargetKind};
use crate::errors::core_error_to_py;
use crate::ffi_convert::{ScalarDtype, StrictF64, StrictU64, StrictUsize, extract_u32_1d};
use crate::pivot_distance_extract::{PivotDistanceMatrix, extract_pivot_distances_1d_or_2d};

use super::layout_dispatch::dispatch_riemannian_target;
use super::sgd::PySgdSolver;
use super::sgd_core::SgdInner;

#[allow(clippy::too_many_arguments)]
pub(super) fn build_ortmann_sparse_stress_solver(
    py: Python<'_>,
    graph: &PyCsrGraph,
    target: PyTargetKind,
    num_pivots: StrictUsize,
    pivot_strategy: PyOrtmannPivotStrategy,
    iterations: StrictUsize,
    eta_max: Option<StrictF64>,
    eta_min: Option<StrictF64>,
    eps: StrictF64,
    seed: StrictU64,
    dtype: ScalarDtype,
) -> PyResult<PySgdSolver> {
    let cfg = OrtmannSparseStressConfig::new()
        .with_num_pivots(num_pivots.0)
        .with_pivot_strategy(pivot_strategy.to_core())
        .with_iterations(iterations.0)
        .with_eta_max(eta_max.map(|v| v.0))
        .with_eta_min(eta_min.map(|v| v.0))
        .with_eps(eps.0)
        .with_seed(seed.0);
    cfg.validate().map_err(core_error_to_py)?;
    let g = graph.inner();
    let inner = py
        .detach(|| {
            dispatch_riemannian_target!(
                SgdInner,
                target,
                dtype,
                SgdSolver::ortmann_sparse_stress(&*g, cfg)
            )
        })
        .map_err(core_error_to_py)?;
    Ok(PySgdSolver::from_inner(inner))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_ortmann_sparse_stress_from_pivots_solver(
    py: Python<'_>,
    graph: &PyCsrGraph,
    pivots: &Bound<'_, PyAny>,
    pivot_distances: &Bound<'_, PyAny>,
    target: PyTargetKind,
    iterations: StrictUsize,
    eta_max: Option<StrictF64>,
    eta_min: Option<StrictF64>,
    eps: StrictF64,
    seed: StrictU64,
    dtype: ScalarDtype,
) -> PyResult<PySgdSolver> {
    let pivot_vec = extract_u32_1d(pivots, "pivots")?;
    let g = graph.inner();
    let n = g.num_nodes();
    let dist_mat =
        extract_pivot_distances_1d_or_2d(pivot_distances, pivot_vec.len(), n, "pivot_distances")?;
    let cfg = OrtmannSparseStressConfig::new()
        .with_num_pivots(pivot_vec.len().max(1))
        .with_iterations(iterations.0)
        .with_eta_max(eta_max.map(|v| v.0))
        .with_eta_min(eta_min.map(|v| v.0))
        .with_eps(eps.0)
        .with_seed(seed.0);
    cfg.validate().map_err(core_error_to_py)?;
    let inner = py
        .detach(|| match &dist_mat {
            PivotDistanceMatrix::F64(d) => dispatch_riemannian_target!(
                SgdInner,
                target,
                dtype,
                SgdSolver::ortmann_sparse_stress_from_pivots(&*g, &pivot_vec, d, cfg)
            ),
            PivotDistanceMatrix::U32(d) => dispatch_riemannian_target!(
                SgdInner,
                target,
                dtype,
                SgdSolver::ortmann_sparse_stress_from_pivots_u32(&*g, &pivot_vec, d, cfg)
            ),
            PivotDistanceMatrix::U16(d) => dispatch_riemannian_target!(
                SgdInner,
                target,
                dtype,
                SgdSolver::ortmann_sparse_stress_from_pivots_u16(&*g, &pivot_vec, d, cfg)
            ),
            PivotDistanceMatrix::U8(d) => dispatch_riemannian_target!(
                SgdInner,
                target,
                dtype,
                SgdSolver::ortmann_sparse_stress_from_pivots_u8(&*g, &pivot_vec, d, cfg)
            ),
        })
        .map_err(core_error_to_py)?;
    Ok(PySgdSolver::from_inner(inner))
}

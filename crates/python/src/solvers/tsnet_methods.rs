//! Helper functions backing `PyTsNetSolver` lifecycle actions, affinity IR, and formatting.

use numpy::PyArray1;
use pyo3::prelude::*;

use crate::enums::PySolverStatus;
use crate::errors::core_error_to_py;
use crate::neighborhood::PySparseProbabilities;
use crate::solver_common::SolverAction;

use super::layout_dispatch::{DualTargetSolver, check_target_space, execute_target_action};
use super::tsnet::PyTsNetSolver;

pub(super) type CsrProbArrays<'py> = (
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<f64>>,
);

pub(super) fn validate_target(
    solver: &PyTsNetSolver,
    py: Python<'_>,
    layout: &Bound<'_, PyAny>,
) -> PyResult<()> {
    check_target_space(&solver.inner, solver.locked_manifold, py, layout)
}

pub(super) fn exec_action(
    solver: &mut PyTsNetSolver,
    py: Python<'_>,
    layout: &Bound<'_, PyAny>,
    action: SolverAction,
) -> PyResult<PySolverStatus> {
    execute_target_action(
        &mut solver.inner,
        &mut solver.locked_manifold,
        py,
        layout,
        action,
    )
}

pub(super) fn probabilities_csr_py<'py>(
    solver: &PyTsNetSolver,
    py: Python<'py>,
) -> Option<CsrProbArrays<'py>> {
    solver.inner.probabilities_csr().map(|(ip, idx, vals)| {
        (
            PyArray1::from_slice(py, ip),
            PyArray1::from_slice(py, idx),
            PyArray1::from_slice(py, vals),
        )
    })
}

pub(super) fn to_sparse_probabilities_py(
    solver: &PyTsNetSolver,
    py: Python<'_>,
) -> PyResult<PySparseProbabilities> {
    let probs = py
        .detach(|| solver.inner.to_sparse_probabilities())
        .map_err(core_error_to_py)?;
    Ok(PySparseProbabilities::from_inner(probs))
}

pub(super) fn to_stage_sparse_probabilities_py(
    solver: &PyTsNetSolver,
    py: Python<'_>,
    stage_idx: usize,
) -> PyResult<PySparseProbabilities> {
    let probs = py
        .detach(|| solver.inner.to_stage_sparse_probabilities(stage_idx))
        .map_err(core_error_to_py)?;
    Ok(PySparseProbabilities::from_inner(probs))
}

pub(super) fn repr_solver(solver: &PyTsNetSolver) -> String {
    format!(
        "TsNetSolver(num_nodes={}, target={}, backend={}, status={}, iteration={}/{:?}, dtype={})",
        solver.inner.num_nodes(),
        solver.inner.target_kind().repr_str(),
        solver.inner.resolved_backend().repr_str(),
        PySolverStatus::from_core(solver.inner.solver_status()).repr_str(),
        solver.inner.solver_iteration(),
        solver.inner.solver_total_iterations(),
        solver.inner.dtype().to_py().repr_str(),
    )
}

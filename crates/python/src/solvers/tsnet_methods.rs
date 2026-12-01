//! Helper functions backing `PyTsNetSolver` lifecycle actions and formatting.

use pyo3::prelude::*;

use crate::enums::PySolverStatus;
use crate::solver_common::SolverAction;

use super::layout_dispatch::{DualTargetSolver, execute_target_action, validate_target_space};
use super::tsnet::PyTsNetSolver;

pub(super) fn validate_target(
    solver: &mut PyTsNetSolver,
    py: Python<'_>,
    layout: &Bound<'_, PyAny>,
) -> PyResult<()> {
    validate_target_space(&solver.inner, &mut solver.locked_manifold, py, layout)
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

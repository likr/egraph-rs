//! Compact-memory edge-incident negative sampling `SNAP-tFDP` layout solver bindings.

use egraph::core::ManifoldKind;
use egraph::layout::{SnapTFdpConfig, SnapTFdpSolver};
use pyo3::prelude::*;

use crate::csr_graph::PyGraph;
use crate::enums::{PyDtype, PySolverStatus, PyTargetKind};
use crate::errors::core_error_to_py;
use crate::ffi_convert::{ScalarDtype, StrictF64, StrictU64, StrictUsize};
use crate::solver_common::format_optional_usize;

use super::layout_dispatch::{
    DualTargetSolver, SolverAction, check_target_space, dispatch_riemannian_target,
    execute_target_action, impl_riemannian_target_solver, match_riemannian_target,
};

impl_riemannian_target_solver!(SnapTFdpInner, SnapTFdpSolver);

/// Cooperative compact-memory edge-incident negative sampling `SNAP-tFDP` solver.
#[pyclass(name = "SnapTFdpSolver", module = "egraph._core")]
pub struct PySnapTFdpSolver {
    inner: SnapTFdpInner,
    locked_manifold: Option<ManifoldKind>,
}

#[pymethods]
impl PySnapTFdpSolver {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (
            graph,
            *,
            target = None,
            iterations = StrictUsize(SnapTFdpConfig::default().iterations),
            negatives_per_edge = StrictUsize(SnapTFdpConfig::default().negatives_per_edge),
            learning_rate = StrictF64(SnapTFdpConfig::default().learning_rate),
            alpha = StrictF64(SnapTFdpConfig::default().alpha),
            repulsion_scale = StrictF64(SnapTFdpConfig::default().repulsion_scale),
            rho_start = StrictF64(SnapTFdpConfig::default().rho_start),
            rho_end = StrictF64(SnapTFdpConfig::default().rho_end),
            rho_power = StrictF64(SnapTFdpConfig::default().rho_power),
            degree_beta = StrictF64(SnapTFdpConfig::default().degree_beta),
            bounded_attraction = SnapTFdpConfig::default().bounded_attraction,
            max_attr_step = StrictF64(SnapTFdpConfig::default().max_attr_step),
            max_rep_step = StrictF64(SnapTFdpConfig::default().max_rep_step),
            seed = StrictU64(SnapTFdpConfig::default().seed),
            dtype = None
        ),
        text_signature = "(graph, *, target=None, iterations=200, negatives_per_edge=3, learning_rate=1.0, alpha=1.0, repulsion_scale=1.0, rho_start=1.0, rho_end=0.35, rho_power=1.0, degree_beta=0.0, bounded_attraction=True, max_attr_step=0.49, max_rep_step=0.5, seed=42, dtype=None)"
    )]
    fn new(
        py: Python<'_>,
        graph: &PyGraph,
        target: Option<PyTargetKind>,
        iterations: StrictUsize,
        negatives_per_edge: StrictUsize,
        learning_rate: StrictF64,
        alpha: StrictF64,
        repulsion_scale: StrictF64,
        rho_start: StrictF64,
        rho_end: StrictF64,
        rho_power: StrictF64,
        degree_beta: StrictF64,
        bounded_attraction: bool,
        max_attr_step: StrictF64,
        max_rep_step: StrictF64,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let target = target.unwrap_or(PyTargetKind::Layout2d);
        let dtype = dtype.unwrap_or(ScalarDtype::F64);
        let cfg = SnapTFdpConfig::new()
            .with_iterations(iterations.0)
            .with_negatives_per_edge(negatives_per_edge.0)
            .with_learning_rate(learning_rate.0)
            .with_alpha(alpha.0)
            .with_repulsion_scale(repulsion_scale.0)
            .with_rho_start(rho_start.0)
            .with_rho_end(rho_end.0)
            .with_rho_power(rho_power.0)
            .with_degree_beta(degree_beta.0)
            .with_bounded_attraction(bounded_attraction)
            .with_max_attr_step(max_attr_step.0)
            .with_max_rep_step(max_rep_step.0)
            .with_seed(seed.0);
        cfg.validate().map_err(core_error_to_py)?;
        let g = graph.inner();
        let inner = py
            .detach(|| {
                dispatch_riemannian_target!(
                    SnapTFdpInner,
                    target,
                    dtype,
                    SnapTFdpSolver::new(&*g, cfg)
                )
            })
            .map_err(core_error_to_py)?;
        Ok(Self {
            inner,
            locked_manifold: None,
        })
    }

    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn validate_target(&self, py: Python<'_>, layout: &Bound<'_, PyAny>) -> PyResult<()> {
        check_target_space(&self.inner, self.locked_manifold, py, layout)
    }

    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn step(&mut self, py: Python<'_>, layout: &Bound<'_, PyAny>) -> PyResult<PySolverStatus> {
        execute_target_action(
            &mut self.inner,
            &mut self.locked_manifold,
            py,
            layout,
            SolverAction::Step,
        )
    }

    #[pyo3(signature = (layout, steps), text_signature = "($self, layout, steps)")]
    fn run_steps(
        &mut self,
        py: Python<'_>,
        layout: &Bound<'_, PyAny>,
        steps: StrictUsize,
    ) -> PyResult<PySolverStatus> {
        execute_target_action(
            &mut self.inner,
            &mut self.locked_manifold,
            py,
            layout,
            SolverAction::RunSteps(steps.0),
        )
    }

    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn run(&mut self, py: Python<'_>, layout: &Bound<'_, PyAny>) -> PyResult<PySolverStatus> {
        execute_target_action(
            &mut self.inner,
            &mut self.locked_manifold,
            py,
            layout,
            SolverAction::Run,
        )
    }

    #[getter]
    fn target(&self) -> PyTargetKind {
        self.inner.target_kind()
    }

    #[getter]
    fn status(&self) -> PySolverStatus {
        PySolverStatus::from_core(self.inner.solver_status())
    }

    #[getter]
    fn iteration(&self) -> usize {
        self.inner.solver_iteration()
    }

    #[getter]
    fn total_iterations(&self) -> Option<usize> {
        self.inner.solver_total_iterations()
    }

    #[getter]
    fn is_finished(&self) -> bool {
        self.inner.solver_status().is_finished()
    }

    #[getter]
    fn num_nodes(&self) -> usize {
        match_riemannian_target!(SnapTFdpInner, &self.inner, s => s.num_nodes())
    }

    #[getter]
    fn num_springs(&self) -> usize {
        match_riemannian_target!(SnapTFdpInner, &self.inner, s => s.num_springs())
    }

    #[getter]
    fn current_eta(&self) -> f64 {
        match_riemannian_target!(SnapTFdpInner, &self.inner, s => s.current_eta())
    }

    #[getter]
    fn dtype(&self) -> PyDtype {
        self.inner.dtype().to_py()
    }

    fn __repr__(&self) -> String {
        format!(
            "SnapTFdpSolver(num_nodes={}, target={}, springs={}, status={}, iteration={}/{}, dtype={})",
            self.num_nodes(),
            self.target().repr_str(),
            self.num_springs(),
            self.status().repr_str(),
            self.iteration(),
            format_optional_usize(self.total_iterations()),
            self.dtype().repr_str()
        )
    }
}

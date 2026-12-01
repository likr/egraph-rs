//! Doubly-stochastic mini-batch diagonal/tangent-Hessian preconditioned stress SGD (`Sgd2Solver`) bindings.

use egraph::core::{CoreError, ManifoldKind};
use egraph::layout::{Sgd2Config, Sgd2Solver};
use pyo3::prelude::*;

use crate::csr_graph::PyGraph;
use crate::enums::{PyDtype, PyManifoldKind, PySgdScheduleKind, PySolverStatus, PyTargetKind};
use crate::errors::{core_error_to_py, unsupported_operation_err};
use crate::ffi_convert::{ScalarDtype, StrictF64, StrictU64, StrictUsize};
use crate::solver_common::format_optional_usize;

use super::layout_dispatch::{
    DualTargetSolver, SolverAction, TargetLayout, check_target_space, dispatch_riemannian_target,
    execute_target_action, extract_target_layout, impl_riemannian_target_solver,
    match_riemannian_target, write_back_target_layout,
};
use super::sgd_core::build_schedule_config;

impl_riemannian_target_solver!(Sgd2Inner, Sgd2Solver);

/// Doubly-stochastic mini-batch tangent-Hessian preconditioned stress SGD solver
/// (distinct from Ahmed et al. 2022 multi-criteria `(SGD)^2`).
#[pyclass(name = "Sgd2Solver", module = "egraph._core")]
pub struct PySgd2Solver {
    inner: Sgd2Inner,
    locked_manifold: Option<ManifoldKind>,
}

#[pymethods]
impl PySgd2Solver {
    /// Construct a doubly-stochastic mini-batch diagonal/tangent-Hessian preconditioned stress SGD solver
    /// (distinct from Ahmed et al. 2022 multi-criteria `(SGD)^2`).
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (
            graph,
            *,
            target = None,
            iterations = StrictUsize(Sgd2Config::default().iterations),
            eps = StrictF64(Sgd2Config::default().eps),
            step_scale = StrictF64(Sgd2Config::default().step_scale),
            batch_size = StrictUsize(Sgd2Config::default().batch_size),
            damping = StrictF64(Sgd2Config::default().damping),
            seed = StrictU64(Sgd2Config::default().seed),
            dtype = None
        ),
        text_signature = "(graph, *, target=None, iterations=60, eps=0.01, step_scale=1.0, batch_size=4096, damping=1e-4, seed=42, dtype=None)"
    )]
    fn new(
        py: Python<'_>,
        graph: &PyGraph,
        target: Option<PyTargetKind>,
        iterations: StrictUsize,
        eps: StrictF64,
        step_scale: StrictF64,
        batch_size: StrictUsize,
        damping: StrictF64,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let target = target.unwrap_or(PyTargetKind::Layout2d);
        let dtype = dtype.unwrap_or(ScalarDtype::F64);
        let cfg = Sgd2Config::new()
            .with_iterations(iterations.0)
            .with_eps(eps.0)
            .with_step_scale(step_scale.0)
            .with_batch_size(batch_size.0)
            .with_damping(damping.0)
            .with_seed(seed.0);
        cfg.validate().map_err(core_error_to_py)?;
        let g = graph.inner();
        let inner = py
            .detach(|| {
                dispatch_riemannian_target!(Sgd2Inner, target, dtype, Sgd2Solver::new(&*g, cfg))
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

    #[pyo3(
        signature = (*, iterations = StrictUsize(60), eps = StrictF64(0.01), schedule = None, step_scale = StrictF64(1.0), max_mu = None, seed = StrictU64(42)),
        text_signature = "($self, *, iterations=60, eps=0.01, schedule=None, step_scale=1.0, max_mu=None, seed=42)"
    )]
    fn reset_schedule(
        &mut self,
        iterations: StrictUsize,
        eps: StrictF64,
        schedule: Option<PySgdScheduleKind>,
        step_scale: StrictF64,
        max_mu: Option<StrictF64>,
        seed: StrictU64,
    ) -> PyResult<()> {
        let sched = build_schedule_config(
            iterations.0,
            eps.0,
            schedule.unwrap_or(PySgdScheduleKind::Squared),
            step_scale.0,
            max_mu.map(|v| v.0),
        )?;
        self.locked_manifold = None;
        match_riemannian_target!(Sgd2Inner, &mut self.inner, s => s.reset_schedule(sched, seed.0))
            .map_err(core_error_to_py)
    }

    #[pyo3(signature = (layout, start_iter, count), text_signature = "($self, layout, start_iter, count)")]
    fn run_schedule_window(
        &mut self,
        py: Python<'_>,
        layout: &Bound<'_, PyAny>,
        start_iter: StrictUsize,
        count: StrictUsize,
    ) -> PyResult<PySolverStatus> {
        let mut extracted =
            extract_target_layout(layout, self.inner.target_kind(), self.inner.dtype())?;
        if let (Some(prev), Some(curr)) = (self.locked_manifold, extracted.manifold_kind())
            && prev != curr
        {
            return Err(unsupported_operation_err(format!(
                "manifold solver is locked to {}, got {}",
                PyManifoldKind::from_core(prev).repr_str(),
                PyManifoldKind::from_core(curr).repr_str()
            )));
        }
        let kind_opt = extracted.manifold_kind();
        let status = py
            .detach(|| match (&mut self.inner, &mut extracted) {
                (Sgd2Inner::L2F64(s), TargetLayout::L2F64(l)) => {
                    s.run_schedule_window(l, start_iter.0, count.0)
                }
                (Sgd2Inner::L2F32(s), TargetLayout::L2F32(l)) => {
                    s.run_schedule_window(l, start_iter.0, count.0)
                }
                (Sgd2Inner::L3F64(s), TargetLayout::L3F64(l)) => {
                    s.run_schedule_window(l, start_iter.0, count.0)
                }
                (Sgd2Inner::L3F32(s), TargetLayout::L3F32(l)) => {
                    s.run_schedule_window(l, start_iter.0, count.0)
                }
                (Sgd2Inner::NdF64(s), TargetLayout::NdF64(l)) => {
                    s.run_schedule_window(l, start_iter.0, count.0)
                }
                (Sgd2Inner::NdF32(s), TargetLayout::NdF32(l)) => {
                    s.run_schedule_window(l, start_iter.0, count.0)
                }
                (Sgd2Inner::M2F64(s), TargetLayout::M2F64(l)) => {
                    s.run_schedule_window(l, start_iter.0, count.0)
                }
                (Sgd2Inner::M2F32(s), TargetLayout::M2F32(l)) => {
                    s.run_schedule_window(l, start_iter.0, count.0)
                }
                _ => Err(CoreError::invalid_input(
                    "internal solver target/dtype mismatch",
                )),
            })
            .map_err(core_error_to_py)?;
        if self.locked_manifold.is_none()
            && let Some(curr) = kind_opt
        {
            self.locked_manifold = Some(curr);
        }
        write_back_target_layout(layout, extracted)?;
        Ok(PySolverStatus::from_core(status))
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
        match_riemannian_target!(Sgd2Inner, &self.inner, s => s.num_nodes())
    }

    #[getter]
    fn num_springs(&self) -> usize {
        match_riemannian_target!(Sgd2Inner, &self.inner, s => s.num_springs())
    }

    #[getter]
    fn current_eta(&self) -> f64 {
        match_riemannian_target!(Sgd2Inner, &self.inner, s => s.current_eta())
    }

    #[getter]
    fn iterations(&self) -> usize {
        match_riemannian_target!(Sgd2Inner, &self.inner, s => s.config().iterations)
    }

    #[getter]
    fn eps(&self) -> f64 {
        match_riemannian_target!(Sgd2Inner, &self.inner, s => s.config().eps)
    }

    #[getter]
    fn step_scale(&self) -> f64 {
        match_riemannian_target!(Sgd2Inner, &self.inner, s => s.config().step_scale)
    }

    #[getter]
    fn batch_size(&self) -> usize {
        match_riemannian_target!(Sgd2Inner, &self.inner, s => s.config().batch_size)
    }

    #[getter]
    fn damping(&self) -> f64 {
        match_riemannian_target!(Sgd2Inner, &self.inner, s => s.config().damping)
    }

    #[getter]
    fn seed(&self) -> u64 {
        match_riemannian_target!(Sgd2Inner, &self.inner, s => s.config().seed)
    }

    #[getter]
    fn dtype(&self) -> PyDtype {
        self.inner.dtype().to_py()
    }

    fn __repr__(&self) -> String {
        format!(
            "Sgd2Solver(num_nodes={}, target={}, springs={}, status={}, iteration={}/{}, dtype={})",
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

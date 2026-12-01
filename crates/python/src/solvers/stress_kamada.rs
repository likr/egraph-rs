//! Cooperative Kamada-Kawai (1989) spring layout solver bindings.

use egraph::core::ManifoldKind;
use egraph::layout::{KamadaKawaiConfig, KamadaKawaiSolver};
use pyo3::prelude::*;

use crate::csr_graph::PyGraph;
use crate::enums::{PyDtype, PySolverStatus, PyTargetKind};
use crate::errors::core_error_to_py;
use crate::ffi_convert::{ScalarDtype, StrictF64, StrictUsize};
use crate::solver_common::format_optional_usize;

use super::distance_extract::extract_distance_matrix_2d;
use super::layout_dispatch::{
    DualTargetSolver, SolverAction, check_target_space, dispatch_riemannian_target,
    execute_target_action, impl_riemannian_target_solver, match_riemannian_target,
};

impl_riemannian_target_solver!(KamadaKawaiInner, KamadaKawaiSolver);

/// Cooperative Kamada-Kawai (1989) spring layout solver with Hessian singularity fallback.
#[pyclass(name = "KamadaKawaiSolver", module = "egraph._core")]
pub struct PyKamadaKawaiSolver {
    inner: KamadaKawaiInner,
    locked_manifold: Option<ManifoldKind>,
}

#[pymethods]
impl PyKamadaKawaiSolver {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (graph, *, target = None, eps = StrictF64(KamadaKawaiConfig::default().eps), max_inner_iters = StrictUsize(KamadaKawaiConfig::default().max_inner_iters), max_iterations = None, hessian_det_tol = StrictF64(KamadaKawaiConfig::default().hessian_det_tol), min_separation = StrictF64(KamadaKawaiConfig::default().min_separation), max_newton_step = StrictF64(KamadaKawaiConfig::default().max_newton_step), dtype = None),
        text_signature = "(graph, *, target=None, eps=1e-2, max_inner_iters=50, max_iterations=None, hessian_det_tol=1e-12, min_separation=1e-12, max_newton_step=1e6, dtype=None)"
    )]
    fn new(
        py: Python<'_>,
        graph: &PyGraph,
        target: Option<PyTargetKind>,
        eps: StrictF64,
        max_inner_iters: StrictUsize,
        max_iterations: Option<StrictUsize>,
        hessian_det_tol: StrictF64,
        min_separation: StrictF64,
        max_newton_step: StrictF64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        Self::from_graph(
            py,
            graph,
            target,
            eps,
            max_inner_iters,
            max_iterations,
            hessian_det_tol,
            min_separation,
            max_newton_step,
            dtype,
        )
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (graph, *, target = None, eps = StrictF64(KamadaKawaiConfig::default().eps), max_inner_iters = StrictUsize(KamadaKawaiConfig::default().max_inner_iters), max_iterations = None, hessian_det_tol = StrictF64(KamadaKawaiConfig::default().hessian_det_tol), min_separation = StrictF64(KamadaKawaiConfig::default().min_separation), max_newton_step = StrictF64(KamadaKawaiConfig::default().max_newton_step), dtype = None),
        text_signature = "(graph, *, target=None, eps=1e-2, max_inner_iters=50, max_iterations=None, hessian_det_tol=1e-12, min_separation=1e-12, max_newton_step=1e6, dtype=None)"
    )]
    fn from_graph(
        py: Python<'_>,
        graph: &PyGraph,
        target: Option<PyTargetKind>,
        eps: StrictF64,
        max_inner_iters: StrictUsize,
        max_iterations: Option<StrictUsize>,
        hessian_det_tol: StrictF64,
        min_separation: StrictF64,
        max_newton_step: StrictF64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let target = target.unwrap_or(PyTargetKind::Layout2d);
        let dtype = dtype.unwrap_or(ScalarDtype::F64);
        let cfg = KamadaKawaiConfig::new()
            .with_eps(eps.0)
            .with_max_inner_iters(max_inner_iters.0)
            .with_max_iterations(max_iterations.map(|v| v.0))
            .with_hessian_det_tol(hessian_det_tol.0)
            .with_min_separation(min_separation.0)
            .with_max_newton_step(max_newton_step.0);
        cfg.validate().map_err(core_error_to_py)?;
        let g = graph.inner();
        let inner = py
            .detach(|| {
                dispatch_riemannian_target!(
                    KamadaKawaiInner,
                    target,
                    dtype,
                    KamadaKawaiSolver::from_graph(&*g, cfg)
                )
            })
            .map_err(core_error_to_py)?;
        Ok(Self {
            inner,
            locked_manifold: None,
        })
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (distances, *, target = None, eps = StrictF64(KamadaKawaiConfig::default().eps), max_inner_iters = StrictUsize(KamadaKawaiConfig::default().max_inner_iters), max_iterations = None, hessian_det_tol = StrictF64(KamadaKawaiConfig::default().hessian_det_tol), min_separation = StrictF64(KamadaKawaiConfig::default().min_separation), max_newton_step = StrictF64(KamadaKawaiConfig::default().max_newton_step), dtype = None),
        text_signature = "(distances, *, target=None, eps=1e-2, max_inner_iters=50, max_iterations=None, hessian_det_tol=1e-12, min_separation=1e-12, max_newton_step=1e6, dtype=None)"
    )]
    fn from_distance_matrix(
        py: Python<'_>,
        distances: &Bound<'_, PyAny>,
        target: Option<PyTargetKind>,
        eps: StrictF64,
        max_inner_iters: StrictUsize,
        max_iterations: Option<StrictUsize>,
        hessian_det_tol: StrictF64,
        min_separation: StrictF64,
        max_newton_step: StrictF64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let target = target.unwrap_or(PyTargetKind::Layout2d);
        let dtype = dtype.unwrap_or(ScalarDtype::F64);
        let cfg = KamadaKawaiConfig::new()
            .with_eps(eps.0)
            .with_max_inner_iters(max_inner_iters.0)
            .with_max_iterations(max_iterations.map(|v| v.0))
            .with_hessian_det_tol(hessian_det_tol.0)
            .with_min_separation(min_separation.0)
            .with_max_newton_step(max_newton_step.0);
        cfg.validate().map_err(core_error_to_py)?;
        let (dists_flat, n) = extract_distance_matrix_2d(distances)?;
        let inner = py
            .detach(|| {
                dispatch_riemannian_target!(
                    KamadaKawaiInner,
                    target,
                    dtype,
                    KamadaKawaiSolver::from_distance_matrix(n, &dists_flat, cfg)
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
        match_riemannian_target!(KamadaKawaiInner, &self.inner, s => s.num_nodes())
    }

    #[getter]
    fn dtype(&self) -> PyDtype {
        self.inner.dtype().to_py()
    }

    fn __repr__(&self) -> String {
        format!(
            "KamadaKawaiSolver(num_nodes={}, target={}, status={}, iteration={}/{}, dtype={})",
            self.num_nodes(),
            self.target().repr_str(),
            self.status().repr_str(),
            self.iteration(),
            format_optional_usize(self.total_iterations()),
            self.dtype().repr_str()
        )
    }
}

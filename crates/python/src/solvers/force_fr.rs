//! Cooperative Fruchterman-Reingold (1991) force-directed layout solver bindings.

use egraph::core::{
    CoreError, CoreResult, IterativeSolver, Layout2d, Layout3d, LayoutNd, ManifoldKind,
    ManifoldLayout2d, SolverStatus,
};
use egraph::layout::force::{BarnesHut as ForceBarnesHut, Exact as ForceExact};
use egraph::layout::{FrBackend, FruchtermanReingoldConfig, FruchtermanReingoldSolver};
use pyo3::prelude::*;

use crate::csr_graph::PyGraph;
use crate::enums::{PyDtype, PyFrBackend, PySolverStatus, PyTargetKind};
use crate::errors::{core_error_to_py, unsupported_operation_err};
use crate::ffi_convert::{ScalarDtype, StrictF64, StrictU64, StrictUsize};
use crate::solver_common::format_optional_usize;

use super::layout_dispatch::{
    DualTargetSolver, SolverAction, TargetLayout, check_target_space, execute_target_action,
};

enum ResolvedFrBackend {
    Euclid23(FrBackend),
    ExactOnly(ForceExact),
}

fn validate_and_resolve_fr_backend(
    target: PyTargetKind,
    backend: PyFrBackend,
    theta: f64,
) -> PyResult<ResolvedFrBackend> {
    ForceBarnesHut::new(theta)
        .validate()
        .map_err(core_error_to_py)?;
    match target {
        PyTargetKind::Layout2d | PyTargetKind::Layout3d => {
            let b = match backend {
                PyFrBackend::Auto | PyFrBackend::Exact => FrBackend::exact(),
                PyFrBackend::BarnesHut => FrBackend::barnes_hut(theta),
                PyFrBackend::Grid => FrBackend::grid(),
            };
            Ok(ResolvedFrBackend::Euclid23(b))
        }
        PyTargetKind::LayoutNd => match backend {
            PyFrBackend::Auto | PyFrBackend::Exact => {
                Ok(ResolvedFrBackend::ExactOnly(ForceExact::new()))
            }
            PyFrBackend::BarnesHut | PyFrBackend::Grid => Err(unsupported_operation_err(
                "FruchtermanReingoldSolver with TargetKind.LayoutNd only supports FrBackend.Exact (or Auto); use TargetKind.Layout2d or TargetKind.Layout3d for Barnes-Hut or Grid repulsion",
            )),
        },
        PyTargetKind::Manifold2d => match backend {
            PyFrBackend::Auto | PyFrBackend::Exact => {
                Ok(ResolvedFrBackend::ExactOnly(ForceExact::new()))
            }
            PyFrBackend::BarnesHut | PyFrBackend::Grid => Err(unsupported_operation_err(
                "FruchtermanReingoldSolver with TargetKind.Manifold2d only supports FrBackend.Exact (or Auto) geodesic repulsion; use TargetKind.Layout2d or TargetKind.Layout3d for Barnes-Hut or Grid repulsion",
            )),
        },
    }
}

pub(super) enum FrInner {
    L2F64(FruchtermanReingoldSolver<Layout2d<f64>, FrBackend>),
    L2F32(FruchtermanReingoldSolver<Layout2d<f32>, FrBackend>),
    L3F64(FruchtermanReingoldSolver<Layout3d<f64>, FrBackend>),
    L3F32(FruchtermanReingoldSolver<Layout3d<f32>, FrBackend>),
    NdF64(FruchtermanReingoldSolver<LayoutNd<f64>, ForceExact>),
    NdF32(FruchtermanReingoldSolver<LayoutNd<f32>, ForceExact>),
    M2F64(FruchtermanReingoldSolver<ManifoldLayout2d<f64>, ForceExact>),
    M2F32(FruchtermanReingoldSolver<ManifoldLayout2d<f32>, ForceExact>),
}

impl DualTargetSolver for FrInner {
    fn target_kind(&self) -> PyTargetKind {
        match self {
            Self::L2F64(_) | Self::L2F32(_) => PyTargetKind::Layout2d,
            Self::L3F64(_) | Self::L3F32(_) => PyTargetKind::Layout3d,
            Self::NdF64(_) | Self::NdF32(_) => PyTargetKind::LayoutNd,
            Self::M2F64(_) | Self::M2F32(_) => PyTargetKind::Manifold2d,
        }
    }
    fn dtype(&self) -> ScalarDtype {
        match self {
            Self::L2F64(_) | Self::L3F64(_) | Self::NdF64(_) | Self::M2F64(_) => ScalarDtype::F64,
            Self::L2F32(_) | Self::L3F32(_) | Self::NdF32(_) | Self::M2F32(_) => ScalarDtype::F32,
        }
    }
    fn solver_status(&self) -> SolverStatus {
        match self {
            Self::L2F64(s) => IterativeSolver::status(s),
            Self::L2F32(s) => IterativeSolver::status(s),
            Self::L3F64(s) => IterativeSolver::status(s),
            Self::L3F32(s) => IterativeSolver::status(s),
            Self::NdF64(s) => IterativeSolver::status(s),
            Self::NdF32(s) => IterativeSolver::status(s),
            Self::M2F64(s) => IterativeSolver::status(s),
            Self::M2F32(s) => IterativeSolver::status(s),
        }
    }
    fn solver_iteration(&self) -> usize {
        match self {
            Self::L2F64(s) => IterativeSolver::iteration(s),
            Self::L2F32(s) => IterativeSolver::iteration(s),
            Self::L3F64(s) => IterativeSolver::iteration(s),
            Self::L3F32(s) => IterativeSolver::iteration(s),
            Self::NdF64(s) => IterativeSolver::iteration(s),
            Self::NdF32(s) => IterativeSolver::iteration(s),
            Self::M2F64(s) => IterativeSolver::iteration(s),
            Self::M2F32(s) => IterativeSolver::iteration(s),
        }
    }
    fn solver_total_iterations(&self) -> Option<usize> {
        match self {
            Self::L2F64(s) => IterativeSolver::total_iterations(s),
            Self::L2F32(s) => IterativeSolver::total_iterations(s),
            Self::L3F64(s) => IterativeSolver::total_iterations(s),
            Self::L3F32(s) => IterativeSolver::total_iterations(s),
            Self::NdF64(s) => IterativeSolver::total_iterations(s),
            Self::NdF32(s) => IterativeSolver::total_iterations(s),
            Self::M2F64(s) => IterativeSolver::total_iterations(s),
            Self::M2F32(s) => IterativeSolver::total_iterations(s),
        }
    }
    fn validate_raw(&self, layout: &TargetLayout) -> CoreResult<()> {
        match (self, layout) {
            (Self::L2F64(s), TargetLayout::L2F64(l)) => IterativeSolver::validate_target(s, l),
            (Self::L2F32(s), TargetLayout::L2F32(l)) => IterativeSolver::validate_target(s, l),
            (Self::L3F64(s), TargetLayout::L3F64(l)) => IterativeSolver::validate_target(s, l),
            (Self::L3F32(s), TargetLayout::L3F32(l)) => IterativeSolver::validate_target(s, l),
            (Self::NdF64(s), TargetLayout::NdF64(l)) => IterativeSolver::validate_target(s, l),
            (Self::NdF32(s), TargetLayout::NdF32(l)) => IterativeSolver::validate_target(s, l),
            (Self::M2F64(s), TargetLayout::M2F64(l)) => IterativeSolver::validate_target(s, l),
            (Self::M2F32(s), TargetLayout::M2F32(l)) => IterativeSolver::validate_target(s, l),
            _ => Err(CoreError::invalid_input(
                "internal solver target/dtype mismatch",
            )),
        }
    }
    fn step_raw(&mut self, layout: &mut TargetLayout) -> CoreResult<SolverStatus> {
        match (self, layout) {
            (Self::L2F64(s), TargetLayout::L2F64(l)) => IterativeSolver::step(s, l),
            (Self::L2F32(s), TargetLayout::L2F32(l)) => IterativeSolver::step(s, l),
            (Self::L3F64(s), TargetLayout::L3F64(l)) => IterativeSolver::step(s, l),
            (Self::L3F32(s), TargetLayout::L3F32(l)) => IterativeSolver::step(s, l),
            (Self::NdF64(s), TargetLayout::NdF64(l)) => IterativeSolver::step(s, l),
            (Self::NdF32(s), TargetLayout::NdF32(l)) => IterativeSolver::step(s, l),
            (Self::M2F64(s), TargetLayout::M2F64(l)) => IterativeSolver::step(s, l),
            (Self::M2F32(s), TargetLayout::M2F32(l)) => IterativeSolver::step(s, l),
            _ => Err(CoreError::invalid_input(
                "internal solver target/dtype mismatch",
            )),
        }
    }
    fn run_steps_raw(
        &mut self,
        layout: &mut TargetLayout,
        steps: usize,
    ) -> CoreResult<SolverStatus> {
        match (self, layout) {
            (Self::L2F64(s), TargetLayout::L2F64(l)) => IterativeSolver::run_steps(s, l, steps),
            (Self::L2F32(s), TargetLayout::L2F32(l)) => IterativeSolver::run_steps(s, l, steps),
            (Self::L3F64(s), TargetLayout::L3F64(l)) => IterativeSolver::run_steps(s, l, steps),
            (Self::L3F32(s), TargetLayout::L3F32(l)) => IterativeSolver::run_steps(s, l, steps),
            (Self::NdF64(s), TargetLayout::NdF64(l)) => IterativeSolver::run_steps(s, l, steps),
            (Self::NdF32(s), TargetLayout::NdF32(l)) => IterativeSolver::run_steps(s, l, steps),
            (Self::M2F64(s), TargetLayout::M2F64(l)) => IterativeSolver::run_steps(s, l, steps),
            (Self::M2F32(s), TargetLayout::M2F32(l)) => IterativeSolver::run_steps(s, l, steps),
            _ => Err(CoreError::invalid_input(
                "internal solver target/dtype mismatch",
            )),
        }
    }
    fn run_raw(&mut self, layout: &mut TargetLayout) -> CoreResult<SolverStatus> {
        match (self, layout) {
            (Self::L2F64(s), TargetLayout::L2F64(l)) => IterativeSolver::run(s, l),
            (Self::L2F32(s), TargetLayout::L2F32(l)) => IterativeSolver::run(s, l),
            (Self::L3F64(s), TargetLayout::L3F64(l)) => IterativeSolver::run(s, l),
            (Self::L3F32(s), TargetLayout::L3F32(l)) => IterativeSolver::run(s, l),
            (Self::NdF64(s), TargetLayout::NdF64(l)) => IterativeSolver::run(s, l),
            (Self::NdF32(s), TargetLayout::NdF32(l)) => IterativeSolver::run(s, l),
            (Self::M2F64(s), TargetLayout::M2F64(l)) => IterativeSolver::run(s, l),
            (Self::M2F32(s), TargetLayout::M2F32(l)) => IterativeSolver::run(s, l),
            _ => Err(CoreError::invalid_input(
                "internal solver target/dtype mismatch",
            )),
        }
    }
}

/// Cooperative Fruchterman-Reingold (1991) force-directed layout solver.
#[pyclass(name = "FruchtermanReingoldSolver", module = "egraph._core")]
pub struct PyFruchtermanReingoldSolver {
    inner: FrInner,
    locked_manifold: Option<ManifoldKind>,
}

#[pymethods]
impl PyFruchtermanReingoldSolver {
    /// Construct a `FruchtermanReingoldSolver` from a `Graph`.
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (
            graph,
            *,
            target = None,
            backend = None,
            iterations = StrictUsize(FruchtermanReingoldConfig::default().iterations),
            k = None,
            area = None,
            initial_temperature = None,
            gravity = StrictF64(FruchtermanReingoldConfig::default().gravity),
            theta = StrictF64(1.2),
            coincident_dist_sq = StrictF64(FruchtermanReingoldConfig::default().coincident_dist_sq),
            coincident_perturb_dist = StrictF64(FruchtermanReingoldConfig::default().coincident_perturb_dist),
            bh_eps_sq = StrictF64(FruchtermanReingoldConfig::default().bh_eps_sq),
            gravity_anchor_limit = StrictUsize(FruchtermanReingoldConfig::default().gravity_anchor_limit),
            seed = StrictU64(FruchtermanReingoldConfig::default().seed),
            dtype = None
        ),
        text_signature = "(graph, *, target=None, backend=None, iterations=200, k=None, area=None, initial_temperature=None, gravity=0.0, theta=1.2, coincident_dist_sq=1e-24, coincident_perturb_dist=1e-6, bh_eps_sq=1e-12, gravity_anchor_limit=16, seed=42, dtype=None)"
    )]
    fn new(
        py: Python<'_>,
        graph: &PyGraph,
        target: Option<PyTargetKind>,
        backend: Option<PyFrBackend>,
        iterations: StrictUsize,
        k: Option<StrictF64>,
        area: Option<StrictF64>,
        initial_temperature: Option<StrictF64>,
        gravity: StrictF64,
        theta: StrictF64,
        coincident_dist_sq: StrictF64,
        coincident_perturb_dist: StrictF64,
        bh_eps_sq: StrictF64,
        gravity_anchor_limit: StrictUsize,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let target = target.unwrap_or(PyTargetKind::Layout2d);
        let backend = backend.unwrap_or(PyFrBackend::Exact);
        let dtype = dtype.unwrap_or(ScalarDtype::F64);
        let resolved_backend = validate_and_resolve_fr_backend(target, backend, theta.0)?;
        let cfg = FruchtermanReingoldConfig::new()
            .with_iterations(iterations.0)
            .with_k(k.map(|v| v.0))
            .with_area(area.map(|v| v.0))
            .with_initial_temperature(initial_temperature.map(|v| v.0))
            .with_gravity(gravity.0)
            .with_coincident_dist_sq(coincident_dist_sq.0)
            .with_coincident_perturb_dist(coincident_perturb_dist.0)
            .with_bh_eps_sq(bh_eps_sq.0)
            .with_gravity_anchor_limit(gravity_anchor_limit.0)
            .with_seed(seed.0);
        cfg.validate().map_err(core_error_to_py)?;
        let g = graph.inner();
        let inner = py
            .detach(|| match (resolved_backend, dtype) {
                (ResolvedFrBackend::Euclid23(b), ScalarDtype::F64) => match target {
                    PyTargetKind::Layout2d => {
                        FruchtermanReingoldSolver::<Layout2d<f64>, FrBackend>::with_backend(
                            &*g, cfg, b,
                        )
                        .map(FrInner::L2F64)
                    }
                    PyTargetKind::Layout3d => {
                        FruchtermanReingoldSolver::<Layout3d<f64>, FrBackend>::with_backend(
                            &*g, cfg, b,
                        )
                        .map(FrInner::L3F64)
                    }
                    _ => unreachable!(),
                },
                (ResolvedFrBackend::Euclid23(b), ScalarDtype::F32) => match target {
                    PyTargetKind::Layout2d => {
                        FruchtermanReingoldSolver::<Layout2d<f32>, FrBackend>::with_backend(
                            &*g, cfg, b,
                        )
                        .map(FrInner::L2F32)
                    }
                    PyTargetKind::Layout3d => {
                        FruchtermanReingoldSolver::<Layout3d<f32>, FrBackend>::with_backend(
                            &*g, cfg, b,
                        )
                        .map(FrInner::L3F32)
                    }
                    _ => unreachable!(),
                },
                (ResolvedFrBackend::ExactOnly(b), ScalarDtype::F64) => match target {
                    PyTargetKind::LayoutNd => {
                        FruchtermanReingoldSolver::<LayoutNd<f64>, ForceExact>::with_backend(
                            &*g, cfg, b,
                        )
                        .map(FrInner::NdF64)
                    }
                    PyTargetKind::Manifold2d => FruchtermanReingoldSolver::<
                        ManifoldLayout2d<f64>,
                        ForceExact,
                    >::with_backend(&*g, cfg, b)
                    .map(FrInner::M2F64),
                    _ => unreachable!(),
                },
                (ResolvedFrBackend::ExactOnly(b), ScalarDtype::F32) => match target {
                    PyTargetKind::LayoutNd => {
                        FruchtermanReingoldSolver::<LayoutNd<f32>, ForceExact>::with_backend(
                            &*g, cfg, b,
                        )
                        .map(FrInner::NdF32)
                    }
                    PyTargetKind::Manifold2d => FruchtermanReingoldSolver::<
                        ManifoldLayout2d<f32>,
                        ForceExact,
                    >::with_backend(&*g, cfg, b)
                    .map(FrInner::M2F32),
                    _ => unreachable!(),
                },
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
        match &self.inner {
            FrInner::L2F64(s) => s.num_nodes(),
            FrInner::L2F32(s) => s.num_nodes(),
            FrInner::L3F64(s) => s.num_nodes(),
            FrInner::L3F32(s) => s.num_nodes(),
            FrInner::NdF64(s) => s.num_nodes(),
            FrInner::NdF32(s) => s.num_nodes(),
            FrInner::M2F64(s) => s.num_nodes(),
            FrInner::M2F32(s) => s.num_nodes(),
        }
    }

    #[getter]
    fn optimal_distance(&self) -> f64 {
        match &self.inner {
            FrInner::L2F64(s) => s.optimal_distance(),
            FrInner::L2F32(s) => s.optimal_distance(),
            FrInner::L3F64(s) => s.optimal_distance(),
            FrInner::L3F32(s) => s.optimal_distance(),
            FrInner::NdF64(s) => s.optimal_distance(),
            FrInner::NdF32(s) => s.optimal_distance(),
            FrInner::M2F64(s) => s.optimal_distance(),
            FrInner::M2F32(s) => s.optimal_distance(),
        }
    }

    #[getter]
    fn current_temperature(&self) -> f64 {
        match &self.inner {
            FrInner::L2F64(s) => s.current_temperature(),
            FrInner::L2F32(s) => s.current_temperature(),
            FrInner::L3F64(s) => s.current_temperature(),
            FrInner::L3F32(s) => s.current_temperature(),
            FrInner::NdF64(s) => s.current_temperature(),
            FrInner::NdF32(s) => s.current_temperature(),
            FrInner::M2F64(s) => s.current_temperature(),
            FrInner::M2F32(s) => s.current_temperature(),
        }
    }

    #[getter]
    fn dtype(&self) -> PyDtype {
        self.inner.dtype().to_py()
    }

    fn __repr__(&self) -> String {
        format!(
            "FruchtermanReingoldSolver(num_nodes={}, target={}, status={}, iteration={}/{}, dtype={})",
            self.num_nodes(),
            self.target().repr_str(),
            self.status().repr_str(),
            self.iteration(),
            format_optional_usize(self.total_iterations()),
            self.dtype().repr_str()
        )
    }
}

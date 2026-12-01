//! Cooperative Noack (2007/2009) LinLog layout solver bindings (`Layout2d | Layout3d | LayoutNd`).

use egraph::core::{
    CoreError, CoreResult, IterativeSolver, Layout2d, Layout3d, LayoutNd, SolverStatus,
};
use egraph::layout::force::{BarnesHut as ForceBarnesHut, Exact as ForceExact};
use egraph::layout::{ForceBackend, LinLogConfig, LinLogSolver};
use pyo3::prelude::*;

use crate::csr_graph::PyGraph;
use crate::enums::{PyDtype, PyForceBackend, PyLinLogRepulsion, PySolverStatus, PyTargetKind};
use crate::errors::{core_error_to_py, invalid_input_err, unsupported_operation_err};
use crate::ffi_convert::{ScalarDtype, StrictF64, StrictU64, StrictUsize};
use crate::solver_common::format_optional_usize;

use super::layout_dispatch::{
    DualTargetSolver, SolverAction, TargetLayout, check_target_space, execute_target_action,
    extract_target_layout,
};

pub(super) enum ResolvedForceBackend {
    Euclid23(ForceBackend),
    NdExact(ForceExact),
}

pub(super) fn resolve_force_backend(
    target: PyTargetKind,
    backend: PyForceBackend,
    use_barnes_hut: Option<bool>,
    theta: f64,
) -> PyResult<ResolvedForceBackend> {
    ForceBarnesHut::new(theta)
        .validate()
        .map_err(core_error_to_py)?;
    let effective = match (backend, use_barnes_hut) {
        (PyForceBackend::Auto, None) => match target {
            PyTargetKind::Layout2d | PyTargetKind::Layout3d => PyForceBackend::BarnesHut,
            PyTargetKind::LayoutNd => PyForceBackend::Exact,
            PyTargetKind::Manifold2d => PyForceBackend::Exact,
        },
        (PyForceBackend::Auto, Some(true)) => PyForceBackend::BarnesHut,
        (PyForceBackend::Auto, Some(false)) => PyForceBackend::Exact,
        (PyForceBackend::Exact, Some(true)) => {
            return Err(invalid_input_err(
                "conflicting options: backend=ForceBackend.Exact cannot be combined with use_barnes_hut=True",
            ));
        }
        (PyForceBackend::BarnesHut, Some(false)) => {
            return Err(invalid_input_err(
                "conflicting options: backend=ForceBackend.BarnesHut cannot be combined with use_barnes_hut=False",
            ));
        }
        (b, _) => b,
    };
    match target {
        PyTargetKind::Layout2d | PyTargetKind::Layout3d => {
            Ok(ResolvedForceBackend::Euclid23(match effective {
                PyForceBackend::Exact => ForceBackend::exact(),
                PyForceBackend::BarnesHut | PyForceBackend::Auto => ForceBackend::barnes_hut(theta),
            }))
        }
        PyTargetKind::LayoutNd => match effective {
            PyForceBackend::Exact | PyForceBackend::Auto => {
                Ok(ResolvedForceBackend::NdExact(ForceExact::new()))
            }
            PyForceBackend::BarnesHut => Err(unsupported_operation_err(
                "Barnes-Hut force repulsion only supports TargetKind.Layout2d or TargetKind.Layout3d; use ForceBackend.Exact (or Auto) for TargetKind.LayoutNd",
            )),
        },
        PyTargetKind::Manifold2d => Err(unsupported_operation_err(
            "Euclidean force solver does not support TargetKind.Manifold2d; use FruchtermanReingoldSolver or TargetKind.Layout2d/Layout3d/LayoutNd",
        )),
    }
}

pub(super) enum LinLogInner {
    L2F64(LinLogSolver<Layout2d<f64>, ForceBackend>),
    L2F32(LinLogSolver<Layout2d<f32>, ForceBackend>),
    L3F64(LinLogSolver<Layout3d<f64>, ForceBackend>),
    L3F32(LinLogSolver<Layout3d<f32>, ForceBackend>),
    NdF64(LinLogSolver<LayoutNd<f64>, ForceExact>),
    NdF32(LinLogSolver<LayoutNd<f32>, ForceExact>),
}

impl DualTargetSolver for LinLogInner {
    fn target_kind(&self) -> PyTargetKind {
        match self {
            Self::L2F64(_) | Self::L2F32(_) => PyTargetKind::Layout2d,
            Self::L3F64(_) | Self::L3F32(_) => PyTargetKind::Layout3d,
            Self::NdF64(_) | Self::NdF32(_) => PyTargetKind::LayoutNd,
        }
    }
    fn dtype(&self) -> ScalarDtype {
        match self {
            Self::L2F64(_) | Self::L3F64(_) | Self::NdF64(_) => ScalarDtype::F64,
            Self::L2F32(_) | Self::L3F32(_) | Self::NdF32(_) => ScalarDtype::F32,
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
            _ => Err(CoreError::invalid_input(
                "internal solver target/dtype mismatch",
            )),
        }
    }
}

/// Cooperative true Noack (2007/2009) LinLog / `(a, r)`-PolyLog layout solver.
#[pyclass(name = "LinLogSolver", module = "egraph._core")]
pub struct PyLinLogSolver {
    inner: LinLogInner,
}

#[pymethods]
impl PyLinLogSolver {
    /// Construct a `LinLogSolver` from a `Graph`.
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (
            graph,
            *,
            target = None,
            backend = None,
            iterations = StrictUsize(LinLogConfig::default().iterations),
            repulsion_model = None,
            attraction_exponent = StrictF64(LinLogConfig::default().attraction_exponent),
            repulsion_exponent = StrictF64(LinLogConfig::default().repulsion_exponent),
            theta = StrictF64(ForceBarnesHut::default().theta()),
            use_barnes_hut = None,
            gravity = StrictF64(LinLogConfig::default().gravity),
            edge_weight_influence = StrictF64(LinLogConfig::default().edge_weight_influence),
            max_displacement = None,
            isolated_node_mass = StrictF64(LinLogConfig::default().isolated_node_mass),
            default_max_displacement_base = StrictF64(LinLogConfig::default().default_max_displacement_base),
            coulomb_eps_sq = StrictF64(LinLogConfig::default().coulomb_eps_sq),
            min_speed = StrictF64(LinLogConfig::default().min_speed),
            max_speed = StrictF64(LinLogConfig::default().max_speed),
            quadtree_max_depth = StrictUsize(LinLogConfig::default().quadtree_max_depth),
            quadtree_coincident_dist_sq = StrictF64(LinLogConfig::default().quadtree_coincident_dist_sq),
            seed = StrictU64(LinLogConfig::default().seed),
            dtype = None
        ),
        text_signature = "(graph, *, target=None, backend=None, iterations=200, repulsion_model=None, attraction_exponent=0.0, repulsion_exponent=-1.0, theta=1.2, use_barnes_hut=None, gravity=0.01, edge_weight_influence=1.0, max_displacement=None, isolated_node_mass=1e-3, default_max_displacement_base=50.0, coulomb_eps_sq=1e-6, min_speed=1e-4, max_speed=10.0, quadtree_max_depth=32, quadtree_coincident_dist_sq=1e-12, seed=42, dtype=None)"
    )]
    fn new(
        py: Python<'_>,
        graph: &PyGraph,
        target: Option<PyTargetKind>,
        backend: Option<PyForceBackend>,
        iterations: StrictUsize,
        repulsion_model: Option<PyLinLogRepulsion>,
        attraction_exponent: StrictF64,
        repulsion_exponent: StrictF64,
        theta: StrictF64,
        use_barnes_hut: Option<bool>,
        gravity: StrictF64,
        edge_weight_influence: StrictF64,
        max_displacement: Option<StrictF64>,
        isolated_node_mass: StrictF64,
        default_max_displacement_base: StrictF64,
        coulomb_eps_sq: StrictF64,
        min_speed: StrictF64,
        max_speed: StrictF64,
        quadtree_max_depth: StrictUsize,
        quadtree_coincident_dist_sq: StrictF64,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let target = target.unwrap_or(PyTargetKind::Layout2d);
        let backend = backend.unwrap_or(PyForceBackend::Auto);
        let model = repulsion_model
            .unwrap_or(PyLinLogRepulsion::EdgeRepulsion)
            .to_core();
        let dtype = dtype.unwrap_or(ScalarDtype::F64);
        let resolved_backend = resolve_force_backend(target, backend, use_barnes_hut, theta.0)?;
        let mut cfg = LinLogConfig::new()
            .with_iterations(iterations.0)
            .with_repulsion_model(model)
            .with_attraction_exponent(attraction_exponent.0)
            .with_repulsion_exponent(repulsion_exponent.0)
            .with_gravity(gravity.0)
            .with_edge_weight_influence(edge_weight_influence.0)
            .with_max_displacement(max_displacement.map(|v| v.0))
            .with_seed(seed.0);
        cfg.isolated_node_mass = isolated_node_mass.0;
        cfg.default_max_displacement_base = default_max_displacement_base.0;
        cfg.coulomb_eps_sq = coulomb_eps_sq.0;
        cfg.min_speed = min_speed.0;
        cfg.max_speed = max_speed.0;
        cfg.quadtree_max_depth = quadtree_max_depth.0;
        cfg.quadtree_coincident_dist_sq = quadtree_coincident_dist_sq.0;
        cfg.validate().map_err(core_error_to_py)?;
        let g = graph.inner();
        let inner = py
            .detach(|| match (resolved_backend, dtype) {
                (ResolvedForceBackend::Euclid23(b), ScalarDtype::F64) => match target {
                    PyTargetKind::Layout2d => {
                        LinLogSolver::<Layout2d<f64>, ForceBackend>::with_backend(&*g, cfg, b)
                            .map(LinLogInner::L2F64)
                    }
                    PyTargetKind::Layout3d => {
                        LinLogSolver::<Layout3d<f64>, ForceBackend>::with_backend(&*g, cfg, b)
                            .map(LinLogInner::L3F64)
                    }
                    _ => unreachable!(),
                },
                (ResolvedForceBackend::Euclid23(b), ScalarDtype::F32) => match target {
                    PyTargetKind::Layout2d => {
                        LinLogSolver::<Layout2d<f32>, ForceBackend>::with_backend(&*g, cfg, b)
                            .map(LinLogInner::L2F32)
                    }
                    PyTargetKind::Layout3d => {
                        LinLogSolver::<Layout3d<f32>, ForceBackend>::with_backend(&*g, cfg, b)
                            .map(LinLogInner::L3F32)
                    }
                    _ => unreachable!(),
                },
                (ResolvedForceBackend::NdExact(b), ScalarDtype::F64) => {
                    LinLogSolver::<LayoutNd<f64>, ForceExact>::with_backend(&*g, cfg, b)
                        .map(LinLogInner::NdF64)
                }
                (ResolvedForceBackend::NdExact(b), ScalarDtype::F32) => {
                    LinLogSolver::<LayoutNd<f32>, ForceExact>::with_backend(&*g, cfg, b)
                        .map(LinLogInner::NdF32)
                }
            })
            .map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    /// Validate that `layout` matches this solver's expected target space, dtype, node count, and finite-coordinate invariant.
    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn validate_target(&self, py: Python<'_>, layout: &Bound<'_, PyAny>) -> PyResult<()> {
        check_target_space(&self.inner, None, py, layout)
    }

    /// Execute one LinLog iteration in place on `layout`.
    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn step(&mut self, py: Python<'_>, layout: &Bound<'_, PyAny>) -> PyResult<PySolverStatus> {
        execute_target_action(&mut self.inner, &mut None, py, layout, SolverAction::Step)
    }

    /// Execute up to `steps` LinLog iterations in place on `layout` while releasing the GIL.
    #[pyo3(signature = (layout, steps), text_signature = "($self, layout, steps)")]
    fn run_steps(
        &mut self,
        py: Python<'_>,
        layout: &Bound<'_, PyAny>,
        steps: StrictUsize,
    ) -> PyResult<PySolverStatus> {
        execute_target_action(
            &mut self.inner,
            &mut None,
            py,
            layout,
            SolverAction::RunSteps(steps.0),
        )
    }

    /// Run LinLog optimization to completion in place on `layout` while releasing the GIL.
    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn run(&mut self, py: Python<'_>, layout: &Bound<'_, PyAny>) -> PyResult<PySolverStatus> {
        execute_target_action(&mut self.inner, &mut None, py, layout, SolverAction::Run)
    }

    /// Evaluate the exact Noack (2009) `(a, r)`-LinLog energy of `layout` while releasing the GIL.
    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn energy(&self, py: Python<'_>, layout: &Bound<'_, PyAny>) -> PyResult<f64> {
        let extracted =
            extract_target_layout(layout, self.inner.target_kind(), self.inner.dtype())?;
        py.detach(|| match (&self.inner, &extracted) {
            (LinLogInner::L2F64(s), TargetLayout::L2F64(l)) => s.energy(l),
            (LinLogInner::L2F32(s), TargetLayout::L2F32(l)) => s.energy(l),
            (LinLogInner::L3F64(s), TargetLayout::L3F64(l)) => s.energy(l),
            (LinLogInner::L3F32(s), TargetLayout::L3F32(l)) => s.energy(l),
            (LinLogInner::NdF64(s), TargetLayout::NdF64(l)) => s.energy(l),
            (LinLogInner::NdF32(s), TargetLayout::NdF32(l)) => s.energy(l),
            _ => Err(CoreError::invalid_input(
                "internal solver target/dtype mismatch",
            )),
        })
        .map_err(core_error_to_py)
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
            LinLogInner::L2F64(s) => s.num_nodes(),
            LinLogInner::L2F32(s) => s.num_nodes(),
            LinLogInner::L3F64(s) => s.num_nodes(),
            LinLogInner::L3F32(s) => s.num_nodes(),
            LinLogInner::NdF64(s) => s.num_nodes(),
            LinLogInner::NdF32(s) => s.num_nodes(),
        }
    }

    #[getter]
    fn max_displacement(&self) -> f64 {
        match &self.inner {
            LinLogInner::L2F64(s) => s.max_displacement(),
            LinLogInner::L2F32(s) => s.max_displacement(),
            LinLogInner::L3F64(s) => s.max_displacement(),
            LinLogInner::L3F32(s) => s.max_displacement(),
            LinLogInner::NdF64(s) => s.max_displacement(),
            LinLogInner::NdF32(s) => s.max_displacement(),
        }
    }

    #[getter]
    fn dtype(&self) -> PyDtype {
        self.inner.dtype().to_py()
    }

    fn __repr__(&self) -> String {
        format!(
            "LinLogSolver(num_nodes={}, target={}, status={}, iteration={}/{}, dtype={})",
            self.num_nodes(),
            self.target().repr_str(),
            self.status().repr_str(),
            self.iteration(),
            format_optional_usize(self.total_iterations()),
            self.dtype().repr_str()
        )
    }
}

//! Cooperative Gansner, Koren, & North (2005) Stress Majorization layout solver bindings.

use egraph::core::{Layout2d, Layout3d, LayoutNd, ManifoldKind, ManifoldLayout2d};
use egraph::layout::{
    EuclideanPcg, GeodesicGradient, StressMajorizationConfig, StressMajorizationSolver,
    StressSparsificationPolicy,
};
use pyo3::prelude::*;

use crate::array_extract::extract_f64_1d;
use crate::csr_graph::PyGraph;
use crate::enums::{PyDtype, PySolverStatus, PyStressMajorizationBackend, PyTargetKind};
use crate::errors::core_error_to_py;
use crate::ffi_convert::{ScalarDtype, StrictF64, StrictUsize};
use crate::solver_common::format_optional_usize;

use super::distance_extract::extract_distance_matrix_2d;
use super::layout_dispatch::{
    DualTargetSolver, SolverAction, check_target_space, execute_target_action,
    extract_target_layout, validate_target_space,
};
use super::stress_majorization_inner::{
    StressMajorizationInner, StressStrategyChoice, match_stress_inner, match_stress_target,
    resolve_stress_strategy_pair,
};
use super::stress_sparsification::PyStressSparsificationPolicy;

/// Cooperative Gansner, Koren, & North (2005) Stress Majorization layout solver.
#[pyclass(name = "StressMajorizationSolver", module = "egraph._core")]
pub struct PyStressMajorizationSolver {
    inner: StressMajorizationInner,
    locked_manifold: Option<ManifoldKind>,
}

#[pymethods]
impl PyStressMajorizationSolver {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (
            graph,
            *,
            target = None,
            strategy = None,
            backend = None,
            epsilon = StrictF64(StressMajorizationConfig::default().epsilon),
            max_iterations = StrictUsize(StressMajorizationConfig::default().max_iterations),
            pcg_tolerance = StrictF64(StressMajorizationConfig::default().pcg_tolerance),
            pcg_max_iterations = None,
            min_norm = StrictF64(StressMajorizationConfig::default().min_norm),
            backtrack_alphas = None,
            sparsification = None,
            dtype = None
        ),
        text_signature = "(graph, *, target=None, strategy=None, backend=None, epsilon=1e-4, max_iterations=100, pcg_tolerance=1e-6, pcg_max_iterations=None, min_norm=1e-4, backtrack_alphas=None, sparsification=None, dtype=None)"
    )]
    fn new(
        py: Python<'_>,
        graph: &PyGraph,
        target: Option<PyTargetKind>,
        strategy: Option<PyStressMajorizationBackend>,
        backend: Option<PyStressMajorizationBackend>,
        epsilon: StrictF64,
        max_iterations: StrictUsize,
        pcg_tolerance: StrictF64,
        pcg_max_iterations: Option<StrictUsize>,
        min_norm: StrictF64,
        backtrack_alphas: Option<&Bound<'_, PyAny>>,
        sparsification: Option<PyStressSparsificationPolicy>,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        Self::from_graph(
            py,
            graph,
            target,
            strategy,
            backend,
            epsilon,
            max_iterations,
            pcg_tolerance,
            pcg_max_iterations,
            min_norm,
            backtrack_alphas,
            sparsification,
            dtype,
        )
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (
            graph,
            *,
            target = None,
            strategy = None,
            backend = None,
            epsilon = StrictF64(StressMajorizationConfig::default().epsilon),
            max_iterations = StrictUsize(StressMajorizationConfig::default().max_iterations),
            pcg_tolerance = StrictF64(StressMajorizationConfig::default().pcg_tolerance),
            pcg_max_iterations = None,
            min_norm = StrictF64(StressMajorizationConfig::default().min_norm),
            backtrack_alphas = None,
            sparsification = None,
            dtype = None
        ),
        text_signature = "(graph, *, target=None, strategy=None, backend=None, epsilon=1e-4, max_iterations=100, pcg_tolerance=1e-6, pcg_max_iterations=None, min_norm=1e-4, backtrack_alphas=None, sparsification=None, dtype=None)"
    )]
    fn from_graph(
        py: Python<'_>,
        graph: &PyGraph,
        target: Option<PyTargetKind>,
        strategy: Option<PyStressMajorizationBackend>,
        backend: Option<PyStressMajorizationBackend>,
        epsilon: StrictF64,
        max_iterations: StrictUsize,
        pcg_tolerance: StrictF64,
        pcg_max_iterations: Option<StrictUsize>,
        min_norm: StrictF64,
        backtrack_alphas: Option<&Bound<'_, PyAny>>,
        sparsification: Option<PyStressSparsificationPolicy>,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let target = target.unwrap_or(PyTargetKind::Layout2d);
        let dtype = dtype.unwrap_or(ScalarDtype::F64);
        let strat = resolve_stress_strategy_pair(target, strategy, backend)?;
        let mut cfg = StressMajorizationConfig::new()
            .with_epsilon(epsilon.0)
            .with_max_iterations(max_iterations.0)
            .with_pcg_tolerance(pcg_tolerance.0)
            .with_pcg_max_iterations(pcg_max_iterations.map(|v| v.0))
            .with_min_norm(min_norm.0)
            .with_sparsification(
                sparsification.map_or(StressSparsificationPolicy::None, |p| p.inner),
            );
        if let Some(obj) = backtrack_alphas.filter(|o| !o.is_none()) {
            cfg = cfg.with_backtrack_alphas(extract_f64_1d(obj, "backtrack_alphas")?);
        }
        cfg.validate().map_err(core_error_to_py)?;
        let g = graph.inner();
        let inner = py
            .detach(|| match (target, strat, dtype) {
                (PyTargetKind::Layout2d, StressStrategyChoice::EuclideanPcg, ScalarDtype::F64) => {
                    StressMajorizationSolver::<Layout2d<f64>, EuclideanPcg>::from_graph_with_strategy(
                        &*g, cfg, EuclideanPcg::new(),
                    ).map(StressMajorizationInner::L2PcgF64)
                }
                (PyTargetKind::Layout2d, StressStrategyChoice::EuclideanPcg, ScalarDtype::F32) => {
                    StressMajorizationSolver::<Layout2d<f32>, EuclideanPcg>::from_graph_with_strategy(
                        &*g, cfg, EuclideanPcg::new(),
                    ).map(StressMajorizationInner::L2PcgF32)
                }
                (PyTargetKind::Layout3d, StressStrategyChoice::EuclideanPcg, ScalarDtype::F64) => {
                    StressMajorizationSolver::<Layout3d<f64>, EuclideanPcg>::from_graph_with_strategy(
                        &*g, cfg, EuclideanPcg::new(),
                    ).map(StressMajorizationInner::L3PcgF64)
                }
                (PyTargetKind::Layout3d, StressStrategyChoice::EuclideanPcg, ScalarDtype::F32) => {
                    StressMajorizationSolver::<Layout3d<f32>, EuclideanPcg>::from_graph_with_strategy(
                        &*g, cfg, EuclideanPcg::new(),
                    ).map(StressMajorizationInner::L3PcgF32)
                }
                (PyTargetKind::LayoutNd, StressStrategyChoice::EuclideanPcg, ScalarDtype::F64) => {
                    StressMajorizationSolver::<LayoutNd<f64>, EuclideanPcg>::from_graph_with_strategy(
                        &*g, cfg, EuclideanPcg::new(),
                    ).map(StressMajorizationInner::NdPcgF64)
                }
                (PyTargetKind::LayoutNd, StressStrategyChoice::EuclideanPcg, ScalarDtype::F32) => {
                    StressMajorizationSolver::<LayoutNd<f32>, EuclideanPcg>::from_graph_with_strategy(
                        &*g, cfg, EuclideanPcg::new(),
                    ).map(StressMajorizationInner::NdPcgF32)
                }
                (PyTargetKind::Layout2d, StressStrategyChoice::GeodesicGradient, ScalarDtype::F64) => {
                    StressMajorizationSolver::<Layout2d<f64>, GeodesicGradient>::from_graph_with_strategy(
                        &*g, cfg, GeodesicGradient::new(),
                    ).map(StressMajorizationInner::L2GeoF64)
                }
                (PyTargetKind::Layout2d, StressStrategyChoice::GeodesicGradient, ScalarDtype::F32) => {
                    StressMajorizationSolver::<Layout2d<f32>, GeodesicGradient>::from_graph_with_strategy(
                        &*g, cfg, GeodesicGradient::new(),
                    ).map(StressMajorizationInner::L2GeoF32)
                }
                (PyTargetKind::Layout3d, StressStrategyChoice::GeodesicGradient, ScalarDtype::F64) => {
                    StressMajorizationSolver::<Layout3d<f64>, GeodesicGradient>::from_graph_with_strategy(
                        &*g, cfg, GeodesicGradient::new(),
                    ).map(StressMajorizationInner::L3GeoF64)
                }
                (PyTargetKind::Layout3d, StressStrategyChoice::GeodesicGradient, ScalarDtype::F32) => {
                    StressMajorizationSolver::<Layout3d<f32>, GeodesicGradient>::from_graph_with_strategy(
                        &*g, cfg, GeodesicGradient::new(),
                    ).map(StressMajorizationInner::L3GeoF32)
                }
                (PyTargetKind::LayoutNd, StressStrategyChoice::GeodesicGradient, ScalarDtype::F64) => {
                    StressMajorizationSolver::<LayoutNd<f64>, GeodesicGradient>::from_graph_with_strategy(
                        &*g, cfg, GeodesicGradient::new(),
                    ).map(StressMajorizationInner::NdGeoF64)
                }
                (PyTargetKind::LayoutNd, StressStrategyChoice::GeodesicGradient, ScalarDtype::F32) => {
                    StressMajorizationSolver::<LayoutNd<f32>, GeodesicGradient>::from_graph_with_strategy(
                        &*g, cfg, GeodesicGradient::new(),
                    ).map(StressMajorizationInner::NdGeoF32)
                }
                (PyTargetKind::Manifold2d, StressStrategyChoice::GeodesicGradient, ScalarDtype::F64) => {
                    StressMajorizationSolver::<ManifoldLayout2d<f64>, GeodesicGradient>::from_graph_with_strategy(
                        &*g, cfg, GeodesicGradient::new(),
                    ).map(StressMajorizationInner::M2GeoF64)
                }
                (PyTargetKind::Manifold2d, StressStrategyChoice::GeodesicGradient, ScalarDtype::F32) => {
                    StressMajorizationSolver::<ManifoldLayout2d<f32>, GeodesicGradient>::from_graph_with_strategy(
                        &*g, cfg, GeodesicGradient::new(),
                    ).map(StressMajorizationInner::M2GeoF32)
                }
                _ => unreachable!(),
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
        signature = (
            distances,
            *,
            target = None,
            strategy = None,
            backend = None,
            epsilon = StrictF64(StressMajorizationConfig::default().epsilon),
            max_iterations = StrictUsize(StressMajorizationConfig::default().max_iterations),
            pcg_tolerance = StrictF64(StressMajorizationConfig::default().pcg_tolerance),
            pcg_max_iterations = None,
            min_norm = StrictF64(StressMajorizationConfig::default().min_norm),
            backtrack_alphas = None,
            sparsification = None,
            dtype = None
        ),
        text_signature = "(distances, *, target=None, strategy=None, backend=None, epsilon=1e-4, max_iterations=100, pcg_tolerance=1e-6, pcg_max_iterations=None, min_norm=1e-4, backtrack_alphas=None, sparsification=None, dtype=None)"
    )]
    fn from_distance_matrix(
        py: Python<'_>,
        distances: &Bound<'_, PyAny>,
        target: Option<PyTargetKind>,
        strategy: Option<PyStressMajorizationBackend>,
        backend: Option<PyStressMajorizationBackend>,
        epsilon: StrictF64,
        max_iterations: StrictUsize,
        pcg_tolerance: StrictF64,
        pcg_max_iterations: Option<StrictUsize>,
        min_norm: StrictF64,
        backtrack_alphas: Option<&Bound<'_, PyAny>>,
        sparsification: Option<PyStressSparsificationPolicy>,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let target = target.unwrap_or(PyTargetKind::Layout2d);
        let dtype = dtype.unwrap_or(ScalarDtype::F64);
        let strat = resolve_stress_strategy_pair(target, strategy, backend)?;
        let mut cfg = StressMajorizationConfig::new()
            .with_epsilon(epsilon.0)
            .with_max_iterations(max_iterations.0)
            .with_pcg_tolerance(pcg_tolerance.0)
            .with_pcg_max_iterations(pcg_max_iterations.map(|v| v.0))
            .with_min_norm(min_norm.0)
            .with_sparsification(
                sparsification.map_or(StressSparsificationPolicy::None, |p| p.inner),
            );
        if let Some(obj) = backtrack_alphas.filter(|o| !o.is_none()) {
            cfg = cfg.with_backtrack_alphas(extract_f64_1d(obj, "backtrack_alphas")?);
        }
        cfg.validate().map_err(core_error_to_py)?;
        let (dists_flat, n) = extract_distance_matrix_2d(distances)?;
        let inner = py
            .detach(|| match (target, strat, dtype) {
                (PyTargetKind::Layout2d, StressStrategyChoice::EuclideanPcg, ScalarDtype::F64) => {
                    StressMajorizationSolver::<Layout2d<f64>, EuclideanPcg>::from_distance_matrix_with_strategy(
                        n, &dists_flat, cfg, EuclideanPcg::new(),
                    ).map(StressMajorizationInner::L2PcgF64)
                }
                (PyTargetKind::Layout2d, StressStrategyChoice::EuclideanPcg, ScalarDtype::F32) => {
                    StressMajorizationSolver::<Layout2d<f32>, EuclideanPcg>::from_distance_matrix_with_strategy(
                        n, &dists_flat, cfg, EuclideanPcg::new(),
                    ).map(StressMajorizationInner::L2PcgF32)
                }
                (PyTargetKind::Layout3d, StressStrategyChoice::EuclideanPcg, ScalarDtype::F64) => {
                    StressMajorizationSolver::<Layout3d<f64>, EuclideanPcg>::from_distance_matrix_with_strategy(
                        n, &dists_flat, cfg, EuclideanPcg::new(),
                    ).map(StressMajorizationInner::L3PcgF64)
                }
                (PyTargetKind::Layout3d, StressStrategyChoice::EuclideanPcg, ScalarDtype::F32) => {
                    StressMajorizationSolver::<Layout3d<f32>, EuclideanPcg>::from_distance_matrix_with_strategy(
                        n, &dists_flat, cfg, EuclideanPcg::new(),
                    ).map(StressMajorizationInner::L3PcgF32)
                }
                (PyTargetKind::LayoutNd, StressStrategyChoice::EuclideanPcg, ScalarDtype::F64) => {
                    StressMajorizationSolver::<LayoutNd<f64>, EuclideanPcg>::from_distance_matrix_with_strategy(
                        n, &dists_flat, cfg, EuclideanPcg::new(),
                    ).map(StressMajorizationInner::NdPcgF64)
                }
                (PyTargetKind::LayoutNd, StressStrategyChoice::EuclideanPcg, ScalarDtype::F32) => {
                    StressMajorizationSolver::<LayoutNd<f32>, EuclideanPcg>::from_distance_matrix_with_strategy(
                        n, &dists_flat, cfg, EuclideanPcg::new(),
                    ).map(StressMajorizationInner::NdPcgF32)
                }
                (PyTargetKind::Layout2d, StressStrategyChoice::GeodesicGradient, ScalarDtype::F64) => {
                    StressMajorizationSolver::<Layout2d<f64>, GeodesicGradient>::from_distance_matrix_with_strategy(
                        n, &dists_flat, cfg, GeodesicGradient::new(),
                    ).map(StressMajorizationInner::L2GeoF64)
                }
                (PyTargetKind::Layout2d, StressStrategyChoice::GeodesicGradient, ScalarDtype::F32) => {
                    StressMajorizationSolver::<Layout2d<f32>, GeodesicGradient>::from_distance_matrix_with_strategy(
                        n, &dists_flat, cfg, GeodesicGradient::new(),
                    ).map(StressMajorizationInner::L2GeoF32)
                }
                (PyTargetKind::Layout3d, StressStrategyChoice::GeodesicGradient, ScalarDtype::F64) => {
                    StressMajorizationSolver::<Layout3d<f64>, GeodesicGradient>::from_distance_matrix_with_strategy(
                        n, &dists_flat, cfg, GeodesicGradient::new(),
                    ).map(StressMajorizationInner::L3GeoF64)
                }
                (PyTargetKind::Layout3d, StressStrategyChoice::GeodesicGradient, ScalarDtype::F32) => {
                    StressMajorizationSolver::<Layout3d<f32>, GeodesicGradient>::from_distance_matrix_with_strategy(
                        n, &dists_flat, cfg, GeodesicGradient::new(),
                    ).map(StressMajorizationInner::L3GeoF32)
                }
                (PyTargetKind::LayoutNd, StressStrategyChoice::GeodesicGradient, ScalarDtype::F64) => {
                    StressMajorizationSolver::<LayoutNd<f64>, GeodesicGradient>::from_distance_matrix_with_strategy(
                        n, &dists_flat, cfg, GeodesicGradient::new(),
                    ).map(StressMajorizationInner::NdGeoF64)
                }
                (PyTargetKind::LayoutNd, StressStrategyChoice::GeodesicGradient, ScalarDtype::F32) => {
                    StressMajorizationSolver::<LayoutNd<f32>, GeodesicGradient>::from_distance_matrix_with_strategy(
                        n, &dists_flat, cfg, GeodesicGradient::new(),
                    ).map(StressMajorizationInner::NdGeoF32)
                }
                (PyTargetKind::Manifold2d, StressStrategyChoice::GeodesicGradient, ScalarDtype::F64) => {
                    StressMajorizationSolver::<ManifoldLayout2d<f64>, GeodesicGradient>::from_distance_matrix_with_strategy(
                        n, &dists_flat, cfg, GeodesicGradient::new(),
                    ).map(StressMajorizationInner::M2GeoF64)
                }
                (PyTargetKind::Manifold2d, StressStrategyChoice::GeodesicGradient, ScalarDtype::F32) => {
                    StressMajorizationSolver::<ManifoldLayout2d<f32>, GeodesicGradient>::from_distance_matrix_with_strategy(
                        n, &dists_flat, cfg, GeodesicGradient::new(),
                    ).map(StressMajorizationInner::M2GeoF32)
                }
                _ => unreachable!(),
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

    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn compute_stress(&mut self, py: Python<'_>, layout: &Bound<'_, PyAny>) -> PyResult<f64> {
        validate_target_space(&self.inner, &mut self.locked_manifold, py, layout)?;
        let mut extracted =
            extract_target_layout(layout, self.inner.target_kind(), self.inner.dtype())?;
        py.detach(
            || match_stress_target!(&self.inner, &mut extracted, (s, l) => s.compute_stress(l)),
        )
        .map_err(core_error_to_py)
    }

    #[getter]
    fn target(&self) -> PyTargetKind {
        self.inner.target_kind()
    }

    #[getter]
    fn last_stress(&self) -> Option<f64> {
        match_stress_inner!(&self.inner, s => s.last_stress())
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
        match_stress_inner!(&self.inner, s => s.num_nodes())
    }

    #[getter]
    fn dtype(&self) -> PyDtype {
        self.inner.dtype().to_py()
    }

    fn __repr__(&self) -> String {
        format!(
            "StressMajorizationSolver(num_nodes={}, target={}, status={}, iteration={}/{}, dtype={})",
            self.num_nodes(),
            self.target().repr_str(),
            self.status().repr_str(),
            self.iteration(),
            format_optional_usize(self.total_iterations()),
            self.dtype().repr_str()
        )
    }
}

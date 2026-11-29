//! Thin Python binding facade for `IbUmapSolver` (`Layout2d` only).

use egraph::layout::IbUmapConfig;
use egraph::layout::neighbor::BarnesHut as NeighborBarnesHut;
use egraph::neighborhood::DogVaradhanConfig;
use egraph::spatial::IbFftConfig;
use numpy::PyArray1;
use pyo3::prelude::*;

use crate::csr_graph::PyGraph;
use crate::enums::{
    InterpolationOrderArg, PyDtype, PyFieldRepulsionBackend, PySolverStatus, PyTargetKind,
};
use crate::ffi_convert::{ScalarDtype, StrictF64, StrictU64, StrictUsize};
use crate::layout_buffers::PyLayout2d;
use crate::neighborhood::{PyDogVaradhanLandmarks, PyKnnGraph, PySparseProbabilities};
use crate::solver_common::{DualIterativeSolver, SolverAction, execute_solver_action};

use super::fit_field_stats::PyFieldFftStats;
use super::ib_umap_builders::{
    IbUmapInner, build_ib_umap_from_fuzzy_set, build_ib_umap_from_knn,
    build_ib_umap_from_landmarks, build_ib_umap_new,
};
use super::ib_umap_damping::PyIbUmapHubDamping;

/// Cooperative interpolation-based batch Graph UMAP (`ibUMAP`) layout solver (`Layout2d`).
#[pyclass(name = "IbUmapSolver", module = "egraph._core")]
pub struct PyIbUmapSolver {
    inner: IbUmapInner,
}

#[pymethods]
impl PyIbUmapSolver {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (graph, *, target = None, max_2hop_per_node = StrictUsize(IbUmapConfig::default().max_2hop_per_node), degree = None, num_landmarks = StrictUsize(DogVaradhanConfig::default().n_landmarks), min_degree = StrictUsize(DogVaradhanConfig::default().min_degree), jl_dim = StrictUsize(DogVaradhanConfig::default().jl_dim), degree_normalize = DogVaradhanConfig::default().degree_normalize, p_exp = StrictF64(DogVaradhanConfig::default().p_exp), eps_psd = StrictF64(DogVaradhanConfig::default().eps_psd), t_coarse = StrictF64(DogVaradhanConfig::default().t_coarse), t1 = None, t2 = None, alpha = None, beta_floor = None, backend = None, iterations = StrictUsize(IbUmapConfig::default().iterations), learning_rate = StrictF64(IbUmapConfig::default().learning_rate), min_dist = StrictF64(IbUmapConfig::default().min_dist), spread = StrictF64(IbUmapConfig::default().spread), a = None, b = None, c_k = StrictF64(IbUmapConfig::default().c_k), repulsive_eps = StrictF64(IbUmapConfig::default().repulsive_eps), tau_scale = StrictF64(IbUmapConfig::default().tau_scale), sigma_iters = StrictUsize(IbUmapConfig::default().sigma_iters), sigma_tolerance = StrictF64(IbUmapConfig::default().sigma_tolerance), tier2_margin = StrictF64(IbUmapConfig::default().tier2_margin), min_dist_sq_clamp = StrictF64(IbUmapConfig::default().min_dist_sq_clamp), eps_dist = StrictF64(IbUmapConfig::default().eps_dist), hub_damping = IbUmapConfig::default().hub_damping, hub_damping_mode = None, hub_eta = None, normalize_attraction_by_median_row_sum = IbUmapConfig::default().normalize_attraction_by_median_row_sum, theta = StrictF64(NeighborBarnesHut::default().theta), quadtree_max_depth = StrictUsize(NeighborBarnesHut::default().quadtree_max_depth), coincident_dist_sq = StrictF64(NeighborBarnesHut::default().coincident_dist_sq), interpolation_order = None, intervals = StrictUsize(IbFftConfig::default().intervals), min_grid_dim = StrictUsize(IbFftConfig::default().min_grid_dim), max_grid_dim = StrictUsize(IbFftConfig::default().max_grid_dim), seed = StrictU64(IbUmapConfig::default().seed), dtype = None),
        text_signature = "(graph, *, target=None, max_2hop_per_node=32, degree=None, num_landmarks=64, min_degree=2, jl_dim=64, degree_normalize=True, p_exp=0.5, eps_psd=1e-4, t_coarse=48.0, t1=None, t2=None, alpha=None, beta_floor=None, backend=None, iterations=200, learning_rate=1.0, min_dist=0.1, spread=1.0, a=None, b=None, c_k=4.0, repulsive_eps=0.05, tau_scale=4.0, sigma_iters=64, sigma_tolerance=1e-5, tier2_margin=1.1, min_dist_sq_clamp=1e-8, eps_dist=1e-6, hub_damping=True, hub_damping_mode=None, hub_eta=None, normalize_attraction_by_median_row_sum=False, theta=0.5, quadtree_max_depth=32, coincident_dist_sq=1e-12, interpolation_order=None, intervals=25, min_grid_dim=64, max_grid_dim=512, seed=42, dtype=None)"
    )]
    fn new(
        py: Python<'_>,
        graph: &PyGraph,
        target: Option<PyTargetKind>,
        max_2hop_per_node: StrictUsize,
        degree: Option<StrictUsize>,
        num_landmarks: StrictUsize,
        min_degree: StrictUsize,
        jl_dim: StrictUsize,
        degree_normalize: bool,
        p_exp: StrictF64,
        eps_psd: StrictF64,
        t_coarse: StrictF64,
        t1: Option<StrictF64>,
        t2: Option<StrictF64>,
        alpha: Option<StrictF64>,
        beta_floor: Option<StrictF64>,
        backend: Option<PyFieldRepulsionBackend>,
        iterations: StrictUsize,
        learning_rate: StrictF64,
        min_dist: StrictF64,
        spread: StrictF64,
        a: Option<StrictF64>,
        b: Option<StrictF64>,
        c_k: StrictF64,
        repulsive_eps: StrictF64,
        tau_scale: StrictF64,
        sigma_iters: StrictUsize,
        sigma_tolerance: StrictF64,
        tier2_margin: StrictF64,
        min_dist_sq_clamp: StrictF64,
        eps_dist: StrictF64,
        hub_damping: bool,
        hub_damping_mode: Option<&PyIbUmapHubDamping>,
        hub_eta: Option<&Bound<'_, PyAny>>,
        normalize_attraction_by_median_row_sum: bool,
        theta: StrictF64,
        quadtree_max_depth: StrictUsize,
        coincident_dist_sq: StrictF64,
        interpolation_order: Option<InterpolationOrderArg>,
        intervals: StrictUsize,
        min_grid_dim: StrictUsize,
        max_grid_dim: StrictUsize,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let opts = ib_umap_common_opts! { target, backend, iterations, learning_rate, min_dist, spread, a, b, c_k, repulsive_eps, tau_scale, sigma_iters, sigma_tolerance, tier2_margin, min_dist_sq_clamp, eps_dist, hub_damping, hub_damping_mode, hub_eta, normalize_attraction_by_median_row_sum, theta, quadtree_max_depth, coincident_dist_sq, interpolation_order, intervals, min_grid_dim, max_grid_dim, seed };
        Ok(Self {
            inner: build_ib_umap_new(
                py,
                graph,
                max_2hop_per_node,
                degree,
                num_landmarks,
                min_degree,
                jl_dim,
                degree_normalize,
                p_exp,
                eps_psd,
                t_coarse,
                t1,
                t2,
                alpha,
                beta_floor,
                seed,
                opts,
                dtype.unwrap_or(ScalarDtype::F64),
            )?,
        })
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (graph, landmarks, max_2hop_per_node = StrictUsize(IbUmapConfig::default().max_2hop_per_node), *, target = None, backend = None, iterations = StrictUsize(IbUmapConfig::default().iterations), learning_rate = StrictF64(IbUmapConfig::default().learning_rate), min_dist = StrictF64(IbUmapConfig::default().min_dist), spread = StrictF64(IbUmapConfig::default().spread), a = None, b = None, c_k = StrictF64(IbUmapConfig::default().c_k), repulsive_eps = StrictF64(IbUmapConfig::default().repulsive_eps), tau_scale = StrictF64(IbUmapConfig::default().tau_scale), sigma_iters = StrictUsize(IbUmapConfig::default().sigma_iters), sigma_tolerance = StrictF64(IbUmapConfig::default().sigma_tolerance), tier2_margin = StrictF64(IbUmapConfig::default().tier2_margin), min_dist_sq_clamp = StrictF64(IbUmapConfig::default().min_dist_sq_clamp), eps_dist = StrictF64(IbUmapConfig::default().eps_dist), hub_damping = IbUmapConfig::default().hub_damping, hub_damping_mode = None, hub_eta = None, normalize_attraction_by_median_row_sum = IbUmapConfig::default().normalize_attraction_by_median_row_sum, theta = StrictF64(NeighborBarnesHut::default().theta), quadtree_max_depth = StrictUsize(NeighborBarnesHut::default().quadtree_max_depth), coincident_dist_sq = StrictF64(NeighborBarnesHut::default().coincident_dist_sq), interpolation_order = None, intervals = StrictUsize(IbFftConfig::default().intervals), min_grid_dim = StrictUsize(IbFftConfig::default().min_grid_dim), max_grid_dim = StrictUsize(IbFftConfig::default().max_grid_dim), seed = StrictU64(IbUmapConfig::default().seed), dtype = None),
        text_signature = "(graph, landmarks, max_2hop_per_node=32, *, target=None, backend=None, iterations=200, learning_rate=1.0, min_dist=0.1, spread=1.0, a=None, b=None, c_k=4.0, repulsive_eps=0.05, tau_scale=4.0, sigma_iters=64, sigma_tolerance=1e-5, tier2_margin=1.1, min_dist_sq_clamp=1e-8, eps_dist=1e-6, hub_damping=True, hub_damping_mode=None, hub_eta=None, normalize_attraction_by_median_row_sum=False, theta=0.5, quadtree_max_depth=32, coincident_dist_sq=1e-12, interpolation_order=None, intervals=25, min_grid_dim=64, max_grid_dim=512, seed=42, dtype=None)"
    )]
    fn from_landmarks(
        py: Python<'_>,
        graph: &PyGraph,
        landmarks: &PyDogVaradhanLandmarks,
        max_2hop_per_node: StrictUsize,
        target: Option<PyTargetKind>,
        backend: Option<PyFieldRepulsionBackend>,
        iterations: StrictUsize,
        learning_rate: StrictF64,
        min_dist: StrictF64,
        spread: StrictF64,
        a: Option<StrictF64>,
        b: Option<StrictF64>,
        c_k: StrictF64,
        repulsive_eps: StrictF64,
        tau_scale: StrictF64,
        sigma_iters: StrictUsize,
        sigma_tolerance: StrictF64,
        tier2_margin: StrictF64,
        min_dist_sq_clamp: StrictF64,
        eps_dist: StrictF64,
        hub_damping: bool,
        hub_damping_mode: Option<&PyIbUmapHubDamping>,
        hub_eta: Option<&Bound<'_, PyAny>>,
        normalize_attraction_by_median_row_sum: bool,
        theta: StrictF64,
        quadtree_max_depth: StrictUsize,
        coincident_dist_sq: StrictF64,
        interpolation_order: Option<InterpolationOrderArg>,
        intervals: StrictUsize,
        min_grid_dim: StrictUsize,
        max_grid_dim: StrictUsize,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let opts = ib_umap_common_opts! { target, backend, iterations, learning_rate, min_dist, spread, a, b, c_k, repulsive_eps, tau_scale, sigma_iters, sigma_tolerance, tier2_margin, min_dist_sq_clamp, eps_dist, hub_damping, hub_damping_mode, hub_eta, normalize_attraction_by_median_row_sum, theta, quadtree_max_depth, coincident_dist_sq, interpolation_order, intervals, min_grid_dim, max_grid_dim, seed };
        Ok(Self {
            inner: build_ib_umap_from_landmarks(
                py,
                graph,
                landmarks,
                max_2hop_per_node,
                opts,
                dtype.unwrap_or(ScalarDtype::F64),
            )?,
        })
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (knn, *, target = None, sigma_iters = StrictUsize(IbUmapConfig::default().sigma_iters), sigma_tolerance = StrictF64(IbUmapConfig::default().sigma_tolerance), backend = None, iterations = StrictUsize(IbUmapConfig::default().iterations), learning_rate = StrictF64(IbUmapConfig::default().learning_rate), min_dist = StrictF64(IbUmapConfig::default().min_dist), spread = StrictF64(IbUmapConfig::default().spread), a = None, b = None, c_k = StrictF64(IbUmapConfig::default().c_k), repulsive_eps = StrictF64(IbUmapConfig::default().repulsive_eps), tau_scale = StrictF64(IbUmapConfig::default().tau_scale), tier2_margin = StrictF64(IbUmapConfig::default().tier2_margin), min_dist_sq_clamp = StrictF64(IbUmapConfig::default().min_dist_sq_clamp), eps_dist = StrictF64(IbUmapConfig::default().eps_dist), hub_damping = IbUmapConfig::default().hub_damping, hub_damping_mode = None, hub_eta = None, normalize_attraction_by_median_row_sum = IbUmapConfig::default().normalize_attraction_by_median_row_sum, theta = StrictF64(NeighborBarnesHut::default().theta), quadtree_max_depth = StrictUsize(NeighborBarnesHut::default().quadtree_max_depth), coincident_dist_sq = StrictF64(NeighborBarnesHut::default().coincident_dist_sq), interpolation_order = None, intervals = StrictUsize(IbFftConfig::default().intervals), min_grid_dim = StrictUsize(IbFftConfig::default().min_grid_dim), max_grid_dim = StrictUsize(IbFftConfig::default().max_grid_dim), seed = StrictU64(IbUmapConfig::default().seed), dtype = None),
        text_signature = "(knn, *, target=None, sigma_iters=64, sigma_tolerance=1e-5, backend=None, iterations=200, learning_rate=1.0, min_dist=0.1, spread=1.0, a=None, b=None, c_k=4.0, repulsive_eps=0.05, tau_scale=4.0, tier2_margin=1.1, min_dist_sq_clamp=1e-8, eps_dist=1e-6, hub_damping=True, hub_damping_mode=None, hub_eta=None, normalize_attraction_by_median_row_sum=False, theta=0.5, quadtree_max_depth=32, coincident_dist_sq=1e-12, interpolation_order=None, intervals=25, min_grid_dim=64, max_grid_dim=512, seed=42, dtype=None)"
    )]
    fn from_knn(
        py: Python<'_>,
        knn: &PyKnnGraph,
        target: Option<PyTargetKind>,
        sigma_iters: StrictUsize,
        sigma_tolerance: StrictF64,
        backend: Option<PyFieldRepulsionBackend>,
        iterations: StrictUsize,
        learning_rate: StrictF64,
        min_dist: StrictF64,
        spread: StrictF64,
        a: Option<StrictF64>,
        b: Option<StrictF64>,
        c_k: StrictF64,
        repulsive_eps: StrictF64,
        tau_scale: StrictF64,
        tier2_margin: StrictF64,
        min_dist_sq_clamp: StrictF64,
        eps_dist: StrictF64,
        hub_damping: bool,
        hub_damping_mode: Option<&PyIbUmapHubDamping>,
        hub_eta: Option<&Bound<'_, PyAny>>,
        normalize_attraction_by_median_row_sum: bool,
        theta: StrictF64,
        quadtree_max_depth: StrictUsize,
        coincident_dist_sq: StrictF64,
        interpolation_order: Option<InterpolationOrderArg>,
        intervals: StrictUsize,
        min_grid_dim: StrictUsize,
        max_grid_dim: StrictUsize,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let opts = ib_umap_common_opts! { target, backend, iterations, learning_rate, min_dist, spread, a, b, c_k, repulsive_eps, tau_scale, sigma_iters, sigma_tolerance, tier2_margin, min_dist_sq_clamp, eps_dist, hub_damping, hub_damping_mode, hub_eta, normalize_attraction_by_median_row_sum, theta, quadtree_max_depth, coincident_dist_sq, interpolation_order, intervals, min_grid_dim, max_grid_dim, seed };
        Ok(Self {
            inner: build_ib_umap_from_knn(py, knn, opts, dtype.unwrap_or(ScalarDtype::F64))?,
        })
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (probs, *, target = None, degrees = None, backend = None, iterations = StrictUsize(IbUmapConfig::default().iterations), learning_rate = StrictF64(IbUmapConfig::default().learning_rate), min_dist = StrictF64(IbUmapConfig::default().min_dist), spread = StrictF64(IbUmapConfig::default().spread), a = None, b = None, c_k = StrictF64(IbUmapConfig::default().c_k), repulsive_eps = StrictF64(IbUmapConfig::default().repulsive_eps), tau_scale = StrictF64(IbUmapConfig::default().tau_scale), sigma_iters = StrictUsize(IbUmapConfig::default().sigma_iters), sigma_tolerance = StrictF64(IbUmapConfig::default().sigma_tolerance), tier2_margin = StrictF64(IbUmapConfig::default().tier2_margin), min_dist_sq_clamp = StrictF64(IbUmapConfig::default().min_dist_sq_clamp), eps_dist = StrictF64(IbUmapConfig::default().eps_dist), hub_damping = IbUmapConfig::default().hub_damping, hub_damping_mode = None, hub_eta = None, normalize_attraction_by_median_row_sum = IbUmapConfig::default().normalize_attraction_by_median_row_sum, theta = StrictF64(NeighborBarnesHut::default().theta), quadtree_max_depth = StrictUsize(NeighborBarnesHut::default().quadtree_max_depth), coincident_dist_sq = StrictF64(NeighborBarnesHut::default().coincident_dist_sq), interpolation_order = None, intervals = StrictUsize(IbFftConfig::default().intervals), min_grid_dim = StrictUsize(IbFftConfig::default().min_grid_dim), max_grid_dim = StrictUsize(IbFftConfig::default().max_grid_dim), seed = StrictU64(IbUmapConfig::default().seed), dtype = None),
        text_signature = "(probs, *, target=None, degrees=None, backend=None, iterations=200, learning_rate=1.0, min_dist=0.1, spread=1.0, a=None, b=None, c_k=4.0, repulsive_eps=0.05, tau_scale=4.0, sigma_iters=64, sigma_tolerance=1e-5, tier2_margin=1.1, min_dist_sq_clamp=1e-8, eps_dist=1e-6, hub_damping=True, hub_damping_mode=None, hub_eta=None, normalize_attraction_by_median_row_sum=False, theta=0.5, quadtree_max_depth=32, coincident_dist_sq=1e-12, interpolation_order=None, intervals=25, min_grid_dim=64, max_grid_dim=512, seed=42, dtype=None)"
    )]
    fn from_fuzzy_set(
        py: Python<'_>,
        probs: &PySparseProbabilities,
        target: Option<PyTargetKind>,
        degrees: Option<&Bound<'_, PyAny>>,
        backend: Option<PyFieldRepulsionBackend>,
        iterations: StrictUsize,
        learning_rate: StrictF64,
        min_dist: StrictF64,
        spread: StrictF64,
        a: Option<StrictF64>,
        b: Option<StrictF64>,
        c_k: StrictF64,
        repulsive_eps: StrictF64,
        tau_scale: StrictF64,
        sigma_iters: StrictUsize,
        sigma_tolerance: StrictF64,
        tier2_margin: StrictF64,
        min_dist_sq_clamp: StrictF64,
        eps_dist: StrictF64,
        hub_damping: bool,
        hub_damping_mode: Option<&PyIbUmapHubDamping>,
        hub_eta: Option<&Bound<'_, PyAny>>,
        normalize_attraction_by_median_row_sum: bool,
        theta: StrictF64,
        quadtree_max_depth: StrictUsize,
        coincident_dist_sq: StrictF64,
        interpolation_order: Option<InterpolationOrderArg>,
        intervals: StrictUsize,
        min_grid_dim: StrictUsize,
        max_grid_dim: StrictUsize,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let opts = ib_umap_common_opts! { target, backend, iterations, learning_rate, min_dist, spread, a, b, c_k, repulsive_eps, tau_scale, sigma_iters, sigma_tolerance, tier2_margin, min_dist_sq_clamp, eps_dist, hub_damping, hub_damping_mode, hub_eta, normalize_attraction_by_median_row_sum, theta, quadtree_max_depth, coincident_dist_sq, interpolation_order, intervals, min_grid_dim, max_grid_dim, seed };
        Ok(Self {
            inner: build_ib_umap_from_fuzzy_set(
                py,
                probs,
                degrees,
                opts,
                dtype.unwrap_or(ScalarDtype::F64),
            )?,
        })
    }

    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn validate_target(&self, py: Python<'_>, layout: &Bound<'_, PyLayout2d>) -> PyResult<()> {
        self.inner.validate_target_py(py, layout)
    }

    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn step(&mut self, py: Python<'_>, layout: &Bound<'_, PyLayout2d>) -> PyResult<PySolverStatus> {
        execute_solver_action(&mut self.inner, py, layout, SolverAction::Step)
    }

    #[pyo3(signature = (layout, steps), text_signature = "($self, layout, steps)")]
    fn run_steps(
        &mut self,
        py: Python<'_>,
        layout: &Bound<'_, PyLayout2d>,
        steps: StrictUsize,
    ) -> PyResult<PySolverStatus> {
        execute_solver_action(&mut self.inner, py, layout, SolverAction::RunSteps(steps.0))
    }

    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn run(&mut self, py: Python<'_>, layout: &Bound<'_, PyLayout2d>) -> PyResult<PySolverStatus> {
        execute_solver_action(&mut self.inner, py, layout, SolverAction::Run)
    }

    fn last_fft_stats(&self) -> Option<PyFieldFftStats> {
        self.inner.last_fft_stats()
    }

    #[getter]
    fn hub_eta<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.hub_eta())
    }

    #[getter]
    fn target(&self) -> PyTargetKind {
        PyTargetKind::Layout2d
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
    fn dtype(&self) -> PyDtype {
        self.inner.dtype().to_py()
    }
    #[getter]
    fn num_nodes(&self) -> usize {
        self.inner.num_nodes()
    }
    #[getter]
    fn current_rho(&self) -> f64 {
        1.0
    }
    #[getter]
    fn num_edges(&self) -> usize {
        self.inner.num_edges()
    }
    #[getter]
    fn total_fft_2d_calls(&self) -> u64 {
        self.inner.total_fft_2d_calls()
    }
    #[getter]
    fn a(&self) -> f64 {
        self.inner.a()
    }
    #[getter]
    fn b(&self) -> f64 {
        self.inner.b()
    }
    #[getter]
    fn ab(&self) -> (f64, f64) {
        self.inner.ab()
    }
    fn __repr__(&self) -> String {
        format!(
            "IbUmapSolver(num_nodes={}, status={}, iteration={}/{:?}, dtype={})",
            self.num_nodes(),
            self.status().repr_str(),
            self.iteration(),
            self.total_iterations(),
            self.dtype().repr_str()
        )
    }
}

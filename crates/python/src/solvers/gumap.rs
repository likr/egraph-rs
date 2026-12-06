//! Graph UMAP (`GuMapSolver`) layout solver bindings across `Layout2d | Layout3d | LayoutNd | ManifoldLayout2d`.

use egraph::core::ManifoldKind;
use egraph::layout::{GuMapConfig, GuMapSolver};
use egraph::neighborhood::DogVaradhanConfig;
use pyo3::prelude::*;

use crate::csr_graph::PyGraph;
use crate::enums::{PyDtype, PySolverStatus, PyTargetKind};
use crate::ffi_convert::{ScalarDtype, StrictF64, StrictU64, StrictUsize};
use crate::neighborhood::{PyDogVaradhanLandmarks, PyKnnGraph, PySparseProbabilities};
use crate::solver_common::format_optional_usize;

use super::gumap_builders::{
    GuMapConfigOpts, build_gumap_from_fuzzy_set, build_gumap_from_graph_dog, build_gumap_from_knn,
    build_gumap_from_landmarks,
};
use super::layout_dispatch::{
    DualTargetSolver, SolverAction, check_target_space, execute_target_action,
    impl_riemannian_target_solver, match_riemannian_target,
};

impl_riemannian_target_solver!(GuMapInner, GuMapSolver);

macro_rules! gumap_cfg_opts {
    ($it:expr, $nsr:expr, $lr:expr, $md:expr, $sp:expr, $a:expr, $b:expr, $si:expr, $st:expr, $sn:expr, $t2m:expr, $mdsc:expr, $rdse:expr, $gc:expr, $ed:expr, $seed:expr) => {
        GuMapConfigOpts {
            iterations: $it.0,
            negative_sample_rate: $nsr.0,
            learning_rate: $lr.0,
            min_dist: $md.0,
            spread: $sp.0,
            a: $a.map(|v| v.0),
            b: $b.map(|v| v.0),
            sigma_iters: $si.0,
            sigma_tolerance: $st.0,
            symmetric_negative: $sn,
            tier2_margin: $t2m.0,
            min_dist_sq_clamp: $mdsc.0,
            repulsive_dist_sq_eps: $rdse.0,
            grad_clamp: $gc.0,
            eps_dist: $ed.0,
            seed: $seed.0,
        }
    };
}

/// Cooperative Graph UMAP (`GuMap`) layout solver supporting `Layout2d`, `Layout3d`, `LayoutNd`, and `ManifoldLayout2d`.
#[pyclass(name = "GuMapSolver", module = "egraph._core")]
pub struct PyGuMapSolver {
    inner: GuMapInner,
    locked_manifold: Option<ManifoldKind>,
}

impl PyGuMapSolver {
    pub(super) fn from_inner(inner: GuMapInner) -> Self {
        Self {
            inner,
            locked_manifold: None,
        }
    }
}

#[pymethods]
impl PyGuMapSolver {
    /// Construct a `GuMapSolver` from a `Graph` using 1+2-hop priority CSR and regularized DoG Varadhan distances.
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (graph, max_2hop_per_node = StrictUsize(32), *, target = None, degree = StrictUsize(DogVaradhanConfig::default().degree), coarse_degree = StrictUsize(DogVaradhanConfig::default().coarse_degree), num_landmarks = StrictUsize(DogVaradhanConfig::default().n_landmarks), degree_normalize = DogVaradhanConfig::default().degree_normalize, p_exp = StrictF64(DogVaradhanConfig::default().p_exp), eps_psd = StrictF64(DogVaradhanConfig::default().eps_psd), t_coarse = StrictF64(DogVaradhanConfig::default().t_coarse), t1 = StrictF64(DogVaradhanConfig::default().t1), t2 = StrictF64(DogVaradhanConfig::default().t2), alpha = StrictF64(DogVaradhanConfig::default().alpha), beta_floor = StrictF64(DogVaradhanConfig::default().beta_floor), min_degree = StrictUsize(DogVaradhanConfig::default().min_degree), jl_dim = StrictUsize(DogVaradhanConfig::default().jl_dim), iterations = StrictUsize(GuMapConfig::default().iterations), negative_sample_rate = StrictUsize(GuMapConfig::default().negative_sample_rate), learning_rate = StrictF64(GuMapConfig::default().learning_rate), min_dist = StrictF64(GuMapConfig::default().min_dist), spread = StrictF64(GuMapConfig::default().spread), a = None, b = None, sigma_iters = StrictUsize(GuMapConfig::default().sigma_iters), sigma_tolerance = StrictF64(GuMapConfig::default().sigma_tolerance), symmetric_negative = GuMapConfig::default().symmetric_negative, tier2_margin = StrictF64(GuMapConfig::default().tier2_margin), min_dist_sq_clamp = StrictF64(GuMapConfig::default().min_dist_sq_clamp), repulsive_dist_sq_eps = StrictF64(GuMapConfig::default().repulsive_dist_sq_eps), grad_clamp = StrictF64(GuMapConfig::default().grad_clamp), eps_dist = StrictF64(GuMapConfig::default().eps_dist), seed = StrictU64(GuMapConfig::default().seed), dtype = None),
        text_signature = "(graph, max_2hop_per_node=32, *, target=None, degree=40, coarse_degree=75, num_landmarks=64, degree_normalize=True, p_exp=0.5, eps_psd=1e-4, t_coarse=48.0, t1=1.0, t2=4.0, alpha=0.5, beta_floor=1e-4, min_degree=2, jl_dim=64, iterations=200, negative_sample_rate=5, learning_rate=1.0, min_dist=0.1, spread=1.0, a=None, b=None, sigma_iters=64, sigma_tolerance=1e-5, symmetric_negative=True, tier2_margin=1.1, min_dist_sq_clamp=1e-8, repulsive_dist_sq_eps=1e-4, grad_clamp=4.0, eps_dist=1e-6, seed=42, dtype=None)"
    )]
    fn new(
        py: Python<'_>,
        graph: &PyGraph,
        max_2hop_per_node: StrictUsize,
        target: Option<PyTargetKind>,
        degree: StrictUsize,
        coarse_degree: StrictUsize,
        num_landmarks: StrictUsize,
        degree_normalize: bool,
        p_exp: StrictF64,
        eps_psd: StrictF64,
        t_coarse: StrictF64,
        t1: StrictF64,
        t2: StrictF64,
        alpha: StrictF64,
        beta_floor: StrictF64,
        min_degree: StrictUsize,
        jl_dim: StrictUsize,
        iterations: StrictUsize,
        negative_sample_rate: StrictUsize,
        learning_rate: StrictF64,
        min_dist: StrictF64,
        spread: StrictF64,
        a: Option<StrictF64>,
        b: Option<StrictF64>,
        sigma_iters: StrictUsize,
        sigma_tolerance: StrictF64,
        symmetric_negative: bool,
        tier2_margin: StrictF64,
        min_dist_sq_clamp: StrictF64,
        repulsive_dist_sq_eps: StrictF64,
        grad_clamp: StrictF64,
        eps_dist: StrictF64,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let opts = gumap_cfg_opts! { iterations, negative_sample_rate, learning_rate, min_dist, spread, a, b, sigma_iters, sigma_tolerance, symmetric_negative, tier2_margin, min_dist_sq_clamp, repulsive_dist_sq_eps, grad_clamp, eps_dist, seed };
        build_gumap_from_graph_dog(
            py,
            graph,
            max_2hop_per_node,
            target.unwrap_or(PyTargetKind::Layout2d),
            degree,
            coarse_degree,
            num_landmarks,
            degree_normalize,
            p_exp,
            eps_psd,
            t_coarse,
            t1,
            t2,
            alpha,
            beta_floor,
            min_degree,
            jl_dim,
            &opts,
            dtype.unwrap_or(ScalarDtype::F64),
        )
    }

    /// Construct a `GuMapSolver` from a precomputed fuzzy simplicial set `SparseProbabilities`.
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (probs, *, target = None, iterations = StrictUsize(GuMapConfig::default().iterations), negative_sample_rate = StrictUsize(GuMapConfig::default().negative_sample_rate), learning_rate = StrictF64(GuMapConfig::default().learning_rate), min_dist = StrictF64(GuMapConfig::default().min_dist), spread = StrictF64(GuMapConfig::default().spread), a = None, b = None, sigma_iters = StrictUsize(GuMapConfig::default().sigma_iters), sigma_tolerance = StrictF64(GuMapConfig::default().sigma_tolerance), symmetric_negative = GuMapConfig::default().symmetric_negative, tier2_margin = StrictF64(GuMapConfig::default().tier2_margin), min_dist_sq_clamp = StrictF64(GuMapConfig::default().min_dist_sq_clamp), repulsive_dist_sq_eps = StrictF64(GuMapConfig::default().repulsive_dist_sq_eps), grad_clamp = StrictF64(GuMapConfig::default().grad_clamp), eps_dist = StrictF64(GuMapConfig::default().eps_dist), seed = StrictU64(GuMapConfig::default().seed), dtype = None),
        text_signature = "(probs, *, target=None, iterations=200, negative_sample_rate=5, learning_rate=1.0, min_dist=0.1, spread=1.0, a=None, b=None, sigma_iters=64, sigma_tolerance=1e-5, symmetric_negative=True, tier2_margin=1.1, min_dist_sq_clamp=1e-8, repulsive_dist_sq_eps=1e-4, grad_clamp=4.0, eps_dist=1e-6, seed=42, dtype=None)"
    )]
    fn from_fuzzy_set(
        py: Python<'_>,
        probs: &PySparseProbabilities,
        target: Option<PyTargetKind>,
        iterations: StrictUsize,
        negative_sample_rate: StrictUsize,
        learning_rate: StrictF64,
        min_dist: StrictF64,
        spread: StrictF64,
        a: Option<StrictF64>,
        b: Option<StrictF64>,
        sigma_iters: StrictUsize,
        sigma_tolerance: StrictF64,
        symmetric_negative: bool,
        tier2_margin: StrictF64,
        min_dist_sq_clamp: StrictF64,
        repulsive_dist_sq_eps: StrictF64,
        grad_clamp: StrictF64,
        eps_dist: StrictF64,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let opts = gumap_cfg_opts! { iterations, negative_sample_rate, learning_rate, min_dist, spread, a, b, sigma_iters, sigma_tolerance, symmetric_negative, tier2_margin, min_dist_sq_clamp, repulsive_dist_sq_eps, grad_clamp, eps_dist, seed };
        build_gumap_from_fuzzy_set(
            py,
            probs,
            target.unwrap_or(PyTargetKind::Layout2d),
            &opts,
            dtype.unwrap_or(ScalarDtype::F64),
        )
    }

    /// Construct a `GuMapSolver` from a validated `KnnGraph` via `compute_fuzzy_simplicial_set`.
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (knn, *, target = None, iterations = StrictUsize(GuMapConfig::default().iterations), negative_sample_rate = StrictUsize(GuMapConfig::default().negative_sample_rate), learning_rate = StrictF64(GuMapConfig::default().learning_rate), min_dist = StrictF64(GuMapConfig::default().min_dist), spread = StrictF64(GuMapConfig::default().spread), a = None, b = None, sigma_iters = StrictUsize(GuMapConfig::default().sigma_iters), sigma_tolerance = StrictF64(GuMapConfig::default().sigma_tolerance), symmetric_negative = GuMapConfig::default().symmetric_negative, tier2_margin = StrictF64(GuMapConfig::default().tier2_margin), min_dist_sq_clamp = StrictF64(GuMapConfig::default().min_dist_sq_clamp), repulsive_dist_sq_eps = StrictF64(GuMapConfig::default().repulsive_dist_sq_eps), grad_clamp = StrictF64(GuMapConfig::default().grad_clamp), eps_dist = StrictF64(GuMapConfig::default().eps_dist), seed = StrictU64(GuMapConfig::default().seed), dtype = None),
        text_signature = "(knn, *, target=None, iterations=200, negative_sample_rate=5, learning_rate=1.0, min_dist=0.1, spread=1.0, a=None, b=None, sigma_iters=64, sigma_tolerance=1e-5, symmetric_negative=True, tier2_margin=1.1, min_dist_sq_clamp=1e-8, repulsive_dist_sq_eps=1e-4, grad_clamp=4.0, eps_dist=1e-6, seed=42, dtype=None)"
    )]
    fn from_knn(
        py: Python<'_>,
        knn: &PyKnnGraph,
        target: Option<PyTargetKind>,
        iterations: StrictUsize,
        negative_sample_rate: StrictUsize,
        learning_rate: StrictF64,
        min_dist: StrictF64,
        spread: StrictF64,
        a: Option<StrictF64>,
        b: Option<StrictF64>,
        sigma_iters: StrictUsize,
        sigma_tolerance: StrictF64,
        symmetric_negative: bool,
        tier2_margin: StrictF64,
        min_dist_sq_clamp: StrictF64,
        repulsive_dist_sq_eps: StrictF64,
        grad_clamp: StrictF64,
        eps_dist: StrictF64,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let opts = gumap_cfg_opts! { iterations, negative_sample_rate, learning_rate, min_dist, spread, a, b, sigma_iters, sigma_tolerance, symmetric_negative, tier2_margin, min_dist_sq_clamp, repulsive_dist_sq_eps, grad_clamp, eps_dist, seed };
        build_gumap_from_knn(
            py,
            knn,
            target.unwrap_or(PyTargetKind::Layout2d),
            &opts,
            dtype.unwrap_or(ScalarDtype::F64),
        )
    }

    /// Construct a `GuMapSolver` from a `Graph` using 1+2-hop priority CSR and regularized DoG Varadhan distances.
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (graph, max_2hop_per_node = StrictUsize(32), *, target = None, degree = StrictUsize(DogVaradhanConfig::default().degree), coarse_degree = StrictUsize(DogVaradhanConfig::default().coarse_degree), num_landmarks = StrictUsize(DogVaradhanConfig::default().n_landmarks), degree_normalize = DogVaradhanConfig::default().degree_normalize, p_exp = StrictF64(DogVaradhanConfig::default().p_exp), eps_psd = StrictF64(DogVaradhanConfig::default().eps_psd), t_coarse = StrictF64(DogVaradhanConfig::default().t_coarse), t1 = StrictF64(DogVaradhanConfig::default().t1), t2 = StrictF64(DogVaradhanConfig::default().t2), alpha = StrictF64(DogVaradhanConfig::default().alpha), beta_floor = StrictF64(DogVaradhanConfig::default().beta_floor), min_degree = StrictUsize(DogVaradhanConfig::default().min_degree), jl_dim = StrictUsize(DogVaradhanConfig::default().jl_dim), iterations = StrictUsize(GuMapConfig::default().iterations), negative_sample_rate = StrictUsize(GuMapConfig::default().negative_sample_rate), learning_rate = StrictF64(GuMapConfig::default().learning_rate), min_dist = StrictF64(GuMapConfig::default().min_dist), spread = StrictF64(GuMapConfig::default().spread), a = None, b = None, sigma_iters = StrictUsize(GuMapConfig::default().sigma_iters), sigma_tolerance = StrictF64(GuMapConfig::default().sigma_tolerance), symmetric_negative = GuMapConfig::default().symmetric_negative, tier2_margin = StrictF64(GuMapConfig::default().tier2_margin), min_dist_sq_clamp = StrictF64(GuMapConfig::default().min_dist_sq_clamp), repulsive_dist_sq_eps = StrictF64(GuMapConfig::default().repulsive_dist_sq_eps), grad_clamp = StrictF64(GuMapConfig::default().grad_clamp), eps_dist = StrictF64(GuMapConfig::default().eps_dist), seed = StrictU64(GuMapConfig::default().seed), dtype = None),
        text_signature = "(graph, max_2hop_per_node=32, *, target=None, degree=40, coarse_degree=75, num_landmarks=64, degree_normalize=True, p_exp=0.5, eps_psd=1e-4, t_coarse=48.0, t1=1.0, t2=4.0, alpha=0.5, beta_floor=1e-4, min_degree=2, jl_dim=64, iterations=200, negative_sample_rate=5, learning_rate=1.0, min_dist=0.1, spread=1.0, a=None, b=None, sigma_iters=64, sigma_tolerance=1e-5, symmetric_negative=True, tier2_margin=1.1, min_dist_sq_clamp=1e-8, repulsive_dist_sq_eps=1e-4, grad_clamp=4.0, eps_dist=1e-6, seed=42, dtype=None)"
    )]
    fn from_graph_dog(
        py: Python<'_>,
        graph: &PyGraph,
        max_2hop_per_node: StrictUsize,
        target: Option<PyTargetKind>,
        degree: StrictUsize,
        coarse_degree: StrictUsize,
        num_landmarks: StrictUsize,
        degree_normalize: bool,
        p_exp: StrictF64,
        eps_psd: StrictF64,
        t_coarse: StrictF64,
        t1: StrictF64,
        t2: StrictF64,
        alpha: StrictF64,
        beta_floor: StrictF64,
        min_degree: StrictUsize,
        jl_dim: StrictUsize,
        iterations: StrictUsize,
        negative_sample_rate: StrictUsize,
        learning_rate: StrictF64,
        min_dist: StrictF64,
        spread: StrictF64,
        a: Option<StrictF64>,
        b: Option<StrictF64>,
        sigma_iters: StrictUsize,
        sigma_tolerance: StrictF64,
        symmetric_negative: bool,
        tier2_margin: StrictF64,
        min_dist_sq_clamp: StrictF64,
        repulsive_dist_sq_eps: StrictF64,
        grad_clamp: StrictF64,
        eps_dist: StrictF64,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let opts = gumap_cfg_opts! { iterations, negative_sample_rate, learning_rate, min_dist, spread, a, b, sigma_iters, sigma_tolerance, symmetric_negative, tier2_margin, min_dist_sq_clamp, repulsive_dist_sq_eps, grad_clamp, eps_dist, seed };
        build_gumap_from_graph_dog(
            py,
            graph,
            max_2hop_per_node,
            target.unwrap_or(PyTargetKind::Layout2d),
            degree,
            coarse_degree,
            num_landmarks,
            degree_normalize,
            p_exp,
            eps_psd,
            t_coarse,
            t1,
            t2,
            alpha,
            beta_floor,
            min_degree,
            jl_dim,
            &opts,
            dtype.unwrap_or(ScalarDtype::F64),
        )
    }

    /// Construct a `GuMapSolver` from precomputed `DogVaradhanLandmarks` and 1+2-hop priority CSR.
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (graph, landmarks, max_2hop_per_node = StrictUsize(32), *, target = None, iterations = StrictUsize(GuMapConfig::default().iterations), negative_sample_rate = StrictUsize(GuMapConfig::default().negative_sample_rate), learning_rate = StrictF64(GuMapConfig::default().learning_rate), min_dist = StrictF64(GuMapConfig::default().min_dist), spread = StrictF64(GuMapConfig::default().spread), a = None, b = None, sigma_iters = StrictUsize(GuMapConfig::default().sigma_iters), sigma_tolerance = StrictF64(GuMapConfig::default().sigma_tolerance), symmetric_negative = GuMapConfig::default().symmetric_negative, tier2_margin = StrictF64(GuMapConfig::default().tier2_margin), min_dist_sq_clamp = StrictF64(GuMapConfig::default().min_dist_sq_clamp), repulsive_dist_sq_eps = StrictF64(GuMapConfig::default().repulsive_dist_sq_eps), grad_clamp = StrictF64(GuMapConfig::default().grad_clamp), eps_dist = StrictF64(GuMapConfig::default().eps_dist), seed = StrictU64(GuMapConfig::default().seed), dtype = None),
        text_signature = "(graph, landmarks, max_2hop_per_node=32, *, target=None, iterations=200, negative_sample_rate=5, learning_rate=1.0, min_dist=0.1, spread=1.0, a=None, b=None, sigma_iters=64, sigma_tolerance=1e-5, symmetric_negative=True, tier2_margin=1.1, min_dist_sq_clamp=1e-8, repulsive_dist_sq_eps=1e-4, grad_clamp=4.0, eps_dist=1e-6, seed=42, dtype=None)"
    )]
    fn from_landmarks(
        py: Python<'_>,
        graph: &PyGraph,
        landmarks: &PyDogVaradhanLandmarks,
        max_2hop_per_node: StrictUsize,
        target: Option<PyTargetKind>,
        iterations: StrictUsize,
        negative_sample_rate: StrictUsize,
        learning_rate: StrictF64,
        min_dist: StrictF64,
        spread: StrictF64,
        a: Option<StrictF64>,
        b: Option<StrictF64>,
        sigma_iters: StrictUsize,
        sigma_tolerance: StrictF64,
        symmetric_negative: bool,
        tier2_margin: StrictF64,
        min_dist_sq_clamp: StrictF64,
        repulsive_dist_sq_eps: StrictF64,
        grad_clamp: StrictF64,
        eps_dist: StrictF64,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let opts = gumap_cfg_opts! { iterations, negative_sample_rate, learning_rate, min_dist, spread, a, b, sigma_iters, sigma_tolerance, symmetric_negative, tier2_margin, min_dist_sq_clamp, repulsive_dist_sq_eps, grad_clamp, eps_dist, seed };
        build_gumap_from_landmarks(
            py,
            graph,
            landmarks,
            max_2hop_per_node,
            target.unwrap_or(PyTargetKind::Layout2d),
            &opts,
            dtype.unwrap_or(ScalarDtype::F64),
        )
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
    fn num_edges(&self) -> usize {
        match_riemannian_target!(GuMapInner, &self.inner, s => s.num_edges())
    }
    #[getter]
    fn num_nodes(&self) -> usize {
        match_riemannian_target!(GuMapInner, &self.inner, s => s.num_nodes())
    }
    #[getter]
    fn a(&self) -> f64 {
        self.ab().0
    }
    #[getter]
    fn b(&self) -> f64 {
        self.ab().1
    }
    #[getter]
    fn ab(&self) -> (f64, f64) {
        match_riemannian_target!(GuMapInner, &self.inner, s => s.ab())
    }
    #[getter]
    fn dtype(&self) -> PyDtype {
        self.inner.dtype().to_py()
    }

    fn __repr__(&self) -> String {
        format!(
            "GuMapSolver(num_nodes={}, target={}, num_edges={}, status={}, iteration={}/{}, dtype={})",
            self.num_nodes(),
            self.target().repr_str(),
            self.num_edges(),
            self.status().repr_str(),
            self.iteration(),
            format_optional_usize(self.total_iterations()),
            self.dtype().repr_str()
        )
    }
}

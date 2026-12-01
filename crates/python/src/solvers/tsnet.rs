//! Thin Python binding facade for `TsNetSolver`.

use egraph::core::ManifoldKind;
use egraph::layout::neighbor::{BarnesHut as NeighborBarnesHut, Exact as NeighborExact};
use egraph::layout::{Auto2d, TsNetConfig};
use egraph::spatial::IbFftConfig;
use pyo3::prelude::*;

use crate::csr_graph::PyGraph;
use crate::enums::{
    InterpolationOrderArg, PyDtype, PySolverStatus, PyTargetKind, PyTsNetBackend,
    PyTwoHopSamplingMode,
};
use crate::ffi_convert::{ScalarDtype, StrictF64, StrictU64, StrictUsize};
use crate::neighborhood::{PyKnnGraph, PySparseProbabilities};
use crate::solver_common::SolverAction;

use super::fit_field_stats::PyFitFieldStats;
use super::layout_dispatch::{DualTargetSolver, execute_target_action, validate_target_space};
use super::tsnet_builders::{
    build_from_graph_partial_bfs, build_from_graph_row_normalized, build_from_knn,
    build_from_probabilities, build_from_probabilities_with_stages, build_pure_2hop,
};
use super::tsnet_config::TsNetInner;
use super::tsnet_conformal::{PyFieldRepulsionKernel, PyUnifiedMetricAnchor};
use super::tsnet_presets::{build_graph_tsne, build_l_tsnet, build_rn_tsnet};

/// Cooperative unified tsNET solver supporting `TargetKind` (`Layout2d`, `Layout3d`,
/// `LayoutNd`, `Manifold2d`) and `TsNetBackend` repulsion backends.
#[pyclass(name = "TsNetSolver", module = "egraph._core")]
pub struct PyTsNetSolver {
    inner: TsNetInner,
    locked_manifold: Option<ManifoldKind>,
}

impl PyTsNetSolver {
    pub(super) fn from_inner(inner: TsNetInner) -> Self {
        Self {
            inner,
            locked_manifold: None,
        }
    }
}

#[pymethods]
impl PyTsNetSolver {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (graph, backend = None, *, target = None, perplexity_c = StrictF64(TsNetConfig::default().perplexity_c), min_perplexity = StrictF64(TsNetConfig::default().min_perplexity), max_perplexity = StrictF64(TsNetConfig::default().max_perplexity), power = StrictF64(TsNetConfig::default().power), sigma_iters = StrictUsize(TsNetConfig::default().sigma_iters), sigma_tolerance = StrictF64(TsNetConfig::default().sigma_tolerance), row_normalize = false, stage_iterations = None, exaggeration = StrictF64(TsNetConfig::default().stages[0].exaggeration), lambda_c_stage1 = StrictF64(TsNetConfig::default().stages[0].lambda_c), lambda_c_stage2 = StrictF64(TsNetConfig::default().stages[1].lambda_c), lambda_c_stage3 = StrictF64(TsNetConfig::default().stages[2].lambda_c), lambda_r_stage3 = StrictF64(TsNetConfig::default().stages[2].lambda_r), learning_rate = None, learning_rate_divisor = StrictF64(TsNetConfig::default().learning_rate_divisor), momentum = StrictF64(TsNetConfig::default().momentum), epsilon_r = StrictF64(TsNetConfig::default().epsilon_r), theta = StrictF64(NeighborBarnesHut::default().theta), intervals = StrictUsize(IbFftConfig::default().intervals), interpolation_order = None, min_grid_dim = StrictUsize(IbFftConfig::default().min_grid_dim), max_grid_dim = StrictUsize(IbFftConfig::default().max_grid_dim), jacobi_precondition = TsNetConfig::default().jacobi_precondition, min_lambda_sum = StrictF64(TsNetConfig::default().min_lambda_sum), exact_threshold = StrictUsize(Auto2d::default().exact_threshold), min_total_z = StrictF64(NeighborExact::default().min_total_z), entropy_min_dist = StrictF64(NeighborExact::default().entropy_min_dist), quadtree_max_depth = StrictUsize(NeighborBarnesHut::default().quadtree_max_depth), coincident_dist_sq = StrictF64(NeighborBarnesHut::default().coincident_dist_sq), lr_warmup_steps = None, max_step_norm = None, seed = StrictU64(TsNetConfig::default().seed), dtype = None),
        text_signature = "(graph, backend=None, *, target=None, perplexity_c=0.9, min_perplexity=5.0, max_perplexity=1200.0, power=2.0, sigma_iters=50, sigma_tolerance=1e-5, row_normalize=False, stage_iterations=None, exaggeration=4.0, lambda_c_stage1=0.1, lambda_c_stage2=0.01, lambda_c_stage3=0.0, lambda_r_stage3=0.0, learning_rate=None, learning_rate_divisor=3.0, momentum=0.8, epsilon_r=0.05, theta=0.5, intervals=25, interpolation_order=None, min_grid_dim=64, max_grid_dim=512, jacobi_precondition=True, min_lambda_sum=1e-12, exact_threshold=256, min_total_z=1e-12, entropy_min_dist=1e-12, quadtree_max_depth=32, coincident_dist_sq=1e-12, lr_warmup_steps=None, max_step_norm=None, seed=42, dtype=None)"
    )]
    fn new(
        py: Python<'_>,
        graph: &PyGraph,
        backend: Option<PyTsNetBackend>,
        target: Option<PyTargetKind>,
        perplexity_c: StrictF64,
        min_perplexity: StrictF64,
        max_perplexity: StrictF64,
        power: StrictF64,
        sigma_iters: StrictUsize,
        sigma_tolerance: StrictF64,
        row_normalize: bool,
        stage_iterations: Option<&Bound<'_, PyAny>>,
        exaggeration: StrictF64,
        lambda_c_stage1: StrictF64,
        lambda_c_stage2: StrictF64,
        lambda_c_stage3: StrictF64,
        lambda_r_stage3: StrictF64,
        learning_rate: Option<StrictF64>,
        learning_rate_divisor: StrictF64,
        momentum: StrictF64,
        epsilon_r: StrictF64,
        theta: StrictF64,
        intervals: StrictUsize,
        interpolation_order: Option<InterpolationOrderArg>,
        min_grid_dim: StrictUsize,
        max_grid_dim: StrictUsize,
        jacobi_precondition: bool,
        min_lambda_sum: StrictF64,
        exact_threshold: StrictUsize,
        min_total_z: StrictF64,
        entropy_min_dist: StrictF64,
        quadtree_max_depth: StrictUsize,
        coincident_dist_sq: StrictF64,
        lr_warmup_steps: Option<StrictUsize>,
        max_step_norm: Option<StrictF64>,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let bo = tsnet_backend_opts! { exact_threshold, min_total_z, entropy_min_dist, quadtree_max_depth, coincident_dist_sq };
        let opts = tsnet_stage_opts! { stage_iterations, exaggeration, lambda_c_stage1, lambda_c_stage2, lambda_c_stage3, lambda_r_stage3, learning_rate, learning_rate_divisor, jacobi_precondition, momentum, epsilon_r, theta, intervals, interpolation_order, min_grid_dim, max_grid_dim, min_lambda_sum, lr_warmup_steps, max_step_norm, bo, seed };
        tsnet_call! { build_pure_2hop, py, graph, target.unwrap_or(PyTargetKind::Layout2d), backend.unwrap_or(PyTsNetBackend::Auto), perplexity_c, min_perplexity, max_perplexity, power, sigma_iters, sigma_tolerance, row_normalize, opts, dtype.unwrap_or(ScalarDtype::F64) }
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (graph, backend = None, *, target = None, perplexity_c = StrictF64(TsNetConfig::default().perplexity_c), min_perplexity = StrictF64(TsNetConfig::default().min_perplexity), max_perplexity = StrictF64(TsNetConfig::default().max_perplexity), power = StrictF64(TsNetConfig::default().power), sigma_iters = StrictUsize(TsNetConfig::default().sigma_iters), sigma_tolerance = StrictF64(TsNetConfig::default().sigma_tolerance), row_normalize = false, stage_iterations = None, exaggeration = StrictF64(TsNetConfig::default().stages[0].exaggeration), lambda_c_stage1 = StrictF64(TsNetConfig::default().stages[0].lambda_c), lambda_c_stage2 = StrictF64(TsNetConfig::default().stages[1].lambda_c), lambda_c_stage3 = StrictF64(TsNetConfig::default().stages[2].lambda_c), lambda_r_stage3 = StrictF64(TsNetConfig::default().stages[2].lambda_r), learning_rate = None, learning_rate_divisor = StrictF64(TsNetConfig::default().learning_rate_divisor), momentum = StrictF64(TsNetConfig::default().momentum), epsilon_r = StrictF64(TsNetConfig::default().epsilon_r), theta = StrictF64(NeighborBarnesHut::default().theta), intervals = StrictUsize(IbFftConfig::default().intervals), interpolation_order = None, min_grid_dim = StrictUsize(IbFftConfig::default().min_grid_dim), max_grid_dim = StrictUsize(IbFftConfig::default().max_grid_dim), jacobi_precondition = TsNetConfig::default().jacobi_precondition, min_lambda_sum = StrictF64(TsNetConfig::default().min_lambda_sum), exact_threshold = StrictUsize(Auto2d::default().exact_threshold), min_total_z = StrictF64(NeighborExact::default().min_total_z), entropy_min_dist = StrictF64(NeighborExact::default().entropy_min_dist), quadtree_max_depth = StrictUsize(NeighborBarnesHut::default().quadtree_max_depth), coincident_dist_sq = StrictF64(NeighborBarnesHut::default().coincident_dist_sq), lr_warmup_steps = None, max_step_norm = None, seed = StrictU64(TsNetConfig::default().seed), dtype = None),
        text_signature = "(graph, backend=None, *, target=None, perplexity_c=0.9, min_perplexity=5.0, max_perplexity=1200.0, power=2.0, sigma_iters=50, sigma_tolerance=1e-5, row_normalize=False, stage_iterations=None, exaggeration=4.0, lambda_c_stage1=0.1, lambda_c_stage2=0.01, lambda_c_stage3=0.0, lambda_r_stage3=0.0, learning_rate=None, learning_rate_divisor=3.0, momentum=0.8, epsilon_r=0.05, theta=0.5, intervals=25, interpolation_order=None, min_grid_dim=64, max_grid_dim=512, jacobi_precondition=True, min_lambda_sum=1e-12, exact_threshold=256, min_total_z=1e-12, entropy_min_dist=1e-12, quadtree_max_depth=32, coincident_dist_sq=1e-12, lr_warmup_steps=None, max_step_norm=None, seed=42, dtype=None)"
    )]
    fn pure_2hop(
        py: Python<'_>,
        graph: &PyGraph,
        backend: Option<PyTsNetBackend>,
        target: Option<PyTargetKind>,
        perplexity_c: StrictF64,
        min_perplexity: StrictF64,
        max_perplexity: StrictF64,
        power: StrictF64,
        sigma_iters: StrictUsize,
        sigma_tolerance: StrictF64,
        row_normalize: bool,
        stage_iterations: Option<&Bound<'_, PyAny>>,
        exaggeration: StrictF64,
        lambda_c_stage1: StrictF64,
        lambda_c_stage2: StrictF64,
        lambda_c_stage3: StrictF64,
        lambda_r_stage3: StrictF64,
        learning_rate: Option<StrictF64>,
        learning_rate_divisor: StrictF64,
        momentum: StrictF64,
        epsilon_r: StrictF64,
        theta: StrictF64,
        intervals: StrictUsize,
        interpolation_order: Option<InterpolationOrderArg>,
        min_grid_dim: StrictUsize,
        max_grid_dim: StrictUsize,
        jacobi_precondition: bool,
        min_lambda_sum: StrictF64,
        exact_threshold: StrictUsize,
        min_total_z: StrictF64,
        entropy_min_dist: StrictF64,
        quadtree_max_depth: StrictUsize,
        coincident_dist_sq: StrictF64,
        lr_warmup_steps: Option<StrictUsize>,
        max_step_norm: Option<StrictF64>,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let bo = tsnet_backend_opts! { exact_threshold, min_total_z, entropy_min_dist, quadtree_max_depth, coincident_dist_sq };
        let opts = tsnet_stage_opts! { stage_iterations, exaggeration, lambda_c_stage1, lambda_c_stage2, lambda_c_stage3, lambda_r_stage3, learning_rate, learning_rate_divisor, jacobi_precondition, momentum, epsilon_r, theta, intervals, interpolation_order, min_grid_dim, max_grid_dim, min_lambda_sum, lr_warmup_steps, max_step_norm, bo, seed };
        tsnet_call! { build_pure_2hop, py, graph, target.unwrap_or(PyTargetKind::Layout2d), backend.unwrap_or(PyTsNetBackend::Auto), perplexity_c, min_perplexity, max_perplexity, power, sigma_iters, sigma_tolerance, row_normalize, opts, dtype.unwrap_or(ScalarDtype::F64) }
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (knn, perplexities = None, uniform_perplexity = StrictF64(15.0), *, target = None, backend = None, power = StrictF64(TsNetConfig::default().power), sigma_iters = StrictUsize(TsNetConfig::default().sigma_iters), sigma_tolerance = StrictF64(TsNetConfig::default().sigma_tolerance), row_normalize = false, stage_iterations = None, exaggeration = StrictF64(TsNetConfig::default().stages[0].exaggeration), lambda_c_stage1 = StrictF64(TsNetConfig::default().stages[0].lambda_c), lambda_c_stage2 = StrictF64(TsNetConfig::default().stages[1].lambda_c), lambda_c_stage3 = StrictF64(TsNetConfig::default().stages[2].lambda_c), lambda_r_stage3 = StrictF64(TsNetConfig::default().stages[2].lambda_r), learning_rate = None, learning_rate_divisor = StrictF64(TsNetConfig::default().learning_rate_divisor), momentum = StrictF64(TsNetConfig::default().momentum), epsilon_r = StrictF64(TsNetConfig::default().epsilon_r), theta = StrictF64(NeighborBarnesHut::default().theta), intervals = StrictUsize(IbFftConfig::default().intervals), interpolation_order = None, min_grid_dim = StrictUsize(IbFftConfig::default().min_grid_dim), max_grid_dim = StrictUsize(IbFftConfig::default().max_grid_dim), jacobi_precondition = TsNetConfig::default().jacobi_precondition, min_lambda_sum = StrictF64(TsNetConfig::default().min_lambda_sum), exact_threshold = StrictUsize(Auto2d::default().exact_threshold), min_total_z = StrictF64(NeighborExact::default().min_total_z), entropy_min_dist = StrictF64(NeighborExact::default().entropy_min_dist), quadtree_max_depth = StrictUsize(NeighborBarnesHut::default().quadtree_max_depth), coincident_dist_sq = StrictF64(NeighborBarnesHut::default().coincident_dist_sq), lr_warmup_steps = None, max_step_norm = None, seed = StrictU64(TsNetConfig::default().seed), dtype = None),
        text_signature = "(knn, perplexities=None, uniform_perplexity=15.0, *, target=None, backend=None, power=2.0, sigma_iters=50, sigma_tolerance=1e-5, row_normalize=False, stage_iterations=None, exaggeration=4.0, lambda_c_stage1=0.1, lambda_c_stage2=0.01, lambda_c_stage3=0.0, lambda_r_stage3=0.0, learning_rate=None, learning_rate_divisor=3.0, momentum=0.8, epsilon_r=0.05, theta=0.5, intervals=25, interpolation_order=None, min_grid_dim=64, max_grid_dim=512, jacobi_precondition=True, min_lambda_sum=1e-12, exact_threshold=256, min_total_z=1e-12, entropy_min_dist=1e-12, quadtree_max_depth=32, coincident_dist_sq=1e-12, lr_warmup_steps=None, max_step_norm=None, seed=42, dtype=None)"
    )]
    fn from_knn(
        py: Python<'_>,
        knn: &PyKnnGraph,
        perplexities: Option<&Bound<'_, PyAny>>,
        uniform_perplexity: StrictF64,
        target: Option<PyTargetKind>,
        backend: Option<PyTsNetBackend>,
        power: StrictF64,
        sigma_iters: StrictUsize,
        sigma_tolerance: StrictF64,
        row_normalize: bool,
        stage_iterations: Option<&Bound<'_, PyAny>>,
        exaggeration: StrictF64,
        lambda_c_stage1: StrictF64,
        lambda_c_stage2: StrictF64,
        lambda_c_stage3: StrictF64,
        lambda_r_stage3: StrictF64,
        learning_rate: Option<StrictF64>,
        learning_rate_divisor: StrictF64,
        momentum: StrictF64,
        epsilon_r: StrictF64,
        theta: StrictF64,
        intervals: StrictUsize,
        interpolation_order: Option<InterpolationOrderArg>,
        min_grid_dim: StrictUsize,
        max_grid_dim: StrictUsize,
        jacobi_precondition: bool,
        min_lambda_sum: StrictF64,
        exact_threshold: StrictUsize,
        min_total_z: StrictF64,
        entropy_min_dist: StrictF64,
        quadtree_max_depth: StrictUsize,
        coincident_dist_sq: StrictF64,
        lr_warmup_steps: Option<StrictUsize>,
        max_step_norm: Option<StrictF64>,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let bo = tsnet_backend_opts! { exact_threshold, min_total_z, entropy_min_dist, quadtree_max_depth, coincident_dist_sq };
        let opts = tsnet_stage_opts! { stage_iterations, exaggeration, lambda_c_stage1, lambda_c_stage2, lambda_c_stage3, lambda_r_stage3, learning_rate, learning_rate_divisor, jacobi_precondition, momentum, epsilon_r, theta, intervals, interpolation_order, min_grid_dim, max_grid_dim, min_lambda_sum, lr_warmup_steps, max_step_norm, bo, seed };
        tsnet_call! { build_from_knn, py, knn, perplexities, uniform_perplexity, target.unwrap_or(PyTargetKind::Layout2d), backend.unwrap_or(PyTsNetBackend::Auto), power, sigma_iters, sigma_tolerance, row_normalize, opts, dtype.unwrap_or(ScalarDtype::F64) }
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (probs, backend = None, *, target = None, stage_iterations = None, exaggeration = StrictF64(TsNetConfig::default().stages[0].exaggeration), lambda_c_stage1 = StrictF64(TsNetConfig::default().stages[0].lambda_c), lambda_c_stage2 = StrictF64(TsNetConfig::default().stages[1].lambda_c), lambda_c_stage3 = StrictF64(TsNetConfig::default().stages[2].lambda_c), lambda_r_stage3 = StrictF64(TsNetConfig::default().stages[2].lambda_r), learning_rate = None, learning_rate_divisor = StrictF64(TsNetConfig::default().learning_rate_divisor), momentum = StrictF64(TsNetConfig::default().momentum), epsilon_r = StrictF64(TsNetConfig::default().epsilon_r), theta = StrictF64(NeighborBarnesHut::default().theta), intervals = StrictUsize(IbFftConfig::default().intervals), interpolation_order = None, min_grid_dim = StrictUsize(IbFftConfig::default().min_grid_dim), max_grid_dim = StrictUsize(IbFftConfig::default().max_grid_dim), jacobi_precondition = TsNetConfig::default().jacobi_precondition, min_lambda_sum = StrictF64(TsNetConfig::default().min_lambda_sum), exact_threshold = StrictUsize(Auto2d::default().exact_threshold), min_total_z = StrictF64(NeighborExact::default().min_total_z), entropy_min_dist = StrictF64(NeighborExact::default().entropy_min_dist), quadtree_max_depth = StrictUsize(NeighborBarnesHut::default().quadtree_max_depth), coincident_dist_sq = StrictF64(NeighborBarnesHut::default().coincident_dist_sq), lr_warmup_steps = None, max_step_norm = None, seed = StrictU64(TsNetConfig::default().seed), dtype = None),
        text_signature = "(probs, backend=None, *, target=None, stage_iterations=None, exaggeration=4.0, lambda_c_stage1=0.1, lambda_c_stage2=0.01, lambda_c_stage3=0.0, lambda_r_stage3=0.0, learning_rate=None, learning_rate_divisor=3.0, momentum=0.8, epsilon_r=0.05, theta=0.5, intervals=25, interpolation_order=None, min_grid_dim=64, max_grid_dim=512, jacobi_precondition=True, min_lambda_sum=1e-12, exact_threshold=256, min_total_z=1e-12, entropy_min_dist=1e-12, quadtree_max_depth=32, coincident_dist_sq=1e-12, lr_warmup_steps=None, max_step_norm=None, seed=42, dtype=None)"
    )]
    fn from_probabilities(
        py: Python<'_>,
        probs: &PySparseProbabilities,
        backend: Option<PyTsNetBackend>,
        target: Option<PyTargetKind>,
        stage_iterations: Option<&Bound<'_, PyAny>>,
        exaggeration: StrictF64,
        lambda_c_stage1: StrictF64,
        lambda_c_stage2: StrictF64,
        lambda_c_stage3: StrictF64,
        lambda_r_stage3: StrictF64,
        learning_rate: Option<StrictF64>,
        learning_rate_divisor: StrictF64,
        momentum: StrictF64,
        epsilon_r: StrictF64,
        theta: StrictF64,
        intervals: StrictUsize,
        interpolation_order: Option<InterpolationOrderArg>,
        min_grid_dim: StrictUsize,
        max_grid_dim: StrictUsize,
        jacobi_precondition: bool,
        min_lambda_sum: StrictF64,
        exact_threshold: StrictUsize,
        min_total_z: StrictF64,
        entropy_min_dist: StrictF64,
        quadtree_max_depth: StrictUsize,
        coincident_dist_sq: StrictF64,
        lr_warmup_steps: Option<StrictUsize>,
        max_step_norm: Option<StrictF64>,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let bo = tsnet_backend_opts! { exact_threshold, min_total_z, entropy_min_dist, quadtree_max_depth, coincident_dist_sq };
        let opts = tsnet_stage_opts! { stage_iterations, exaggeration, lambda_c_stage1, lambda_c_stage2, lambda_c_stage3, lambda_r_stage3, learning_rate, learning_rate_divisor, jacobi_precondition, momentum, epsilon_r, theta, intervals, interpolation_order, min_grid_dim, max_grid_dim, min_lambda_sum, lr_warmup_steps, max_step_norm, bo, seed };
        tsnet_call! { build_from_probabilities, py, probs, target.unwrap_or(PyTargetKind::Layout2d), backend.unwrap_or(PyTsNetBackend::Auto), opts, dtype.unwrap_or(ScalarDtype::F64) }
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (probs, stages, *, target = None, backend = None, repulsion_kernel = None, final_lr_floor = StrictF64(TsNetConfig::default().final_lr_floor), alpha_update_interval = StrictUsize(TsNetConfig::default().alpha_update_interval), learning_rate = None, learning_rate_divisor = StrictF64(TsNetConfig::default().learning_rate_divisor), jacobi_precondition = TsNetConfig::default().jacobi_precondition, momentum = StrictF64(TsNetConfig::default().momentum), epsilon_r = StrictF64(TsNetConfig::default().epsilon_r), theta = StrictF64(NeighborBarnesHut::default().theta), intervals = StrictUsize(IbFftConfig::default().intervals), interpolation_order = None, min_grid_dim = StrictUsize(IbFftConfig::default().min_grid_dim), max_grid_dim = StrictUsize(IbFftConfig::default().max_grid_dim), min_lambda_sum = StrictF64(TsNetConfig::default().min_lambda_sum), exact_threshold = StrictUsize(Auto2d::default().exact_threshold), min_total_z = StrictF64(NeighborExact::default().min_total_z), entropy_min_dist = StrictF64(NeighborExact::default().entropy_min_dist), quadtree_max_depth = StrictUsize(NeighborBarnesHut::default().quadtree_max_depth), coincident_dist_sq = StrictF64(NeighborBarnesHut::default().coincident_dist_sq), lr_warmup_steps = None, max_step_norm = None, seed = StrictU64(TsNetConfig::default().seed), dtype = None),
        text_signature = "(probs, stages, *, target=None, backend=None, repulsion_kernel=None, final_lr_floor=1.0, alpha_update_interval=10, learning_rate=None, learning_rate_divisor=3.0, jacobi_precondition=True, momentum=0.8, epsilon_r=0.05, theta=0.5, intervals=25, interpolation_order=None, min_grid_dim=64, max_grid_dim=512, min_lambda_sum=1e-12, exact_threshold=256, min_total_z=1e-12, entropy_min_dist=1e-12, quadtree_max_depth=32, coincident_dist_sq=1e-12, lr_warmup_steps=None, max_step_norm=None, seed=42, dtype=None)"
    )]
    fn from_probabilities_with_stages(
        py: Python<'_>,
        probs: &PySparseProbabilities,
        stages: &Bound<'_, PyAny>,
        target: Option<PyTargetKind>,
        backend: Option<PyTsNetBackend>,
        repulsion_kernel: Option<&PyFieldRepulsionKernel>,
        final_lr_floor: StrictF64,
        alpha_update_interval: StrictUsize,
        learning_rate: Option<StrictF64>,
        learning_rate_divisor: StrictF64,
        jacobi_precondition: bool,
        momentum: StrictF64,
        epsilon_r: StrictF64,
        theta: StrictF64,
        intervals: StrictUsize,
        interpolation_order: Option<InterpolationOrderArg>,
        min_grid_dim: StrictUsize,
        max_grid_dim: StrictUsize,
        min_lambda_sum: StrictF64,
        exact_threshold: StrictUsize,
        min_total_z: StrictF64,
        entropy_min_dist: StrictF64,
        quadtree_max_depth: StrictUsize,
        coincident_dist_sq: StrictF64,
        lr_warmup_steps: Option<StrictUsize>,
        max_step_norm: Option<StrictF64>,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let bo = tsnet_backend_opts! { exact_threshold, min_total_z, entropy_min_dist, quadtree_max_depth, coincident_dist_sq };
        tsnet_call! { build_from_probabilities_with_stages, py, probs, stages, None, None, repulsion_kernel, final_lr_floor, alpha_update_interval, target.unwrap_or(PyTargetKind::Layout2d), backend.unwrap_or(PyTsNetBackend::Auto), learning_rate, learning_rate_divisor, jacobi_precondition, momentum, epsilon_r, theta, intervals, interpolation_order.map(|v| v.0), min_grid_dim, max_grid_dim, min_lambda_sum, lr_warmup_steps, max_step_norm, bo, seed, dtype.unwrap_or(ScalarDtype::F64) }
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (probs, stages, *, edge_tether = None, metric_anchor = None, repulsion_kernel = None, final_lr_floor = StrictF64(TsNetConfig::default().final_lr_floor), alpha_update_interval = StrictUsize(TsNetConfig::default().alpha_update_interval), target = None, backend = None, learning_rate = None, learning_rate_divisor = StrictF64(TsNetConfig::default().learning_rate_divisor), jacobi_precondition = TsNetConfig::default().jacobi_precondition, momentum = StrictF64(TsNetConfig::default().momentum), epsilon_r = StrictF64(TsNetConfig::default().epsilon_r), theta = StrictF64(NeighborBarnesHut::default().theta), intervals = StrictUsize(IbFftConfig::default().intervals), interpolation_order = None, min_grid_dim = StrictUsize(IbFftConfig::default().min_grid_dim), max_grid_dim = StrictUsize(IbFftConfig::default().max_grid_dim), min_lambda_sum = StrictF64(TsNetConfig::default().min_lambda_sum), exact_threshold = StrictUsize(Auto2d::default().exact_threshold), min_total_z = StrictF64(NeighborExact::default().min_total_z), entropy_min_dist = StrictF64(NeighborExact::default().entropy_min_dist), quadtree_max_depth = StrictUsize(NeighborBarnesHut::default().quadtree_max_depth), coincident_dist_sq = StrictF64(NeighborBarnesHut::default().coincident_dist_sq), lr_warmup_steps = None, max_step_norm = None, seed = StrictU64(TsNetConfig::default().seed), dtype = None),
        text_signature = "(probs, stages, *, edge_tether=None, metric_anchor=None, repulsion_kernel=None, final_lr_floor=1.0, alpha_update_interval=10, target=None, backend=None, learning_rate=None, learning_rate_divisor=3.0, jacobi_precondition=True, momentum=0.8, epsilon_r=0.05, theta=0.5, intervals=25, interpolation_order=None, min_grid_dim=64, max_grid_dim=512, min_lambda_sum=1e-12, exact_threshold=256, min_total_z=1e-12, entropy_min_dist=1e-12, quadtree_max_depth=32, coincident_dist_sq=1e-12, lr_warmup_steps=None, max_step_norm=None, seed=42, dtype=None)"
    )]
    fn from_probabilities_with_conformal(
        py: Python<'_>,
        probs: &PySparseProbabilities,
        stages: &Bound<'_, PyAny>,
        edge_tether: Option<&Bound<'_, PyAny>>,
        metric_anchor: Option<&PyUnifiedMetricAnchor>,
        repulsion_kernel: Option<&PyFieldRepulsionKernel>,
        final_lr_floor: StrictF64,
        alpha_update_interval: StrictUsize,
        target: Option<PyTargetKind>,
        backend: Option<PyTsNetBackend>,
        learning_rate: Option<StrictF64>,
        learning_rate_divisor: StrictF64,
        jacobi_precondition: bool,
        momentum: StrictF64,
        epsilon_r: StrictF64,
        theta: StrictF64,
        intervals: StrictUsize,
        interpolation_order: Option<InterpolationOrderArg>,
        min_grid_dim: StrictUsize,
        max_grid_dim: StrictUsize,
        min_lambda_sum: StrictF64,
        exact_threshold: StrictUsize,
        min_total_z: StrictF64,
        entropy_min_dist: StrictF64,
        quadtree_max_depth: StrictUsize,
        coincident_dist_sq: StrictF64,
        lr_warmup_steps: Option<StrictUsize>,
        max_step_norm: Option<StrictF64>,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let bo = tsnet_backend_opts! { exact_threshold, min_total_z, entropy_min_dist, quadtree_max_depth, coincident_dist_sq };
        tsnet_call! { build_from_probabilities_with_stages, py, probs, stages, edge_tether, metric_anchor, repulsion_kernel, final_lr_floor, alpha_update_interval, target.unwrap_or(PyTargetKind::Layout2d), backend.unwrap_or(PyTsNetBackend::Auto), learning_rate, learning_rate_divisor, jacobi_precondition, momentum, epsilon_r, theta, intervals, interpolation_order.map(|v| v.0), min_grid_dim, max_grid_dim, min_lambda_sum, lr_warmup_steps, max_step_norm, bo, seed, dtype.unwrap_or(ScalarDtype::F64) }
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (graph, *, k = StrictUsize(15), uniform_perplexity = StrictF64(15.0), target = None, backend = None, power = StrictF64(TsNetConfig::default().power), sigma_iters = StrictUsize(TsNetConfig::default().sigma_iters), sigma_tolerance = StrictF64(TsNetConfig::default().sigma_tolerance), row_normalize = false, stage_iterations = None, exaggeration = StrictF64(TsNetConfig::default().stages[0].exaggeration), lambda_c_stage1 = StrictF64(TsNetConfig::default().stages[0].lambda_c), lambda_c_stage2 = StrictF64(TsNetConfig::default().stages[1].lambda_c), lambda_c_stage3 = StrictF64(TsNetConfig::default().stages[2].lambda_c), lambda_r_stage3 = StrictF64(TsNetConfig::default().stages[2].lambda_r), learning_rate = None, learning_rate_divisor = StrictF64(TsNetConfig::default().learning_rate_divisor), momentum = StrictF64(TsNetConfig::default().momentum), epsilon_r = StrictF64(TsNetConfig::default().epsilon_r), theta = StrictF64(NeighborBarnesHut::default().theta), intervals = StrictUsize(IbFftConfig::default().intervals), interpolation_order = None, min_grid_dim = StrictUsize(IbFftConfig::default().min_grid_dim), max_grid_dim = StrictUsize(IbFftConfig::default().max_grid_dim), jacobi_precondition = TsNetConfig::default().jacobi_precondition, min_lambda_sum = StrictF64(TsNetConfig::default().min_lambda_sum), exact_threshold = StrictUsize(Auto2d::default().exact_threshold), min_total_z = StrictF64(NeighborExact::default().min_total_z), entropy_min_dist = StrictF64(NeighborExact::default().entropy_min_dist), quadtree_max_depth = StrictUsize(NeighborBarnesHut::default().quadtree_max_depth), coincident_dist_sq = StrictF64(NeighborBarnesHut::default().coincident_dist_sq), lr_warmup_steps = None, max_step_norm = None, seed = StrictU64(TsNetConfig::default().seed), dtype = None),
        text_signature = "(graph, *, k=15, uniform_perplexity=15.0, target=None, backend=None, power=2.0, sigma_iters=50, sigma_tolerance=1e-5, row_normalize=False, stage_iterations=None, exaggeration=4.0, lambda_c_stage1=0.1, lambda_c_stage2=0.01, lambda_c_stage3=0.0, lambda_r_stage3=0.0, learning_rate=None, learning_rate_divisor=3.0, momentum=0.8, epsilon_r=0.05, theta=0.5, intervals=25, interpolation_order=None, min_grid_dim=64, max_grid_dim=512, jacobi_precondition=True, min_lambda_sum=1e-12, exact_threshold=256, min_total_z=1e-12, entropy_min_dist=1e-12, quadtree_max_depth=32, coincident_dist_sq=1e-12, lr_warmup_steps=None, max_step_norm=None, seed=42, dtype=None)"
    )]
    fn from_graph_partial_bfs(
        py: Python<'_>,
        graph: &PyGraph,
        k: StrictUsize,
        uniform_perplexity: StrictF64,
        target: Option<PyTargetKind>,
        backend: Option<PyTsNetBackend>,
        power: StrictF64,
        sigma_iters: StrictUsize,
        sigma_tolerance: StrictF64,
        row_normalize: bool,
        stage_iterations: Option<&Bound<'_, PyAny>>,
        exaggeration: StrictF64,
        lambda_c_stage1: StrictF64,
        lambda_c_stage2: StrictF64,
        lambda_c_stage3: StrictF64,
        lambda_r_stage3: StrictF64,
        learning_rate: Option<StrictF64>,
        learning_rate_divisor: StrictF64,
        momentum: StrictF64,
        epsilon_r: StrictF64,
        theta: StrictF64,
        intervals: StrictUsize,
        interpolation_order: Option<InterpolationOrderArg>,
        min_grid_dim: StrictUsize,
        max_grid_dim: StrictUsize,
        jacobi_precondition: bool,
        min_lambda_sum: StrictF64,
        exact_threshold: StrictUsize,
        min_total_z: StrictF64,
        entropy_min_dist: StrictF64,
        quadtree_max_depth: StrictUsize,
        coincident_dist_sq: StrictF64,
        lr_warmup_steps: Option<StrictUsize>,
        max_step_norm: Option<StrictF64>,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let bo = tsnet_backend_opts! { exact_threshold, min_total_z, entropy_min_dist, quadtree_max_depth, coincident_dist_sq };
        let opts = tsnet_stage_opts! { stage_iterations, exaggeration, lambda_c_stage1, lambda_c_stage2, lambda_c_stage3, lambda_r_stage3, learning_rate, learning_rate_divisor, jacobi_precondition, momentum, epsilon_r, theta, intervals, interpolation_order, min_grid_dim, max_grid_dim, min_lambda_sum, lr_warmup_steps, max_step_norm, bo, seed };
        tsnet_call! { build_from_graph_partial_bfs, py, graph, k, uniform_perplexity, target.unwrap_or(PyTargetKind::Layout2d), backend.unwrap_or(PyTsNetBackend::Auto), power, sigma_iters, sigma_tolerance, row_normalize, opts, dtype.unwrap_or(ScalarDtype::F64) }
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (graph, *, w2 = StrictF64(0.5), max_2hop_per_node = Some(StrictUsize(32)), degree_beta = StrictF64(0.0), mode = None, max_bridge_degree = None, target = None, backend = None, stage_iterations = None, exaggeration = StrictF64(TsNetConfig::default().stages[0].exaggeration), lambda_c_stage1 = StrictF64(TsNetConfig::default().stages[0].lambda_c), lambda_c_stage2 = StrictF64(TsNetConfig::default().stages[1].lambda_c), lambda_c_stage3 = StrictF64(TsNetConfig::default().stages[2].lambda_c), lambda_r_stage3 = StrictF64(TsNetConfig::default().stages[2].lambda_r), learning_rate = None, learning_rate_divisor = StrictF64(TsNetConfig::default().learning_rate_divisor), momentum = StrictF64(TsNetConfig::default().momentum), epsilon_r = StrictF64(TsNetConfig::default().epsilon_r), theta = StrictF64(NeighborBarnesHut::default().theta), intervals = StrictUsize(IbFftConfig::default().intervals), interpolation_order = None, min_grid_dim = StrictUsize(IbFftConfig::default().min_grid_dim), max_grid_dim = StrictUsize(IbFftConfig::default().max_grid_dim), jacobi_precondition = TsNetConfig::default().jacobi_precondition, min_lambda_sum = StrictF64(TsNetConfig::default().min_lambda_sum), exact_threshold = StrictUsize(Auto2d::default().exact_threshold), min_total_z = StrictF64(NeighborExact::default().min_total_z), entropy_min_dist = StrictF64(NeighborExact::default().entropy_min_dist), quadtree_max_depth = StrictUsize(NeighborBarnesHut::default().quadtree_max_depth), coincident_dist_sq = StrictF64(NeighborBarnesHut::default().coincident_dist_sq), lr_warmup_steps = None, max_step_norm = None, seed = StrictU64(TsNetConfig::default().seed), dtype = None),
        text_signature = "(graph, *, w2=0.5, max_2hop_per_node=32, degree_beta=0.0, mode=None, max_bridge_degree=None, target=None, backend=None, stage_iterations=None, exaggeration=4.0, lambda_c_stage1=0.1, lambda_c_stage2=0.01, lambda_c_stage3=0.0, lambda_r_stage3=0.0, learning_rate=None, learning_rate_divisor=3.0, momentum=0.8, epsilon_r=0.05, theta=0.5, intervals=25, interpolation_order=None, min_grid_dim=64, max_grid_dim=512, jacobi_precondition=True, min_lambda_sum=1e-12, exact_threshold=256, min_total_z=1e-12, entropy_min_dist=1e-12, quadtree_max_depth=32, coincident_dist_sq=1e-12, lr_warmup_steps=None, max_step_norm=None, seed=42, dtype=None)"
    )]
    fn from_graph_row_normalized(
        py: Python<'_>,
        graph: &PyGraph,
        w2: StrictF64,
        max_2hop_per_node: Option<StrictUsize>,
        degree_beta: StrictF64,
        mode: Option<PyTwoHopSamplingMode>,
        max_bridge_degree: Option<StrictUsize>,
        target: Option<PyTargetKind>,
        backend: Option<PyTsNetBackend>,
        stage_iterations: Option<&Bound<'_, PyAny>>,
        exaggeration: StrictF64,
        lambda_c_stage1: StrictF64,
        lambda_c_stage2: StrictF64,
        lambda_c_stage3: StrictF64,
        lambda_r_stage3: StrictF64,
        learning_rate: Option<StrictF64>,
        learning_rate_divisor: StrictF64,
        momentum: StrictF64,
        epsilon_r: StrictF64,
        theta: StrictF64,
        intervals: StrictUsize,
        interpolation_order: Option<InterpolationOrderArg>,
        min_grid_dim: StrictUsize,
        max_grid_dim: StrictUsize,
        jacobi_precondition: bool,
        min_lambda_sum: StrictF64,
        exact_threshold: StrictUsize,
        min_total_z: StrictF64,
        entropy_min_dist: StrictF64,
        quadtree_max_depth: StrictUsize,
        coincident_dist_sq: StrictF64,
        lr_warmup_steps: Option<StrictUsize>,
        max_step_norm: Option<StrictF64>,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let bo = tsnet_backend_opts! { exact_threshold, min_total_z, entropy_min_dist, quadtree_max_depth, coincident_dist_sq };
        let opts = tsnet_stage_opts! { stage_iterations, exaggeration, lambda_c_stage1, lambda_c_stage2, lambda_c_stage3, lambda_r_stage3, learning_rate, learning_rate_divisor, jacobi_precondition, momentum, epsilon_r, theta, intervals, interpolation_order, min_grid_dim, max_grid_dim, min_lambda_sum, lr_warmup_steps, max_step_norm, bo, seed };
        tsnet_call! { build_from_graph_row_normalized, py, graph, w2, max_2hop_per_node, degree_beta, mode.unwrap_or(PyTwoHopSamplingMode::TwoStepRandomWalk), max_bridge_degree, target.unwrap_or(PyTargetKind::Layout2d), backend.unwrap_or(PyTsNetBackend::Auto), opts, dtype.unwrap_or(ScalarDtype::F64) }
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (graph, *, target = None, backend = None, rn_w2 = None, rn_max_2hop = Some(StrictUsize(32)), stage_iterations = None, exaggeration = None, lambda_c_stage1 = None, lambda_c_stage2 = None, lambda_c_stage3 = None, lambda_r_stage3 = None, learning_rate = None, learning_rate_divisor = None, jacobi_precondition = None, momentum = None, epsilon_r = None, theta = StrictF64(NeighborBarnesHut::default().theta), intervals = StrictUsize(IbFftConfig::default().intervals), interpolation_order = None, min_grid_dim = StrictUsize(IbFftConfig::default().min_grid_dim), max_grid_dim = StrictUsize(IbFftConfig::default().max_grid_dim), min_lambda_sum = None, exact_threshold = StrictUsize(Auto2d::default().exact_threshold), min_total_z = StrictF64(NeighborExact::default().min_total_z), entropy_min_dist = StrictF64(NeighborExact::default().entropy_min_dist), quadtree_max_depth = StrictUsize(NeighborBarnesHut::default().quadtree_max_depth), coincident_dist_sq = StrictF64(NeighborBarnesHut::default().coincident_dist_sq), lr_warmup_steps = None, max_step_norm = None, seed = StrictU64(TsNetConfig::default().seed), dtype = None),
        text_signature = "(graph, *, target=None, backend=None, rn_w2=None, rn_max_2hop=32, stage_iterations=None, exaggeration=None, lambda_c_stage1=None, lambda_c_stage2=None, lambda_c_stage3=None, lambda_r_stage3=None, learning_rate=None, learning_rate_divisor=None, jacobi_precondition=None, momentum=None, epsilon_r=None, theta=0.5, intervals=25, interpolation_order=None, min_grid_dim=64, max_grid_dim=512, min_lambda_sum=None, exact_threshold=256, min_total_z=1e-12, entropy_min_dist=1e-12, quadtree_max_depth=32, coincident_dist_sq=1e-12, lr_warmup_steps=None, max_step_norm=None, seed=42, dtype=None)"
    )]
    fn rn_tsnet(
        py: Python<'_>,
        graph: &PyGraph,
        target: Option<PyTargetKind>,
        backend: Option<PyTsNetBackend>,
        rn_w2: Option<StrictF64>,
        rn_max_2hop: Option<StrictUsize>,
        stage_iterations: Option<&Bound<'_, PyAny>>,
        exaggeration: Option<StrictF64>,
        lambda_c_stage1: Option<StrictF64>,
        lambda_c_stage2: Option<StrictF64>,
        lambda_c_stage3: Option<StrictF64>,
        lambda_r_stage3: Option<StrictF64>,
        learning_rate: Option<StrictF64>,
        learning_rate_divisor: Option<StrictF64>,
        jacobi_precondition: Option<bool>,
        momentum: Option<StrictF64>,
        epsilon_r: Option<StrictF64>,
        theta: StrictF64,
        intervals: StrictUsize,
        interpolation_order: Option<InterpolationOrderArg>,
        min_grid_dim: StrictUsize,
        max_grid_dim: StrictUsize,
        min_lambda_sum: Option<StrictF64>,
        exact_threshold: StrictUsize,
        min_total_z: StrictF64,
        entropy_min_dist: StrictF64,
        quadtree_max_depth: StrictUsize,
        coincident_dist_sq: StrictF64,
        lr_warmup_steps: Option<StrictUsize>,
        max_step_norm: Option<StrictF64>,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let bo = tsnet_backend_opts! { exact_threshold, min_total_z, entropy_min_dist, quadtree_max_depth, coincident_dist_sq };
        let lr2_none: Option<StrictF64> = None;
        let rm2_opt = Some(rn_max_2hop.map(|v| v.0));
        let opts = tsnet_preset_opts! { stage_iterations, exaggeration, lambda_c_stage1, lambda_c_stage2, lr2_none, lambda_c_stage3, lambda_r_stage3, learning_rate, learning_rate_divisor, jacobi_precondition, momentum, epsilon_r, theta, intervals, interpolation_order, min_grid_dim, max_grid_dim, min_lambda_sum, lr_warmup_steps, max_step_norm, rn_w2, rm2_opt, bo, seed };
        tsnet_call! { build_rn_tsnet, py, graph, target.unwrap_or(PyTargetKind::Layout2d), backend.unwrap_or(PyTsNetBackend::Auto), opts, dtype.unwrap_or(ScalarDtype::F64) }
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (graph, *, target = None, backend = None, stage_iterations = None, exaggeration = None, lambda_c_stage1 = None, lambda_c_stage2 = None, lambda_c_stage3 = None, lambda_r_stage3 = None, learning_rate = None, learning_rate_divisor = None, jacobi_precondition = None, momentum = None, epsilon_r = None, theta = StrictF64(NeighborBarnesHut::default().theta), intervals = StrictUsize(IbFftConfig::default().intervals), interpolation_order = None, min_grid_dim = StrictUsize(IbFftConfig::default().min_grid_dim), max_grid_dim = StrictUsize(IbFftConfig::default().max_grid_dim), min_lambda_sum = None, exact_threshold = StrictUsize(Auto2d::default().exact_threshold), min_total_z = StrictF64(NeighborExact::default().min_total_z), entropy_min_dist = StrictF64(NeighborExact::default().entropy_min_dist), quadtree_max_depth = StrictUsize(NeighborBarnesHut::default().quadtree_max_depth), coincident_dist_sq = StrictF64(NeighborBarnesHut::default().coincident_dist_sq), lr_warmup_steps = None, max_step_norm = None, seed = StrictU64(TsNetConfig::default().seed), dtype = None),
        text_signature = "(graph, *, target=None, backend=None, stage_iterations=None, exaggeration=None, lambda_c_stage1=None, lambda_c_stage2=None, lambda_c_stage3=None, lambda_r_stage3=None, learning_rate=None, learning_rate_divisor=None, jacobi_precondition=None, momentum=None, epsilon_r=None, theta=0.5, intervals=25, interpolation_order=None, min_grid_dim=64, max_grid_dim=512, min_lambda_sum=None, exact_threshold=256, min_total_z=1e-12, entropy_min_dist=1e-12, quadtree_max_depth=32, coincident_dist_sq=1e-12, lr_warmup_steps=None, max_step_norm=None, seed=42, dtype=None)"
    )]
    fn graph_tsne(
        py: Python<'_>,
        graph: &PyGraph,
        target: Option<PyTargetKind>,
        backend: Option<PyTsNetBackend>,
        stage_iterations: Option<&Bound<'_, PyAny>>,
        exaggeration: Option<StrictF64>,
        lambda_c_stage1: Option<StrictF64>,
        lambda_c_stage2: Option<StrictF64>,
        lambda_c_stage3: Option<StrictF64>,
        lambda_r_stage3: Option<StrictF64>,
        learning_rate: Option<StrictF64>,
        learning_rate_divisor: Option<StrictF64>,
        jacobi_precondition: Option<bool>,
        momentum: Option<StrictF64>,
        epsilon_r: Option<StrictF64>,
        theta: StrictF64,
        intervals: StrictUsize,
        interpolation_order: Option<InterpolationOrderArg>,
        min_grid_dim: StrictUsize,
        max_grid_dim: StrictUsize,
        min_lambda_sum: Option<StrictF64>,
        exact_threshold: StrictUsize,
        min_total_z: StrictF64,
        entropy_min_dist: StrictF64,
        quadtree_max_depth: StrictUsize,
        coincident_dist_sq: StrictF64,
        lr_warmup_steps: Option<StrictUsize>,
        max_step_norm: Option<StrictF64>,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let bo = tsnet_backend_opts! { exact_threshold, min_total_z, entropy_min_dist, quadtree_max_depth, coincident_dist_sq };
        let (lr2_none, rw2_none, rm2_none): (
            Option<StrictF64>,
            Option<StrictF64>,
            Option<Option<usize>>,
        ) = (None, None, None);
        let opts = tsnet_preset_opts! { stage_iterations, exaggeration, lambda_c_stage1, lambda_c_stage2, lr2_none, lambda_c_stage3, lambda_r_stage3, learning_rate, learning_rate_divisor, jacobi_precondition, momentum, epsilon_r, theta, intervals, interpolation_order, min_grid_dim, max_grid_dim, min_lambda_sum, lr_warmup_steps, max_step_norm, rw2_none, rm2_none, bo, seed };
        tsnet_call! { build_graph_tsne, py, graph, target.unwrap_or(PyTargetKind::Layout2d), backend.unwrap_or(PyTsNetBackend::Auto), opts, dtype.unwrap_or(ScalarDtype::F64) }
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (graph, *, target = None, backend = None, stage_iterations = None, exaggeration = None, lambda_c_stage1 = None, lambda_c_stage2 = None, lambda_r_stage2 = None, learning_rate = None, learning_rate_divisor = None, jacobi_precondition = None, momentum = None, epsilon_r = None, theta = StrictF64(NeighborBarnesHut::default().theta), intervals = StrictUsize(IbFftConfig::default().intervals), interpolation_order = None, min_grid_dim = StrictUsize(IbFftConfig::default().min_grid_dim), max_grid_dim = StrictUsize(IbFftConfig::default().max_grid_dim), min_lambda_sum = None, exact_threshold = StrictUsize(Auto2d::default().exact_threshold), min_total_z = StrictF64(NeighborExact::default().min_total_z), entropy_min_dist = StrictF64(NeighborExact::default().entropy_min_dist), quadtree_max_depth = StrictUsize(NeighborBarnesHut::default().quadtree_max_depth), coincident_dist_sq = StrictF64(NeighborBarnesHut::default().coincident_dist_sq), lr_warmup_steps = None, max_step_norm = None, seed = StrictU64(TsNetConfig::default().seed), dtype = None),
        text_signature = "(graph, *, target=None, backend=None, stage_iterations=None, exaggeration=None, lambda_c_stage1=None, lambda_c_stage2=None, lambda_r_stage2=None, learning_rate=None, learning_rate_divisor=None, jacobi_precondition=None, momentum=None, epsilon_r=None, theta=0.5, intervals=25, interpolation_order=None, min_grid_dim=64, max_grid_dim=512, min_lambda_sum=None, exact_threshold=256, min_total_z=1e-12, entropy_min_dist=1e-12, quadtree_max_depth=32, coincident_dist_sq=1e-12, lr_warmup_steps=None, max_step_norm=None, seed=42, dtype=None)"
    )]
    fn l_tsnet(
        py: Python<'_>,
        graph: &PyGraph,
        target: Option<PyTargetKind>,
        backend: Option<PyTsNetBackend>,
        stage_iterations: Option<&Bound<'_, PyAny>>,
        exaggeration: Option<StrictF64>,
        lambda_c_stage1: Option<StrictF64>,
        lambda_c_stage2: Option<StrictF64>,
        lambda_r_stage2: Option<StrictF64>,
        learning_rate: Option<StrictF64>,
        learning_rate_divisor: Option<StrictF64>,
        jacobi_precondition: Option<bool>,
        momentum: Option<StrictF64>,
        epsilon_r: Option<StrictF64>,
        theta: StrictF64,
        intervals: StrictUsize,
        interpolation_order: Option<InterpolationOrderArg>,
        min_grid_dim: StrictUsize,
        max_grid_dim: StrictUsize,
        min_lambda_sum: Option<StrictF64>,
        exact_threshold: StrictUsize,
        min_total_z: StrictF64,
        entropy_min_dist: StrictF64,
        quadtree_max_depth: StrictUsize,
        coincident_dist_sq: StrictF64,
        lr_warmup_steps: Option<StrictUsize>,
        max_step_norm: Option<StrictF64>,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let bo = tsnet_backend_opts! { exact_threshold, min_total_z, entropy_min_dist, quadtree_max_depth, coincident_dist_sq };
        let (lc3_none, lr3_none, rw2_none, rm2_none): (
            Option<StrictF64>,
            Option<StrictF64>,
            Option<StrictF64>,
            Option<Option<usize>>,
        ) = (None, None, None, None);
        let opts = tsnet_preset_opts! { stage_iterations, exaggeration, lambda_c_stage1, lambda_c_stage2, lambda_r_stage2, lc3_none, lr3_none, learning_rate, learning_rate_divisor, jacobi_precondition, momentum, epsilon_r, theta, intervals, interpolation_order, min_grid_dim, max_grid_dim, min_lambda_sum, lr_warmup_steps, max_step_norm, rw2_none, rm2_none, bo, seed };
        tsnet_call! { build_l_tsnet, py, graph, target.unwrap_or(PyTargetKind::Layout2d), backend.unwrap_or(PyTsNetBackend::Auto), opts, dtype.unwrap_or(ScalarDtype::F64) }
    }

    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn validate_target(&mut self, py: Python<'_>, layout: &Bound<'_, PyAny>) -> PyResult<()> {
        validate_target_space(&self.inner, &mut self.locked_manifold, py, layout)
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
    fn resolved_backend(&self) -> PyTsNetBackend {
        self.inner.resolved_backend()
    }
    #[getter]
    fn total_fft_2d_calls(&self) -> u64 {
        self.inner.total_fft_2d_calls()
    }
    fn last_fft_stats(&self) -> Option<PyFitFieldStats> {
        self.inner.last_fft_stats()
    }
    #[getter]
    fn num_nodes(&self) -> usize {
        self.inner.num_nodes()
    }
    #[getter]
    fn stage_index(&self) -> usize {
        self.inner.stage_index()
    }
    #[getter]
    fn current_stage_lr(&self) -> f64 {
        self.inner.current_stage_lr()
    }
    #[getter]
    fn current_effective_lr(&self) -> f64 {
        self.inner.current_effective_lr()
    }
    #[getter]
    fn dtype(&self) -> PyDtype {
        self.inner.dtype().to_py()
    }

    fn __repr__(&self) -> String {
        format!(
            "TsNetSolver(num_nodes={}, target={}, backend={}, status={}, iteration={}/{:?}, dtype={})",
            self.num_nodes(),
            self.target().repr_str(),
            self.resolved_backend().repr_str(),
            self.status().repr_str(),
            self.iteration(),
            self.total_iterations(),
            self.dtype().repr_str()
        )
    }
}

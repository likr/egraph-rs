//! Thin Python binding facade for `TsNetSolver`.

#![allow(clippy::too_many_arguments)]

use egraph::core::ManifoldKind;
use egraph::layout::neighbor::{BarnesHut as NeighborBarnesHut, Exact as NeighborExact};
use egraph::layout::{FitFft, TsNetConfig};
use pyo3::prelude::*;

use crate::csr_graph::PyGraph;
use crate::enums::{
    InterpolationOrderArg, PyDtype, PyEntropyKernel, PySolverStatus, PyTargetKind, PyTsNetBackend,
    PyTwoHopSamplingMode, PyTwoHopScoringMode, PyTwoHopWeightingMode,
};
use crate::ffi_convert::{ScalarDtype, StrictF64, StrictU64, StrictUsize};
use crate::neighborhood::{PyBridgeCompConfig, PyKnnGraph, PySparseProbabilities};
use crate::pluggable_policies::{
    PyHop2Budget, PyIbFftGridPolicy, PyKernelCompensationPolicy, PyKernelSofteningPolicy,
    PyOneHopWeightingMode,
};
use crate::solver_common::SolverAction;

use super::fit_field_stats::PyFitFieldStats;
use super::layout_dispatch::DualTargetSolver;
use super::tsnet_builders::{
    build_from_graph_partial_bfs, build_from_knn, build_from_probabilities,
    build_from_probabilities_with_stages, build_pure_2hop,
};
use super::tsnet_conformal::{PyFieldRepulsionKernel, PyUnifiedMetricAnchor};
use super::tsnet_exag::{PyExaggerationReleasePolicy, PyExaggerationSchedulePolicy};
use super::tsnet_inner::TsNetInner;
use super::tsnet_methods::{
    CsrProbArrays, exec_action, probabilities_csr_py, repr_solver, to_sparse_probabilities_py,
    to_stage_sparse_probabilities_py, validate_target,
};
use super::tsnet_precond::{PyFieldAccelPolicy, PyScaleNormalizedPolishConfig};
use super::tsnet_presets::{
    build_graph_tsne, build_l_tsnet, build_rn_tsnet, build_rn_tsnet_balanced, build_rn_tsnet_drng,
    build_rn_tsnet_fast,
};
use super::tsnet_row_normalized::{
    build_from_graph_row_normalized, build_from_graph_row_normalized_conformal,
};

/// Cooperative unified tsNET solver supporting `TargetKind` (`Layout2d`, `Layout3d`,
/// `LayoutNd`, `Manifold2d`) and explicit `TsNetBackend` repulsion backends.
#[pyclass(name = "TsNetSolver", module = "egraph._core")]
pub struct PyTsNetSolver {
    pub(super) inner: TsNetInner,
    pub(super) locked_manifold: Option<ManifoldKind>,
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
    /// Construct a Pure 1+2-Hop adaptive Fit-tsNET solver from a `Graph`.
    #[new]
    #[rustfmt::skip]
    #[pyo3(
        signature = (graph, backend = None, *, target = None, perplexity_c = StrictF64(TsNetConfig::default().perplexity_c), min_perplexity = StrictF64(TsNetConfig::default().min_perplexity), max_perplexity = StrictF64(TsNetConfig::default().max_perplexity), power = StrictF64(TsNetConfig::default().power), sigma_iters = StrictUsize(TsNetConfig::default().sigma_iters), sigma_tolerance = StrictF64(TsNetConfig::default().sigma_tolerance), row_normalize = false, stage_iterations = None, exaggeration = StrictF64(TsNetConfig::default().stages[0].exaggeration), lambda_c_stage1 = StrictF64(TsNetConfig::default().stages[0].lambda_c), lambda_c_stage2 = StrictF64(TsNetConfig::default().stages[1].lambda_c), lambda_c_stage3 = StrictF64(TsNetConfig::default().stages[2].lambda_c), lambda_r_stage3 = StrictF64(TsNetConfig::default().stages[2].lambda_r), learning_rate = StrictF64(TsNetConfig::default().learning_rate), momentum = StrictF64(TsNetConfig::default().momentum), epsilon_r = StrictF64(TsNetConfig::default().epsilon_r), theta = StrictF64(NeighborBarnesHut::default().theta), intervals = StrictUsize(25), interpolation_order = None, min_grid_dim = StrictUsize(64), max_grid_dim = StrictUsize(512), grid_policy = None, softening_policy = None, kernel_compensation = None, jacobi_precondition = TsNetConfig::default().jacobi_precondition, min_lambda_sum = StrictF64(TsNetConfig::default().min_lambda_sum), min_total_z = StrictF64(NeighborExact::default().min_total_z), entropy_min_dist = StrictF64(NeighborExact::default().entropy_min_dist), quadtree_max_depth = StrictUsize(NeighborBarnesHut::default().quadtree_max_depth), coincident_dist_sq = StrictF64(NeighborBarnesHut::default().coincident_dist_sq), lr_warmup_steps = None, max_step_norm = None, adaptive_gains = TsNetConfig::default().adaptive_gains, entropy_kernel = None, kernel_cache_tolerance = StrictF64(FitFft::default().kernel_cache_tolerance), continuous_exag_cosine = TsNetConfig::default().continuous_exag_cosine, stage3_decay_tether_to_zero = TsNetConfig::default().stage3_decay_tether_to_zero, accel_policy = None, scale_normalized_polish = None, amari_alpha = None, exaggeration_schedule = None, release_damping = None, seed = StrictU64(TsNetConfig::default().seed), dtype = None),
        text_signature = "(graph, backend=None, *, target=None, perplexity_c=0.9, min_perplexity=5.0, max_perplexity=1200.0, power=2.0, sigma_iters=50, sigma_tolerance=1e-5, row_normalize=False, stage_iterations=None, exaggeration=4.0, lambda_c_stage1=0.1, lambda_c_stage2=0.01, lambda_c_stage3=0.0, lambda_r_stage3=0.0, learning_rate=200.0, momentum=0.8, epsilon_r=0.05, theta=0.5, intervals=25, interpolation_order=None, min_grid_dim=64, max_grid_dim=512, grid_policy=None, softening_policy=None, kernel_compensation=None, jacobi_precondition=True, min_lambda_sum=1e-12, min_total_z=1e-12, entropy_min_dist=1e-12, quadtree_max_depth=32, coincident_dist_sq=1e-12, lr_warmup_steps=None, max_step_norm=None, adaptive_gains=False, entropy_kernel=None, kernel_cache_tolerance=0.005, continuous_exag_cosine=False, stage3_decay_tether_to_zero=False, accel_policy=None, scale_normalized_polish=None, amari_alpha=None, exaggeration_schedule=None, release_damping=None, seed=42, dtype=None)"
    )]
    fn new(
        py: Python<'_>, graph: &PyGraph, backend: Option<PyTsNetBackend>, target: Option<PyTargetKind>,
        perplexity_c: StrictF64, min_perplexity: StrictF64, max_perplexity: StrictF64, power: StrictF64,
        sigma_iters: StrictUsize, sigma_tolerance: StrictF64, row_normalize: bool, stage_iterations: Option<&Bound<'_, PyAny>>,
        exaggeration: StrictF64, lambda_c_stage1: StrictF64, lambda_c_stage2: StrictF64, lambda_c_stage3: StrictF64, lambda_r_stage3: StrictF64,
        learning_rate: StrictF64, momentum: StrictF64, epsilon_r: StrictF64,
        theta: StrictF64, intervals: StrictUsize, interpolation_order: Option<InterpolationOrderArg>, min_grid_dim: StrictUsize, max_grid_dim: StrictUsize,
        grid_policy: Option<PyIbFftGridPolicy>, softening_policy: Option<PyKernelSofteningPolicy>, kernel_compensation: Option<PyKernelCompensationPolicy>,
        jacobi_precondition: bool, min_lambda_sum: StrictF64, min_total_z: StrictF64,
        entropy_min_dist: StrictF64, quadtree_max_depth: StrictUsize, coincident_dist_sq: StrictF64, lr_warmup_steps: Option<StrictUsize>,
        max_step_norm: Option<StrictF64>, adaptive_gains: bool, entropy_kernel: Option<PyEntropyKernel>, kernel_cache_tolerance: StrictF64,
        continuous_exag_cosine: bool, stage3_decay_tether_to_zero: bool, accel_policy: Option<PyFieldAccelPolicy>, scale_normalized_polish: Option<PyScaleNormalizedPolishConfig>, amari_alpha: Option<StrictF64>, exaggeration_schedule: Option<PyExaggerationSchedulePolicy>, release_damping: Option<PyExaggerationReleasePolicy>, seed: StrictU64, dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let bo = tsnet_backend_opts! { min_total_z, entropy_min_dist, quadtree_max_depth, coincident_dist_sq };
        let opts = tsnet_stage_opts! { stage_iterations, false, exaggeration, lambda_c_stage1, lambda_c_stage2, lambda_c_stage3, lambda_r_stage3, learning_rate, jacobi_precondition, momentum, epsilon_r, theta, intervals, interpolation_order, min_grid_dim, max_grid_dim, grid_policy, softening_policy, kernel_compensation, min_lambda_sum, lr_warmup_steps, max_step_norm, adaptive_gains, entropy_kernel, kernel_cache_tolerance, continuous_exag_cosine, stage3_decay_tether_to_zero, accel_policy, scale_normalized_polish, amari_alpha, exaggeration_schedule, release_damping, bo, seed };
        tsnet_call! { build_pure_2hop, py, graph, target.unwrap_or(PyTargetKind::Layout2d), backend, perplexity_c, min_perplexity, max_perplexity, power, sigma_iters, sigma_tolerance, row_normalize, opts, dtype.unwrap_or(ScalarDtype::F64) }
    }

    /// Construct a Pure 1+2-Hop adaptive Fit-tsNET solver from a `Graph`.
    #[staticmethod]
    #[rustfmt::skip]
    #[pyo3(
        signature = (graph, backend = None, *, target = None, perplexity_c = StrictF64(TsNetConfig::default().perplexity_c), min_perplexity = StrictF64(TsNetConfig::default().min_perplexity), max_perplexity = StrictF64(TsNetConfig::default().max_perplexity), power = StrictF64(TsNetConfig::default().power), sigma_iters = StrictUsize(TsNetConfig::default().sigma_iters), sigma_tolerance = StrictF64(TsNetConfig::default().sigma_tolerance), row_normalize = false, stage_iterations = None, exaggeration = StrictF64(TsNetConfig::default().stages[0].exaggeration), lambda_c_stage1 = StrictF64(TsNetConfig::default().stages[0].lambda_c), lambda_c_stage2 = StrictF64(TsNetConfig::default().stages[1].lambda_c), lambda_c_stage3 = StrictF64(TsNetConfig::default().stages[2].lambda_c), lambda_r_stage3 = StrictF64(TsNetConfig::default().stages[2].lambda_r), learning_rate = StrictF64(TsNetConfig::default().learning_rate), momentum = StrictF64(TsNetConfig::default().momentum), epsilon_r = StrictF64(TsNetConfig::default().epsilon_r), theta = StrictF64(NeighborBarnesHut::default().theta), intervals = StrictUsize(25), interpolation_order = None, min_grid_dim = StrictUsize(64), max_grid_dim = StrictUsize(512), grid_policy = None, softening_policy = None, kernel_compensation = None, jacobi_precondition = TsNetConfig::default().jacobi_precondition, min_lambda_sum = StrictF64(TsNetConfig::default().min_lambda_sum), min_total_z = StrictF64(NeighborExact::default().min_total_z), entropy_min_dist = StrictF64(NeighborExact::default().entropy_min_dist), quadtree_max_depth = StrictUsize(NeighborBarnesHut::default().quadtree_max_depth), coincident_dist_sq = StrictF64(NeighborBarnesHut::default().coincident_dist_sq), lr_warmup_steps = None, max_step_norm = None, adaptive_gains = TsNetConfig::default().adaptive_gains, entropy_kernel = None, kernel_cache_tolerance = StrictF64(FitFft::default().kernel_cache_tolerance), continuous_exag_cosine = TsNetConfig::default().continuous_exag_cosine, stage3_decay_tether_to_zero = TsNetConfig::default().stage3_decay_tether_to_zero, accel_policy = None, scale_normalized_polish = None, amari_alpha = None, exaggeration_schedule = None, release_damping = None, seed = StrictU64(TsNetConfig::default().seed), dtype = None),
        text_signature = "(graph, backend=None, *, target=None, perplexity_c=0.9, min_perplexity=5.0, max_perplexity=1200.0, power=2.0, sigma_iters=50, sigma_tolerance=1e-5, row_normalize=False, stage_iterations=None, exaggeration=4.0, lambda_c_stage1=0.1, lambda_c_stage2=0.01, lambda_c_stage3=0.0, lambda_r_stage3=0.0, learning_rate=200.0, momentum=0.8, epsilon_r=0.05, theta=0.5, intervals=25, interpolation_order=None, min_grid_dim=64, max_grid_dim=512, grid_policy=None, softening_policy=None, kernel_compensation=None, jacobi_precondition=True, min_lambda_sum=1e-12, min_total_z=1e-12, entropy_min_dist=1e-12, quadtree_max_depth=32, coincident_dist_sq=1e-12, lr_warmup_steps=None, max_step_norm=None, adaptive_gains=False, entropy_kernel=None, kernel_cache_tolerance=0.005, continuous_exag_cosine=False, stage3_decay_tether_to_zero=False, accel_policy=None, scale_normalized_polish=None, amari_alpha=None, exaggeration_schedule=None, release_damping=None, seed=42, dtype=None)"
    )]
    fn pure_2hop(
        py: Python<'_>, graph: &PyGraph, backend: Option<PyTsNetBackend>, target: Option<PyTargetKind>,
        perplexity_c: StrictF64, min_perplexity: StrictF64, max_perplexity: StrictF64, power: StrictF64,
        sigma_iters: StrictUsize, sigma_tolerance: StrictF64, row_normalize: bool, stage_iterations: Option<&Bound<'_, PyAny>>,
        exaggeration: StrictF64, lambda_c_stage1: StrictF64, lambda_c_stage2: StrictF64, lambda_c_stage3: StrictF64, lambda_r_stage3: StrictF64,
        learning_rate: StrictF64, momentum: StrictF64, epsilon_r: StrictF64,
        theta: StrictF64, intervals: StrictUsize, interpolation_order: Option<InterpolationOrderArg>, min_grid_dim: StrictUsize, max_grid_dim: StrictUsize,
        grid_policy: Option<PyIbFftGridPolicy>, softening_policy: Option<PyKernelSofteningPolicy>, kernel_compensation: Option<PyKernelCompensationPolicy>,
        jacobi_precondition: bool, min_lambda_sum: StrictF64, min_total_z: StrictF64,
        entropy_min_dist: StrictF64, quadtree_max_depth: StrictUsize, coincident_dist_sq: StrictF64, lr_warmup_steps: Option<StrictUsize>,
        max_step_norm: Option<StrictF64>, adaptive_gains: bool, entropy_kernel: Option<PyEntropyKernel>, kernel_cache_tolerance: StrictF64,
        continuous_exag_cosine: bool, stage3_decay_tether_to_zero: bool, accel_policy: Option<PyFieldAccelPolicy>, scale_normalized_polish: Option<PyScaleNormalizedPolishConfig>, amari_alpha: Option<StrictF64>, exaggeration_schedule: Option<PyExaggerationSchedulePolicy>, release_damping: Option<PyExaggerationReleasePolicy>, seed: StrictU64, dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let bo = tsnet_backend_opts! { min_total_z, entropy_min_dist, quadtree_max_depth, coincident_dist_sq };
        let opts = tsnet_stage_opts! { stage_iterations, false, exaggeration, lambda_c_stage1, lambda_c_stage2, lambda_c_stage3, lambda_r_stage3, learning_rate, jacobi_precondition, momentum, epsilon_r, theta, intervals, interpolation_order, min_grid_dim, max_grid_dim, grid_policy, softening_policy, kernel_compensation, min_lambda_sum, lr_warmup_steps, max_step_norm, adaptive_gains, entropy_kernel, kernel_cache_tolerance, continuous_exag_cosine, stage3_decay_tether_to_zero, accel_policy, scale_normalized_polish, amari_alpha, exaggeration_schedule, release_damping, bo, seed };
        tsnet_call! { build_pure_2hop, py, graph, target.unwrap_or(PyTargetKind::Layout2d), backend, perplexity_c, min_perplexity, max_perplexity, power, sigma_iters, sigma_tolerance, row_normalize, opts, dtype.unwrap_or(ScalarDtype::F64) }
    }

    /// Construct a `TsNetSolver` from a precomputed `KnnGraph` and target perplexities.
    #[staticmethod]
    #[rustfmt::skip]
    #[pyo3(
        signature = (knn, perplexities = None, uniform_perplexity = StrictF64(15.0), *, target = None, backend = None, power = StrictF64(TsNetConfig::default().power), sigma_iters = StrictUsize(TsNetConfig::default().sigma_iters), sigma_tolerance = StrictF64(TsNetConfig::default().sigma_tolerance), row_normalize = false, stage_iterations = None, exaggeration = StrictF64(TsNetConfig::default().stages[0].exaggeration), lambda_c_stage1 = StrictF64(TsNetConfig::default().stages[0].lambda_c), lambda_c_stage2 = StrictF64(TsNetConfig::default().stages[1].lambda_c), lambda_c_stage3 = StrictF64(TsNetConfig::default().stages[2].lambda_c), lambda_r_stage3 = StrictF64(TsNetConfig::default().stages[2].lambda_r), learning_rate = StrictF64(TsNetConfig::default().learning_rate), momentum = StrictF64(TsNetConfig::default().momentum), epsilon_r = StrictF64(TsNetConfig::default().epsilon_r), theta = StrictF64(NeighborBarnesHut::default().theta), intervals = StrictUsize(25), interpolation_order = None, min_grid_dim = StrictUsize(64), max_grid_dim = StrictUsize(512), grid_policy = None, softening_policy = None, kernel_compensation = None, jacobi_precondition = TsNetConfig::default().jacobi_precondition, min_lambda_sum = StrictF64(TsNetConfig::default().min_lambda_sum), min_total_z = StrictF64(NeighborExact::default().min_total_z), entropy_min_dist = StrictF64(NeighborExact::default().entropy_min_dist), quadtree_max_depth = StrictUsize(NeighborBarnesHut::default().quadtree_max_depth), coincident_dist_sq = StrictF64(NeighborBarnesHut::default().coincident_dist_sq), lr_warmup_steps = None, max_step_norm = None, adaptive_gains = TsNetConfig::default().adaptive_gains, entropy_kernel = None, kernel_cache_tolerance = StrictF64(FitFft::default().kernel_cache_tolerance), continuous_exag_cosine = TsNetConfig::default().continuous_exag_cosine, stage3_decay_tether_to_zero = TsNetConfig::default().stage3_decay_tether_to_zero, accel_policy = None, scale_normalized_polish = None, amari_alpha = None, exaggeration_schedule = None, release_damping = None, seed = StrictU64(TsNetConfig::default().seed), dtype = None),
        text_signature = "(knn, perplexities=None, uniform_perplexity=15.0, *, target=None, backend=None, power=2.0, sigma_iters=50, sigma_tolerance=1e-5, row_normalize=False, stage_iterations=None, exaggeration=4.0, lambda_c_stage1=0.1, lambda_c_stage2=0.01, lambda_c_stage3=0.0, lambda_r_stage3=0.0, learning_rate=200.0, momentum=0.8, epsilon_r=0.05, theta=0.5, intervals=25, interpolation_order=None, min_grid_dim=64, max_grid_dim=512, grid_policy=None, softening_policy=None, kernel_compensation=None, jacobi_precondition=True, min_lambda_sum=1e-12, min_total_z=1e-12, entropy_min_dist=1e-12, quadtree_max_depth=32, coincident_dist_sq=1e-12, lr_warmup_steps=None, max_step_norm=None, adaptive_gains=False, entropy_kernel=None, kernel_cache_tolerance=0.005, continuous_exag_cosine=False, stage3_decay_tether_to_zero=False, accel_policy=None, scale_normalized_polish=None, amari_alpha=None, exaggeration_schedule=None, release_damping=None, seed=42, dtype=None)"
    )]
    fn from_knn(
        py: Python<'_>, knn: &PyKnnGraph, perplexities: Option<&Bound<'_, PyAny>>, uniform_perplexity: StrictF64,
        target: Option<PyTargetKind>, backend: Option<PyTsNetBackend>, power: StrictF64, sigma_iters: StrictUsize,
        sigma_tolerance: StrictF64, row_normalize: bool, stage_iterations: Option<&Bound<'_, PyAny>>,
        exaggeration: StrictF64, lambda_c_stage1: StrictF64, lambda_c_stage2: StrictF64, lambda_c_stage3: StrictF64, lambda_r_stage3: StrictF64,
        learning_rate: StrictF64, momentum: StrictF64, epsilon_r: StrictF64,
        theta: StrictF64, intervals: StrictUsize, interpolation_order: Option<InterpolationOrderArg>, min_grid_dim: StrictUsize, max_grid_dim: StrictUsize,
        grid_policy: Option<PyIbFftGridPolicy>, softening_policy: Option<PyKernelSofteningPolicy>, kernel_compensation: Option<PyKernelCompensationPolicy>,
        jacobi_precondition: bool, min_lambda_sum: StrictF64, min_total_z: StrictF64,
        entropy_min_dist: StrictF64, quadtree_max_depth: StrictUsize, coincident_dist_sq: StrictF64, lr_warmup_steps: Option<StrictUsize>,
        max_step_norm: Option<StrictF64>, adaptive_gains: bool, entropy_kernel: Option<PyEntropyKernel>, kernel_cache_tolerance: StrictF64,
        continuous_exag_cosine: bool, stage3_decay_tether_to_zero: bool, accel_policy: Option<PyFieldAccelPolicy>, scale_normalized_polish: Option<PyScaleNormalizedPolishConfig>, amari_alpha: Option<StrictF64>, exaggeration_schedule: Option<PyExaggerationSchedulePolicy>, release_damping: Option<PyExaggerationReleasePolicy>, seed: StrictU64, dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let bo = tsnet_backend_opts! { min_total_z, entropy_min_dist, quadtree_max_depth, coincident_dist_sq };
        let opts = tsnet_stage_opts! { stage_iterations, false, exaggeration, lambda_c_stage1, lambda_c_stage2, lambda_c_stage3, lambda_r_stage3, learning_rate, jacobi_precondition, momentum, epsilon_r, theta, intervals, interpolation_order, min_grid_dim, max_grid_dim, grid_policy, softening_policy, kernel_compensation, min_lambda_sum, lr_warmup_steps, max_step_norm, adaptive_gains, entropy_kernel, kernel_cache_tolerance, continuous_exag_cosine, stage3_decay_tether_to_zero, accel_policy, scale_normalized_polish, amari_alpha, exaggeration_schedule, release_damping, bo, seed };
        tsnet_call! { build_from_knn, py, knn, perplexities, uniform_perplexity, target.unwrap_or(PyTargetKind::Layout2d), backend, power, sigma_iters, sigma_tolerance, row_normalize, opts, dtype.unwrap_or(ScalarDtype::F64) }
    }

    /// Construct a `TsNetSolver` from precomputed `SparseProbabilities`.
    #[staticmethod]
    #[rustfmt::skip]
    #[pyo3(
        signature = (probs, backend = None, *, target = None, stage_iterations = None, exaggeration = StrictF64(TsNetConfig::default().stages[0].exaggeration), lambda_c_stage1 = StrictF64(TsNetConfig::default().stages[0].lambda_c), lambda_c_stage2 = StrictF64(TsNetConfig::default().stages[1].lambda_c), lambda_c_stage3 = StrictF64(TsNetConfig::default().stages[2].lambda_c), lambda_r_stage3 = StrictF64(TsNetConfig::default().stages[2].lambda_r), learning_rate = StrictF64(TsNetConfig::default().learning_rate), momentum = StrictF64(TsNetConfig::default().momentum), epsilon_r = StrictF64(TsNetConfig::default().epsilon_r), theta = StrictF64(NeighborBarnesHut::default().theta), intervals = StrictUsize(25), interpolation_order = None, min_grid_dim = StrictUsize(64), max_grid_dim = StrictUsize(512), grid_policy = None, softening_policy = None, kernel_compensation = None, jacobi_precondition = TsNetConfig::default().jacobi_precondition, min_lambda_sum = StrictF64(TsNetConfig::default().min_lambda_sum), min_total_z = StrictF64(NeighborExact::default().min_total_z), entropy_min_dist = StrictF64(NeighborExact::default().entropy_min_dist), quadtree_max_depth = StrictUsize(NeighborBarnesHut::default().quadtree_max_depth), coincident_dist_sq = StrictF64(NeighborBarnesHut::default().coincident_dist_sq), lr_warmup_steps = None, max_step_norm = None, adaptive_gains = TsNetConfig::default().adaptive_gains, entropy_kernel = None, kernel_cache_tolerance = StrictF64(FitFft::default().kernel_cache_tolerance), continuous_exag_cosine = TsNetConfig::default().continuous_exag_cosine, stage3_decay_tether_to_zero = TsNetConfig::default().stage3_decay_tether_to_zero, accel_policy = None, scale_normalized_polish = None, amari_alpha = None, exaggeration_schedule = None, release_damping = None, seed = StrictU64(TsNetConfig::default().seed), dtype = None),
        text_signature = "(probs, backend=None, *, target=None, stage_iterations=None, exaggeration=4.0, lambda_c_stage1=0.1, lambda_c_stage2=0.01, lambda_c_stage3=0.0, lambda_r_stage3=0.0, learning_rate=200.0, momentum=0.8, epsilon_r=0.05, theta=0.5, intervals=25, interpolation_order=None, min_grid_dim=64, max_grid_dim=512, grid_policy=None, softening_policy=None, kernel_compensation=None, jacobi_precondition=True, min_lambda_sum=1e-12, min_total_z=1e-12, entropy_min_dist=1e-12, quadtree_max_depth=32, coincident_dist_sq=1e-12, lr_warmup_steps=None, max_step_norm=None, adaptive_gains=False, entropy_kernel=None, kernel_cache_tolerance=0.005, continuous_exag_cosine=False, stage3_decay_tether_to_zero=False, accel_policy=None, scale_normalized_polish=None, amari_alpha=None, exaggeration_schedule=None, release_damping=None, seed=42, dtype=None)"
    )]
    fn from_probabilities(
        py: Python<'_>, probs: &PySparseProbabilities, backend: Option<PyTsNetBackend>, target: Option<PyTargetKind>,
        stage_iterations: Option<&Bound<'_, PyAny>>, exaggeration: StrictF64, lambda_c_stage1: StrictF64, lambda_c_stage2: StrictF64,
        lambda_c_stage3: StrictF64, lambda_r_stage3: StrictF64, learning_rate: StrictF64,
        momentum: StrictF64, epsilon_r: StrictF64, theta: StrictF64, intervals: StrictUsize, interpolation_order: Option<InterpolationOrderArg>,
        min_grid_dim: StrictUsize, max_grid_dim: StrictUsize, grid_policy: Option<PyIbFftGridPolicy>, softening_policy: Option<PyKernelSofteningPolicy>, kernel_compensation: Option<PyKernelCompensationPolicy>,
        jacobi_precondition: bool, min_lambda_sum: StrictF64, min_total_z: StrictF64, entropy_min_dist: StrictF64, quadtree_max_depth: StrictUsize,
        coincident_dist_sq: StrictF64, lr_warmup_steps: Option<StrictUsize>, max_step_norm: Option<StrictF64>,
        adaptive_gains: bool, entropy_kernel: Option<PyEntropyKernel>, kernel_cache_tolerance: StrictF64,
        continuous_exag_cosine: bool, stage3_decay_tether_to_zero: bool, accel_policy: Option<PyFieldAccelPolicy>, scale_normalized_polish: Option<PyScaleNormalizedPolishConfig>, amari_alpha: Option<StrictF64>, exaggeration_schedule: Option<PyExaggerationSchedulePolicy>, release_damping: Option<PyExaggerationReleasePolicy>, seed: StrictU64, dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let bo = tsnet_backend_opts! { min_total_z, entropy_min_dist, quadtree_max_depth, coincident_dist_sq };
        let opts = tsnet_stage_opts! { stage_iterations, false, exaggeration, lambda_c_stage1, lambda_c_stage2, lambda_c_stage3, lambda_r_stage3, learning_rate, jacobi_precondition, momentum, epsilon_r, theta, intervals, interpolation_order, min_grid_dim, max_grid_dim, grid_policy, softening_policy, kernel_compensation, min_lambda_sum, lr_warmup_steps, max_step_norm, adaptive_gains, entropy_kernel, kernel_cache_tolerance, continuous_exag_cosine, stage3_decay_tether_to_zero, accel_policy, scale_normalized_polish, amari_alpha, exaggeration_schedule, release_damping, bo, seed };
        tsnet_call! { build_from_probabilities, py, probs, target.unwrap_or(PyTargetKind::Layout2d), backend, opts, dtype.unwrap_or(ScalarDtype::F64) }
    }

    /// Construct a `TsNetSolver` from `SparseProbabilities` and explicit `TsNetStage` stages.
    #[staticmethod]
    #[rustfmt::skip]
    #[pyo3(
        signature = (probs, stages, *, target = None, backend = None, repulsion_kernel = None, final_lr_floor = StrictF64(TsNetConfig::default().final_lr_floor), alpha_update_interval = StrictUsize(TsNetConfig::default().alpha_update_interval), learning_rate = StrictF64(TsNetConfig::default().learning_rate), jacobi_precondition = TsNetConfig::default().jacobi_precondition, momentum = StrictF64(TsNetConfig::default().momentum), epsilon_r = StrictF64(TsNetConfig::default().epsilon_r), theta = StrictF64(NeighborBarnesHut::default().theta), intervals = StrictUsize(25), interpolation_order = None, min_grid_dim = StrictUsize(64), max_grid_dim = StrictUsize(512), grid_policy = None, softening_policy = None, kernel_compensation = None, min_lambda_sum = StrictF64(TsNetConfig::default().min_lambda_sum), min_total_z = StrictF64(NeighborExact::default().min_total_z), entropy_min_dist = StrictF64(NeighborExact::default().entropy_min_dist), quadtree_max_depth = StrictUsize(NeighborBarnesHut::default().quadtree_max_depth), coincident_dist_sq = StrictF64(NeighborBarnesHut::default().coincident_dist_sq), lr_warmup_steps = None, max_step_norm = None, adaptive_gains = TsNetConfig::default().adaptive_gains, entropy_kernel = None, kernel_cache_tolerance = StrictF64(FitFft::default().kernel_cache_tolerance), continuous_exag_cosine = TsNetConfig::default().continuous_exag_cosine, stage3_decay_tether_to_zero = TsNetConfig::default().stage3_decay_tether_to_zero, accel_policy = None, scale_normalized_polish = None, amari_alpha = None, exaggeration_schedule = None, release_damping = None, seed = StrictU64(TsNetConfig::default().seed), dtype = None),
        text_signature = "(probs, stages, *, target=None, backend=None, repulsion_kernel=None, final_lr_floor=1.0, alpha_update_interval=10, learning_rate=200.0, jacobi_precondition=True, momentum=0.8, epsilon_r=0.05, theta=0.5, intervals=25, interpolation_order=None, min_grid_dim=64, max_grid_dim=512, grid_policy=None, softening_policy=None, kernel_compensation=None, min_lambda_sum=1e-12, min_total_z=1e-12, entropy_min_dist=1e-12, quadtree_max_depth=32, coincident_dist_sq=1e-12, lr_warmup_steps=None, max_step_norm=None, adaptive_gains=False, entropy_kernel=None, kernel_cache_tolerance=0.005, continuous_exag_cosine=False, stage3_decay_tether_to_zero=False, accel_policy=None, scale_normalized_polish=None, amari_alpha=None, exaggeration_schedule=None, release_damping=None, seed=42, dtype=None)"
    )]
    fn from_probabilities_with_stages(
        py: Python<'_>, probs: &PySparseProbabilities, stages: &Bound<'_, PyAny>, target: Option<PyTargetKind>,
        backend: Option<PyTsNetBackend>, repulsion_kernel: Option<&PyFieldRepulsionKernel>, final_lr_floor: StrictF64, alpha_update_interval: StrictUsize,
        learning_rate: StrictF64, jacobi_precondition: bool, momentum: StrictF64, epsilon_r: StrictF64,
        theta: StrictF64, intervals: StrictUsize, interpolation_order: Option<InterpolationOrderArg>, min_grid_dim: StrictUsize, max_grid_dim: StrictUsize,
        grid_policy: Option<PyIbFftGridPolicy>, softening_policy: Option<PyKernelSofteningPolicy>, kernel_compensation: Option<PyKernelCompensationPolicy>,
        min_lambda_sum: StrictF64, min_total_z: StrictF64, entropy_min_dist: StrictF64,
        quadtree_max_depth: StrictUsize, coincident_dist_sq: StrictF64, lr_warmup_steps: Option<StrictUsize>, max_step_norm: Option<StrictF64>,
        adaptive_gains: bool, entropy_kernel: Option<PyEntropyKernel>, kernel_cache_tolerance: StrictF64,
        continuous_exag_cosine: bool, stage3_decay_tether_to_zero: bool, accel_policy: Option<PyFieldAccelPolicy>, scale_normalized_polish: Option<PyScaleNormalizedPolishConfig>, amari_alpha: Option<StrictF64>, exaggeration_schedule: Option<PyExaggerationSchedulePolicy>, release_damping: Option<PyExaggerationReleasePolicy>, seed: StrictU64, dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let bo = tsnet_backend_opts! { min_total_z, entropy_min_dist, quadtree_max_depth, coincident_dist_sq };
        tsnet_call! { build_from_probabilities_with_stages, py, probs, stages, None, None, repulsion_kernel, final_lr_floor, alpha_update_interval, target.unwrap_or(PyTargetKind::Layout2d), backend, learning_rate, jacobi_precondition, momentum, epsilon_r, theta, intervals, interpolation_order.map(|v| v.0), min_grid_dim, max_grid_dim, grid_policy, softening_policy, kernel_compensation, min_lambda_sum, lr_warmup_steps, max_step_norm, adaptive_gains, entropy_kernel, kernel_cache_tolerance, continuous_exag_cosine, stage3_decay_tether_to_zero, accel_policy, scale_normalized_polish, amari_alpha, exaggeration_schedule, release_damping, bo, seed, dtype.unwrap_or(ScalarDtype::F64) }
    }

    /// Construct a conformal `TsNetSolver` from `SparseProbabilities`, optional 1-hop edge tether, and metric anchor.
    #[staticmethod]
    #[rustfmt::skip]
    #[pyo3(
        signature = (probs, stages, *, edge_tether = None, metric_anchor = None, repulsion_kernel = None, final_lr_floor = StrictF64(TsNetConfig::default().final_lr_floor), alpha_update_interval = StrictUsize(TsNetConfig::default().alpha_update_interval), target = None, backend = None, learning_rate = StrictF64(TsNetConfig::default().learning_rate), jacobi_precondition = TsNetConfig::default().jacobi_precondition, momentum = StrictF64(TsNetConfig::default().momentum), epsilon_r = StrictF64(TsNetConfig::default().epsilon_r), theta = StrictF64(NeighborBarnesHut::default().theta), intervals = StrictUsize(25), interpolation_order = None, min_grid_dim = StrictUsize(64), max_grid_dim = StrictUsize(512), grid_policy = None, softening_policy = None, kernel_compensation = None, min_lambda_sum = StrictF64(TsNetConfig::default().min_lambda_sum), min_total_z = StrictF64(NeighborExact::default().min_total_z), entropy_min_dist = StrictF64(NeighborExact::default().entropy_min_dist), quadtree_max_depth = StrictUsize(NeighborBarnesHut::default().quadtree_max_depth), coincident_dist_sq = StrictF64(NeighborBarnesHut::default().coincident_dist_sq), lr_warmup_steps = None, max_step_norm = None, adaptive_gains = TsNetConfig::default().adaptive_gains, entropy_kernel = None, kernel_cache_tolerance = StrictF64(FitFft::default().kernel_cache_tolerance), continuous_exag_cosine = TsNetConfig::default().continuous_exag_cosine, stage3_decay_tether_to_zero = TsNetConfig::default().stage3_decay_tether_to_zero, accel_policy = None, scale_normalized_polish = None, amari_alpha = None, exaggeration_schedule = None, release_damping = None, seed = StrictU64(TsNetConfig::default().seed), dtype = None),
        text_signature = "(probs, stages, *, edge_tether=None, metric_anchor=None, repulsion_kernel=None, final_lr_floor=1.0, alpha_update_interval=10, target=None, backend=None, learning_rate=200.0, jacobi_precondition=True, momentum=0.8, epsilon_r=0.05, theta=0.5, intervals=25, interpolation_order=None, min_grid_dim=64, max_grid_dim=512, grid_policy=None, softening_policy=None, kernel_compensation=None, min_lambda_sum=1e-12, min_total_z=1e-12, entropy_min_dist=1e-12, quadtree_max_depth=32, coincident_dist_sq=1e-12, lr_warmup_steps=None, max_step_norm=None, adaptive_gains=False, entropy_kernel=None, kernel_cache_tolerance=0.005, continuous_exag_cosine=False, stage3_decay_tether_to_zero=False, accel_policy=None, scale_normalized_polish=None, amari_alpha=None, exaggeration_schedule=None, release_damping=None, seed=42, dtype=None)"
    )]
    fn from_probabilities_with_conformal(
        py: Python<'_>, probs: &PySparseProbabilities, stages: &Bound<'_, PyAny>, edge_tether: Option<&Bound<'_, PyAny>>,
        metric_anchor: Option<&PyUnifiedMetricAnchor>, repulsion_kernel: Option<&PyFieldRepulsionKernel>, final_lr_floor: StrictF64,
        alpha_update_interval: StrictUsize, target: Option<PyTargetKind>, backend: Option<PyTsNetBackend>, learning_rate: StrictF64,
        jacobi_precondition: bool, momentum: StrictF64, epsilon_r: StrictF64, theta: StrictF64,
        intervals: StrictUsize, interpolation_order: Option<InterpolationOrderArg>, min_grid_dim: StrictUsize, max_grid_dim: StrictUsize,
        grid_policy: Option<PyIbFftGridPolicy>, softening_policy: Option<PyKernelSofteningPolicy>, kernel_compensation: Option<PyKernelCompensationPolicy>,
        min_lambda_sum: StrictF64, min_total_z: StrictF64, entropy_min_dist: StrictF64,
        quadtree_max_depth: StrictUsize, coincident_dist_sq: StrictF64, lr_warmup_steps: Option<StrictUsize>, max_step_norm: Option<StrictF64>,
        adaptive_gains: bool, entropy_kernel: Option<PyEntropyKernel>, kernel_cache_tolerance: StrictF64,
        continuous_exag_cosine: bool, stage3_decay_tether_to_zero: bool, accel_policy: Option<PyFieldAccelPolicy>, scale_normalized_polish: Option<PyScaleNormalizedPolishConfig>, amari_alpha: Option<StrictF64>, exaggeration_schedule: Option<PyExaggerationSchedulePolicy>, release_damping: Option<PyExaggerationReleasePolicy>, seed: StrictU64, dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let bo = tsnet_backend_opts! { min_total_z, entropy_min_dist, quadtree_max_depth, coincident_dist_sq };
        tsnet_call! { build_from_probabilities_with_stages, py, probs, stages, edge_tether, metric_anchor, repulsion_kernel, final_lr_floor, alpha_update_interval, target.unwrap_or(PyTargetKind::Layout2d), backend, learning_rate, jacobi_precondition, momentum, epsilon_r, theta, intervals, interpolation_order.map(|v| v.0), min_grid_dim, max_grid_dim, grid_policy, softening_policy, kernel_compensation, min_lambda_sum, lr_warmup_steps, max_step_norm, adaptive_gains, entropy_kernel, kernel_cache_tolerance, continuous_exag_cosine, stage3_decay_tether_to_zero, accel_policy, scale_normalized_polish, amari_alpha, exaggeration_schedule, release_damping, bo, seed, dtype.unwrap_or(ScalarDtype::F64) }
    }

    /// Construct a `TsNetSolver` from a `Graph` using Partial BFS k-NN and uniform perplexity.
    #[staticmethod]
    #[rustfmt::skip]
    #[pyo3(
        signature = (graph, *, k = StrictUsize(15), uniform_perplexity = StrictF64(15.0), target = None, backend = None, power = StrictF64(TsNetConfig::default().power), sigma_iters = StrictUsize(TsNetConfig::default().sigma_iters), sigma_tolerance = StrictF64(TsNetConfig::default().sigma_tolerance), row_normalize = false, stage_iterations = None, exaggeration = StrictF64(TsNetConfig::default().stages[0].exaggeration), lambda_c_stage1 = StrictF64(TsNetConfig::default().stages[0].lambda_c), lambda_c_stage2 = StrictF64(TsNetConfig::default().stages[1].lambda_c), lambda_c_stage3 = StrictF64(TsNetConfig::default().stages[2].lambda_c), lambda_r_stage3 = StrictF64(TsNetConfig::default().stages[2].lambda_r), learning_rate = StrictF64(TsNetConfig::default().learning_rate), momentum = StrictF64(TsNetConfig::default().momentum), epsilon_r = StrictF64(TsNetConfig::default().epsilon_r), theta = StrictF64(NeighborBarnesHut::default().theta), intervals = StrictUsize(25), interpolation_order = None, min_grid_dim = StrictUsize(64), max_grid_dim = StrictUsize(512), grid_policy = None, softening_policy = None, kernel_compensation = None, jacobi_precondition = TsNetConfig::default().jacobi_precondition, min_lambda_sum = StrictF64(TsNetConfig::default().min_lambda_sum), min_total_z = StrictF64(NeighborExact::default().min_total_z), entropy_min_dist = StrictF64(NeighborExact::default().entropy_min_dist), quadtree_max_depth = StrictUsize(NeighborBarnesHut::default().quadtree_max_depth), coincident_dist_sq = StrictF64(NeighborBarnesHut::default().coincident_dist_sq), lr_warmup_steps = None, max_step_norm = None, adaptive_gains = TsNetConfig::default().adaptive_gains, entropy_kernel = None, kernel_cache_tolerance = StrictF64(FitFft::default().kernel_cache_tolerance), continuous_exag_cosine = TsNetConfig::default().continuous_exag_cosine, stage3_decay_tether_to_zero = TsNetConfig::default().stage3_decay_tether_to_zero, accel_policy = None, scale_normalized_polish = None, amari_alpha = None, exaggeration_schedule = None, release_damping = None, seed = StrictU64(TsNetConfig::default().seed), dtype = None),
        text_signature = "(graph, *, k=15, uniform_perplexity=15.0, target=None, backend=None, power=2.0, sigma_iters=50, sigma_tolerance=1e-5, row_normalize=False, stage_iterations=None, exaggeration=4.0, lambda_c_stage1=0.1, lambda_c_stage2=0.01, lambda_c_stage3=0.0, lambda_r_stage3=0.0, learning_rate=200.0, momentum=0.8, epsilon_r=0.05, theta=0.5, intervals=25, interpolation_order=None, min_grid_dim=64, max_grid_dim=512, grid_policy=None, softening_policy=None, kernel_compensation=None, jacobi_precondition=True, min_lambda_sum=1e-12, min_total_z=1e-12, entropy_min_dist=1e-12, quadtree_max_depth=32, coincident_dist_sq=1e-12, lr_warmup_steps=None, max_step_norm=None, adaptive_gains=False, entropy_kernel=None, kernel_cache_tolerance=0.005, continuous_exag_cosine=False, stage3_decay_tether_to_zero=False, accel_policy=None, scale_normalized_polish=None, amari_alpha=None, exaggeration_schedule=None, release_damping=None, seed=42, dtype=None)"
    )]
    fn from_graph_partial_bfs(
        py: Python<'_>, graph: &PyGraph, k: StrictUsize, uniform_perplexity: StrictF64, target: Option<PyTargetKind>,
        backend: Option<PyTsNetBackend>, power: StrictF64, sigma_iters: StrictUsize, sigma_tolerance: StrictF64,
        row_normalize: bool, stage_iterations: Option<&Bound<'_, PyAny>>, exaggeration: StrictF64, lambda_c_stage1: StrictF64,
        lambda_c_stage2: StrictF64, lambda_c_stage3: StrictF64, lambda_r_stage3: StrictF64, learning_rate: StrictF64,
        momentum: StrictF64, epsilon_r: StrictF64, theta: StrictF64, intervals: StrictUsize,
        interpolation_order: Option<InterpolationOrderArg>, min_grid_dim: StrictUsize, max_grid_dim: StrictUsize,
        grid_policy: Option<PyIbFftGridPolicy>, softening_policy: Option<PyKernelSofteningPolicy>, kernel_compensation: Option<PyKernelCompensationPolicy>,
        jacobi_precondition: bool, min_lambda_sum: StrictF64, min_total_z: StrictF64,
        entropy_min_dist: StrictF64, quadtree_max_depth: StrictUsize, coincident_dist_sq: StrictF64, lr_warmup_steps: Option<StrictUsize>,
        max_step_norm: Option<StrictF64>, adaptive_gains: bool, entropy_kernel: Option<PyEntropyKernel>, kernel_cache_tolerance: StrictF64,
        continuous_exag_cosine: bool, stage3_decay_tether_to_zero: bool, accel_policy: Option<PyFieldAccelPolicy>, scale_normalized_polish: Option<PyScaleNormalizedPolishConfig>, amari_alpha: Option<StrictF64>, exaggeration_schedule: Option<PyExaggerationSchedulePolicy>, release_damping: Option<PyExaggerationReleasePolicy>, seed: StrictU64, dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let bo = tsnet_backend_opts! { min_total_z, entropy_min_dist, quadtree_max_depth, coincident_dist_sq };
        let opts = tsnet_stage_opts! { stage_iterations, false, exaggeration, lambda_c_stage1, lambda_c_stage2, lambda_c_stage3, lambda_r_stage3, learning_rate, jacobi_precondition, momentum, epsilon_r, theta, intervals, interpolation_order, min_grid_dim, max_grid_dim, grid_policy, softening_policy, kernel_compensation, min_lambda_sum, lr_warmup_steps, max_step_norm, adaptive_gains, entropy_kernel, kernel_cache_tolerance, continuous_exag_cosine, stage3_decay_tether_to_zero, accel_policy, scale_normalized_polish, amari_alpha, exaggeration_schedule, release_damping, bo, seed };
        tsnet_call! { build_from_graph_partial_bfs, py, graph, k, uniform_perplexity, target.unwrap_or(PyTargetKind::Layout2d), backend, power, sigma_iters, sigma_tolerance, row_normalize, opts, dtype.unwrap_or(ScalarDtype::F64) }
    }

    /// Construct a `TsNetSolver` using pluggable row-normalized 1+2-hop affinities.
    #[staticmethod]
    #[rustfmt::skip]
    #[pyo3(
        signature = (graph, *, w2 = StrictF64(0.5), max_2hop_per_node = Some(StrictUsize(256)), stage_two_hop_caps = None, degree_beta = StrictF64(0.0), deg_decay = StrictF64(0.0), mode = None, max_bridge_degree = None, hop2_budget = None, one_hop_weighting = None, two_hop_scoring = None, two_hop_weighting = None, use_2hop_path_scores = false, bridge_comp = None, stage_w2 = None, stage_hop2_budgets = None, metric_anchor = None, target = None, backend = None, stage_iterations = None, exaggeration = StrictF64(TsNetConfig::default().stages[0].exaggeration), lambda_c_stage1 = StrictF64(TsNetConfig::default().stages[0].lambda_c), lambda_c_stage2 = StrictF64(TsNetConfig::default().stages[1].lambda_c), lambda_c_stage3 = StrictF64(TsNetConfig::default().stages[2].lambda_c), lambda_r_stage3 = StrictF64(TsNetConfig::default().stages[2].lambda_r), learning_rate = StrictF64(TsNetConfig::default().learning_rate), momentum = StrictF64(TsNetConfig::default().momentum), epsilon_r = StrictF64(TsNetConfig::default().epsilon_r), theta = StrictF64(NeighborBarnesHut::default().theta), intervals = StrictUsize(25), interpolation_order = None, min_grid_dim = StrictUsize(64), max_grid_dim = StrictUsize(512), grid_policy = None, softening_policy = None, kernel_compensation = None, jacobi_precondition = TsNetConfig::default().jacobi_precondition, min_lambda_sum = StrictF64(TsNetConfig::default().min_lambda_sum), min_total_z = StrictF64(NeighborExact::default().min_total_z), entropy_min_dist = StrictF64(NeighborExact::default().entropy_min_dist), quadtree_max_depth = StrictUsize(NeighborBarnesHut::default().quadtree_max_depth), coincident_dist_sq = StrictF64(NeighborBarnesHut::default().coincident_dist_sq), lr_warmup_steps = None, max_step_norm = None, adaptive_gains = TsNetConfig::default().adaptive_gains, entropy_kernel = None, kernel_cache_tolerance = StrictF64(FitFft::default().kernel_cache_tolerance), continuous_exag_cosine = TsNetConfig::default().continuous_exag_cosine, stage3_decay_tether_to_zero = TsNetConfig::default().stage3_decay_tether_to_zero, accel_policy = None, scale_normalized_polish = None, amari_alpha = None, exaggeration_schedule = None, release_damping = None, seed = StrictU64(TsNetConfig::default().seed), dtype = None),
        text_signature = "(graph, *, w2=0.5, max_2hop_per_node=256, stage_two_hop_caps=None, degree_beta=0.0, deg_decay=0.0, mode=None, max_bridge_degree=None, hop2_budget=None, one_hop_weighting=None, two_hop_scoring=None, two_hop_weighting=None, use_2hop_path_scores=False, bridge_comp=None, stage_w2=None, stage_hop2_budgets=None, metric_anchor=None, target=None, backend=None, stage_iterations=None, exaggeration=4.0, lambda_c_stage1=0.1, lambda_c_stage2=0.01, lambda_c_stage3=0.0, lambda_r_stage3=0.0, learning_rate=200.0, momentum=0.8, epsilon_r=0.05, theta=0.5, intervals=25, interpolation_order=None, min_grid_dim=64, max_grid_dim=512, grid_policy=None, softening_policy=None, kernel_compensation=None, jacobi_precondition=True, min_lambda_sum=1e-12, min_total_z=1e-12, entropy_min_dist=1e-12, quadtree_max_depth=32, coincident_dist_sq=1e-12, lr_warmup_steps=None, max_step_norm=None, adaptive_gains=False, entropy_kernel=None, kernel_cache_tolerance=0.005, continuous_exag_cosine=False, stage3_decay_tether_to_zero=False, accel_policy=None, scale_normalized_polish=None, amari_alpha=None, exaggeration_schedule=None, release_damping=None, seed=42, dtype=None)"
    )]
    fn from_graph_row_normalized(
        py: Python<'_>, graph: &PyGraph, w2: StrictF64, max_2hop_per_node: Option<StrictUsize>, stage_two_hop_caps: Option<&Bound<'_, PyAny>>,
        degree_beta: StrictF64, deg_decay: StrictF64, mode: Option<PyTwoHopSamplingMode>, max_bridge_degree: Option<StrictUsize>,
        hop2_budget: Option<PyHop2Budget>, one_hop_weighting: Option<PyOneHopWeightingMode>, two_hop_scoring: Option<PyTwoHopScoringMode>,
        two_hop_weighting: Option<PyTwoHopWeightingMode>, use_2hop_path_scores: bool, bridge_comp: Option<PyBridgeCompConfig>, stage_w2: Option<&Bound<'_, PyAny>>,
        stage_hop2_budgets: Option<&Bound<'_, PyAny>>, metric_anchor: Option<&PyUnifiedMetricAnchor>,
        target: Option<PyTargetKind>, backend: Option<PyTsNetBackend>, stage_iterations: Option<&Bound<'_, PyAny>>, exaggeration: StrictF64,
        lambda_c_stage1: StrictF64, lambda_c_stage2: StrictF64, lambda_c_stage3: StrictF64, lambda_r_stage3: StrictF64, learning_rate: StrictF64,
        momentum: StrictF64, epsilon_r: StrictF64, theta: StrictF64, intervals: StrictUsize,
        interpolation_order: Option<InterpolationOrderArg>, min_grid_dim: StrictUsize, max_grid_dim: StrictUsize,
        grid_policy: Option<PyIbFftGridPolicy>, softening_policy: Option<PyKernelSofteningPolicy>, kernel_compensation: Option<PyKernelCompensationPolicy>,
        jacobi_precondition: bool, min_lambda_sum: StrictF64, min_total_z: StrictF64,
        entropy_min_dist: StrictF64, quadtree_max_depth: StrictUsize, coincident_dist_sq: StrictF64, lr_warmup_steps: Option<StrictUsize>,
        max_step_norm: Option<StrictF64>, adaptive_gains: bool, entropy_kernel: Option<PyEntropyKernel>, kernel_cache_tolerance: StrictF64,
        continuous_exag_cosine: bool, stage3_decay_tether_to_zero: bool, accel_policy: Option<PyFieldAccelPolicy>, scale_normalized_polish: Option<PyScaleNormalizedPolishConfig>, amari_alpha: Option<StrictF64>, exaggeration_schedule: Option<PyExaggerationSchedulePolicy>, release_damping: Option<PyExaggerationReleasePolicy>, seed: StrictU64, dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let bo = tsnet_backend_opts! { min_total_z, entropy_min_dist, quadtree_max_depth, coincident_dist_sq };
        let opts = tsnet_stage_opts! { stage_iterations, true, exaggeration, lambda_c_stage1, lambda_c_stage2, lambda_c_stage3, lambda_r_stage3, learning_rate, jacobi_precondition, momentum, epsilon_r, theta, intervals, interpolation_order, min_grid_dim, max_grid_dim, grid_policy, softening_policy, kernel_compensation, min_lambda_sum, lr_warmup_steps, max_step_norm, adaptive_gains, entropy_kernel, kernel_cache_tolerance, continuous_exag_cosine, stage3_decay_tether_to_zero, accel_policy, scale_normalized_polish, amari_alpha, exaggeration_schedule, release_damping, bo, seed };
        tsnet_call! { build_from_graph_row_normalized, py, graph, w2, max_2hop_per_node, stage_two_hop_caps, degree_beta, deg_decay, mode.unwrap_or(PyTwoHopSamplingMode::TwoStepRandomWalk), max_bridge_degree, hop2_budget, one_hop_weighting, two_hop_scoring, two_hop_weighting, use_2hop_path_scores, bridge_comp, stage_w2, stage_hop2_budgets, metric_anchor, target.unwrap_or(PyTargetKind::Layout2d), backend, opts, dtype.unwrap_or(ScalarDtype::F64) }
    }

    /// Construct a conformal factorized `TsNetSolver` directly from a `Graph` and `UnifiedMetricAnchor`.
    #[staticmethod]
    #[rustfmt::skip]
    #[pyo3(
        signature = (graph, metric_anchor, *, stages = None, w2 = StrictF64(0.5), max_2hop_per_node = Some(StrictUsize(256)), stage_two_hop_caps = None, degree_beta = StrictF64(0.0), deg_decay = StrictF64(0.0), mode = None, max_bridge_degree = None, hop2_budget = None, one_hop_weighting = None, two_hop_scoring = None, two_hop_weighting = None, use_2hop_path_scores = false, bridge_comp = None, stage_w2 = None, stage_hop2_budgets = None, repulsion_kernel = None, final_lr_floor = StrictF64(TsNetConfig::default().final_lr_floor), alpha_update_interval = StrictUsize(TsNetConfig::default().alpha_update_interval), target = None, backend = None, stage_iterations = None, exaggeration = None, lambda_c_stage1 = None, lambda_c_stage2 = None, lambda_c_stage3 = None, lambda_r_stage3 = None, learning_rate = StrictF64(TsNetConfig::default().learning_rate), momentum = StrictF64(TsNetConfig::default().momentum), epsilon_r = StrictF64(TsNetConfig::default().epsilon_r), theta = StrictF64(NeighborBarnesHut::default().theta), intervals = StrictUsize(25), interpolation_order = None, min_grid_dim = StrictUsize(64), max_grid_dim = StrictUsize(512), grid_policy = None, softening_policy = None, kernel_compensation = None, jacobi_precondition = TsNetConfig::default().jacobi_precondition, min_lambda_sum = StrictF64(TsNetConfig::default().min_lambda_sum), min_total_z = StrictF64(NeighborExact::default().min_total_z), entropy_min_dist = StrictF64(NeighborExact::default().entropy_min_dist), quadtree_max_depth = StrictUsize(NeighborBarnesHut::default().quadtree_max_depth), coincident_dist_sq = StrictF64(NeighborBarnesHut::default().coincident_dist_sq), lr_warmup_steps = None, max_step_norm = None, adaptive_gains = TsNetConfig::default().adaptive_gains, entropy_kernel = None, kernel_cache_tolerance = StrictF64(FitFft::default().kernel_cache_tolerance), continuous_exag_cosine = TsNetConfig::default().continuous_exag_cosine, stage3_decay_tether_to_zero = TsNetConfig::default().stage3_decay_tether_to_zero, accel_policy = None, scale_normalized_polish = None, amari_alpha = None, exaggeration_schedule = None, release_damping = None, seed = StrictU64(TsNetConfig::default().seed), dtype = None),
        text_signature = "(graph, metric_anchor, *, stages=None, w2=0.5, max_2hop_per_node=256, stage_two_hop_caps=None, degree_beta=0.0, deg_decay=0.0, mode=None, max_bridge_degree=None, hop2_budget=None, one_hop_weighting=None, two_hop_scoring=None, two_hop_weighting=None, use_2hop_path_scores=False, bridge_comp=None, stage_w2=None, stage_hop2_budgets=None, repulsion_kernel=None, final_lr_floor=1.0, alpha_update_interval=10, target=None, backend=None, stage_iterations=None, exaggeration=None, lambda_c_stage1=None, lambda_c_stage2=None, lambda_c_stage3=None, lambda_r_stage3=None, learning_rate=200.0, momentum=0.8, epsilon_r=0.05, theta=0.5, intervals=25, interpolation_order=None, min_grid_dim=64, max_grid_dim=512, grid_policy=None, softening_policy=None, kernel_compensation=None, jacobi_precondition=True, min_lambda_sum=1e-12, min_total_z=1e-12, entropy_min_dist=1e-12, quadtree_max_depth=32, coincident_dist_sq=1e-12, lr_warmup_steps=None, max_step_norm=None, adaptive_gains=False, entropy_kernel=None, kernel_cache_tolerance=0.005, continuous_exag_cosine=False, stage3_decay_tether_to_zero=False, accel_policy=None, scale_normalized_polish=None, amari_alpha=None, exaggeration_schedule=None, release_damping=None, seed=42, dtype=None)"
    )]
    fn from_graph_row_normalized_with_conformal(
        py: Python<'_>, graph: &PyGraph, metric_anchor: &PyUnifiedMetricAnchor, stages: Option<&Bound<'_, PyAny>>,
        w2: StrictF64, max_2hop_per_node: Option<StrictUsize>, stage_two_hop_caps: Option<&Bound<'_, PyAny>>,
        degree_beta: StrictF64, deg_decay: StrictF64, mode: Option<PyTwoHopSamplingMode>, max_bridge_degree: Option<StrictUsize>,
        hop2_budget: Option<PyHop2Budget>, one_hop_weighting: Option<PyOneHopWeightingMode>, two_hop_scoring: Option<PyTwoHopScoringMode>,
        two_hop_weighting: Option<PyTwoHopWeightingMode>, use_2hop_path_scores: bool, bridge_comp: Option<PyBridgeCompConfig>, stage_w2: Option<&Bound<'_, PyAny>>,
        stage_hop2_budgets: Option<&Bound<'_, PyAny>>, repulsion_kernel: Option<&PyFieldRepulsionKernel>,
        final_lr_floor: StrictF64, alpha_update_interval: StrictUsize, target: Option<PyTargetKind>, backend: Option<PyTsNetBackend>,
        stage_iterations: Option<&Bound<'_, PyAny>>, exaggeration: Option<StrictF64>, lambda_c_stage1: Option<StrictF64>,
        lambda_c_stage2: Option<StrictF64>, lambda_c_stage3: Option<StrictF64>, lambda_r_stage3: Option<StrictF64>,
        learning_rate: StrictF64, momentum: StrictF64, epsilon_r: StrictF64, theta: StrictF64, intervals: StrictUsize,
        interpolation_order: Option<InterpolationOrderArg>, min_grid_dim: StrictUsize, max_grid_dim: StrictUsize,
        grid_policy: Option<PyIbFftGridPolicy>, softening_policy: Option<PyKernelSofteningPolicy>, kernel_compensation: Option<PyKernelCompensationPolicy>, jacobi_precondition: bool,
        min_lambda_sum: StrictF64, min_total_z: StrictF64, entropy_min_dist: StrictF64, quadtree_max_depth: StrictUsize,
        coincident_dist_sq: StrictF64, lr_warmup_steps: Option<StrictUsize>, max_step_norm: Option<StrictF64>, adaptive_gains: bool,
        entropy_kernel: Option<PyEntropyKernel>, kernel_cache_tolerance: StrictF64, continuous_exag_cosine: bool,
        stage3_decay_tether_to_zero: bool, accel_policy: Option<PyFieldAccelPolicy>, scale_normalized_polish: Option<PyScaleNormalizedPolishConfig>, amari_alpha: Option<StrictF64>, exaggeration_schedule: Option<PyExaggerationSchedulePolicy>, release_damping: Option<PyExaggerationReleasePolicy>, seed: StrictU64, dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let bo = tsnet_backend_opts! { min_total_z, entropy_min_dist, quadtree_max_depth, coincident_dist_sq };
        let (lr2_none, flf_some) = (None::<StrictF64>, Some(final_lr_floor));
        let (lr_some, jp_some, mom_some, eps_some, mls_some, cec_some, s3d_some) = (
            Some(learning_rate), Some(jacobi_precondition), Some(momentum), Some(epsilon_r),
            Some(min_lambda_sum), Some(continuous_exag_cosine), Some(stage3_decay_tether_to_zero),
        );
        let opts = tsnet_preset_opts! { stage_iterations, true, exaggeration, lambda_c_stage1, lambda_c_stage2, lr2_none, lambda_c_stage3, lambda_r_stage3, lr_some, jp_some, mom_some, eps_some, flf_some, theta, intervals, interpolation_order, min_grid_dim, max_grid_dim, grid_policy, softening_policy, kernel_compensation, mls_some, lr_warmup_steps, max_step_norm, adaptive_gains, entropy_kernel, kernel_cache_tolerance, cec_some, s3d_some, accel_policy, scale_normalized_polish, amari_alpha, exaggeration_schedule, release_damping, bo, seed };
        tsnet_call! { build_from_graph_row_normalized_conformal, py, graph, metric_anchor, stages, w2, max_2hop_per_node, stage_two_hop_caps, degree_beta, deg_decay, mode.unwrap_or(PyTwoHopSamplingMode::TwoStepRandomWalk), max_bridge_degree, hop2_budget, one_hop_weighting, two_hop_scoring, two_hop_weighting, use_2hop_path_scores, bridge_comp, stage_w2, stage_hop2_budgets, repulsion_kernel, final_lr_floor, alpha_update_interval, target.unwrap_or(PyTargetKind::Layout2d), backend, opts, dtype.unwrap_or(ScalarDtype::F64) }
    }

    /// Construct the canonical `RN-tsNET` row-normalized 1+2-hop preset solver.
    #[staticmethod]
    #[rustfmt::skip]
    #[pyo3(
        signature = (graph, *, target = None, backend = None, w2 = StrictF64(0.5), max_2hop_per_node = Some(StrictUsize(256)), stage_two_hop_caps = None, hop2_budget = None, one_hop_weighting = None, two_hop_scoring = None, two_hop_weighting = None, use_2hop_path_scores = false, bridge_comp = None, stage_w2 = None, stage_hop2_budgets = None, stage_iterations = None, exaggeration = None, lambda_c_stage1 = None, lambda_c_stage2 = None, lambda_c_stage3 = None, lambda_r_stage3 = None, learning_rate = None, jacobi_precondition = None, momentum = None, epsilon_r = None, theta = StrictF64(NeighborBarnesHut::default().theta), intervals = StrictUsize(25), interpolation_order = None, min_grid_dim = StrictUsize(64), max_grid_dim = StrictUsize(512), grid_policy = None, softening_policy = None, kernel_compensation = None, min_lambda_sum = None, min_total_z = StrictF64(NeighborExact::default().min_total_z), entropy_min_dist = StrictF64(NeighborExact::default().entropy_min_dist), quadtree_max_depth = StrictUsize(NeighborBarnesHut::default().quadtree_max_depth), coincident_dist_sq = StrictF64(NeighborBarnesHut::default().coincident_dist_sq), lr_warmup_steps = None, max_step_norm = Some(StrictF64(2.0)), adaptive_gains = false, entropy_kernel = None, kernel_cache_tolerance = StrictF64(FitFft::default().kernel_cache_tolerance), continuous_exag_cosine = None, stage3_decay_tether_to_zero = None, accel_policy = None, scale_normalized_polish = None, amari_alpha = None, exaggeration_schedule = None, release_damping = None, seed = StrictU64(TsNetConfig::default().seed), dtype = None),
        text_signature = "(graph, *, target=None, backend=None, w2=0.5, max_2hop_per_node=256, stage_two_hop_caps=None, hop2_budget=None, one_hop_weighting=None, two_hop_scoring=None, two_hop_weighting=None, use_2hop_path_scores=False, bridge_comp=None, stage_w2=None, stage_hop2_budgets=None, stage_iterations=None, exaggeration=None, lambda_c_stage1=None, lambda_c_stage2=None, lambda_c_stage3=None, lambda_r_stage3=None, learning_rate=None, jacobi_precondition=None, momentum=None, epsilon_r=None, theta=0.5, intervals=25, interpolation_order=None, min_grid_dim=64, max_grid_dim=512, grid_policy=None, softening_policy=None, kernel_compensation=None, min_lambda_sum=None, min_total_z=1e-12, entropy_min_dist=1e-12, quadtree_max_depth=32, coincident_dist_sq=1e-12, lr_warmup_steps=None, max_step_norm=2.0, adaptive_gains=False, entropy_kernel=None, kernel_cache_tolerance=0.005, continuous_exag_cosine=None, stage3_decay_tether_to_zero=None, accel_policy=None, scale_normalized_polish=None, amari_alpha=None, exaggeration_schedule=None, release_damping=None, seed=42, dtype=None)"
    )]
    fn rn_tsnet(
        py: Python<'_>, graph: &PyGraph, target: Option<PyTargetKind>, backend: Option<PyTsNetBackend>, w2: StrictF64,
        max_2hop_per_node: Option<StrictUsize>, stage_two_hop_caps: Option<&Bound<'_, PyAny>>, hop2_budget: Option<PyHop2Budget>,
        one_hop_weighting: Option<PyOneHopWeightingMode>, two_hop_scoring: Option<PyTwoHopScoringMode>,
        two_hop_weighting: Option<PyTwoHopWeightingMode>, use_2hop_path_scores: bool, bridge_comp: Option<PyBridgeCompConfig>,
        stage_w2: Option<&Bound<'_, PyAny>>, stage_hop2_budgets: Option<&Bound<'_, PyAny>>, stage_iterations: Option<&Bound<'_, PyAny>>,
        exaggeration: Option<StrictF64>, lambda_c_stage1: Option<StrictF64>, lambda_c_stage2: Option<StrictF64>, lambda_c_stage3: Option<StrictF64>,
        lambda_r_stage3: Option<StrictF64>, learning_rate: Option<StrictF64>,
        jacobi_precondition: Option<bool>, momentum: Option<StrictF64>, epsilon_r: Option<StrictF64>, theta: StrictF64, intervals: StrictUsize,
        interpolation_order: Option<InterpolationOrderArg>, min_grid_dim: StrictUsize, max_grid_dim: StrictUsize,
        grid_policy: Option<PyIbFftGridPolicy>, softening_policy: Option<PyKernelSofteningPolicy>, kernel_compensation: Option<PyKernelCompensationPolicy>,
        min_lambda_sum: Option<StrictF64>, min_total_z: StrictF64, entropy_min_dist: StrictF64,
        quadtree_max_depth: StrictUsize, coincident_dist_sq: StrictF64, lr_warmup_steps: Option<StrictUsize>, max_step_norm: Option<StrictF64>,
        adaptive_gains: bool, entropy_kernel: Option<PyEntropyKernel>, kernel_cache_tolerance: StrictF64,
        continuous_exag_cosine: Option<bool>, stage3_decay_tether_to_zero: Option<bool>, accel_policy: Option<PyFieldAccelPolicy>, scale_normalized_polish: Option<PyScaleNormalizedPolishConfig>, amari_alpha: Option<StrictF64>, exaggeration_schedule: Option<PyExaggerationSchedulePolicy>, release_damping: Option<PyExaggerationReleasePolicy>, seed: StrictU64, dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let bo = tsnet_backend_opts! { min_total_z, entropy_min_dist, quadtree_max_depth, coincident_dist_sq };
        let (lr2_none, flf_none): (Option<StrictF64>, Option<StrictF64>) = (None, None);
        let opts = tsnet_preset_opts! { stage_iterations, true, exaggeration, lambda_c_stage1, lambda_c_stage2, lr2_none, lambda_c_stage3, lambda_r_stage3, learning_rate, jacobi_precondition, momentum, epsilon_r, flf_none, theta, intervals, interpolation_order, min_grid_dim, max_grid_dim, grid_policy, softening_policy, kernel_compensation, min_lambda_sum, lr_warmup_steps, max_step_norm, adaptive_gains, entropy_kernel, kernel_cache_tolerance, continuous_exag_cosine, stage3_decay_tether_to_zero, accel_policy, scale_normalized_polish, amari_alpha, exaggeration_schedule, release_damping, bo, seed };
        tsnet_call! { build_rn_tsnet, py, graph, w2, max_2hop_per_node, stage_two_hop_caps, hop2_budget, one_hop_weighting, two_hop_scoring, two_hop_weighting, use_2hop_path_scores, bridge_comp, stage_w2, stage_hop2_budgets, target.unwrap_or(PyTargetKind::Layout2d), backend, opts, dtype.unwrap_or(ScalarDtype::F64) }
    }

    /// Construct the fast coarse-to-fine `RN-tsNET` preset solver (`500` iterations, `lr = N / 2`, `coarse_cap = 64`).
    #[staticmethod]
    #[rustfmt::skip]
    #[pyo3(
        signature = (graph, *, target = None, backend = None, w2 = StrictF64(0.5), max_2hop_per_node = Some(StrictUsize(256)), stage_two_hop_caps = None, hop2_budget = None, two_hop_weighting = None, bridge_comp = None, stage_w2 = None, stage_hop2_budgets = None, stage_iterations = None, exaggeration = None, lambda_c_stage1 = None, lambda_c_stage2 = None, lambda_c_stage3 = None, lambda_r_stage3 = None, learning_rate = None, jacobi_precondition = None, momentum = None, epsilon_r = None, final_lr_floor = None, theta = StrictF64(NeighborBarnesHut::default().theta), intervals = StrictUsize(25), interpolation_order = None, min_grid_dim = StrictUsize(64), max_grid_dim = StrictUsize(512), grid_policy = None, softening_policy = None, kernel_compensation = None, min_lambda_sum = None, min_total_z = StrictF64(NeighborExact::default().min_total_z), entropy_min_dist = StrictF64(NeighborExact::default().entropy_min_dist), quadtree_max_depth = StrictUsize(NeighborBarnesHut::default().quadtree_max_depth), coincident_dist_sq = StrictF64(NeighborBarnesHut::default().coincident_dist_sq), lr_warmup_steps = None, max_step_norm = Some(StrictF64(2.0)), adaptive_gains = false, entropy_kernel = None, kernel_cache_tolerance = StrictF64(FitFft::default().kernel_cache_tolerance), continuous_exag_cosine = None, stage3_decay_tether_to_zero = None, accel_policy = None, scale_normalized_polish = None, amari_alpha = None, exaggeration_schedule = None, release_damping = None, seed = StrictU64(TsNetConfig::default().seed), dtype = None),
        text_signature = "(graph, *, target=None, backend=None, w2=0.5, max_2hop_per_node=256, stage_two_hop_caps=None, hop2_budget=None, two_hop_weighting=None, bridge_comp=None, stage_w2=None, stage_hop2_budgets=None, stage_iterations=None, exaggeration=None, lambda_c_stage1=None, lambda_c_stage2=None, lambda_c_stage3=None, lambda_r_stage3=None, learning_rate=None, jacobi_precondition=None, momentum=None, epsilon_r=None, final_lr_floor=None, theta=0.5, intervals=25, interpolation_order=None, min_grid_dim=64, max_grid_dim=512, grid_policy=None, softening_policy=None, kernel_compensation=None, min_lambda_sum=None, min_total_z=1e-12, entropy_min_dist=1e-12, quadtree_max_depth=32, coincident_dist_sq=1e-12, lr_warmup_steps=None, max_step_norm=2.0, adaptive_gains=False, entropy_kernel=None, kernel_cache_tolerance=0.005, continuous_exag_cosine=None, stage3_decay_tether_to_zero=None, accel_policy=None, scale_normalized_polish=None, amari_alpha=None, exaggeration_schedule=None, release_damping=None, seed=42, dtype=None)"
    )]
    fn rn_tsnet_fast(
        py: Python<'_>, graph: &PyGraph, target: Option<PyTargetKind>, backend: Option<PyTsNetBackend>, w2: StrictF64,
        max_2hop_per_node: Option<StrictUsize>, stage_two_hop_caps: Option<&Bound<'_, PyAny>>, hop2_budget: Option<PyHop2Budget>,
        two_hop_weighting: Option<PyTwoHopWeightingMode>, bridge_comp: Option<PyBridgeCompConfig>, stage_w2: Option<&Bound<'_, PyAny>>,
        stage_hop2_budgets: Option<&Bound<'_, PyAny>>, stage_iterations: Option<&Bound<'_, PyAny>>,
        exaggeration: Option<StrictF64>, lambda_c_stage1: Option<StrictF64>, lambda_c_stage2: Option<StrictF64>, lambda_c_stage3: Option<StrictF64>,
        lambda_r_stage3: Option<StrictF64>, learning_rate: Option<StrictF64>,
        jacobi_precondition: Option<bool>, momentum: Option<StrictF64>, epsilon_r: Option<StrictF64>, final_lr_floor: Option<StrictF64>,
        theta: StrictF64, intervals: StrictUsize, interpolation_order: Option<InterpolationOrderArg>, min_grid_dim: StrictUsize, max_grid_dim: StrictUsize,
        grid_policy: Option<PyIbFftGridPolicy>, softening_policy: Option<PyKernelSofteningPolicy>, kernel_compensation: Option<PyKernelCompensationPolicy>,
        min_lambda_sum: Option<StrictF64>, min_total_z: StrictF64, entropy_min_dist: StrictF64,
        quadtree_max_depth: StrictUsize, coincident_dist_sq: StrictF64, lr_warmup_steps: Option<StrictUsize>, max_step_norm: Option<StrictF64>,
        adaptive_gains: bool, entropy_kernel: Option<PyEntropyKernel>, kernel_cache_tolerance: StrictF64,
        continuous_exag_cosine: Option<bool>, stage3_decay_tether_to_zero: Option<bool>, accel_policy: Option<PyFieldAccelPolicy>, scale_normalized_polish: Option<PyScaleNormalizedPolishConfig>, amari_alpha: Option<StrictF64>, exaggeration_schedule: Option<PyExaggerationSchedulePolicy>, release_damping: Option<PyExaggerationReleasePolicy>, seed: StrictU64, dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let bo = tsnet_backend_opts! { min_total_z, entropy_min_dist, quadtree_max_depth, coincident_dist_sq };
        let lr2_none: Option<StrictF64> = None;
        let opts = tsnet_preset_opts! { stage_iterations, false, exaggeration, lambda_c_stage1, lambda_c_stage2, lr2_none, lambda_c_stage3, lambda_r_stage3, learning_rate, jacobi_precondition, momentum, epsilon_r, final_lr_floor, theta, intervals, interpolation_order, min_grid_dim, max_grid_dim, grid_policy, softening_policy, kernel_compensation, min_lambda_sum, lr_warmup_steps, max_step_norm, adaptive_gains, entropy_kernel, kernel_cache_tolerance, continuous_exag_cosine, stage3_decay_tether_to_zero, accel_policy, scale_normalized_polish, amari_alpha, exaggeration_schedule, release_damping, bo, seed };
        tsnet_call! { build_rn_tsnet_fast, py, graph, w2, max_2hop_per_node, stage_two_hop_caps, hop2_budget, two_hop_weighting, bridge_comp, stage_w2, stage_hop2_budgets, target.unwrap_or(PyTargetKind::Layout2d), backend, opts, dtype.unwrap_or(ScalarDtype::F64) }
    }

    /// Construct the balanced `RN-tsNET` preset solver (`c12_cap_a075_b060_s075`, 4 stages `(250, 250, 425, 75)`, `w2=0.50`, `Hop2Budget.capped(0.75) -> Hop2Budget.capped(0.60)`).
    #[staticmethod]
    #[rustfmt::skip]
    #[pyo3(
        signature = (graph, *, target = None, backend = None, w2 = None, max_2hop_per_node = Some(StrictUsize(256)), stage_two_hop_caps = None, hop2_budget = None, two_hop_weighting = None, bridge_comp = None, stage_w2 = None, stage_hop2_budgets = None, stage_iterations = None, learning_rate = None, theta = StrictF64(NeighborBarnesHut::default().theta), intervals = StrictUsize(25), interpolation_order = None, min_grid_dim = StrictUsize(64), max_grid_dim = StrictUsize(512), grid_policy = None, softening_policy = None, kernel_compensation = None, min_total_z = StrictF64(NeighborExact::default().min_total_z), entropy_min_dist = StrictF64(NeighborExact::default().entropy_min_dist), quadtree_max_depth = StrictUsize(NeighborBarnesHut::default().quadtree_max_depth), coincident_dist_sq = StrictF64(NeighborBarnesHut::default().coincident_dist_sq), max_step_norm = Some(StrictF64(2.0)), adaptive_gains = false, entropy_kernel = None, kernel_cache_tolerance = StrictF64(FitFft::default().kernel_cache_tolerance), accel_policy = None, scale_normalized_polish = None, amari_alpha = None, exaggeration_schedule = None, release_damping = None, seed = StrictU64(TsNetConfig::default().seed), dtype = None),
        text_signature = "(graph, *, target=None, backend=None, w2=None, max_2hop_per_node=256, stage_two_hop_caps=None, hop2_budget=None, two_hop_weighting=None, bridge_comp=None, stage_w2=None, stage_hop2_budgets=None, stage_iterations=None, learning_rate=None, theta=0.5, intervals=25, interpolation_order=None, min_grid_dim=64, max_grid_dim=512, grid_policy=None, softening_policy=None, kernel_compensation=None, min_total_z=1e-12, entropy_min_dist=1e-12, quadtree_max_depth=32, coincident_dist_sq=1e-12, max_step_norm=2.0, adaptive_gains=False, entropy_kernel=None, kernel_cache_tolerance=0.005, accel_policy=None, scale_normalized_polish=None, amari_alpha=None, exaggeration_schedule=None, release_damping=None, seed=42, dtype=None)"
    )]
    fn rn_tsnet_balanced(
        py: Python<'_>, graph: &PyGraph, target: Option<PyTargetKind>, backend: Option<PyTsNetBackend>, w2: Option<StrictF64>,
        max_2hop_per_node: Option<StrictUsize>, stage_two_hop_caps: Option<&Bound<'_, PyAny>>, hop2_budget: Option<PyHop2Budget>,
        two_hop_weighting: Option<PyTwoHopWeightingMode>, bridge_comp: Option<PyBridgeCompConfig>, stage_w2: Option<&Bound<'_, PyAny>>,
        stage_hop2_budgets: Option<&Bound<'_, PyAny>>, stage_iterations: Option<&Bound<'_, PyAny>>,
        learning_rate: Option<StrictF64>, theta: StrictF64, intervals: StrictUsize, interpolation_order: Option<InterpolationOrderArg>,
        min_grid_dim: StrictUsize, max_grid_dim: StrictUsize, grid_policy: Option<PyIbFftGridPolicy>, softening_policy: Option<PyKernelSofteningPolicy>, kernel_compensation: Option<PyKernelCompensationPolicy>,
        min_total_z: StrictF64, entropy_min_dist: StrictF64, quadtree_max_depth: StrictUsize, coincident_dist_sq: StrictF64,
        max_step_norm: Option<StrictF64>, adaptive_gains: bool, entropy_kernel: Option<PyEntropyKernel>, kernel_cache_tolerance: StrictF64,
        accel_policy: Option<PyFieldAccelPolicy>, scale_normalized_polish: Option<PyScaleNormalizedPolishConfig>, amari_alpha: Option<StrictF64>, exaggeration_schedule: Option<PyExaggerationSchedulePolicy>, release_damping: Option<PyExaggerationReleasePolicy>, seed: StrictU64, dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let bo = tsnet_backend_opts! { min_total_z, entropy_min_dist, quadtree_max_depth, coincident_dist_sq };
        let (none_f, none_b, none_u): (Option<StrictF64>, Option<bool>, Option<StrictUsize>) = (None, None, None);
        let opts = tsnet_preset_opts! { stage_iterations, false, none_f, none_f, none_f, none_f, none_f, none_f, learning_rate, none_b, none_f, none_f, none_f, theta, intervals, interpolation_order, min_grid_dim, max_grid_dim, grid_policy, softening_policy, kernel_compensation, none_f, none_u, max_step_norm, adaptive_gains, entropy_kernel, kernel_cache_tolerance, none_b, none_b, accel_policy, scale_normalized_polish, amari_alpha, exaggeration_schedule, release_damping, bo, seed };
        tsnet_call! { build_rn_tsnet_balanced, py, graph, w2, max_2hop_per_node, stage_two_hop_caps, hop2_budget, two_hop_weighting, bridge_comp, stage_w2, stage_hop2_budgets, target.unwrap_or(PyTargetKind::Layout2d), backend, opts, dtype.unwrap_or(ScalarDtype::F64) }
    }

    /// Construct the `dRNG`-oriented `RN-tsNET` preset solver (`c1_cap_a050`, 3 canonical stages `(250, 250, 500)`, `w2=0.50`, `Hop2Budget.capped(0.50)`).
    #[staticmethod]
    #[rustfmt::skip]
    #[pyo3(
        signature = (graph, *, target = None, backend = None, w2 = None, max_2hop_per_node = Some(StrictUsize(256)), stage_two_hop_caps = None, hop2_budget = None, two_hop_weighting = None, bridge_comp = None, stage_w2 = None, stage_hop2_budgets = None, stage_iterations = None, learning_rate = None, theta = StrictF64(NeighborBarnesHut::default().theta), intervals = StrictUsize(25), interpolation_order = None, min_grid_dim = StrictUsize(64), max_grid_dim = StrictUsize(512), grid_policy = None, softening_policy = None, kernel_compensation = None, min_total_z = StrictF64(NeighborExact::default().min_total_z), entropy_min_dist = StrictF64(NeighborExact::default().entropy_min_dist), quadtree_max_depth = StrictUsize(NeighborBarnesHut::default().quadtree_max_depth), coincident_dist_sq = StrictF64(NeighborBarnesHut::default().coincident_dist_sq), max_step_norm = Some(StrictF64(2.0)), adaptive_gains = false, entropy_kernel = None, kernel_cache_tolerance = StrictF64(FitFft::default().kernel_cache_tolerance), accel_policy = None, scale_normalized_polish = None, amari_alpha = None, exaggeration_schedule = None, release_damping = None, seed = StrictU64(TsNetConfig::default().seed), dtype = None),
        text_signature = "(graph, *, target=None, backend=None, w2=None, max_2hop_per_node=256, stage_two_hop_caps=None, hop2_budget=None, two_hop_weighting=None, bridge_comp=None, stage_w2=None, stage_hop2_budgets=None, stage_iterations=None, learning_rate=None, theta=0.5, intervals=25, interpolation_order=None, min_grid_dim=64, max_grid_dim=512, grid_policy=None, softening_policy=None, kernel_compensation=None, min_total_z=1e-12, entropy_min_dist=1e-12, quadtree_max_depth=32, coincident_dist_sq=1e-12, max_step_norm=2.0, adaptive_gains=False, entropy_kernel=None, kernel_cache_tolerance=0.005, accel_policy=None, scale_normalized_polish=None, amari_alpha=None, exaggeration_schedule=None, release_damping=None, seed=42, dtype=None)"
    )]
    fn rn_tsnet_drng(
        py: Python<'_>, graph: &PyGraph, target: Option<PyTargetKind>, backend: Option<PyTsNetBackend>, w2: Option<StrictF64>,
        max_2hop_per_node: Option<StrictUsize>, stage_two_hop_caps: Option<&Bound<'_, PyAny>>, hop2_budget: Option<PyHop2Budget>,
        two_hop_weighting: Option<PyTwoHopWeightingMode>, bridge_comp: Option<PyBridgeCompConfig>, stage_w2: Option<&Bound<'_, PyAny>>,
        stage_hop2_budgets: Option<&Bound<'_, PyAny>>, stage_iterations: Option<&Bound<'_, PyAny>>,
        learning_rate: Option<StrictF64>, theta: StrictF64, intervals: StrictUsize, interpolation_order: Option<InterpolationOrderArg>,
        min_grid_dim: StrictUsize, max_grid_dim: StrictUsize, grid_policy: Option<PyIbFftGridPolicy>, softening_policy: Option<PyKernelSofteningPolicy>, kernel_compensation: Option<PyKernelCompensationPolicy>,
        min_total_z: StrictF64, entropy_min_dist: StrictF64, quadtree_max_depth: StrictUsize, coincident_dist_sq: StrictF64,
        max_step_norm: Option<StrictF64>, adaptive_gains: bool, entropy_kernel: Option<PyEntropyKernel>, kernel_cache_tolerance: StrictF64,
        accel_policy: Option<PyFieldAccelPolicy>, scale_normalized_polish: Option<PyScaleNormalizedPolishConfig>, amari_alpha: Option<StrictF64>, exaggeration_schedule: Option<PyExaggerationSchedulePolicy>, release_damping: Option<PyExaggerationReleasePolicy>, seed: StrictU64, dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let bo = tsnet_backend_opts! { min_total_z, entropy_min_dist, quadtree_max_depth, coincident_dist_sq };
        let (none_f, none_b, none_u): (Option<StrictF64>, Option<bool>, Option<StrictUsize>) = (None, None, None);
        let opts = tsnet_preset_opts! { stage_iterations, false, none_f, none_f, none_f, none_f, none_f, none_f, learning_rate, none_b, none_f, none_f, none_f, theta, intervals, interpolation_order, min_grid_dim, max_grid_dim, grid_policy, softening_policy, kernel_compensation, none_f, none_u, max_step_norm, adaptive_gains, entropy_kernel, kernel_cache_tolerance, none_b, none_b, accel_policy, scale_normalized_polish, amari_alpha, exaggeration_schedule, release_damping, bo, seed };
        tsnet_call! { build_rn_tsnet_drng, py, graph, w2, max_2hop_per_node, stage_two_hop_caps, hop2_budget, two_hop_weighting, bridge_comp, stage_w2, stage_hop2_budgets, target.unwrap_or(PyTargetKind::Layout2d), backend, opts, dtype.unwrap_or(ScalarDtype::F64) }
    }

    /// Construct the 1-hop row-normalized `graph t-SNE` preset solver.
    #[staticmethod]
    #[rustfmt::skip]
    #[pyo3(
        signature = (graph, *, target = None, backend = None, stage_iterations = None, exaggeration = None, lambda_c_stage1 = None, lambda_c_stage2 = None, lambda_c_stage3 = None, lambda_r_stage3 = None, learning_rate = None, jacobi_precondition = None, momentum = None, epsilon_r = None, theta = StrictF64(NeighborBarnesHut::default().theta), intervals = StrictUsize(25), interpolation_order = None, min_grid_dim = StrictUsize(64), max_grid_dim = StrictUsize(512), grid_policy = None, softening_policy = None, kernel_compensation = None, min_lambda_sum = None, min_total_z = StrictF64(NeighborExact::default().min_total_z), entropy_min_dist = StrictF64(NeighborExact::default().entropy_min_dist), quadtree_max_depth = StrictUsize(NeighborBarnesHut::default().quadtree_max_depth), coincident_dist_sq = StrictF64(NeighborBarnesHut::default().coincident_dist_sq), lr_warmup_steps = None, max_step_norm = Some(StrictF64(2.0)), adaptive_gains = false, entropy_kernel = None, kernel_cache_tolerance = StrictF64(FitFft::default().kernel_cache_tolerance), continuous_exag_cosine = None, stage3_decay_tether_to_zero = None, accel_policy = None, scale_normalized_polish = None, amari_alpha = None, exaggeration_schedule = None, release_damping = None, seed = StrictU64(TsNetConfig::default().seed), dtype = None),
        text_signature = "(graph, *, target=None, backend=None, stage_iterations=None, exaggeration=None, lambda_c_stage1=None, lambda_c_stage2=None, lambda_c_stage3=None, lambda_r_stage3=None, learning_rate=None, jacobi_precondition=None, momentum=None, epsilon_r=None, theta=0.5, intervals=25, interpolation_order=None, min_grid_dim=64, max_grid_dim=512, grid_policy=None, softening_policy=None, kernel_compensation=None, min_lambda_sum=None, min_total_z=1e-12, entropy_min_dist=1e-12, quadtree_max_depth=32, coincident_dist_sq=1e-12, lr_warmup_steps=None, max_step_norm=2.0, adaptive_gains=False, entropy_kernel=None, kernel_cache_tolerance=0.005, continuous_exag_cosine=None, stage3_decay_tether_to_zero=None, accel_policy=None, scale_normalized_polish=None, amari_alpha=None, exaggeration_schedule=None, release_damping=None, seed=42, dtype=None)"
    )]
    fn graph_tsne(
        py: Python<'_>, graph: &PyGraph, target: Option<PyTargetKind>, backend: Option<PyTsNetBackend>, stage_iterations: Option<&Bound<'_, PyAny>>,
        exaggeration: Option<StrictF64>, lambda_c_stage1: Option<StrictF64>, lambda_c_stage2: Option<StrictF64>, lambda_c_stage3: Option<StrictF64>,
        lambda_r_stage3: Option<StrictF64>, learning_rate: Option<StrictF64>,
        jacobi_precondition: Option<bool>, momentum: Option<StrictF64>, epsilon_r: Option<StrictF64>, theta: StrictF64, intervals: StrictUsize,
        interpolation_order: Option<InterpolationOrderArg>, min_grid_dim: StrictUsize, max_grid_dim: StrictUsize,
        grid_policy: Option<PyIbFftGridPolicy>, softening_policy: Option<PyKernelSofteningPolicy>, kernel_compensation: Option<PyKernelCompensationPolicy>,
        min_lambda_sum: Option<StrictF64>, min_total_z: StrictF64, entropy_min_dist: StrictF64,
        quadtree_max_depth: StrictUsize, coincident_dist_sq: StrictF64, lr_warmup_steps: Option<StrictUsize>, max_step_norm: Option<StrictF64>,
        adaptive_gains: bool, entropy_kernel: Option<PyEntropyKernel>, kernel_cache_tolerance: StrictF64,
        continuous_exag_cosine: Option<bool>, stage3_decay_tether_to_zero: Option<bool>, accel_policy: Option<PyFieldAccelPolicy>, scale_normalized_polish: Option<PyScaleNormalizedPolishConfig>, amari_alpha: Option<StrictF64>, exaggeration_schedule: Option<PyExaggerationSchedulePolicy>, release_damping: Option<PyExaggerationReleasePolicy>, seed: StrictU64, dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let bo = tsnet_backend_opts! { min_total_z, entropy_min_dist, quadtree_max_depth, coincident_dist_sq };
        let (lr2_none, flf_none): (Option<StrictF64>, Option<StrictF64>) = (None, None);
        let opts = tsnet_preset_opts! { stage_iterations, false, exaggeration, lambda_c_stage1, lambda_c_stage2, lr2_none, lambda_c_stage3, lambda_r_stage3, learning_rate, jacobi_precondition, momentum, epsilon_r, flf_none, theta, intervals, interpolation_order, min_grid_dim, max_grid_dim, grid_policy, softening_policy, kernel_compensation, min_lambda_sum, lr_warmup_steps, max_step_norm, adaptive_gains, entropy_kernel, kernel_cache_tolerance, continuous_exag_cosine, stage3_decay_tether_to_zero, accel_policy, scale_normalized_polish, amari_alpha, exaggeration_schedule, release_damping, bo, seed };
        tsnet_call! { build_graph_tsne, py, graph, target.unwrap_or(PyTargetKind::Layout2d), backend, opts, dtype.unwrap_or(ScalarDtype::F64) }
    }

    /// Construct the `L-tsNET` two-stage Partial-BFS preset solver with explicit `(k, uniform_perplexity)`.
    #[staticmethod]
    #[rustfmt::skip]
    #[pyo3(
        signature = (graph, *, k = StrictUsize(30), uniform_perplexity = StrictF64(30.0), target = None, backend = None, stage_iterations = None, exaggeration = None, lambda_c_stage1 = None, lambda_c_stage2 = None, lambda_r_stage2 = None, learning_rate = None, jacobi_precondition = None, momentum = None, epsilon_r = None, theta = StrictF64(NeighborBarnesHut::default().theta), intervals = StrictUsize(25), interpolation_order = None, min_grid_dim = StrictUsize(64), max_grid_dim = StrictUsize(512), grid_policy = None, softening_policy = None, kernel_compensation = None, min_lambda_sum = None, min_total_z = StrictF64(NeighborExact::default().min_total_z), entropy_min_dist = StrictF64(NeighborExact::default().entropy_min_dist), quadtree_max_depth = StrictUsize(NeighborBarnesHut::default().quadtree_max_depth), coincident_dist_sq = StrictF64(NeighborBarnesHut::default().coincident_dist_sq), lr_warmup_steps = None, max_step_norm = Some(StrictF64(5.0)), adaptive_gains = true, entropy_kernel = None, kernel_cache_tolerance = StrictF64(FitFft::default().kernel_cache_tolerance), continuous_exag_cosine = None, stage3_decay_tether_to_zero = None, accel_policy = None, scale_normalized_polish = None, amari_alpha = None, exaggeration_schedule = None, release_damping = None, seed = StrictU64(TsNetConfig::default().seed), dtype = None),
        text_signature = "(graph, *, k=30, uniform_perplexity=30.0, target=None, backend=None, stage_iterations=None, exaggeration=None, lambda_c_stage1=None, lambda_c_stage2=None, lambda_r_stage2=None, learning_rate=None, jacobi_precondition=None, momentum=None, epsilon_r=None, theta=0.5, intervals=25, interpolation_order=None, min_grid_dim=64, max_grid_dim=512, grid_policy=None, softening_policy=None, kernel_compensation=None, min_lambda_sum=None, min_total_z=1e-12, entropy_min_dist=1e-12, quadtree_max_depth=32, coincident_dist_sq=1e-12, lr_warmup_steps=None, max_step_norm=5.0, adaptive_gains=True, entropy_kernel=None, kernel_cache_tolerance=0.005, continuous_exag_cosine=None, stage3_decay_tether_to_zero=None, accel_policy=None, scale_normalized_polish=None, amari_alpha=None, exaggeration_schedule=None, release_damping=None, seed=42, dtype=None)"
    )]
    fn l_tsnet(
        py: Python<'_>, graph: &PyGraph, k: StrictUsize, uniform_perplexity: StrictF64, target: Option<PyTargetKind>, backend: Option<PyTsNetBackend>, stage_iterations: Option<&Bound<'_, PyAny>>,
        exaggeration: Option<StrictF64>, lambda_c_stage1: Option<StrictF64>, lambda_c_stage2: Option<StrictF64>, lambda_r_stage2: Option<StrictF64>,
        learning_rate: Option<StrictF64>, jacobi_precondition: Option<bool>, momentum: Option<StrictF64>,
        epsilon_r: Option<StrictF64>, theta: StrictF64, intervals: StrictUsize, interpolation_order: Option<InterpolationOrderArg>,
        min_grid_dim: StrictUsize, max_grid_dim: StrictUsize, grid_policy: Option<PyIbFftGridPolicy>, softening_policy: Option<PyKernelSofteningPolicy>, kernel_compensation: Option<PyKernelCompensationPolicy>,
        min_lambda_sum: Option<StrictF64>, min_total_z: StrictF64, entropy_min_dist: StrictF64, quadtree_max_depth: StrictUsize, coincident_dist_sq: StrictF64,
        lr_warmup_steps: Option<StrictUsize>, max_step_norm: Option<StrictF64>, adaptive_gains: bool, entropy_kernel: Option<PyEntropyKernel>,
        kernel_cache_tolerance: StrictF64, continuous_exag_cosine: Option<bool>, stage3_decay_tether_to_zero: Option<bool>, accel_policy: Option<PyFieldAccelPolicy>, scale_normalized_polish: Option<PyScaleNormalizedPolishConfig>, amari_alpha: Option<StrictF64>, exaggeration_schedule: Option<PyExaggerationSchedulePolicy>, release_damping: Option<PyExaggerationReleasePolicy>, seed: StrictU64, dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let bo = tsnet_backend_opts! { min_total_z, entropy_min_dist, quadtree_max_depth, coincident_dist_sq };
        let (lc3_none, lr3_none, flf_none): (Option<StrictF64>, Option<StrictF64>, Option<StrictF64>) = (None, None, None);
        let opts = tsnet_preset_opts! { stage_iterations, false, exaggeration, lambda_c_stage1, lambda_c_stage2, lambda_r_stage2, lc3_none, lr3_none, learning_rate, jacobi_precondition, momentum, epsilon_r, flf_none, theta, intervals, interpolation_order, min_grid_dim, max_grid_dim, grid_policy, softening_policy, kernel_compensation, min_lambda_sum, lr_warmup_steps, max_step_norm, adaptive_gains, entropy_kernel, kernel_cache_tolerance, continuous_exag_cosine, stage3_decay_tether_to_zero, accel_policy, scale_normalized_polish, amari_alpha, exaggeration_schedule, release_damping, bo, seed };
        tsnet_call! { build_l_tsnet, py, graph, k, uniform_perplexity, target.unwrap_or(PyTargetKind::Layout2d), backend, opts, dtype.unwrap_or(ScalarDtype::F64) }
    }

    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn validate_target(&self, py: Python<'_>, layout: &Bound<'_, PyAny>) -> PyResult<()> {
        validate_target(self, py, layout)
    }

    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn step(&mut self, py: Python<'_>, layout: &Bound<'_, PyAny>) -> PyResult<PySolverStatus> {
        exec_action(self, py, layout, SolverAction::Step)
    }

    #[pyo3(signature = (layout, steps), text_signature = "($self, layout, steps)")]
    fn run_steps(
        &mut self,
        py: Python<'_>,
        layout: &Bound<'_, PyAny>,
        steps: StrictUsize,
    ) -> PyResult<PySolverStatus> {
        exec_action(self, py, layout, SolverAction::RunSteps(steps.0))
    }

    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn run(&mut self, py: Python<'_>, layout: &Bound<'_, PyAny>) -> PyResult<PySolverStatus> {
        exec_action(self, py, layout, SolverAction::Run)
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
    #[pyo3(signature = (), text_signature = "($self)")]
    fn last_fft_stats(&self) -> Option<PyFitFieldStats> {
        self.inner.last_fft_stats()
    }
    #[getter]
    fn num_nodes(&self) -> usize {
        self.inner.num_nodes()
    }
    #[getter]
    fn num_edges(&self) -> usize {
        self.inner.num_edges()
    }
    #[getter]
    fn num_undirected_edges(&self) -> usize {
        self.inner.num_undirected_edges()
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
    fn adaptive_gains(&self) -> bool {
        self.inner.adaptive_gains()
    }
    #[getter]
    fn entropy_kernel(&self) -> PyEntropyKernel {
        self.inner.entropy_kernel()
    }
    #[getter]
    fn kernel_cache_tolerance(&self) -> Option<f64> {
        self.inner.kernel_cache_tolerance()
    }
    #[getter]
    fn kernel_compensation(&self) -> Option<PyKernelCompensationPolicy> {
        self.inner.kernel_compensation()
    }
    #[getter]
    fn continuous_exag_cosine(&self) -> bool {
        self.inner.continuous_exag_cosine()
    }
    #[getter]
    fn stage3_decay_tether_to_zero(&self) -> bool {
        self.inner.stage3_decay_tether_to_zero()
    }
    #[getter]
    fn coarse_max_2hop_per_node(&self) -> Option<usize> {
        self.inner.coarse_max_2hop_per_node()
    }
    #[getter]
    fn amari_alpha(&self) -> Option<f64> {
        self.inner.amari_alpha()
    }
    #[getter]
    fn exaggeration_schedule(&self) -> PyExaggerationSchedulePolicy {
        self.inner.exaggeration_schedule()
    }
    #[getter]
    fn release_damping(&self) -> PyExaggerationReleasePolicy {
        self.inner.release_damping()
    }
    #[getter]
    fn arn_restarts(&self) -> usize {
        self.inner.arn_restarts()
    }
    #[getter]
    fn last_virial_scale(&self) -> f64 {
        self.inner.last_virial_scale()
    }
    #[pyo3(signature = (), text_signature = "($self)")]
    fn probabilities_csr<'py>(&self, py: Python<'py>) -> Option<CsrProbArrays<'py>> {
        probabilities_csr_py(self, py)
    }
    #[pyo3(signature = (), text_signature = "($self)")]
    fn to_sparse_probabilities(&self, py: Python<'_>) -> PyResult<PySparseProbabilities> {
        to_sparse_probabilities_py(self, py)
    }
    #[pyo3(signature = (stage_idx), text_signature = "($self, stage_idx)")]
    fn to_stage_sparse_probabilities(
        &self,
        py: Python<'_>,
        stage_idx: StrictUsize,
    ) -> PyResult<PySparseProbabilities> {
        to_stage_sparse_probabilities_py(self, py, stage_idx.0)
    }
    #[getter]
    fn dtype(&self) -> PyDtype {
        self.inner.dtype().to_py()
    }
    fn __repr__(&self) -> String {
        repr_solver(self)
    }
}

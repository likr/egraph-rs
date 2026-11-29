//! Thin Python binding facade for `TsNetSolver`.

use egraph::core::ManifoldKind;
use pyo3::prelude::*;

use crate::csr_graph::PyCsrGraph;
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
use super::tsnet_config::{TsNetInner, TsNetStageOpts};
use super::tsnet_conformal::{PyFieldRepulsionKernel, PyUnifiedMetricAnchor};

macro_rules! tsnet_stage_opts {
    ($si:expr, $ex:expr, $lc1:expr, $lc2:expr, $lc3:expr, $lr3:expr, $lr:expr, $lrd:expr, $jp:expr, $mom:expr, $eps:expr, $th:expr, $iv:expr, $ord:expr, $ming:expr, $maxg:expr, $seed:expr) => {
        TsNetStageOpts {
            stage_iterations: $si,
            exaggeration: $ex.0,
            lambda_c_stage1: $lc1.0,
            lambda_c_stage2: $lc2.0,
            lambda_c_stage3: $lc3.0,
            lambda_r_stage3: $lr3.0,
            learning_rate: $lr.map(|v| v.0),
            learning_rate_divisor: $lrd.0,
            jacobi_precondition: $jp,
            momentum: $mom.0,
            epsilon_r: $eps.0,
            theta: $th.0,
            intervals: $iv.0,
            interpolation_order: $ord.unwrap_or(InterpolationOrderArg(3)).0,
            min_grid_dim: $ming.0,
            max_grid_dim: $maxg.0,
            seed: $seed.0,
        }
    };
}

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
        signature = (graph, backend = None, *, target = None, perplexity_c = StrictF64(0.9), min_perplexity = StrictF64(5.0), max_perplexity = StrictF64(1200.0), power = StrictF64(2.0), sigma_iters = StrictUsize(50), sigma_tolerance = StrictF64(1e-5), row_normalize = false, stage_iterations = None, exaggeration = StrictF64(4.0), lambda_c_stage1 = StrictF64(0.1), lambda_c_stage2 = StrictF64(0.01), lambda_c_stage3 = StrictF64(0.0), lambda_r_stage3 = StrictF64(0.0), learning_rate = None, learning_rate_divisor = StrictF64(3.0), momentum = StrictF64(0.8), epsilon_r = StrictF64(0.05), theta = StrictF64(0.5), intervals = StrictUsize(25), interpolation_order = None, min_grid_dim = StrictUsize(64), max_grid_dim = StrictUsize(512), jacobi_precondition = true, seed = StrictU64(42), dtype = None),
        text_signature = "(graph, backend=None, *, target=None, perplexity_c=0.9, min_perplexity=5.0, max_perplexity=1200.0, power=2.0, sigma_iters=50, sigma_tolerance=1e-5, row_normalize=False, stage_iterations=None, exaggeration=4.0, lambda_c_stage1=0.1, lambda_c_stage2=0.01, lambda_c_stage3=0.0, lambda_r_stage3=0.0, learning_rate=None, learning_rate_divisor=3.0, momentum=0.8, epsilon_r=0.05, theta=0.5, intervals=25, interpolation_order=None, min_grid_dim=64, max_grid_dim=512, jacobi_precondition=True, seed=42, dtype=None)"
    )]
    fn new(
        py: Python<'_>,
        graph: &PyCsrGraph,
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
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let opts = tsnet_stage_opts!(
            stage_iterations,
            exaggeration,
            lambda_c_stage1,
            lambda_c_stage2,
            lambda_c_stage3,
            lambda_r_stage3,
            learning_rate,
            learning_rate_divisor,
            jacobi_precondition,
            momentum,
            epsilon_r,
            theta,
            intervals,
            interpolation_order,
            min_grid_dim,
            max_grid_dim,
            seed
        );
        build_pure_2hop(
            py,
            graph,
            target.unwrap_or(PyTargetKind::Layout2d),
            backend.unwrap_or(PyTsNetBackend::Auto),
            perplexity_c,
            min_perplexity,
            max_perplexity,
            power,
            sigma_iters,
            sigma_tolerance,
            row_normalize,
            opts,
            dtype.unwrap_or(ScalarDtype::F64),
        )
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (graph, backend = None, *, target = None, perplexity_c = StrictF64(0.9), min_perplexity = StrictF64(5.0), max_perplexity = StrictF64(1200.0), power = StrictF64(2.0), sigma_iters = StrictUsize(50), sigma_tolerance = StrictF64(1e-5), row_normalize = false, stage_iterations = None, exaggeration = StrictF64(4.0), lambda_c_stage1 = StrictF64(0.1), lambda_c_stage2 = StrictF64(0.01), lambda_c_stage3 = StrictF64(0.0), lambda_r_stage3 = StrictF64(0.0), learning_rate = None, learning_rate_divisor = StrictF64(3.0), momentum = StrictF64(0.8), epsilon_r = StrictF64(0.05), theta = StrictF64(0.5), intervals = StrictUsize(25), interpolation_order = None, min_grid_dim = StrictUsize(64), max_grid_dim = StrictUsize(512), jacobi_precondition = true, seed = StrictU64(42), dtype = None),
        text_signature = "(graph, backend=None, *, target=None, perplexity_c=0.9, min_perplexity=5.0, max_perplexity=1200.0, power=2.0, sigma_iters=50, sigma_tolerance=1e-5, row_normalize=False, stage_iterations=None, exaggeration=4.0, lambda_c_stage1=0.1, lambda_c_stage2=0.01, lambda_c_stage3=0.0, lambda_r_stage3=0.0, learning_rate=None, learning_rate_divisor=3.0, momentum=0.8, epsilon_r=0.05, theta=0.5, intervals=25, interpolation_order=None, min_grid_dim=64, max_grid_dim=512, jacobi_precondition=True, seed=42, dtype=None)"
    )]
    fn pure_2hop(
        py: Python<'_>,
        graph: &PyCsrGraph,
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
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let opts = tsnet_stage_opts!(
            stage_iterations,
            exaggeration,
            lambda_c_stage1,
            lambda_c_stage2,
            lambda_c_stage3,
            lambda_r_stage3,
            learning_rate,
            learning_rate_divisor,
            jacobi_precondition,
            momentum,
            epsilon_r,
            theta,
            intervals,
            interpolation_order,
            min_grid_dim,
            max_grid_dim,
            seed
        );
        build_pure_2hop(
            py,
            graph,
            target.unwrap_or(PyTargetKind::Layout2d),
            backend.unwrap_or(PyTsNetBackend::Auto),
            perplexity_c,
            min_perplexity,
            max_perplexity,
            power,
            sigma_iters,
            sigma_tolerance,
            row_normalize,
            opts,
            dtype.unwrap_or(ScalarDtype::F64),
        )
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (knn, perplexities = None, uniform_perplexity = StrictF64(15.0), *, target = None, backend = None, power = StrictF64(2.0), sigma_iters = StrictUsize(50), sigma_tolerance = StrictF64(1e-5), row_normalize = false, stage_iterations = None, exaggeration = StrictF64(4.0), lambda_c_stage1 = StrictF64(0.1), lambda_c_stage2 = StrictF64(0.01), lambda_c_stage3 = StrictF64(0.0), lambda_r_stage3 = StrictF64(0.0), learning_rate = None, learning_rate_divisor = StrictF64(3.0), momentum = StrictF64(0.8), epsilon_r = StrictF64(0.05), theta = StrictF64(0.5), intervals = StrictUsize(25), interpolation_order = None, min_grid_dim = StrictUsize(64), max_grid_dim = StrictUsize(512), jacobi_precondition = true, seed = StrictU64(42), dtype = None),
        text_signature = "(knn, perplexities=None, uniform_perplexity=15.0, *, target=None, backend=None, power=2.0, sigma_iters=50, sigma_tolerance=1e-5, row_normalize=False, stage_iterations=None, exaggeration=4.0, lambda_c_stage1=0.1, lambda_c_stage2=0.01, lambda_c_stage3=0.0, lambda_r_stage3=0.0, learning_rate=None, learning_rate_divisor=3.0, momentum=0.8, epsilon_r=0.05, theta=0.5, intervals=25, interpolation_order=None, min_grid_dim=64, max_grid_dim=512, jacobi_precondition=True, seed=42, dtype=None)"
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
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let opts = tsnet_stage_opts!(
            stage_iterations,
            exaggeration,
            lambda_c_stage1,
            lambda_c_stage2,
            lambda_c_stage3,
            lambda_r_stage3,
            learning_rate,
            learning_rate_divisor,
            jacobi_precondition,
            momentum,
            epsilon_r,
            theta,
            intervals,
            interpolation_order,
            min_grid_dim,
            max_grid_dim,
            seed
        );
        build_from_knn(
            py,
            knn,
            perplexities,
            uniform_perplexity,
            target.unwrap_or(PyTargetKind::Layout2d),
            backend.unwrap_or(PyTsNetBackend::Auto),
            power,
            sigma_iters,
            sigma_tolerance,
            row_normalize,
            opts,
            dtype.unwrap_or(ScalarDtype::F64),
        )
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (probs, backend = None, *, target = None, stage_iterations = None, exaggeration = StrictF64(4.0), lambda_c_stage1 = StrictF64(0.1), lambda_c_stage2 = StrictF64(0.01), lambda_c_stage3 = StrictF64(0.0), lambda_r_stage3 = StrictF64(0.0), learning_rate = None, learning_rate_divisor = StrictF64(3.0), momentum = StrictF64(0.8), epsilon_r = StrictF64(0.05), theta = StrictF64(0.5), intervals = StrictUsize(25), interpolation_order = None, min_grid_dim = StrictUsize(64), max_grid_dim = StrictUsize(512), jacobi_precondition = true, seed = StrictU64(42), dtype = None),
        text_signature = "(probs, backend=None, *, target=None, stage_iterations=None, exaggeration=4.0, lambda_c_stage1=0.1, lambda_c_stage2=0.01, lambda_c_stage3=0.0, lambda_r_stage3=0.0, learning_rate=None, learning_rate_divisor=3.0, momentum=0.8, epsilon_r=0.05, theta=0.5, intervals=25, interpolation_order=None, min_grid_dim=64, max_grid_dim=512, jacobi_precondition=True, seed=42, dtype=None)"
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
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let opts = tsnet_stage_opts!(
            stage_iterations,
            exaggeration,
            lambda_c_stage1,
            lambda_c_stage2,
            lambda_c_stage3,
            lambda_r_stage3,
            learning_rate,
            learning_rate_divisor,
            jacobi_precondition,
            momentum,
            epsilon_r,
            theta,
            intervals,
            interpolation_order,
            min_grid_dim,
            max_grid_dim,
            seed
        );
        build_from_probabilities(
            py,
            probs,
            target.unwrap_or(PyTargetKind::Layout2d),
            backend.unwrap_or(PyTsNetBackend::Auto),
            opts,
            dtype.unwrap_or(ScalarDtype::F64),
        )
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (probs, stages, *, target = None, backend = None, repulsion_kernel = None, final_lr_floor = StrictF64(1.0), alpha_update_interval = StrictUsize(10), learning_rate = None, learning_rate_divisor = StrictF64(3.0), jacobi_precondition = true, momentum = StrictF64(0.8), epsilon_r = StrictF64(0.05), theta = StrictF64(0.5), intervals = StrictUsize(25), interpolation_order = None, min_grid_dim = StrictUsize(64), max_grid_dim = StrictUsize(512), seed = StrictU64(42), dtype = None),
        text_signature = "(probs, stages, *, target=None, backend=None, repulsion_kernel=None, final_lr_floor=1.0, alpha_update_interval=10, learning_rate=None, learning_rate_divisor=3.0, jacobi_precondition=True, momentum=0.8, epsilon_r=0.05, theta=0.5, intervals=25, interpolation_order=None, min_grid_dim=64, max_grid_dim=512, seed=42, dtype=None)"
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
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        build_from_probabilities_with_stages(
            py,
            probs,
            stages,
            None,
            None,
            repulsion_kernel,
            final_lr_floor,
            alpha_update_interval,
            target.unwrap_or(PyTargetKind::Layout2d),
            backend.unwrap_or(PyTsNetBackend::Auto),
            learning_rate,
            learning_rate_divisor,
            jacobi_precondition,
            momentum,
            epsilon_r,
            theta,
            intervals,
            interpolation_order.unwrap_or(InterpolationOrderArg(3)).0,
            min_grid_dim,
            max_grid_dim,
            seed,
            dtype.unwrap_or(ScalarDtype::F64),
        )
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (probs, stages, *, edge_tether = None, metric_anchor = None, repulsion_kernel = None, final_lr_floor = StrictF64(1.0), alpha_update_interval = StrictUsize(10), target = None, backend = None, learning_rate = None, learning_rate_divisor = StrictF64(3.0), jacobi_precondition = true, momentum = StrictF64(0.8), epsilon_r = StrictF64(0.05), theta = StrictF64(0.5), intervals = StrictUsize(25), interpolation_order = None, min_grid_dim = StrictUsize(64), max_grid_dim = StrictUsize(512), seed = StrictU64(42), dtype = None),
        text_signature = "(probs, stages, *, edge_tether=None, metric_anchor=None, repulsion_kernel=None, final_lr_floor=1.0, alpha_update_interval=10, target=None, backend=None, learning_rate=None, learning_rate_divisor=3.0, jacobi_precondition=True, momentum=0.8, epsilon_r=0.05, theta=0.5, intervals=25, interpolation_order=None, min_grid_dim=64, max_grid_dim=512, seed=42, dtype=None)"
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
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        build_from_probabilities_with_stages(
            py,
            probs,
            stages,
            edge_tether,
            metric_anchor,
            repulsion_kernel,
            final_lr_floor,
            alpha_update_interval,
            target.unwrap_or(PyTargetKind::Layout2d),
            backend.unwrap_or(PyTsNetBackend::Auto),
            learning_rate,
            learning_rate_divisor,
            jacobi_precondition,
            momentum,
            epsilon_r,
            theta,
            intervals,
            interpolation_order.unwrap_or(InterpolationOrderArg(3)).0,
            min_grid_dim,
            max_grid_dim,
            seed,
            dtype.unwrap_or(ScalarDtype::F64),
        )
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (graph, *, k = StrictUsize(15), uniform_perplexity = StrictF64(15.0), target = None, backend = None, power = StrictF64(2.0), sigma_iters = StrictUsize(50), sigma_tolerance = StrictF64(1e-5), row_normalize = false, stage_iterations = None, exaggeration = StrictF64(4.0), lambda_c_stage1 = StrictF64(0.1), lambda_c_stage2 = StrictF64(0.01), lambda_c_stage3 = StrictF64(0.0), lambda_r_stage3 = StrictF64(0.0), learning_rate = None, learning_rate_divisor = StrictF64(3.0), momentum = StrictF64(0.8), epsilon_r = StrictF64(0.05), theta = StrictF64(0.5), intervals = StrictUsize(25), interpolation_order = None, min_grid_dim = StrictUsize(64), max_grid_dim = StrictUsize(512), jacobi_precondition = true, seed = StrictU64(42), dtype = None),
        text_signature = "(graph, *, k=15, uniform_perplexity=15.0, target=None, backend=None, power=2.0, sigma_iters=50, sigma_tolerance=1e-5, row_normalize=False, stage_iterations=None, exaggeration=4.0, lambda_c_stage1=0.1, lambda_c_stage2=0.01, lambda_c_stage3=0.0, lambda_r_stage3=0.0, learning_rate=None, learning_rate_divisor=3.0, momentum=0.8, epsilon_r=0.05, theta=0.5, intervals=25, interpolation_order=None, min_grid_dim=64, max_grid_dim=512, jacobi_precondition=True, seed=42, dtype=None)"
    )]
    fn from_graph_partial_bfs(
        py: Python<'_>,
        graph: &PyCsrGraph,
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
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let opts = tsnet_stage_opts!(
            stage_iterations,
            exaggeration,
            lambda_c_stage1,
            lambda_c_stage2,
            lambda_c_stage3,
            lambda_r_stage3,
            learning_rate,
            learning_rate_divisor,
            jacobi_precondition,
            momentum,
            epsilon_r,
            theta,
            intervals,
            interpolation_order,
            min_grid_dim,
            max_grid_dim,
            seed
        );
        build_from_graph_partial_bfs(
            py,
            graph,
            k,
            uniform_perplexity,
            target.unwrap_or(PyTargetKind::Layout2d),
            backend.unwrap_or(PyTsNetBackend::Auto),
            power,
            sigma_iters,
            sigma_tolerance,
            row_normalize,
            opts,
            dtype.unwrap_or(ScalarDtype::F64),
        )
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (graph, *, w2 = StrictF64(0.35), max_2hop_per_node = Some(StrictUsize(32)), degree_beta = StrictF64(0.0), mode = None, max_bridge_degree = None, target = None, backend = None, stage_iterations = None, exaggeration = StrictF64(4.0), lambda_c_stage1 = StrictF64(0.1), lambda_c_stage2 = StrictF64(0.01), lambda_c_stage3 = StrictF64(0.0), lambda_r_stage3 = StrictF64(0.0), learning_rate = None, learning_rate_divisor = StrictF64(3.0), momentum = StrictF64(0.8), epsilon_r = StrictF64(0.05), theta = StrictF64(0.5), intervals = StrictUsize(25), interpolation_order = None, min_grid_dim = StrictUsize(64), max_grid_dim = StrictUsize(512), jacobi_precondition = true, seed = StrictU64(42), dtype = None),
        text_signature = "(graph, *, w2=0.35, max_2hop_per_node=32, degree_beta=0.0, mode=None, max_bridge_degree=None, target=None, backend=None, stage_iterations=None, exaggeration=4.0, lambda_c_stage1=0.1, lambda_c_stage2=0.01, lambda_c_stage3=0.0, lambda_r_stage3=0.0, learning_rate=None, learning_rate_divisor=3.0, momentum=0.8, epsilon_r=0.05, theta=0.5, intervals=25, interpolation_order=None, min_grid_dim=64, max_grid_dim=512, jacobi_precondition=True, seed=42, dtype=None)"
    )]
    fn from_graph_row_normalized(
        py: Python<'_>,
        graph: &PyCsrGraph,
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
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let opts = tsnet_stage_opts!(
            stage_iterations,
            exaggeration,
            lambda_c_stage1,
            lambda_c_stage2,
            lambda_c_stage3,
            lambda_r_stage3,
            learning_rate,
            learning_rate_divisor,
            jacobi_precondition,
            momentum,
            epsilon_r,
            theta,
            intervals,
            interpolation_order,
            min_grid_dim,
            max_grid_dim,
            seed
        );
        build_from_graph_row_normalized(
            py,
            graph,
            w2,
            max_2hop_per_node,
            degree_beta,
            mode.unwrap_or(PyTwoHopSamplingMode::DegreeOrderedHubSuppressed),
            max_bridge_degree,
            target.unwrap_or(PyTargetKind::Layout2d),
            backend.unwrap_or(PyTsNetBackend::Auto),
            opts,
            dtype.unwrap_or(ScalarDtype::F64),
        )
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

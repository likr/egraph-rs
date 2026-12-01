//! Cluster-faithful layout refiner (`ClusterRefineSolver`, `refine_cluster_layout`) bindings.

use egraph::layout as egraph_layout;
use egraph_layout::{
    ClusterRefineConfig, ClusterRefineSolver, refine_cluster_layout as layout_refine_cluster_layout,
};
use pyo3::prelude::*;

use crate::csr_graph::PyGraph;
use crate::enums::{PyClusterRefineMethod, PyDtype, PySolverStatus};
use crate::ffi_convert::{
    ScalarDtype, StrictF64, StrictU64, StrictUsize, core_error_to_py, extract_u32_1d,
};
use crate::layout_buffers::{Layout2dInner, PyLayout2d};
use crate::solver_common::{
    DualIterativeSolver, SolverAction, SolverLayout, execute_solver_action,
    execute_validate_target, extract_solver_layout, format_optional_usize, impl_dual_solver,
    write_back_solver_layout,
};

impl_dual_solver!(ClusterRefineInner, ClusterRefineSolver);

/// Cooperative cluster-faithful layout refiner (`Cluster-kmeans` and `Cluster-HAC`, Cai et al., 2024).
///
/// Supports both `Dtype.Float64` and `Dtype.Float32` `Layout2d` while releasing the Python GIL.
#[pyclass(name = "ClusterRefineSolver", module = "egraph._core")]
pub struct PyClusterRefineSolver {
    inner: ClusterRefineInner,
}

#[pymethods]
impl PyClusterRefineSolver {
    /// Construct a `ClusterRefineSolver` from per-node `labels`.
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (
            labels,
            *,
            method = None,
            max_iterations = StrictUsize(ClusterRefineConfig::default().max_iterations),
            kmeans_n_init = StrictUsize(ClusterRefineConfig::default().kmeans_n_init),
            kmeans_max_iterations = StrictUsize(ClusterRefineConfig::default().kmeans_max_iters),
            shift_step = StrictF64(ClusterRefineConfig::default().shift_step),
            margin = StrictF64(ClusterRefineConfig::default().margin),
            geom_eps = StrictF64(ClusterRefineConfig::default().geom_eps),
            seed = StrictU64(ClusterRefineConfig::default().seed),
            dtype = None
        ),
        text_signature = "(labels, *, method=None, max_iterations=10, kmeans_n_init=5, kmeans_max_iterations=100, shift_step=1.0, margin=0.1, geom_eps=1e-12, seed=42, dtype=None)"
    )]
    fn new(
        py: Python<'_>,
        labels: &Bound<'_, PyAny>,
        method: Option<PyClusterRefineMethod>,
        max_iterations: StrictUsize,
        kmeans_n_init: StrictUsize,
        kmeans_max_iterations: StrictUsize,
        shift_step: StrictF64,
        margin: StrictF64,
        geom_eps: StrictF64,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let parsed_method = method.unwrap_or(PyClusterRefineMethod::Kmeans).to_core();
        let dtype = dtype.unwrap_or(ScalarDtype::F64);
        let labels_vec = extract_u32_1d(labels, "labels")?;
        let cfg = ClusterRefineConfig::new()
            .with_method(parsed_method)
            .with_max_iterations(max_iterations.0)
            .with_kmeans_n_init(kmeans_n_init.0)
            .with_kmeans_max_iters(kmeans_max_iterations.0)
            .with_shift_step(shift_step.0)
            .with_margin(margin.0)
            .with_geom_eps(geom_eps.0)
            .with_seed(seed.0);
        cfg.validate().map_err(core_error_to_py)?;
        let inner = py
            .detach(|| match dtype {
                ScalarDtype::F64 => {
                    ClusterRefineSolver::<f64>::new(&labels_vec, cfg).map(ClusterRefineInner::F64)
                }
                ScalarDtype::F32 => {
                    ClusterRefineSolver::<f32>::new(&labels_vec, cfg).map(ClusterRefineInner::F32)
                }
            })
            .map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    /// Construct a `ClusterRefineSolver` using `graph` edges for mean edge length scaling in HAC mode.
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (
            graph,
            labels,
            *,
            method = None,
            max_iterations = StrictUsize(ClusterRefineConfig::default().max_iterations),
            kmeans_n_init = StrictUsize(ClusterRefineConfig::default().kmeans_n_init),
            kmeans_max_iterations = StrictUsize(ClusterRefineConfig::default().kmeans_max_iters),
            shift_step = StrictF64(ClusterRefineConfig::default().shift_step),
            margin = StrictF64(ClusterRefineConfig::default().margin),
            geom_eps = StrictF64(ClusterRefineConfig::default().geom_eps),
            seed = StrictU64(ClusterRefineConfig::default().seed),
            dtype = None
        ),
        text_signature = "(graph, labels, *, method=None, max_iterations=10, kmeans_n_init=5, kmeans_max_iterations=100, shift_step=1.0, margin=0.1, geom_eps=1e-12, seed=42, dtype=None)"
    )]
    fn from_graph(
        py: Python<'_>,
        graph: &PyGraph,
        labels: &Bound<'_, PyAny>,
        method: Option<PyClusterRefineMethod>,
        max_iterations: StrictUsize,
        kmeans_n_init: StrictUsize,
        kmeans_max_iterations: StrictUsize,
        shift_step: StrictF64,
        margin: StrictF64,
        geom_eps: StrictF64,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let parsed_method = method.unwrap_or(PyClusterRefineMethod::Kmeans).to_core();
        let dtype = dtype.unwrap_or(ScalarDtype::F64);
        let labels_vec = extract_u32_1d(labels, "labels")?;
        let cfg = ClusterRefineConfig::new()
            .with_method(parsed_method)
            .with_max_iterations(max_iterations.0)
            .with_kmeans_n_init(kmeans_n_init.0)
            .with_kmeans_max_iters(kmeans_max_iterations.0)
            .with_shift_step(shift_step.0)
            .with_margin(margin.0)
            .with_geom_eps(geom_eps.0)
            .with_seed(seed.0);
        cfg.validate().map_err(core_error_to_py)?;
        let g = graph.inner();
        let inner = py
            .detach(|| match dtype {
                ScalarDtype::F64 => ClusterRefineSolver::<f64>::from_graph(&*g, &labels_vec, cfg)
                    .map(ClusterRefineInner::F64),
                ScalarDtype::F32 => ClusterRefineSolver::<f32>::from_graph(&*g, &labels_vec, cfg)
                    .map(ClusterRefineInner::F32),
            })
            .map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    /// Validate that `layout` matches this refiner's expected node count and finite-coordinate invariant.
    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn validate_target(&self, py: Python<'_>, layout: &Bound<'_, PyLayout2d>) -> PyResult<()> {
        execute_validate_target(&self.inner, py, layout)
    }

    /// Execute one cluster refinement round in place on `layout` while releasing the GIL.
    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn step(&mut self, py: Python<'_>, layout: &Bound<'_, PyLayout2d>) -> PyResult<PySolverStatus> {
        execute_solver_action(&mut self.inner, py, layout, SolverAction::Step)
    }

    /// Execute up to `steps` cluster refinement rounds in place on `layout` while releasing the GIL.
    #[pyo3(signature = (layout, steps), text_signature = "($self, layout, steps)")]
    fn run_steps(
        &mut self,
        py: Python<'_>,
        layout: &Bound<'_, PyLayout2d>,
        steps: StrictUsize,
    ) -> PyResult<PySolverStatus> {
        execute_solver_action(&mut self.inner, py, layout, SolverAction::RunSteps(steps.0))
    }

    /// Run cluster refinement until convergence or `max_iterations` in place on `layout`.
    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn run(&mut self, py: Python<'_>, layout: &Bound<'_, PyLayout2d>) -> PyResult<PySolverStatus> {
        execute_solver_action(&mut self.inner, py, layout, SolverAction::Run)
    }

    /// Number of misplaced vertices shifted in the most recent refinement round.
    #[getter]
    fn last_moved_count(&self) -> usize {
        match &self.inner {
            ClusterRefineInner::F64(s) => s.last_moved_count(),
            ClusterRefineInner::F32(s) => s.last_moved_count(),
        }
    }

    /// Number of distinct ground-truth clusters.
    #[getter]
    fn num_clusters(&self) -> usize {
        match &self.inner {
            ClusterRefineInner::F64(s) => s.num_clusters(),
            ClusterRefineInner::F32(s) => s.num_clusters(),
        }
    }

    /// Current solver status (`SolverStatus`).
    #[getter]
    fn status(&self) -> PySolverStatus {
        PySolverStatus::from_core(self.inner.solver_status())
    }

    /// Number of refinement rounds executed so far.
    #[getter]
    fn iteration(&self) -> usize {
        self.inner.solver_iteration()
    }

    /// Configured maximum number of refinement rounds.
    #[getter]
    fn total_iterations(&self) -> Option<usize> {
        self.inner.solver_total_iterations()
    }

    /// Whether the solver has reached `"converged"`, `"completed"`, or `"failed"`.
    #[getter]
    fn is_finished(&self) -> bool {
        self.inner.solver_status().is_finished()
    }

    /// Expected number of vertices in `Layout2d`.
    #[getter]
    fn num_nodes(&self) -> usize {
        match &self.inner {
            ClusterRefineInner::F64(s) => s.num_nodes(),
            ClusterRefineInner::F32(s) => s.num_nodes(),
        }
    }

    /// Solver scalar precision (`Dtype.Float64` or `Dtype.Float32`).
    #[getter]
    fn dtype(&self) -> PyDtype {
        self.inner.dtype().to_py()
    }

    /// Return a concise string representation of the `ClusterRefineSolver`.
    fn __repr__(&self) -> String {
        format!(
            "ClusterRefineSolver(num_nodes={}, num_clusters={}, last_moved_count={}, status={}, iteration={}/{}, dtype={})",
            self.num_nodes(),
            self.num_clusters(),
            self.last_moved_count(),
            self.status().repr_str(),
            self.iteration(),
            format_optional_usize(self.total_iterations()),
            self.dtype().repr_str()
        )
    }
}

/// Refine `layout` in place to improve geometric cluster faithfulness and return total vertex shifts.
///
/// Releases the Python GIL during computation.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(
    signature = (
        layout,
        labels,
        *,
        graph = None,
        method = None,
        max_iterations = StrictUsize(ClusterRefineConfig::default().max_iterations),
        kmeans_n_init = StrictUsize(ClusterRefineConfig::default().kmeans_n_init),
        kmeans_max_iterations = StrictUsize(ClusterRefineConfig::default().kmeans_max_iters),
        shift_step = StrictF64(ClusterRefineConfig::default().shift_step),
        margin = StrictF64(ClusterRefineConfig::default().margin),
        geom_eps = StrictF64(ClusterRefineConfig::default().geom_eps),
        seed = StrictU64(ClusterRefineConfig::default().seed)
    ),
    text_signature = "(layout, labels, *, graph=None, method=None, max_iterations=10, kmeans_n_init=5, kmeans_max_iterations=100, shift_step=1.0, margin=0.1, geom_eps=1e-12, seed=42)"
)]
fn refine_cluster_layout(
    py: Python<'_>,
    layout: &Bound<'_, PyLayout2d>,
    labels: &Bound<'_, PyAny>,
    graph: Option<&PyGraph>,
    method: Option<PyClusterRefineMethod>,
    max_iterations: StrictUsize,
    kmeans_n_init: StrictUsize,
    kmeans_max_iterations: StrictUsize,
    shift_step: StrictF64,
    margin: StrictF64,
    geom_eps: StrictF64,
    seed: StrictU64,
) -> PyResult<usize> {
    let parsed_method = method.unwrap_or(PyClusterRefineMethod::Kmeans).to_core();
    let labels_vec = extract_u32_1d(labels, "labels")?;
    let cfg = ClusterRefineConfig::new()
        .with_method(parsed_method)
        .with_max_iterations(max_iterations.0)
        .with_kmeans_n_init(kmeans_n_init.0)
        .with_kmeans_max_iters(kmeans_max_iterations.0)
        .with_shift_step(shift_step.0)
        .with_margin(margin.0)
        .with_geom_eps(geom_eps.0)
        .with_seed(seed.0);
    cfg.validate().map_err(core_error_to_py)?;
    let target_dtype = match layout.try_borrow()?.inner() {
        Layout2dInner::F64(_) => ScalarDtype::F64,
        Layout2dInner::F32(_) => ScalarDtype::F32,
    };
    let mut soa = extract_solver_layout(layout, target_dtype)?;
    let g_cow = graph.map(PyGraph::inner);
    let g_ref = g_cow.as_deref();
    let total_moved = match &mut soa {
        SolverLayout::F64(l64) => py
            .detach(|| layout_refine_cluster_layout(l64, &labels_vec, g_ref, &cfg))
            .map_err(core_error_to_py)?,
        SolverLayout::F32(l32) => py
            .detach(|| layout_refine_cluster_layout(l32, &labels_vec, g_ref, &cfg))
            .map_err(core_error_to_py)?,
    };
    write_back_solver_layout(layout, &soa)?;
    Ok(total_moved)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyClusterRefineSolver>()?;
    m.add_function(wrap_pyfunction!(refine_cluster_layout, m)?)?;
    Ok(())
}

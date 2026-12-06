//! Spatial intruder post-processing refiner (`SpatialIntruderRefiner`) bindings.

use egraph::layout as egraph_layout;
use egraph_layout::{
    SpatialIntruderRefiner, SpatialRefinerConfig, TwoHopRefinerStrategy,
    default_non_hub_degree_threshold as layout_default_non_hub_degree_threshold,
    estimate_two_hop_work as layout_estimate_two_hop_work,
};
use pyo3::prelude::*;

use super::spatial_refiner_stats::{PySpatialRefinerRoundStats, PySpatialRefinerStats};
use crate::csr_graph::PyGraph;
use crate::enums::{PyDtype, PySolverStatus};
use crate::ffi_convert::{ScalarDtype, StrictF64, StrictU64, StrictUsize, core_error_to_py};
use crate::layout_buffers::PyLayout2d;
use crate::pluggable_policies::PyTwoHopRefinerStrategy;
use crate::solver_common::{
    DualIterativeSolver, SolverAction, execute_solver_action, execute_validate_target,
    format_optional_usize, impl_dual_solver,
};

impl_dual_solver!(RefinerInner, SpatialIntruderRefiner);

/// Cooperative :math:`O(N \log N)` ``StaticKdTree`` active-set spatial intruder refiner.
///
/// Detects strictly `> 2`-hop spatial false positives inside each vertex's local spatial neighborhood
/// and resolves them while protecting 1-hop anchors. Releases the Python GIL during stepping.
#[pyclass(name = "SpatialIntruderRefiner", module = "egraph._core")]
pub struct PySpatialIntruderRefiner {
    inner: RefinerInner,
}

#[pymethods]
impl PySpatialIntruderRefiner {
    /// Create a `SpatialIntruderRefiner` precomputing 1+2-hop topology from `graph`.
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (
            graph,
            *,
            iterations = StrictUsize(SpatialRefinerConfig::default().iterations),
            k_cap = StrictUsize(SpatialRefinerConfig::default().k_cap),
            margin_scale = StrictF64(SpatialRefinerConfig::default().margin_scale),
            w_anchor = StrictF64(SpatialRefinerConfig::default().w_anchor),
            w_fn = StrictF64(SpatialRefinerConfig::default().w_fn),
            w_fp = StrictF64(SpatialRefinerConfig::default().w_fp),
            fn_shrink = StrictF64(SpatialRefinerConfig::default().fn_shrink),
            round_decay = StrictF64(SpatialRefinerConfig::default().round_decay),
            sgd_iterations = StrictUsize(SpatialRefinerConfig::default().sgd_iterations),
            eps = StrictF64(SpatialRefinerConfig::default().eps),
            hinge_fp = SpatialRefinerConfig::default().hinge_fp,
            seed = StrictU64(SpatialRefinerConfig::default().seed),
            w_anchor2 = StrictF64(SpatialRefinerConfig::default().w_anchor2),
            k_cap_decay = StrictF64(SpatialRefinerConfig::default().k_cap_decay),
            k_cap_min = StrictUsize(SpatialRefinerConfig::default().k_cap_min),
            min_sep_ratio = StrictF64(SpatialRefinerConfig::default().min_sep_ratio),
            w_sep = StrictF64(SpatialRefinerConfig::default().w_sep),
            max_weight_ratio = StrictF64(SpatialRefinerConfig::default().max_weight_ratio),
            two_hop_strategy = None,
            dtype = None
        ),
        text_signature = "(graph, *, iterations=4, k_cap=32, margin_scale=1.2, w_anchor=1.0, w_fn=0.0, w_fp=0.2, fn_shrink=0.88, round_decay=0.75, sgd_iterations=20, eps=0.05, hinge_fp=True, seed=42, w_anchor2=0.0, k_cap_decay=1.0, k_cap_min=1, min_sep_ratio=0.0, w_sep=0.0, max_weight_ratio=8100.0, two_hop_strategy=None, dtype=None)"
    )]
    fn new(
        py: Python<'_>,
        graph: &PyGraph,
        iterations: StrictUsize,
        k_cap: StrictUsize,
        margin_scale: StrictF64,
        w_anchor: StrictF64,
        w_fn: StrictF64,
        w_fp: StrictF64,
        fn_shrink: StrictF64,
        round_decay: StrictF64,
        sgd_iterations: StrictUsize,
        eps: StrictF64,
        hinge_fp: bool,
        seed: StrictU64,
        w_anchor2: StrictF64,
        k_cap_decay: StrictF64,
        k_cap_min: StrictUsize,
        min_sep_ratio: StrictF64,
        w_sep: StrictF64,
        max_weight_ratio: StrictF64,
        two_hop_strategy: Option<PyTwoHopRefinerStrategy>,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let dtype = dtype.unwrap_or(ScalarDtype::F64);
        let cfg = SpatialRefinerConfig::new()
            .with_iterations(iterations.0)
            .with_k_cap(k_cap.0)
            .with_margin_scale(margin_scale.0)
            .with_w_anchor(w_anchor.0)
            .with_w_anchor2(w_anchor2.0)
            .with_w_fn(w_fn.0)
            .with_w_fp(w_fp.0)
            .with_fn_shrink(fn_shrink.0)
            .with_round_decay(round_decay.0)
            .with_k_cap_decay(k_cap_decay.0)
            .with_k_cap_min(k_cap_min.0)
            .with_sgd_iterations(sgd_iterations.0)
            .with_eps(eps.0)
            .with_hinge_fp(hinge_fp)
            .with_min_sep_ratio(min_sep_ratio.0)
            .with_w_sep(w_sep.0)
            .with_max_weight_ratio(max_weight_ratio.0)
            .with_two_hop_strategy(
                two_hop_strategy.map_or_else(TwoHopRefinerStrategy::default, |s| s.inner),
            )
            .with_seed(seed.0);
        cfg.validate().map_err(core_error_to_py)?;
        let g = graph.inner();
        let inner = py
            .detach(|| match dtype {
                ScalarDtype::F64 => {
                    SpatialIntruderRefiner::<f64>::new(&*g, cfg).map(RefinerInner::F64)
                }
                ScalarDtype::F32 => {
                    SpatialIntruderRefiner::<f32>::new(&*g, cfg).map(RefinerInner::F32)
                }
            })
            .map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    /// Validate that `layout` matches this refiner's expected node count and finite-coordinate invariant.
    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn validate_target(&self, py: Python<'_>, layout: &Bound<'_, PyLayout2d>) -> PyResult<()> {
        execute_validate_target(&self.inner, py, layout)
    }

    /// Execute one spatial intruder refinement round in place on `layout` while releasing the GIL.
    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn step(&mut self, py: Python<'_>, layout: &Bound<'_, PyLayout2d>) -> PyResult<PySolverStatus> {
        execute_solver_action(&mut self.inner, py, layout, SolverAction::Step)
    }

    /// Execute up to `steps` refinement rounds in place on `layout` while releasing the GIL.
    #[pyo3(signature = (layout, steps), text_signature = "($self, layout, steps)")]
    fn run_steps(
        &mut self,
        py: Python<'_>,
        layout: &Bound<'_, PyLayout2d>,
        steps: StrictUsize,
    ) -> PyResult<PySolverStatus> {
        execute_solver_action(&mut self.inner, py, layout, SolverAction::RunSteps(steps.0))
    }

    /// Run spatial refinement to completion (or early convergence) in place on `layout` while releasing the GIL.
    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn run(&mut self, py: Python<'_>, layout: &Bound<'_, PyLayout2d>) -> PyResult<PySolverStatus> {
        execute_solver_action(&mut self.inner, py, layout, SolverAction::Run)
    }

    /// Return cumulative and per-round refinement diagnostics as a frozen `SpatialRefinerStats`.
    #[pyo3(signature = (), text_signature = "($self)")]
    fn stats(&self) -> PySpatialRefinerStats {
        let stats = match &self.inner {
            RefinerInner::F64(r) => r.stats(),
            RefinerInner::F32(r) => r.stats(),
        };
        PySpatialRefinerStats::from_inner(stats)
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

    /// Whether the refiner has reached `"converged"`, `"completed"`, or `"failed"`.
    #[getter]
    fn is_finished(&self) -> bool {
        self.inner.solver_status().is_finished()
    }

    /// Expected number of vertices in `Layout2d`.
    #[getter]
    fn num_nodes(&self) -> usize {
        match &self.inner {
            RefinerInner::F64(r) => r.num_nodes(),
            RefinerInner::F32(r) => r.num_nodes(),
        }
    }

    /// Current dynamic active-set neighborhood cap `k_cap`.
    #[getter]
    fn current_k_cap(&self) -> usize {
        match &self.inner {
            RefinerInner::F64(r) => r.current_k_cap(),
            RefinerInner::F32(r) => r.current_k_cap(),
        }
    }

    /// Update the active-set neighborhood cap `k_cap` for subsequent refinement rounds.
    #[pyo3(signature = (k_cap), text_signature = "($self, k_cap)")]
    fn set_k_cap(&mut self, py: Python<'_>, k_cap: StrictUsize) -> PyResult<()> {
        let cap = k_cap.0;
        py.detach(|| match &mut self.inner {
            RefinerInner::F64(r) => r.set_k_cap(cap),
            RefinerInner::F32(r) => r.set_k_cap(cap),
        })
        .map_err(core_error_to_py)
    }

    /// Refiner scalar precision (`Dtype.Float64` or `Dtype.Float32`).
    #[getter]
    fn dtype(&self) -> PyDtype {
        PyDtype::from_scalar(self.inner.dtype())
    }

    /// Return a concise string representation of the `SpatialIntruderRefiner`.
    fn __repr__(&self) -> String {
        format!(
            "SpatialIntruderRefiner(num_nodes={}, status={}, round={}/{}, dtype={})",
            self.num_nodes(),
            self.status().repr_str(),
            self.iteration(),
            format_optional_usize(self.total_iterations()),
            self.dtype().repr_str()
        )
    }
}

/// Pure application-side helper returning the default non-hub bridge degree threshold for `num_nodes`.
#[pyfunction]
#[pyo3(signature = (num_nodes), text_signature = "(num_nodes)")]
fn default_non_hub_degree_threshold(num_nodes: StrictUsize) -> usize {
    layout_default_non_hub_degree_threshold(num_nodes.0)
}

/// Pure application-side helper estimating 2-hop wedge expansion work for `graph`.
#[pyfunction]
#[pyo3(signature = (graph), text_signature = "(graph)")]
fn estimate_two_hop_work(py: Python<'_>, graph: &PyGraph) -> u128 {
    let g = graph.inner();
    py.detach(|| layout_estimate_two_hop_work(&*g))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySpatialRefinerRoundStats>()?;
    m.add_class::<PySpatialRefinerStats>()?;
    m.add_class::<PySpatialIntruderRefiner>()?;
    m.add_function(wrap_pyfunction!(default_non_hub_degree_threshold, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_two_hop_work, m)?)?;
    Ok(())
}

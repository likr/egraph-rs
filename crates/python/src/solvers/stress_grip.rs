//! Cooperative Gajer & Kobourov (2002) GRIP multilevel graph drawing solver (`GripSolver`).

use egraph::layout::{GripConfig, GripSolver};
use pyo3::prelude::*;

use crate::csr_graph::PyGraph;
use crate::enums::{PyDtype, PySolverStatus};
use crate::errors::core_error_to_py;
use crate::ffi_convert::{ScalarDtype, StrictF64, StrictU64, StrictUsize};
use crate::impl_dual_solver;
use crate::layout_buffers::PyLayout2d;
use crate::solver_common::{
    DualIterativeSolver, SolverAction as DualSolverAction, execute_solver_action,
    execute_validate_target, format_optional_usize,
};

impl_dual_solver!(GripInner, GripSolver);

/// Cooperative Gajer & Kobourov (2002) GRIP multilevel graph drawing solver (`Layout2d`).
#[pyclass(name = "GripSolver", module = "egraph._core")]
pub struct PyGripSolver {
    inner: GripInner,
}

#[pymethods]
impl PyGripSolver {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (
            graph,
            *,
            rounds_min = StrictUsize(GripConfig::default().rounds_min),
            rounds_max = StrictUsize(GripConfig::default().rounds_max),
            local_neighborhood_size = StrictUsize(GripConfig::default().local_neighborhood_size),
            repulsion_scale = StrictF64(GripConfig::default().repulsion_scale),
            edge_length = StrictF64(GripConfig::default().edge_length),
            temp_r = StrictF64(GripConfig::default().temp_r),
            temp_s = StrictF64(GripConfig::default().temp_s),
            min_separation_sq_factor = StrictF64(GripConfig::default().min_separation_sq_factor),
            coincident_sq_factor = StrictF64(GripConfig::default().coincident_sq_factor),
            treemap_padding = StrictF64(GripConfig::default().treemap_padding),
            seed = StrictU64(GripConfig::default().seed),
            dtype = None
        ),
        text_signature = "(graph, *, rounds_min=5, rounds_max=30, local_neighborhood_size=20, repulsion_scale=0.05, edge_length=1.0, temp_r=0.15, temp_s=3.0, min_separation_sq_factor=1e-12, coincident_sq_factor=1e-18, treemap_padding=0.08, seed=42, dtype=None)"
    )]
    fn new(
        py: Python<'_>,
        graph: &PyGraph,
        rounds_min: StrictUsize,
        rounds_max: StrictUsize,
        local_neighborhood_size: StrictUsize,
        repulsion_scale: StrictF64,
        edge_length: StrictF64,
        temp_r: StrictF64,
        temp_s: StrictF64,
        min_separation_sq_factor: StrictF64,
        coincident_sq_factor: StrictF64,
        treemap_padding: StrictF64,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let dtype = dtype.unwrap_or(ScalarDtype::F64);
        let cfg = GripConfig::new()
            .with_rounds_min(rounds_min.0)
            .with_rounds_max(rounds_max.0)
            .with_local_neighborhood_size(local_neighborhood_size.0)
            .with_repulsion_scale(repulsion_scale.0)
            .with_edge_length(edge_length.0)
            .with_temp_r(temp_r.0)
            .with_temp_s(temp_s.0)
            .with_min_separation_sq_factor(min_separation_sq_factor.0)
            .with_coincident_sq_factor(coincident_sq_factor.0)
            .with_treemap_padding(treemap_padding.0)
            .with_seed(seed.0);
        cfg.validate().map_err(core_error_to_py)?;
        let g = graph.inner();
        let inner = py
            .detach(|| match dtype {
                ScalarDtype::F64 => GripSolver::<f64>::new(&*g, cfg).map(GripInner::F64),
                ScalarDtype::F32 => GripSolver::<f32>::new(&*g, cfg).map(GripInner::F32),
            })
            .map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn validate_target(&self, py: Python<'_>, layout: &Bound<'_, PyLayout2d>) -> PyResult<()> {
        execute_validate_target(&self.inner, py, layout)
    }

    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn step(&mut self, py: Python<'_>, layout: &Bound<'_, PyLayout2d>) -> PyResult<PySolverStatus> {
        execute_solver_action(&mut self.inner, py, layout, DualSolverAction::Step)
    }

    #[pyo3(signature = (layout, steps), text_signature = "($self, layout, steps)")]
    fn run_steps(
        &mut self,
        py: Python<'_>,
        layout: &Bound<'_, PyLayout2d>,
        steps: StrictUsize,
    ) -> PyResult<PySolverStatus> {
        execute_solver_action(
            &mut self.inner,
            py,
            layout,
            DualSolverAction::RunSteps(steps.0),
        )
    }

    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn run(&mut self, py: Python<'_>, layout: &Bound<'_, PyLayout2d>) -> PyResult<PySolverStatus> {
        execute_solver_action(&mut self.inner, py, layout, DualSolverAction::Run)
    }

    #[getter]
    fn num_levels(&self) -> usize {
        match &self.inner {
            GripInner::F64(s) => s.num_levels(),
            GripInner::F32(s) => s.num_levels(),
        }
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
            GripInner::F64(s) => s.num_nodes(),
            GripInner::F32(s) => s.num_nodes(),
        }
    }

    #[getter]
    fn dtype(&self) -> PyDtype {
        self.inner.dtype().to_py()
    }

    fn __repr__(&self) -> String {
        format!(
            "GripSolver(num_nodes={}, num_levels={}, status={}, iteration={}/{}, dtype={})",
            self.num_nodes(),
            self.num_levels(),
            self.status().repr_str(),
            self.iteration(),
            format_optional_usize(self.total_iterations()),
            self.dtype().repr_str()
        )
    }
}

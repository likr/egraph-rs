//! Fast Compound Spring Embedder (`fCoSE`) draft generator and solver bindings (Balcı & Doğrusöz, 2022).

use egraph::core::LayoutGenerator;
use egraph::layout::{FcoseConstraints, FcoseDraftGenerator, FcoseSolver};
use pyo3::prelude::*;

use crate::csr_graph::PyGraph;
use crate::enums::{PyDtype, PySolverStatus};
use crate::errors::core_error_to_py;
use crate::ffi_convert::{ScalarDtype, StrictUsize};
use crate::impl_dual_solver;
use crate::layout_buffers::PyLayout2d;
use crate::solver_common::{
    DualIterativeSolver, SolverAction, execute_solver_action, execute_validate_target,
    format_optional_usize,
};

use super::compound::{
    PyCompoundRect, bounds_f64_to_f32_checked, extract_compound_hierarchy, extract_node_bounds_f64,
    rects_to_py,
};
use super::fcose_constraints::PyFcoseConstraints;
use super::fcose_types::PyFcoseConfig;

enum FcoseDraftInner {
    F64(FcoseDraftGenerator<f64>),
    F32(FcoseDraftGenerator<f32>),
}

impl_dual_solver!(FcoseInner, FcoseSolver);

/// One-shot `fCoSE` Phase I (compound-aware `PivotMds` spectral draft) + Phase II
/// (Orthogonal Procrustes + constraint enforcement) draft layout generator.
#[pyclass(name = "FcoseDraftGenerator", module = "egraph._core")]
pub struct PyFcoseDraftGenerator {
    inner: FcoseDraftInner,
}

#[pymethods]
impl PyFcoseDraftGenerator {
    /// Construct an `FcoseDraftGenerator` for `graph` with optional hierarchy, sizes, constraints, and `config`.
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (
            graph,
            *,
            parents = None,
            compound_flags = None,
            widths = None,
            heights = None,
            constraints = None,
            config = None,
            dtype = None
        ),
        text_signature = "(graph, *, parents=None, compound_flags=None, widths=None, heights=None, constraints=None, config=None, dtype=None)"
    )]
    fn new(
        py: Python<'_>,
        graph: &PyGraph,
        parents: Option<&Bound<'_, PyAny>>,
        compound_flags: Option<&Bound<'_, PyAny>>,
        widths: Option<&Bound<'_, PyAny>>,
        heights: Option<&Bound<'_, PyAny>>,
        constraints: Option<PyFcoseConstraints>,
        config: Option<PyFcoseConfig>,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let cfg = config.unwrap_or_default();
        let dtype = dtype.unwrap_or(ScalarDtype::F64);
        let hierarchy = extract_compound_hierarchy(graph, parents, compound_flags)?;
        let g = graph.inner();
        let bounds64 = extract_node_bounds_f64(
            g.num_nodes(),
            widths,
            heights,
            cfg.default_node_width,
            cfg.default_node_height,
            cfg.padding,
        )?;
        let constraints_py = constraints.unwrap_or_default();
        let inner = match dtype {
            ScalarDtype::F64 => {
                let c64: FcoseConstraints<f64> = constraints_py.inner().clone();
                py.detach(|| {
                    FcoseDraftGenerator::<f64>::new(&*g, hierarchy, bounds64, c64, cfg.core)
                })
                .map(FcoseDraftInner::F64)
                .map_err(core_error_to_py)?
            }
            ScalarDtype::F32 => {
                let bounds32 = bounds_f64_to_f32_checked(&bounds64)?;
                let c32 = constraints_py.to_core_f32()?;
                let cfg32 = cfg.to_core_f32()?;
                py.detach(|| FcoseDraftGenerator::<f32>::new(&*g, hierarchy, bounds32, c32, cfg32))
                    .map(FcoseDraftInner::F32)
                    .map_err(core_error_to_py)?
            }
        };
        Ok(Self { inner })
    }

    /// Run Phase I + Phase II once and return a freshly allocated `Layout2d`.
    #[pyo3(signature = (), text_signature = "($self)")]
    fn generate(&mut self, py: Python<'_>) -> PyResult<PyLayout2d> {
        match &mut self.inner {
            FcoseDraftInner::F64(generator) => {
                let layout = py
                    .detach(|| generator.generate())
                    .map_err(core_error_to_py)?;
                Ok(PyLayout2d::from_f64_layout(&layout))
            }
            FcoseDraftInner::F32(generator) => {
                let layout = py
                    .detach(|| generator.generate())
                    .map_err(core_error_to_py)?;
                Ok(PyLayout2d::from_f32_layout(&layout))
            }
        }
    }

    /// Return the most recently computed per-node bounding rectangles (`CompoundRect`).
    #[pyo3(signature = (), text_signature = "($self)")]
    fn compound_bounds(&self) -> Vec<PyCompoundRect> {
        match &self.inner {
            FcoseDraftInner::F64(g) => rects_to_py(g.compound_bounds()),
            FcoseDraftInner::F32(g) => rects_to_py(g.compound_bounds()),
        }
    }

    /// Expected number of vertices in generated `Layout2d`.
    #[getter]
    fn num_nodes(&self) -> usize {
        match &self.inner {
            FcoseDraftInner::F64(g) => g.num_nodes(),
            FcoseDraftInner::F32(g) => g.num_nodes(),
        }
    }

    /// Output layout scalar precision (`Dtype.Float64` or `Dtype.Float32`).
    #[getter]
    fn dtype(&self) -> PyDtype {
        match &self.inner {
            FcoseDraftInner::F64(_) => PyDtype::Float64,
            FcoseDraftInner::F32(_) => PyDtype::Float32,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "FcoseDraftGenerator(num_nodes={}, dtype={})",
            self.num_nodes(),
            self.dtype().repr_str()
        )
    }
}

/// Cooperative Fast Compound Spring Embedder (`fCoSE`) solver (Balcı & Doğrusöz, 2022).
#[pyclass(name = "FcoseSolver", module = "egraph._core")]
pub struct PyFcoseSolver {
    inner: FcoseInner,
}

#[pymethods]
impl PyFcoseSolver {
    /// Construct an `FcoseSolver` for `graph` with optional hierarchy, sizes, constraints, and `config`.
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (
            graph,
            *,
            parents = None,
            compound_flags = None,
            widths = None,
            heights = None,
            constraints = None,
            config = None,
            dtype = None
        ),
        text_signature = "(graph, *, parents=None, compound_flags=None, widths=None, heights=None, constraints=None, config=None, dtype=None)"
    )]
    fn new(
        py: Python<'_>,
        graph: &PyGraph,
        parents: Option<&Bound<'_, PyAny>>,
        compound_flags: Option<&Bound<'_, PyAny>>,
        widths: Option<&Bound<'_, PyAny>>,
        heights: Option<&Bound<'_, PyAny>>,
        constraints: Option<PyFcoseConstraints>,
        config: Option<PyFcoseConfig>,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let cfg = config.unwrap_or_default();
        let dtype = dtype.unwrap_or(ScalarDtype::F64);
        let hierarchy = extract_compound_hierarchy(graph, parents, compound_flags)?;
        let g = graph.inner();
        let bounds64 = extract_node_bounds_f64(
            g.num_nodes(),
            widths,
            heights,
            cfg.default_node_width,
            cfg.default_node_height,
            cfg.padding,
        )?;
        let constraints_py = constraints.unwrap_or_default();
        let inner = match dtype {
            ScalarDtype::F64 => {
                let c64 = constraints_py.inner().clone();
                py.detach(|| FcoseSolver::<f64>::new(&*g, hierarchy, bounds64, c64, cfg.core))
                    .map(FcoseInner::F64)
                    .map_err(core_error_to_py)?
            }
            ScalarDtype::F32 => {
                let bounds32 = bounds_f64_to_f32_checked(&bounds64)?;
                let c32 = constraints_py.to_core_f32()?;
                let cfg32 = cfg.to_core_f32()?;
                py.detach(|| FcoseSolver::<f32>::new(&*g, hierarchy, bounds32, c32, cfg32))
                    .map(FcoseInner::F32)
                    .map_err(core_error_to_py)?
            }
        };
        Ok(Self { inner })
    }

    /// Validate that `layout` matches this solver's expected node count and finite-coordinate invariant.
    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn validate_target(&self, py: Python<'_>, layout: &Bound<'_, PyLayout2d>) -> PyResult<()> {
        execute_validate_target(&self.inner, py, layout)
    }

    /// Execute one fCoSE Phase III iteration in place on `layout` while releasing the GIL.
    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn step(&mut self, py: Python<'_>, layout: &Bound<'_, PyLayout2d>) -> PyResult<PySolverStatus> {
        execute_solver_action(&mut self.inner, py, layout, SolverAction::Step)
    }

    /// Execute up to `steps` fCoSE Phase III iterations in place on `layout` while releasing the GIL.
    #[pyo3(signature = (layout, steps), text_signature = "($self, layout, steps)")]
    fn run_steps(
        &mut self,
        py: Python<'_>,
        layout: &Bound<'_, PyLayout2d>,
        steps: StrictUsize,
    ) -> PyResult<PySolverStatus> {
        execute_solver_action(&mut self.inner, py, layout, SolverAction::RunSteps(steps.0))
    }

    /// Run fCoSE optimization to completion in place on `layout` while releasing the GIL.
    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn run(&mut self, py: Python<'_>, layout: &Bound<'_, PyLayout2d>) -> PyResult<PySolverStatus> {
        execute_solver_action(&mut self.inner, py, layout, SolverAction::Run)
    }

    /// Return the current per-node bounding rectangles (`CompoundRect`) in node index order.
    #[pyo3(signature = (), text_signature = "($self)")]
    fn compound_bounds(&self) -> Vec<PyCompoundRect> {
        match &self.inner {
            FcoseInner::F64(s) => rects_to_py(s.compound_bounds()),
            FcoseInner::F32(s) => rects_to_py(s.compound_bounds()),
        }
    }

    /// Current solver status (`SolverStatus`).
    #[getter]
    fn status(&self) -> PySolverStatus {
        PySolverStatus::from_core(self.inner.solver_status())
    }

    /// Number of Phase III iterations executed so far.
    #[getter]
    fn iteration(&self) -> usize {
        self.inner.solver_iteration()
    }

    /// Configured maximum number of Phase III iterations.
    #[getter]
    fn total_iterations(&self) -> Option<usize> {
        self.inner.solver_total_iterations()
    }

    /// Whether the solver has reached `Converged`, `Completed`, or `Failed`.
    #[getter]
    fn is_finished(&self) -> bool {
        self.inner.solver_status().is_finished()
    }

    /// Expected number of vertices in `Layout2d`.
    #[getter]
    fn num_nodes(&self) -> usize {
        match &self.inner {
            FcoseInner::F64(s) => s.num_nodes(),
            FcoseInner::F32(s) => s.num_nodes(),
        }
    }

    /// Solver scalar precision (`Dtype.Float64` or `Dtype.Float32`).
    #[getter]
    fn dtype(&self) -> PyDtype {
        self.inner.dtype().to_py()
    }

    fn __repr__(&self) -> String {
        format!(
            "FcoseSolver(num_nodes={}, status={}, iteration={}/{}, dtype={})",
            self.num_nodes(),
            self.status().repr_str(),
            self.iteration(),
            format_optional_usize(self.total_iterations()),
            self.dtype().repr_str()
        )
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyFcoseConstraints>()?;
    m.add_class::<PyFcoseConfig>()?;
    m.add_class::<PyFcoseDraftGenerator>()?;
    m.add_class::<PyFcoseSolver>()?;
    Ok(())
}

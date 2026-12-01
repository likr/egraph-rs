//! Compound Spring Embedder (`CoSE`) configuration and solver bindings (Doğrusöz et al., 2009).

use egraph::layout::{CompoundNodeBounds, CoseConfig, CoseSolver};
use pyo3::prelude::*;

use crate::csr_graph::PyGraph;
use crate::enums::{PyCoseRepulsionBackend, PyDtype, PySolverStatus};
use crate::errors::core_error_to_py;
use crate::ffi_convert::{ScalarDtype, StrictF64, StrictU64, StrictUsize};
use crate::impl_dual_solver;
use crate::layout_buffers::PyLayout2d;
use crate::solver_common::{
    DualIterativeSolver, SolverAction, execute_solver_action, execute_validate_target,
    format_optional_usize,
};

use super::compound::{
    PyCompoundRect, bounds_f64_to_f32_checked, extract_compound_hierarchy, extract_node_bounds_f64,
    f64_to_f32_checked, rects_to_py, validate_non_negative_f64,
};

impl_dual_solver!(CoseInner, CoseSolver);

/// Configuration parameters for `CoseSolver` (Doğrusöz et al., 2009).
#[pyclass(name = "CoseConfig", module = "egraph._core", from_py_object)]
#[derive(Clone, Debug)]
pub struct PyCoseConfig {
    core: CoseConfig<f64>,
    padding: f64,
    default_node_width: f64,
    default_node_height: f64,
}

impl Default for PyCoseConfig {
    fn default() -> Self {
        Self {
            core: CoseConfig::default(),
            padding: CompoundNodeBounds::<f64>::default_padding(),
            default_node_width: CompoundNodeBounds::<f64>::default_node_width(),
            default_node_height: CompoundNodeBounds::<f64>::default_node_height(),
        }
    }
}

impl PyCoseConfig {
    fn to_core_f32(&self) -> PyResult<CoseConfig<f32>> {
        let cfg = CoseConfig::<f32>::new()
            .with_seed(self.core.seed)
            .with_max_iterations(self.core.max_iterations)
            .with_ideal_edge_length(f64_to_f32_checked(
                self.core.ideal_edge_length,
                "ideal_edge_length",
            )?)
            .with_nesting_factor(f64_to_f32_checked(
                self.core.nesting_factor,
                "nesting_factor",
            )?)
            .with_edge_elasticity(f64_to_f32_checked(
                self.core.edge_elasticity,
                "edge_elasticity",
            )?)
            .with_repulsion_strength(f64_to_f32_checked(
                self.core.repulsion_strength,
                "repulsion_strength",
            )?)
            .with_repulsion_range(f64_to_f32_checked(
                self.core.repulsion_range,
                "repulsion_range",
            )?)
            .with_gravity_strength(f64_to_f32_checked(
                self.core.gravity_strength,
                "gravity_strength",
            )?)
            .with_compound_gravity_strength(f64_to_f32_checked(
                self.core.compound_gravity_strength,
                "compound_gravity_strength",
            )?)
            .with_initial_temperature(f64_to_f32_checked(
                self.core.initial_temperature,
                "initial_temperature",
            )?)
            .with_cooling_factor(f64_to_f32_checked(
                self.core.cooling_factor,
                "cooling_factor",
            )?)
            .with_convergence_threshold(f64_to_f32_checked(
                self.core.convergence_threshold,
                "convergence_threshold",
            )?)
            .with_max_displacement(f64_to_f32_checked(
                self.core.max_displacement,
                "max_displacement",
            )?)
            .with_incremental(self.core.incremental)
            .with_repulsion_backend(self.core.repulsion_backend);
        cfg.validate().map_err(core_error_to_py)?;
        Ok(cfg)
    }
}

#[pymethods]
impl PyCoseConfig {
    /// Construct and validate a `CoseConfig` object.
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (
            *,
            seed = StrictU64(CoseConfig::<f64>::default().seed),
            max_iterations = StrictUsize(CoseConfig::<f64>::default().max_iterations),
            ideal_edge_length = StrictF64(CoseConfig::<f64>::default().ideal_edge_length),
            nesting_factor = StrictF64(CoseConfig::<f64>::default().nesting_factor),
            edge_elasticity = StrictF64(CoseConfig::<f64>::default().edge_elasticity),
            repulsion_strength = StrictF64(CoseConfig::<f64>::default().repulsion_strength),
            repulsion_range = StrictF64(CoseConfig::<f64>::default().repulsion_range),
            gravity_strength = StrictF64(CoseConfig::<f64>::default().gravity_strength),
            compound_gravity_strength = StrictF64(CoseConfig::<f64>::default().compound_gravity_strength),
            initial_temperature = StrictF64(CoseConfig::<f64>::default().initial_temperature),
            cooling_factor = StrictF64(CoseConfig::<f64>::default().cooling_factor),
            convergence_threshold = StrictF64(CoseConfig::<f64>::default().convergence_threshold),
            max_displacement = StrictF64(CoseConfig::<f64>::default().max_displacement),
            incremental = CoseConfig::<f64>::default().incremental,
            padding = StrictF64(CompoundNodeBounds::<f64>::default_padding()),
            default_node_width = StrictF64(CompoundNodeBounds::<f64>::default_node_width()),
            default_node_height = StrictF64(CompoundNodeBounds::<f64>::default_node_height()),
            repulsion_backend = None
        ),
        text_signature = "(*, seed=42, max_iterations=2500, ideal_edge_length=50.0, nesting_factor=10.0, edge_elasticity=100.0, repulsion_strength=4500.0, repulsion_range=350.0, gravity_strength=0.4, compound_gravity_strength=1.5, initial_temperature=100.0, cooling_factor=0.985, convergence_threshold=0.05, max_displacement=100.0, incremental=False, padding=10.0, default_node_width=30.0, default_node_height=30.0, repulsion_backend=None)"
    )]
    fn new(
        seed: StrictU64,
        max_iterations: StrictUsize,
        ideal_edge_length: StrictF64,
        nesting_factor: StrictF64,
        edge_elasticity: StrictF64,
        repulsion_strength: StrictF64,
        repulsion_range: StrictF64,
        gravity_strength: StrictF64,
        compound_gravity_strength: StrictF64,
        initial_temperature: StrictF64,
        cooling_factor: StrictF64,
        convergence_threshold: StrictF64,
        max_displacement: StrictF64,
        incremental: bool,
        padding: StrictF64,
        default_node_width: StrictF64,
        default_node_height: StrictF64,
        repulsion_backend: Option<PyCoseRepulsionBackend>,
    ) -> PyResult<Self> {
        let pad = validate_non_negative_f64(padding.0, "CoseConfig::padding")?;
        let def_w =
            validate_non_negative_f64(default_node_width.0, "CoseConfig::default_node_width")?;
        let def_h =
            validate_non_negative_f64(default_node_height.0, "CoseConfig::default_node_height")?;
        let backend = repulsion_backend
            .unwrap_or(PyCoseRepulsionBackend::Grid)
            .to_core();
        let core = CoseConfig::new()
            .with_seed(seed.0)
            .with_max_iterations(max_iterations.0)
            .with_ideal_edge_length(ideal_edge_length.0)
            .with_nesting_factor(nesting_factor.0)
            .with_edge_elasticity(edge_elasticity.0)
            .with_repulsion_strength(repulsion_strength.0)
            .with_repulsion_range(repulsion_range.0)
            .with_gravity_strength(gravity_strength.0)
            .with_compound_gravity_strength(compound_gravity_strength.0)
            .with_initial_temperature(initial_temperature.0)
            .with_cooling_factor(cooling_factor.0)
            .with_convergence_threshold(convergence_threshold.0)
            .with_max_displacement(max_displacement.0)
            .with_incremental(incremental)
            .with_repulsion_backend(backend);
        core.validate().map_err(core_error_to_py)?;
        Ok(Self {
            core,
            padding: pad,
            default_node_width: def_w,
            default_node_height: def_h,
        })
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.core.seed
    }
    #[getter]
    fn max_iterations(&self) -> usize {
        self.core.max_iterations
    }
    #[getter]
    fn ideal_edge_length(&self) -> f64 {
        self.core.ideal_edge_length
    }
    #[getter]
    fn nesting_factor(&self) -> f64 {
        self.core.nesting_factor
    }
    #[getter]
    fn edge_elasticity(&self) -> f64 {
        self.core.edge_elasticity
    }
    #[getter]
    fn repulsion_strength(&self) -> f64 {
        self.core.repulsion_strength
    }
    #[getter]
    fn repulsion_range(&self) -> f64 {
        self.core.repulsion_range
    }
    #[getter]
    fn gravity_strength(&self) -> f64 {
        self.core.gravity_strength
    }
    #[getter]
    fn compound_gravity_strength(&self) -> f64 {
        self.core.compound_gravity_strength
    }
    #[getter]
    fn initial_temperature(&self) -> f64 {
        self.core.initial_temperature
    }
    #[getter]
    fn cooling_factor(&self) -> f64 {
        self.core.cooling_factor
    }
    #[getter]
    fn convergence_threshold(&self) -> f64 {
        self.core.convergence_threshold
    }
    #[getter]
    fn max_displacement(&self) -> f64 {
        self.core.max_displacement
    }
    #[getter]
    fn incremental(&self) -> bool {
        self.core.incremental
    }
    #[getter]
    fn padding(&self) -> f64 {
        self.padding
    }
    #[getter]
    fn default_node_width(&self) -> f64 {
        self.default_node_width
    }
    #[getter]
    fn default_node_height(&self) -> f64 {
        self.default_node_height
    }
    #[getter]
    fn repulsion_backend(&self) -> PyCoseRepulsionBackend {
        PyCoseRepulsionBackend::from_core(self.core.repulsion_backend)
    }

    fn __repr__(&self) -> String {
        format!(
            "CoseConfig(seed={}, max_iterations={}, ideal_edge_length={}, backend={})",
            self.core.seed,
            self.core.max_iterations,
            self.core.ideal_edge_length,
            self.repulsion_backend().repr_str()
        )
    }
}

/// Cooperative Compound Spring Embedder (`CoSE`) solver (Doğrusöz et al., 2009).
#[pyclass(name = "CoseSolver", module = "egraph._core")]
pub struct PyCoseSolver {
    inner: CoseInner,
}

#[pymethods]
impl PyCoseSolver {
    /// Construct a `CoseSolver` for `graph` with optional compound hierarchy, node sizes, and `config`.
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
            config = None,
            dtype = None
        ),
        text_signature = "(graph, *, parents=None, compound_flags=None, widths=None, heights=None, config=None, dtype=None)"
    )]
    fn new(
        py: Python<'_>,
        graph: &PyGraph,
        parents: Option<&Bound<'_, PyAny>>,
        compound_flags: Option<&Bound<'_, PyAny>>,
        widths: Option<&Bound<'_, PyAny>>,
        heights: Option<&Bound<'_, PyAny>>,
        config: Option<PyCoseConfig>,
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
        let inner = match dtype {
            ScalarDtype::F64 => py
                .detach(|| CoseSolver::<f64>::new(&*g, hierarchy, bounds64, cfg.core))
                .map(CoseInner::F64)
                .map_err(core_error_to_py)?,
            ScalarDtype::F32 => {
                let bounds32 = bounds_f64_to_f32_checked(&bounds64)?;
                let cfg32 = cfg.to_core_f32()?;
                py.detach(|| CoseSolver::<f32>::new(&*g, hierarchy, bounds32, cfg32))
                    .map(CoseInner::F32)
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

    /// Execute one CoSE iteration in place on `layout` while releasing the GIL.
    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn step(&mut self, py: Python<'_>, layout: &Bound<'_, PyLayout2d>) -> PyResult<PySolverStatus> {
        execute_solver_action(&mut self.inner, py, layout, SolverAction::Step)
    }

    /// Execute up to `steps` CoSE iterations in place on `layout` while releasing the GIL.
    #[pyo3(signature = (layout, steps), text_signature = "($self, layout, steps)")]
    fn run_steps(
        &mut self,
        py: Python<'_>,
        layout: &Bound<'_, PyLayout2d>,
        steps: StrictUsize,
    ) -> PyResult<PySolverStatus> {
        execute_solver_action(&mut self.inner, py, layout, SolverAction::RunSteps(steps.0))
    }

    /// Run CoSE optimization to completion in place on `layout` while releasing the GIL.
    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn run(&mut self, py: Python<'_>, layout: &Bound<'_, PyLayout2d>) -> PyResult<PySolverStatus> {
        execute_solver_action(&mut self.inner, py, layout, SolverAction::Run)
    }

    /// Return the current per-node bounding rectangles (`CompoundRect`) in node index order.
    #[pyo3(signature = (), text_signature = "($self)")]
    fn compound_bounds(&self) -> Vec<PyCompoundRect> {
        match &self.inner {
            CoseInner::F64(s) => rects_to_py(s.compound_bounds()),
            CoseInner::F32(s) => rects_to_py(s.compound_bounds()),
        }
    }

    /// Current solver status (`SolverStatus`).
    #[getter]
    fn status(&self) -> PySolverStatus {
        PySolverStatus::from_core(self.inner.solver_status())
    }

    /// Number of iterations executed so far.
    #[getter]
    fn iteration(&self) -> usize {
        self.inner.solver_iteration()
    }

    /// Configured maximum number of iterations.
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
            CoseInner::F64(s) => s.num_nodes(),
            CoseInner::F32(s) => s.num_nodes(),
        }
    }

    /// Solver scalar precision (`Dtype.Float64` or `Dtype.Float32`).
    #[getter]
    fn dtype(&self) -> PyDtype {
        self.inner.dtype().to_py()
    }

    fn __repr__(&self) -> String {
        format!(
            "CoseSolver(num_nodes={}, status={}, iteration={}/{}, dtype={})",
            self.num_nodes(),
            self.status().repr_str(),
            self.iteration(),
            format_optional_usize(self.total_iterations()),
            self.dtype().repr_str()
        )
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCoseConfig>()?;
    m.add_class::<PyCoseSolver>()?;
    Ok(())
}

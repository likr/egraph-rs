//! Cooperative ForceAtlas2 layout solver bindings (`Layout2d | Layout3d | LayoutNd`).

use egraph::layout::ForceAtlas2Config;
use egraph::layout::force::BarnesHut as ForceBarnesHut;
use numpy::PyArray1;
use pyo3::prelude::*;

use crate::array_extract::extract_f64_1d;
use crate::csr_graph::PyGraph;
use crate::enums::{PyDtype, PyForceBackend, PySolverStatus, PyTargetKind};
use crate::ffi_convert::{ScalarDtype, StrictF64, StrictU64, StrictUsize};
use crate::solver_common::format_optional_usize;

use super::force_multilevel_inner::{ForceAtlas2Inner, build_force_atlas2};
use super::layout_dispatch::{
    DualTargetSolver, SolverAction, check_target_space, execute_target_action,
};

/// Cooperative ForceAtlas2 force-directed layout solver.
#[pyclass(name = "ForceAtlas2Solver", module = "egraph._core")]
pub struct PyForceAtlas2Solver {
    inner: ForceAtlas2Inner,
}

#[pymethods]
impl PyForceAtlas2Solver {
    /// Construct a `ForceAtlas2Solver` from a `Graph`.
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (
            graph,
            *,
            target = None,
            backend = None,
            iterations = StrictUsize(ForceAtlas2Config::default().iterations),
            theta = StrictF64(ForceBarnesHut::default().theta()),
            use_barnes_hut = None,
            linlog_mode = ForceAtlas2Config::default().linlog_mode,
            strong_gravity = ForceAtlas2Config::default().strong_gravity,
            gravity = StrictF64(ForceAtlas2Config::default().gravity),
            scaling_ratio = StrictF64(ForceAtlas2Config::default().scaling_ratio),
            edge_weight_influence = StrictF64(ForceAtlas2Config::default().edge_weight_influence),
            outbound_attraction_distribution = ForceAtlas2Config::default().outbound_attraction_distribution,
            jitter_tolerance = StrictF64(ForceAtlas2Config::default().jitter_tolerance),
            max_displacement = None,
            prevent_overlap = ForceAtlas2Config::default().prevent_overlap,
            default_node_radius = StrictF64(ForceAtlas2Config::default().default_node_radius),
            node_radii = None,
            default_max_displacement_base = StrictF64(ForceAtlas2Config::default().default_max_displacement_base),
            coulomb_eps_sq = StrictF64(ForceAtlas2Config::default().coulomb_eps_sq),
            min_speed = StrictF64(ForceAtlas2Config::default().min_speed),
            overlap_dprime_min = StrictF64(ForceAtlas2Config::default().overlap_dprime_min),
            overlap_repulsion_k = StrictF64(ForceAtlas2Config::default().overlap_repulsion_k),
            overlap_quadtree_max_depth = StrictUsize(ForceAtlas2Config::default().overlap_quadtree_max_depth),
            overlap_quadtree_coincident_sq = StrictF64(ForceAtlas2Config::default().overlap_quadtree_coincident_sq),
            seed = StrictU64(ForceAtlas2Config::default().seed),
            dtype = None
        ),
        text_signature = "(graph, *, target=None, backend=None, iterations=200, theta=1.2, use_barnes_hut=None, linlog_mode=False, strong_gravity=False, gravity=1.0, scaling_ratio=2.0, edge_weight_influence=1.0, outbound_attraction_distribution=False, jitter_tolerance=1.0, max_displacement=None, prevent_overlap=False, default_node_radius=1.0, node_radii=None, default_max_displacement_base=50.0, coulomb_eps_sq=1e-6, min_speed=1e-4, overlap_dprime_min=1e-6, overlap_repulsion_k=100.0, overlap_quadtree_max_depth=32, overlap_quadtree_coincident_sq=1e-12, seed=42, dtype=None)"
    )]
    fn new(
        py: Python<'_>,
        graph: &PyGraph,
        target: Option<PyTargetKind>,
        backend: Option<PyForceBackend>,
        iterations: StrictUsize,
        theta: StrictF64,
        use_barnes_hut: Option<bool>,
        linlog_mode: bool,
        strong_gravity: bool,
        gravity: StrictF64,
        scaling_ratio: StrictF64,
        edge_weight_influence: StrictF64,
        outbound_attraction_distribution: bool,
        jitter_tolerance: StrictF64,
        max_displacement: Option<StrictF64>,
        prevent_overlap: bool,
        default_node_radius: StrictF64,
        node_radii: Option<&Bound<'_, PyAny>>,
        default_max_displacement_base: StrictF64,
        coulomb_eps_sq: StrictF64,
        min_speed: StrictF64,
        overlap_dprime_min: StrictF64,
        overlap_repulsion_k: StrictF64,
        overlap_quadtree_max_depth: StrictUsize,
        overlap_quadtree_coincident_sq: StrictF64,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let radii_vec = match node_radii {
            Some(obj) if !obj.is_none() => Some(extract_f64_1d(obj, "node_radii")?),
            _ => None,
        };
        let mut cfg = ForceAtlas2Config::new()
            .with_iterations(iterations.0)
            .with_linlog_mode(linlog_mode)
            .with_strong_gravity(strong_gravity)
            .with_gravity(gravity.0)
            .with_scaling_ratio(scaling_ratio.0)
            .with_edge_weight_influence(edge_weight_influence.0)
            .with_outbound_attraction_distribution(outbound_attraction_distribution)
            .with_jitter_tolerance(jitter_tolerance.0)
            .with_max_displacement(max_displacement.map(|v| v.0))
            .with_prevent_overlap(prevent_overlap)
            .with_default_node_radius(default_node_radius.0)
            .with_seed(seed.0);
        cfg.default_max_displacement_base = default_max_displacement_base.0;
        cfg.coulomb_eps_sq = coulomb_eps_sq.0;
        cfg.min_speed = min_speed.0;
        cfg.overlap_dprime_min = overlap_dprime_min.0;
        cfg.overlap_repulsion_k = overlap_repulsion_k.0;
        cfg.overlap_quadtree_max_depth = overlap_quadtree_max_depth.0;
        cfg.overlap_quadtree_coincident_sq = overlap_quadtree_coincident_sq.0;
        let inner = build_force_atlas2(
            py,
            graph,
            target.unwrap_or(PyTargetKind::Layout2d),
            backend.unwrap_or(PyForceBackend::Auto),
            use_barnes_hut,
            theta.0,
            dtype.unwrap_or(ScalarDtype::F64),
            cfg,
            radii_vec,
        )?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn validate_target(&self, py: Python<'_>, layout: &Bound<'_, PyAny>) -> PyResult<()> {
        check_target_space(&self.inner, None, py, layout)
    }

    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn step(&mut self, py: Python<'_>, layout: &Bound<'_, PyAny>) -> PyResult<PySolverStatus> {
        execute_target_action(&mut self.inner, &mut None, py, layout, SolverAction::Step)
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
            &mut None,
            py,
            layout,
            SolverAction::RunSteps(steps.0),
        )
    }

    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn run(&mut self, py: Python<'_>, layout: &Bound<'_, PyAny>) -> PyResult<PySolverStatus> {
        execute_target_action(&mut self.inner, &mut None, py, layout, SolverAction::Run)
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
    fn num_nodes(&self) -> usize {
        self.inner.num_nodes()
    }
    #[getter]
    fn prevent_overlap(&self) -> bool {
        self.inner.config().prevent_overlap
    }
    #[getter]
    fn default_node_radius(&self) -> f64 {
        self.inner.config().default_node_radius
    }
    #[getter]
    fn node_radii<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.node_radii())
    }
    #[getter]
    fn theta(&self) -> f64 {
        self.inner.backend_theta()
    }
    #[getter]
    fn use_barnes_hut(&self) -> bool {
        self.inner.uses_barnes_hut()
    }
    #[getter]
    fn linlog_mode(&self) -> bool {
        self.inner.config().linlog_mode
    }
    #[getter]
    fn strong_gravity(&self) -> bool {
        self.inner.config().strong_gravity
    }
    #[getter]
    fn gravity(&self) -> f64 {
        self.inner.config().gravity
    }
    #[getter]
    fn scaling_ratio(&self) -> f64 {
        self.inner.config().scaling_ratio
    }
    #[getter]
    fn edge_weight_influence(&self) -> f64 {
        self.inner.config().edge_weight_influence
    }
    #[getter]
    fn outbound_attraction_distribution(&self) -> bool {
        self.inner.config().outbound_attraction_distribution
    }
    #[getter]
    fn jitter_tolerance(&self) -> f64 {
        self.inner.config().jitter_tolerance
    }
    #[getter]
    fn max_displacement(&self) -> Option<f64> {
        self.inner.config().max_displacement
    }
    #[getter]
    fn seed(&self) -> u64 {
        self.inner.config().seed
    }
    #[getter]
    fn dtype(&self) -> PyDtype {
        self.inner.dtype().to_py()
    }

    fn __repr__(&self) -> String {
        format!(
            "ForceAtlas2Solver(num_nodes={}, target={}, status={}, iteration={}/{}, dtype={})",
            self.num_nodes(),
            self.target().repr_str(),
            self.status().repr_str(),
            self.iteration(),
            format_optional_usize(self.total_iterations()),
            self.dtype().repr_str()
        )
    }
}

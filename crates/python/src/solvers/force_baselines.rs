//! Cooperative GEM and Structural Entropy Layout (`SEL`) solver bindings (`Layout2d`).

use egraph::layout::force::BarnesHut as ForceBarnesHut;
use egraph::layout::neighbor::BarnesHut as NeighborBarnesHut;
use egraph::layout::{
    FrBackend, FruchtermanReingoldConfig, GemConfig, GemSolver, RhoSchedule, SelConfig,
    SelLayoutSolver, TFdpBackend2d, TFdpConfig,
};
use egraph::spatial::{IbFftConfig, InterpolationOrder};
use numpy::PyArray1;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::csr_graph::PyGraph;
use crate::enums::{
    InterpolationOrderArg, PyDtype, PyFieldRepulsionBackend, PyFrBackend, PySelLayoutBackend,
    PySelWeightMapping, PySolverStatus,
};
use crate::errors::{core_error_to_py, invalid_input_err};
use crate::ffi_convert::{ScalarDtype, StrictF64, StrictU64, StrictUsize};
use crate::impl_dual_solver;
use crate::layout_buffers::PyLayout2d;
use crate::solver_common::{
    DualIterativeSolver, SolverAction, execute_solver_action, execute_validate_target,
    format_optional_usize,
};

use super::t_fdp_builders::build_t_fdp_backend_2d;

impl_dual_solver!(GemInner, GemSolver);

/// Cooperative Frick et al. (1995) GEM layout solver (`Layout2d`).
#[pyclass(name = "GemSolver", module = "egraph._core")]
pub struct PyGemSolver {
    inner: GemInner,
}

#[pymethods]
impl PyGemSolver {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (
            graph,
            *,
            edge_length = StrictF64(GemConfig::default().edge_length),
            gravity = StrictF64(GemConfig::default().gravity),
            t_init = StrictF64(GemConfig::default().t_init),
            t_max = StrictF64(GemConfig::default().t_max),
            t_min = StrictF64(GemConfig::default().t_min),
            max_iterations = None,
            oscillation_angle = StrictF64(GemConfig::default().oscillation_angle),
            rotation_angle = StrictF64(GemConfig::default().rotation_angle),
            oscillation_sensitivity = StrictF64(GemConfig::default().oscillation_sensitivity),
            rotation_sensitivity = None,
            perturbation = StrictF64(GemConfig::default().perturbation),
            min_dist_sq = StrictF64(GemConfig::default().min_dist_sq),
            min_norm = StrictF64(GemConfig::default().min_norm),
            seed = StrictU64(GemConfig::default().seed),
            dtype = None
        ),
        text_signature = "(graph, *, edge_length=128.0, gravity=0.0625, t_init=128.0, t_max=256.0, t_min=3.0, max_iterations=None, oscillation_angle=3.141592653589793, rotation_angle=1.0471975511965976, oscillation_sensitivity=0.3333333333333333, rotation_sensitivity=None, perturbation=32.0, min_dist_sq=1e-12, min_norm=1e-18, seed=42, dtype=None)"
    )]
    fn new(
        py: Python<'_>,
        graph: &PyGraph,
        edge_length: StrictF64,
        gravity: StrictF64,
        t_init: StrictF64,
        t_max: StrictF64,
        t_min: StrictF64,
        max_iterations: Option<StrictUsize>,
        oscillation_angle: StrictF64,
        rotation_angle: StrictF64,
        oscillation_sensitivity: StrictF64,
        rotation_sensitivity: Option<StrictF64>,
        perturbation: StrictF64,
        min_dist_sq: StrictF64,
        min_norm: StrictF64,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let dtype = dtype.unwrap_or(ScalarDtype::F64);
        let mut cfg = GemConfig::new()
            .with_edge_length(edge_length.0)
            .with_gravity(gravity.0)
            .with_t_init(t_init.0)
            .with_t_max(t_max.0)
            .with_t_min(t_min.0)
            .with_max_iterations(max_iterations.map(|v| v.0))
            .with_oscillation_angle(oscillation_angle.0)
            .with_rotation_angle(rotation_angle.0)
            .with_oscillation_sensitivity(oscillation_sensitivity.0)
            .with_rotation_sensitivity(rotation_sensitivity.map(|v| v.0))
            .with_perturbation(perturbation.0)
            .with_seed(seed.0);
        cfg.min_dist_sq = min_dist_sq.0;
        cfg.min_norm = min_norm.0;
        cfg.validate().map_err(core_error_to_py)?;
        let g = graph.inner();
        let inner = py
            .detach(|| match dtype {
                ScalarDtype::F64 => GemSolver::<f64>::new(&*g, cfg).map(GemInner::F64),
                ScalarDtype::F32 => GemSolver::<f32>::new(&*g, cfg).map(GemInner::F32),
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
        execute_solver_action(&mut self.inner, py, layout, SolverAction::Step)
    }

    #[pyo3(signature = (layout, steps), text_signature = "($self, layout, steps)")]
    fn run_steps(
        &mut self,
        py: Python<'_>,
        layout: &Bound<'_, PyLayout2d>,
        steps: StrictUsize,
    ) -> PyResult<PySolverStatus> {
        execute_solver_action(&mut self.inner, py, layout, SolverAction::RunSteps(steps.0))
    }

    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn run(&mut self, py: Python<'_>, layout: &Bound<'_, PyLayout2d>) -> PyResult<PySolverStatus> {
        execute_solver_action(&mut self.inner, py, layout, SolverAction::Run)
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
            GemInner::F64(s) => s.num_nodes(),
            GemInner::F32(s) => s.num_nodes(),
        }
    }

    #[getter]
    fn dtype(&self) -> PyDtype {
        self.inner.dtype().to_py()
    }

    fn __repr__(&self) -> String {
        format!(
            "GemSolver(num_nodes={}, status={}, iteration={}/{}, dtype={})",
            self.num_nodes(),
            self.status().repr_str(),
            self.iteration(),
            format_optional_usize(self.total_iterations()),
            self.dtype().repr_str()
        )
    }
}

impl_dual_solver!(SelLayoutInner, SelLayoutSolver);

/// Cooperative Xue et al. (2025) Structural Entropy Layout (`SEL`) solver (`Layout2d`).
#[pyclass(name = "SelLayoutSolver", module = "egraph._core")]
pub struct PySelLayoutSolver {
    inner: SelLayoutInner,
}

fn parse_sel_fr_config(
    dict: &Bound<'_, PyDict>,
) -> PyResult<(FruchtermanReingoldConfig, FrBackend)> {
    let mut cfg = FruchtermanReingoldConfig::default();
    let mut backend = PyFrBackend::Exact;
    let mut theta = ForceBarnesHut::default().theta();
    for (k_any, v_any) in dict.iter() {
        let key: String = k_any.extract()?;
        match key.as_str() {
            "iterations" => cfg = cfg.with_iterations(v_any.extract::<StrictUsize>()?.0),
            "backend" => backend = v_any.extract::<PyFrBackend>()?,
            "k" => cfg = cfg.with_k(v_any.extract::<Option<StrictF64>>()?.map(|x| x.0)),
            "area" => cfg = cfg.with_area(v_any.extract::<Option<StrictF64>>()?.map(|x| x.0)),
            "initial_temperature" => {
                cfg = cfg
                    .with_initial_temperature(v_any.extract::<Option<StrictF64>>()?.map(|x| x.0));
            }
            "gravity" => cfg = cfg.with_gravity(v_any.extract::<StrictF64>()?.0),
            "theta" => theta = v_any.extract::<StrictF64>()?.0,
            "coincident_dist_sq" => {
                cfg = cfg.with_coincident_dist_sq(v_any.extract::<StrictF64>()?.0);
            }
            "coincident_perturb_dist" => {
                cfg = cfg.with_coincident_perturb_dist(v_any.extract::<StrictF64>()?.0);
            }
            "bh_eps_sq" => cfg = cfg.with_bh_eps_sq(v_any.extract::<StrictF64>()?.0),
            "gravity_anchor_limit" => {
                cfg = cfg.with_gravity_anchor_limit(v_any.extract::<StrictUsize>()?.0);
            }
            "seed" => cfg = cfg.with_seed(v_any.extract::<StrictU64>()?.0),
            _ => {
                return Err(invalid_input_err(format!("unknown fr_config key {key:?}")));
            }
        }
    }
    cfg.validate().map_err(core_error_to_py)?;
    ForceBarnesHut::new(theta)
        .validate()
        .map_err(core_error_to_py)?;
    let fr_backend = match backend {
        PyFrBackend::Auto | PyFrBackend::Exact => FrBackend::exact(),
        PyFrBackend::BarnesHut => FrBackend::barnes_hut(theta),
        PyFrBackend::Grid => FrBackend::grid(),
    };
    fr_backend.validate().map_err(core_error_to_py)?;
    Ok((cfg, fr_backend))
}

fn parse_sel_t_fdp_config(dict: &Bound<'_, PyDict>) -> PyResult<(TFdpConfig, TFdpBackend2d)> {
    let def = TFdpConfig::default();
    let bh_def = NeighborBarnesHut::default();
    let ibfft_def = IbFftConfig::default();
    let mut backend = PyFieldRepulsionBackend::IbFft;
    let mut iterations = def.iterations;
    let mut learning_rate = def.learning_rate;
    let mut momentum = def.momentum;
    let mut theta = bh_def.theta;
    let mut quadtree_max_depth = bh_def.quadtree_max_depth;
    let mut coincident_dist_sq = bh_def.coincident_dist_sq;
    let mut alpha = def.alpha;
    let mut gamma = def.gamma;
    let mut rho_start = def.rho.start_weight;
    let mut rho_end = def.rho.end_weight;
    let mut rho_power = def.rho.power;
    let mut interpolation_order = ibfft_def.order.order();
    let mut intervals = ibfft_def.intervals;
    let mut min_grid_dim = ibfft_def.min_grid_dim;
    let mut max_grid_dim = ibfft_def.max_grid_dim;
    let mut seed = def.seed;
    for (k_any, v_any) in dict.iter() {
        let key: String = k_any.extract()?;
        match key.as_str() {
            "backend" => backend = v_any.extract::<PyFieldRepulsionBackend>()?,
            "iterations" => iterations = v_any.extract::<StrictUsize>()?.0,
            "learning_rate" => learning_rate = v_any.extract::<StrictF64>()?.0,
            "momentum" => momentum = v_any.extract::<StrictF64>()?.0,
            "theta" => theta = v_any.extract::<StrictF64>()?.0,
            "quadtree_max_depth" => quadtree_max_depth = v_any.extract::<StrictUsize>()?.0,
            "coincident_dist_sq" => coincident_dist_sq = v_any.extract::<StrictF64>()?.0,
            "alpha" => alpha = v_any.extract::<StrictF64>()?.0,
            "gamma" => gamma = v_any.extract::<StrictF64>()?.0,
            "rho_start" => rho_start = v_any.extract::<StrictF64>()?.0,
            "rho_end" => rho_end = v_any.extract::<StrictF64>()?.0,
            "rho_power" => rho_power = v_any.extract::<StrictF64>()?.0,
            "interpolation_order" => {
                interpolation_order = v_any.extract::<InterpolationOrderArg>()?.0;
            }
            "intervals" => intervals = v_any.extract::<StrictUsize>()?.0,
            "min_grid_dim" => min_grid_dim = v_any.extract::<StrictUsize>()?.0,
            "max_grid_dim" => max_grid_dim = v_any.extract::<StrictUsize>()?.0,
            "seed" => seed = v_any.extract::<StrictU64>()?.0,
            _ => {
                return Err(invalid_input_err(format!(
                    "unknown t_fdp_config key {key:?}"
                )));
            }
        }
    }
    let order = InterpolationOrder::from_order(interpolation_order).map_err(core_error_to_py)?;
    let ibfft = IbFftConfig::default()
        .with_order(order)
        .with_intervals(intervals)
        .with_min_grid_dim(min_grid_dim)
        .with_max_grid_dim(max_grid_dim);
    let resolved_backend = build_t_fdp_backend_2d(
        backend,
        theta,
        quadtree_max_depth,
        coincident_dist_sq,
        ibfft,
    )?;
    let rho = RhoSchedule::new()
        .with_start_weight(rho_start)
        .with_end_weight(rho_end)
        .with_power(rho_power);
    let cfg = TFdpConfig::new()
        .with_iterations(iterations)
        .with_learning_rate(learning_rate)
        .with_momentum(momentum)
        .with_alpha(alpha)
        .with_gamma(gamma)
        .with_rho(rho)
        .with_seed(seed);
    cfg.validate().map_err(core_error_to_py)?;
    Ok((cfg, resolved_backend))
}

#[pymethods]
impl PySelLayoutSolver {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (
            graph,
            *,
            tree_depth = StrictUsize(SelConfig::default().tree_depth),
            pq_max_pops = StrictUsize(SelConfig::default().pq_max_pops),
            mapping = None,
            layout_backend = None,
            iterations = StrictUsize(SelConfig::default().iterations),
            unassigned_entropy_sentinel = StrictF64(SelConfig::default().unassigned_entropy_sentinel),
            seed = StrictU64(SelConfig::default().seed),
            fr_config = None,
            t_fdp_config = None,
            dtype = None
        ),
        text_signature = "(graph, *, tree_depth=5, pq_max_pops=10, mapping=None, layout_backend=None, iterations=200, unassigned_entropy_sentinel=100.0, seed=42, fr_config=None, t_fdp_config=None, dtype=None)"
    )]
    fn new(
        py: Python<'_>,
        graph: &PyGraph,
        tree_depth: StrictUsize,
        pq_max_pops: StrictUsize,
        mapping: Option<PySelWeightMapping>,
        layout_backend: Option<PySelLayoutBackend>,
        iterations: StrictUsize,
        unassigned_entropy_sentinel: StrictF64,
        seed: StrictU64,
        fr_config: Option<&Bound<'_, PyDict>>,
        t_fdp_config: Option<&Bound<'_, PyDict>>,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let parsed_mapping = mapping.unwrap_or(PySelWeightMapping::Sigmoid).to_core();
        let parsed_backend = layout_backend.unwrap_or(PySelLayoutBackend::Fr).to_core();
        let dtype = dtype.unwrap_or(ScalarDtype::F64);
        let mut cfg = SelConfig::new()
            .with_tree_depth(tree_depth.0)
            .with_pq_max_pops(pq_max_pops.0)
            .with_mapping(parsed_mapping)
            .with_layout_backend(parsed_backend)
            .with_iterations(iterations.0)
            .with_seed(seed.0);
        cfg.unassigned_entropy_sentinel = unassigned_entropy_sentinel.0;
        if let Some((fr_cfg, fr_b)) = fr_config.map(parse_sel_fr_config).transpose()? {
            cfg = cfg.with_fr_config(Some(fr_cfg)).with_fr_backend(fr_b);
        }
        if let Some((tfdp_cfg, tfdp_b)) = t_fdp_config.map(parse_sel_t_fdp_config).transpose()? {
            cfg = cfg
                .with_t_fdp_config(Some(tfdp_cfg))
                .with_t_fdp_backend(tfdp_b);
        }
        cfg.validate().map_err(core_error_to_py)?;
        let g = graph.inner();
        let inner = py
            .detach(|| match dtype {
                ScalarDtype::F64 => SelLayoutSolver::<f64>::new(&*g, cfg).map(SelLayoutInner::F64),
                ScalarDtype::F32 => SelLayoutSolver::<f32>::new(&*g, cfg).map(SelLayoutInner::F32),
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
        execute_solver_action(&mut self.inner, py, layout, SolverAction::Step)
    }

    #[pyo3(signature = (layout, steps), text_signature = "($self, layout, steps)")]
    fn run_steps(
        &mut self,
        py: Python<'_>,
        layout: &Bound<'_, PyLayout2d>,
        steps: StrictUsize,
    ) -> PyResult<PySolverStatus> {
        execute_solver_action(&mut self.inner, py, layout, SolverAction::RunSteps(steps.0))
    }

    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn run(&mut self, py: Python<'_>, layout: &Bound<'_, PyLayout2d>) -> PyResult<PySolverStatus> {
        execute_solver_action(&mut self.inner, py, layout, SolverAction::Run)
    }

    #[pyo3(signature = (), text_signature = "($self)")]
    fn modulated_weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let slice = match &self.inner {
            SelLayoutInner::F64(s) => s.modulated_weights(),
            SelLayoutInner::F32(s) => s.modulated_weights(),
        };
        PyArray1::from_slice(py, slice)
    }

    #[getter]
    fn se_target(&self) -> f64 {
        match &self.inner {
            SelLayoutInner::F64(s) => s.se_target(),
            SelLayoutInner::F32(s) => s.se_target(),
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
            SelLayoutInner::F64(s) => s.num_nodes(),
            SelLayoutInner::F32(s) => s.num_nodes(),
        }
    }

    #[getter]
    fn dtype(&self) -> PyDtype {
        self.inner.dtype().to_py()
    }

    fn __repr__(&self) -> String {
        format!(
            "SelLayoutSolver(num_nodes={}, se_target={:.4}, status={}, iteration={}/{}, dtype={})",
            self.num_nodes(),
            self.se_target(),
            self.status().repr_str(),
            self.iteration(),
            format_optional_usize(self.total_iterations()),
            self.dtype().repr_str()
        )
    }
}

//! WebAssembly bindings for GEM and Structural Entropy Layout (`SEL`) baseline solvers (`f32`).

use egraph::layout::force::BarnesHut as ForceBarnesHut;
use egraph::layout::neighbor::{BarnesHut as NeighborBarnesHut, Exact as NeighborExact, IbFft};
use egraph::layout::{
    FrBackend, FruchtermanReingoldConfig, GemConfig, GemSolver, SelConfig, SelLayoutSolver,
    TFdpBackend2d, TFdpConfig,
};
use wasm_bindgen::prelude::*;

use crate::csr_graph::JsGraph;
use crate::enums::{
    FieldRepulsionBackend, FrBackend as JsFrBackend, SelLayoutBackend as JsSelLayoutBackend,
    SelWeightMapping as JsSelWeightMapping, SolverStatus, TargetKind,
};
use crate::force_fr::parse_fr_config;
use crate::js_convert::{core_err_to_js, invalid_input_err, unsupported_err};
use crate::js_options::{
    check_options_arg, get_prop, opt_enum_prop, opt_f64_prop, opt_maybe_bool_prop,
    opt_maybe_f64_prop, opt_maybe_usize_prop, opt_seed_prop_with_default, opt_usize_prop,
};
use crate::layout_buffers::JsLayout2d;
use crate::solver_runner::{run_layout_in_place, run_steps_layout_in_place, step_layout_in_place};
use crate::t_fdp::{parse_ibfft_from_options, parse_t_fdp_config_with_ctx};

/// Cooperative Frick et al. (1995) GEM adaptive local-temperature layout solver (`f32`).
#[wasm_bindgen(js_name = GemSolver)]
#[derive(Debug, Clone)]
pub struct JsGemSolver {
    inner: GemSolver<f32>,
}

#[wasm_bindgen(js_class = GemSolver)]
impl JsGemSolver {
    /// Constructs a `GemSolver` from `graph` and optional `GemOptions`.
    #[wasm_bindgen(constructor)]
    pub fn new(graph: &JsGraph, options: &JsValue) -> Result<JsGemSolver, JsValue> {
        let mut cfg = GemConfig::default();
        if check_options_arg(options, "GemSolver")? {
            cfg.edge_length = opt_f64_prop(options, "edgeLength", cfg.edge_length)?;
            cfg.gravity = opt_f64_prop(options, "gravity", cfg.gravity)?;
            cfg.t_init = opt_f64_prop(options, "tInit", cfg.t_init)?;
            cfg.t_max = opt_f64_prop(options, "tMax", cfg.t_max)?;
            cfg.t_min = opt_f64_prop(options, "tMin", cfg.t_min)?;
            cfg.max_iterations = opt_maybe_usize_prop(options, "maxIterations")?;
            cfg.oscillation_angle =
                opt_f64_prop(options, "oscillationAngle", cfg.oscillation_angle)?;
            cfg.rotation_angle = opt_f64_prop(options, "rotationAngle", cfg.rotation_angle)?;
            cfg.oscillation_sensitivity = opt_f64_prop(
                options,
                "oscillationSensitivity",
                cfg.oscillation_sensitivity,
            )?;
            cfg.rotation_sensitivity = opt_maybe_f64_prop(options, "rotationSensitivity")?;
            cfg.perturbation = opt_f64_prop(options, "perturbation", cfg.perturbation)?;
            cfg.min_dist_sq = opt_f64_prop(options, "minDistSq", cfg.min_dist_sq)?;
            cfg.min_norm = opt_f64_prop(options, "minNorm", cfg.min_norm)?;
            cfg.seed = opt_seed_prop_with_default(options, cfg.seed)?;
        }
        cfg.validate().map_err(core_err_to_js)?;
        let inner = GemSolver::<f32>::new(graph.inner(), cfg).map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    /// Executes one GEM round on `layout` in place.
    pub fn step(&mut self, layout: &mut JsLayout2d) -> Result<SolverStatus, JsValue> {
        step_layout_in_place(&mut self.inner, layout)
    }

    /// Executes up to `steps` GEM rounds on `layout` in place.
    #[wasm_bindgen(js_name = runSteps)]
    pub fn run_steps(
        &mut self,
        layout: &mut JsLayout2d,
        steps: f64,
    ) -> Result<SolverStatus, JsValue> {
        run_steps_layout_in_place(
            self.inner.num_nodes(),
            &mut self.inner,
            layout,
            steps,
            "GemSolver::run_steps",
        )
    }

    /// Runs GEM layout optimization to completion on `layout` in place.
    pub fn run(&mut self, layout: &mut JsLayout2d) -> Result<SolverStatus, JsValue> {
        run_layout_in_place(
            self.inner.num_nodes(),
            &mut self.inner,
            layout,
            "GemSolver::run",
        )
    }

    /// Returns the solver lifecycle status.
    #[wasm_bindgen(getter)]
    pub fn status(&self) -> SolverStatus {
        self.inner.status().into()
    }

    /// Returns the number of rounds executed so far.
    #[wasm_bindgen(getter)]
    pub fn iteration(&self) -> usize {
        self.inner.iteration()
    }

    /// Returns the maximum scheduled iterations (`maxIterations`).
    #[wasm_bindgen(getter, js_name = totalIterations)]
    pub fn total_iterations(&self) -> Option<usize> {
        self.inner.total_iterations()
    }

    /// Returns `true` when the solver has converged or completed.
    #[wasm_bindgen(getter, js_name = isFinished)]
    pub fn is_finished(&self) -> bool {
        self.inner.status().is_finished()
    }

    /// Returns the expected vertex count.
    #[wasm_bindgen(getter, js_name = numNodes)]
    pub fn num_nodes(&self) -> usize {
        self.inner.num_nodes()
    }
}

fn ensure_sel_subconfig_target_2d(val: &JsValue, ctx: &str) -> Result<(), JsValue> {
    if let Some(target) = opt_enum_prop::<TargetKind>(val, "target", ctx)?
        && target != TargetKind::Layout2d
    {
        return Err(unsupported_err(format!(
            "{ctx} only supports target TargetKind.Layout2d, got {target:?}"
        )));
    }
    Ok(())
}

fn parse_sel_fr_config(
    fr_val: &JsValue,
) -> Result<(FruchtermanReingoldConfig, FrBackend), JsValue> {
    let cfg = parse_fr_config(fr_val, "SelLayoutSolver.frConfig")?;
    ensure_sel_subconfig_target_2d(fr_val, "SelLayoutSolver.frConfig")?;
    let theta = opt_f64_prop(fr_val, "theta", ForceBarnesHut::default().theta())?;
    ForceBarnesHut::new(theta)
        .validate()
        .map_err(core_err_to_js)?;
    let backend_opt = opt_enum_prop::<JsFrBackend>(fr_val, "backend", "SelLayoutSolver.frConfig")?;
    let use_bh_opt = opt_maybe_bool_prop(fr_val, "useBarnesHut")?;
    let fr_backend = match backend_opt {
        Some(JsFrBackend::Exact) => {
            if use_bh_opt == Some(true) {
                return Err(invalid_input_err(
                    "conflicting SelLayoutSolver.frConfig options: backend=FrBackend.Exact cannot be combined with useBarnesHut=true",
                ));
            }
            FrBackend::exact()
        }
        Some(JsFrBackend::BarnesHut) => {
            if use_bh_opt == Some(false) {
                return Err(invalid_input_err(
                    "conflicting SelLayoutSolver.frConfig options: backend=FrBackend.BarnesHut cannot be combined with useBarnesHut=false",
                ));
            }
            FrBackend::barnes_hut(theta)
        }
        Some(JsFrBackend::Grid) => {
            if use_bh_opt == Some(true) {
                return Err(invalid_input_err(
                    "conflicting SelLayoutSolver.frConfig options: backend=FrBackend.Grid cannot be combined with useBarnesHut=true",
                ));
            }
            FrBackend::grid()
        }
        None | Some(JsFrBackend::Auto) => {
            if use_bh_opt == Some(true) {
                FrBackend::barnes_hut(theta)
            } else {
                FrBackend::exact()
            }
        }
    };
    cfg.validate().map_err(core_err_to_js)?;
    fr_backend.validate().map_err(core_err_to_js)?;
    Ok((cfg, fr_backend))
}

fn parse_sel_t_fdp_config(tfdp_val: &JsValue) -> Result<(TFdpConfig, TFdpBackend2d), JsValue> {
    let cfg = parse_t_fdp_config_with_ctx(tfdp_val, "SelLayoutSolver.tFdpConfig")?;
    ensure_sel_subconfig_target_2d(tfdp_val, "SelLayoutSolver.tFdpConfig")?;
    let theta = opt_f64_prop(tfdp_val, "theta", NeighborBarnesHut::default().theta)?;
    NeighborBarnesHut::new(theta)
        .validate()
        .map_err(core_err_to_js)?;
    let ibfft_cfg = parse_ibfft_from_options(tfdp_val)?;
    ibfft_cfg.validate().map_err(core_err_to_js)?;
    let backend_opt =
        opt_enum_prop::<FieldRepulsionBackend>(tfdp_val, "backend", "SelLayoutSolver.tFdpConfig")?;
    let use_bh_opt = opt_maybe_bool_prop(tfdp_val, "useBarnesHut")?;
    let t_fdp_backend = match backend_opt {
        Some(FieldRepulsionBackend::IbFft) => {
            if use_bh_opt == Some(true) {
                return Err(invalid_input_err(
                    "conflicting SelLayoutSolver.tFdpConfig options: backend=FieldRepulsionBackend.IbFft cannot be combined with useBarnesHut=true",
                ));
            }
            TFdpBackend2d::IbFft(IbFft::new().with_ibfft(ibfft_cfg))
        }
        Some(FieldRepulsionBackend::BarnesHut) => {
            if use_bh_opt == Some(false) {
                return Err(invalid_input_err(
                    "conflicting SelLayoutSolver.tFdpConfig options: backend=FieldRepulsionBackend.BarnesHut cannot be combined with useBarnesHut=false",
                ));
            }
            TFdpBackend2d::BarnesHut(NeighborBarnesHut::new(theta))
        }
        Some(FieldRepulsionBackend::Exact) => {
            if use_bh_opt == Some(true) {
                return Err(invalid_input_err(
                    "conflicting SelLayoutSolver.tFdpConfig options: backend=FieldRepulsionBackend.Exact cannot be combined with useBarnesHut=true",
                ));
            }
            TFdpBackend2d::Exact(NeighborExact::new())
        }
        None | Some(FieldRepulsionBackend::Auto) => {
            if use_bh_opt == Some(true) {
                TFdpBackend2d::BarnesHut(NeighborBarnesHut::new(theta))
            } else {
                TFdpBackend2d::IbFft(IbFft::new().with_ibfft(ibfft_cfg))
            }
        }
    };
    cfg.validate().map_err(core_err_to_js)?;
    t_fdp_backend.validate().map_err(core_err_to_js)?;
    Ok((cfg, t_fdp_backend))
}

/// Cooperative Xue et al. (2025) Structural Entropy Layout (`SEL`) solver (`f32`).
#[wasm_bindgen(js_name = SelLayoutSolver)]
#[derive(Debug, Clone)]
pub struct JsSelLayoutSolver {
    inner: SelLayoutSolver<f32>,
}

#[wasm_bindgen(js_class = SelLayoutSolver)]
impl JsSelLayoutSolver {
    /// Constructs a `SelLayoutSolver` from `graph` and optional `SelOptions`.
    #[wasm_bindgen(constructor)]
    pub fn new(graph: &JsGraph, options: &JsValue) -> Result<JsSelLayoutSolver, JsValue> {
        let mut cfg = SelConfig::default();
        if check_options_arg(options, "SelLayoutSolver")? {
            cfg.tree_depth = opt_usize_prop(options, "treeDepth", cfg.tree_depth)?;
            cfg.pq_max_pops = opt_usize_prop(options, "pqMaxPops", cfg.pq_max_pops)?;
            if let Some(m) =
                opt_enum_prop::<JsSelWeightMapping>(options, "mapping", "SelLayoutSolver")?
            {
                cfg.mapping = m.into();
            }
            if let Some(b) =
                opt_enum_prop::<JsSelLayoutBackend>(options, "layoutBackend", "SelLayoutSolver")?
            {
                cfg.layout_backend = b.into();
            }
            cfg.iterations = opt_usize_prop(options, "iterations", cfg.iterations)?;
            cfg.unassigned_entropy_sentinel = opt_f64_prop(
                options,
                "unassignedEntropySentinel",
                cfg.unassigned_entropy_sentinel,
            )?;
            cfg.seed = opt_seed_prop_with_default(options, cfg.seed)?;
            let fr_val = get_prop(options, "frConfig")?;
            if !fr_val.is_undefined() && !fr_val.is_null() {
                let (fr_cfg, fr_backend) = parse_sel_fr_config(&fr_val)?;
                cfg = cfg.with_fr_config(Some(fr_cfg)).with_fr_backend(fr_backend);
            }
            let tfdp_val = get_prop(options, "tFdpConfig")?;
            if !tfdp_val.is_undefined() && !tfdp_val.is_null() {
                let (tfdp_cfg, tfdp_backend) = parse_sel_t_fdp_config(&tfdp_val)?;
                cfg = cfg
                    .with_t_fdp_config(Some(tfdp_cfg))
                    .with_t_fdp_backend(tfdp_backend);
            }
        }
        cfg.validate().map_err(core_err_to_js)?;
        let inner = SelLayoutSolver::<f32>::new(graph.inner(), cfg).map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    /// Executes one SEL layout iteration on `layout` in place.
    pub fn step(&mut self, layout: &mut JsLayout2d) -> Result<SolverStatus, JsValue> {
        step_layout_in_place(&mut self.inner, layout)
    }

    /// Executes up to `steps` SEL layout iterations on `layout` in place.
    #[wasm_bindgen(js_name = runSteps)]
    pub fn run_steps(
        &mut self,
        layout: &mut JsLayout2d,
        steps: f64,
    ) -> Result<SolverStatus, JsValue> {
        run_steps_layout_in_place(
            self.inner.num_nodes(),
            &mut self.inner,
            layout,
            steps,
            "SelLayoutSolver::run_steps",
        )
    }

    /// Runs SEL layout optimization to completion on `layout` in place.
    pub fn run(&mut self, layout: &mut JsLayout2d) -> Result<SolverStatus, JsValue> {
        run_layout_in_place(
            self.inner.num_nodes(),
            &mut self.inner,
            layout,
            "SelLayoutSolver::run",
        )
    }

    /// Returns the SEL-modulated edge weights aligned with canonical undirected edges `(u < v)` (`Float64Array`).
    #[wasm_bindgen(js_name = modulatedWeights)]
    pub fn modulated_weights(&self) -> Vec<f64> {
        self.inner.modulated_weights().to_vec()
    }

    /// Returns the elbow-selected structural entropy threshold $\mathrm{SE}_{\mathrm{target}}$.
    #[wasm_bindgen(getter, js_name = seTarget)]
    pub fn se_target(&self) -> f64 {
        self.inner.se_target()
    }

    /// Returns the solver lifecycle status.
    #[wasm_bindgen(getter)]
    pub fn status(&self) -> SolverStatus {
        self.inner.status().into()
    }

    /// Returns the number of iterations executed so far.
    #[wasm_bindgen(getter)]
    pub fn iteration(&self) -> usize {
        self.inner.iteration()
    }

    /// Returns the scheduled iteration count.
    #[wasm_bindgen(getter, js_name = totalIterations)]
    pub fn total_iterations(&self) -> Option<usize> {
        self.inner.total_iterations()
    }

    /// Returns `true` when the solver has converged or completed.
    #[wasm_bindgen(getter, js_name = isFinished)]
    pub fn is_finished(&self) -> bool {
        self.inner.status().is_finished()
    }

    /// Returns the expected vertex count.
    #[wasm_bindgen(getter, js_name = numNodes)]
    pub fn num_nodes(&self) -> usize {
        self.inner.num_nodes()
    }
}

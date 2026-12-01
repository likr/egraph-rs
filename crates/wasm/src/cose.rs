//! WebAssembly bindings for Doğrusöz et al. (2009) Compound Spring Embedder (`CoSE`, `f32`).

use egraph::layout::{CoseConfig, CoseSolver};
use wasm_bindgen::prelude::*;

use crate::compound_options::{
    compound_bounds_to_js, opt_f32_prop, parse_compound_bounds, parse_compound_hierarchy,
};
use crate::csr_graph::JsGraph;
use crate::enums::{CoseRepulsionBackend as JsCoseRepulsionBackend, SolverStatus};
use crate::js_convert::core_err_to_js;
use crate::js_options::{
    check_options_arg, opt_bool_prop, opt_enum_prop, opt_seed_prop_with_default, opt_usize_prop,
};
use crate::layout_buffers::JsLayout2d;
use crate::solver_runner::{run_layout_in_place, run_steps_layout_in_place, step_layout_in_place};

fn parse_cose_config(
    options: &JsValue,
    has_opts: bool,
    ctx: &str,
) -> Result<CoseConfig<f32>, JsValue> {
    let mut cfg = CoseConfig::<f32>::default();
    if has_opts {
        cfg.seed = opt_seed_prop_with_default(options, cfg.seed)?;
        cfg.max_iterations = opt_usize_prop(options, "maxIterations", cfg.max_iterations)?;
        cfg.ideal_edge_length = opt_f32_prop(options, "idealEdgeLength", cfg.ideal_edge_length)?;
        cfg.nesting_factor = opt_f32_prop(options, "nestingFactor", cfg.nesting_factor)?;
        cfg.edge_elasticity = opt_f32_prop(options, "edgeElasticity", cfg.edge_elasticity)?;
        cfg.repulsion_strength =
            opt_f32_prop(options, "repulsionStrength", cfg.repulsion_strength)?;
        cfg.repulsion_range = opt_f32_prop(options, "repulsionRange", cfg.repulsion_range)?;
        cfg.gravity_strength = opt_f32_prop(options, "gravityStrength", cfg.gravity_strength)?;
        cfg.compound_gravity_strength = opt_f32_prop(
            options,
            "compoundGravityStrength",
            cfg.compound_gravity_strength,
        )?;
        cfg.initial_temperature =
            opt_f32_prop(options, "initialTemperature", cfg.initial_temperature)?;
        cfg.cooling_factor = opt_f32_prop(options, "coolingFactor", cfg.cooling_factor)?;
        cfg.convergence_threshold =
            opt_f32_prop(options, "convergenceThreshold", cfg.convergence_threshold)?;
        cfg.max_displacement = opt_f32_prop(options, "maxDisplacement", cfg.max_displacement)?;
        cfg.incremental = opt_bool_prop(options, "incremental", cfg.incremental)?;
        if let Some(backend) =
            opt_enum_prop::<JsCoseRepulsionBackend>(options, "repulsionBackend", ctx)?
        {
            cfg.repulsion_backend = backend.into();
        }
    }
    cfg.validate().map_err(core_err_to_js)?;
    Ok(cfg)
}

/// Cooperative Doğrusöz et al. (2009) Compound Spring Embedder (`CoSE`) solver (`f32`).
#[wasm_bindgen(js_name = CoseSolver)]
#[derive(Debug, Clone)]
pub struct JsCoseSolver {
    inner: CoseSolver<f32>,
}

#[wasm_bindgen(js_class = CoseSolver)]
impl JsCoseSolver {
    /// Constructs a `CoseSolver` from `graph` and optional `CoseOptions`.
    #[wasm_bindgen(constructor)]
    pub fn new(graph: &JsGraph, options: &JsValue) -> Result<JsCoseSolver, JsValue> {
        let has_opts = check_options_arg(options, "CoseSolver")?;
        let cfg = parse_cose_config(options, has_opts, "CoseSolver")?;
        let hierarchy = parse_compound_hierarchy(graph.inner(), options, has_opts)?;
        let bounds = parse_compound_bounds(graph.inner().num_nodes(), options, has_opts)?;
        let inner = CoseSolver::<f32>::new(graph.inner(), hierarchy, bounds, cfg)
            .map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    /// Executes one `CoSE` iteration on `layout` in place.
    pub fn step(&mut self, layout: &mut JsLayout2d) -> Result<SolverStatus, JsValue> {
        step_layout_in_place(&mut self.inner, layout)
    }

    /// Executes up to `steps` `CoSE` iterations on `layout` in place.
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
            "CoseSolver::run_steps",
        )
    }

    /// Runs `CoSE` optimization to completion on `layout` in place.
    pub fn run(&mut self, layout: &mut JsLayout2d) -> Result<SolverStatus, JsValue> {
        run_layout_in_place(
            self.inner.num_nodes(),
            &mut self.inner,
            layout,
            "CoseSolver::run",
        )
    }

    /// Returns the current per-node bounding rectangles (`centerX`, `centerY`, `width`, `height`,
    /// `minX`, `maxX`, `minY`, `maxY`).
    #[wasm_bindgen(js_name = compoundBounds)]
    pub fn compound_bounds(&self) -> Result<js_sys::Array, JsValue> {
        compound_bounds_to_js(self.inner.compound_bounds())
    }

    /// Returns the solver lifecycle status (`SolverStatus`).
    #[wasm_bindgen(getter)]
    pub fn status(&self) -> SolverStatus {
        self.inner.status().into()
    }

    /// Returns the number of iterations executed so far.
    #[wasm_bindgen(getter)]
    pub fn iteration(&self) -> usize {
        self.inner.iteration()
    }

    /// Returns the scheduled maximum iteration budget (`maxIterations`).
    #[wasm_bindgen(getter, js_name = totalIterations)]
    pub fn total_iterations(&self) -> Option<usize> {
        self.inner.total_iterations()
    }

    /// Returns `true` when the solver has converged, completed, or failed.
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

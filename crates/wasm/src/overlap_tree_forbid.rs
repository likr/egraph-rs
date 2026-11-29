//! WebAssembly bindings for GTree and FORBID node overlap removal solvers (`f32`).

use egraph::core::{IterativeSolver, NodeExtents2d};
use egraph::layout::{ForbidConfig, ForbidOverlapRemoval, GTreeConfig, GTreeOverlapRemoval};
use wasm_bindgen::prelude::*;

use crate::enums::{ForbidVariant as JsForbidVariant, SolverStatus};
use crate::js_convert::core_err_to_js;
use crate::js_options::{
    check_options_arg, opt_enum_prop, opt_f64_prop, opt_maybe_f64_prop, opt_seed_prop_with_default,
    opt_usize_prop,
};
use crate::layout_buffers::JsLayout2d;
use crate::solver_runner::{run_layout_in_place, run_steps_layout_in_place, step_layout_in_place};

fn parse_gtree_config(options: &JsValue, ctx: &str) -> Result<GTreeConfig, JsValue> {
    let mut cfg = GTreeConfig::default();
    if check_options_arg(options, ctx)? {
        cfg.max_iterations = opt_usize_prop(options, "maxIterations", cfg.max_iterations)?;
        cfg.padding = opt_f64_prop(options, "padding", cfg.padding)?;
        cfg.compact_t_max = opt_maybe_f64_prop(options, "compactTMax")?;
        cfg.min_edge_dist = opt_f64_prop(options, "minEdgeDist", cfg.min_edge_dist)?;
        cfg.max_stage2_final_iters =
            opt_usize_prop(options, "maxStage2FinalIters", cfg.max_stage2_final_iters)?;
        cfg.seed = opt_seed_prop_with_default(options, cfg.seed)?;
    }
    cfg.validate().map_err(core_err_to_js)?;
    Ok(cfg)
}

/// Cooperative Nachmanson et al. (2016) GTree overlap removal solver (`f32`).
#[wasm_bindgen(js_name = GTreeOverlapRemoval)]
#[derive(Debug, Clone)]
pub struct JsGTreeOverlapRemoval {
    inner: GTreeOverlapRemoval<f32>,
}

#[wasm_bindgen(js_class = GTreeOverlapRemoval)]
impl JsGTreeOverlapRemoval {
    /// Constructs a `GTreeOverlapRemoval` solver from per-node `halfWidths` and `halfHeights`.
    ///
    /// When `options.compactTMax` is set, it must satisfy `compactTMax > 1.0` (`null`/`undefined`
    /// disables compact expansion capping; values `<= 1.0` throw `Error`).
    #[wasm_bindgen(constructor)]
    pub fn new(
        half_widths: &[f32],
        half_heights: &[f32],
        options: &JsValue,
    ) -> Result<JsGTreeOverlapRemoval, JsValue> {
        let cfg = parse_gtree_config(options, "GTreeOverlapRemoval")?;
        let extents = NodeExtents2d::new(half_widths, half_heights).map_err(core_err_to_js)?;
        let inner = GTreeOverlapRemoval::<f32>::new(extents, cfg).map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    /// Constructs a `GTreeOverlapRemoval` solver with uniform square `radii`.
    ///
    /// When `options.compactTMax` is set, it must satisfy `compactTMax > 1.0` (`null`/`undefined`
    /// disables compact expansion capping; values `<= 1.0` throw `Error`).
    #[wasm_bindgen(js_name = fromRadii)]
    pub fn from_radii(radii: &[f32], options: &JsValue) -> Result<JsGTreeOverlapRemoval, JsValue> {
        let cfg = parse_gtree_config(options, "GTreeOverlapRemoval.fromRadii")?;
        let inner = GTreeOverlapRemoval::<f32>::from_radii(radii, cfg).map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    /// Executes one GTree overlap removal pass on `layout` in place.
    pub fn step(&mut self, layout: &mut JsLayout2d) -> Result<SolverStatus, JsValue> {
        step_layout_in_place(&mut self.inner, layout)
    }

    /// Executes up to `steps` GTree overlap removal passes on `layout` in place.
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
            "GTreeOverlapRemoval::run_steps",
        )
    }

    /// Runs GTree overlap removal until `0` overlaps remain or `maxIterations` is reached.
    pub fn run(&mut self, layout: &mut JsLayout2d) -> Result<SolverStatus, JsValue> {
        run_layout_in_place(
            self.inner.num_nodes(),
            &mut self.inner,
            layout,
            "GTreeOverlapRemoval::run",
        )
    }

    /// Returns the number of overlapping rectangle pairs remaining after the most recent step.
    #[wasm_bindgen(getter, js_name = lastOverlapCount)]
    pub fn last_overlap_count(&self) -> usize {
        self.inner.last_overlap_count()
    }

    /// Returns the solver lifecycle status (`SolverStatus`).
    #[wasm_bindgen(getter)]
    pub fn status(&self) -> SolverStatus {
        self.inner.status().into()
    }

    /// Returns the number of passes executed so far.
    #[wasm_bindgen(getter)]
    pub fn iteration(&self) -> usize {
        self.inner.iteration()
    }

    /// Returns the maximum scheduled passes (`maxIterations`).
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

fn parse_forbid_config(options: &JsValue, ctx: &str) -> Result<ForbidConfig, JsValue> {
    let mut cfg = ForbidConfig::default();
    if check_options_arg(options, ctx)? {
        if let Some(v) = opt_enum_prop::<JsForbidVariant>(options, "variant", ctx)? {
            cfg.variant = v.into();
        }
        cfg.max_scale_iters = opt_usize_prop(options, "maxScaleIters", cfg.max_scale_iters)?;
        cfg.sgd_iterations = opt_usize_prop(options, "sgdIterations", cfg.sgd_iterations)?;
        cfg.sparse_k = opt_usize_prop(options, "sparseK", cfg.sparse_k)?;
        cfg.overlap_weight_k = opt_f64_prop(options, "overlapWeightK", cfg.overlap_weight_k)?;
        cfg.scale_step = opt_f64_prop(options, "scaleStep", cfg.scale_step)?;
        cfg.padding = opt_f64_prop(options, "padding", cfg.padding)?;
        cfg.min_edge_dist = opt_f64_prop(options, "minEdgeDist", cfg.min_edge_dist)?;
        cfg.min_target_dist = opt_f64_prop(options, "minTargetDist", cfg.min_target_dist)?;
        cfg.sgd2_eps = opt_f64_prop(options, "sgd2Eps", cfg.sgd2_eps)?;
        cfg.seed = opt_seed_prop_with_default(options, cfg.seed)?;
    }
    cfg.validate().map_err(core_err_to_js)?;
    Ok(cfg)
}

/// Cooperative FORBID / FORBID' / SparseFORBID overlap removal solver (`f32`).
#[wasm_bindgen(js_name = ForbidOverlapRemoval)]
#[derive(Debug, Clone)]
pub struct JsForbidOverlapRemoval {
    inner: ForbidOverlapRemoval<f32>,
}

#[wasm_bindgen(js_class = ForbidOverlapRemoval)]
impl JsForbidOverlapRemoval {
    /// Constructs a `ForbidOverlapRemoval` solver from per-node `halfWidths` and `halfHeights`.
    #[wasm_bindgen(constructor)]
    pub fn new(
        half_widths: &[f32],
        half_heights: &[f32],
        options: &JsValue,
    ) -> Result<JsForbidOverlapRemoval, JsValue> {
        let cfg = parse_forbid_config(options, "ForbidOverlapRemoval")?;
        let extents = NodeExtents2d::new(half_widths, half_heights).map_err(core_err_to_js)?;
        let inner = ForbidOverlapRemoval::<f32>::new(extents, cfg).map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    /// Constructs a `ForbidOverlapRemoval` solver with uniform square `radii`.
    #[wasm_bindgen(js_name = fromRadii)]
    pub fn from_radii(radii: &[f32], options: &JsValue) -> Result<JsForbidOverlapRemoval, JsValue> {
        let cfg = parse_forbid_config(options, "ForbidOverlapRemoval.fromRadii")?;
        let inner = ForbidOverlapRemoval::<f32>::from_radii(radii, cfg).map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    /// Executes one FORBID scaling + SGD round on `layout` in place.
    pub fn step(&mut self, layout: &mut JsLayout2d) -> Result<SolverStatus, JsValue> {
        step_layout_in_place(&mut self.inner, layout)
    }

    /// Executes up to `steps` FORBID rounds on `layout` in place.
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
            "ForbidOverlapRemoval::run_steps",
        )
    }

    /// Runs FORBID overlap removal until `0` overlaps remain or `maxScaleIters` is reached.
    pub fn run(&mut self, layout: &mut JsLayout2d) -> Result<SolverStatus, JsValue> {
        run_layout_in_place(
            self.inner.num_nodes(),
            &mut self.inner,
            layout,
            "ForbidOverlapRemoval::run",
        )
    }

    /// Returns the number of overlapping rectangle pairs remaining after the most recent step.
    #[wasm_bindgen(getter, js_name = lastOverlapCount)]
    pub fn last_overlap_count(&self) -> usize {
        self.inner.last_overlap_count()
    }

    /// Returns the solver lifecycle status (`SolverStatus`).
    #[wasm_bindgen(getter)]
    pub fn status(&self) -> SolverStatus {
        self.inner.status().into()
    }

    /// Returns the number of scaling rounds executed so far.
    #[wasm_bindgen(getter)]
    pub fn iteration(&self) -> usize {
        self.inner.iteration()
    }

    /// Returns the maximum scheduled scaling rounds (`maxScaleIters`).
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

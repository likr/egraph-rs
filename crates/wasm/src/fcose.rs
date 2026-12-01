//! WebAssembly bindings for Balcı & Doğrusöz (2022) Fast Compound Spring Embedder
//! (`FcoseDraftGenerator` and `FcoseSolver`, `f32`).

use egraph::core::LayoutGenerator;
use egraph::layout::{FcoseConfig, FcoseConstraints, FcoseDraftGenerator, FcoseSolver};
use wasm_bindgen::prelude::*;

use crate::compound_options::{
    compound_bounds_to_js, f64_to_f32_checked, opt_f32_prop, parse_compound_bounds,
    parse_compound_hierarchy,
};
use crate::csr_graph::JsGraph;
use crate::enums::{
    CoseRepulsionBackend as JsCoseRepulsionBackend, FcoseQuality as JsFcoseQuality, SolverStatus,
};
use crate::js_convert::{
    core_err_to_js, invalid_input_err, parse_non_negative_u32, parse_u32_sequence,
};
use crate::js_options::{
    check_options_arg, get_prop, is_plain_js_object, opt_bool_prop, opt_enum_prop,
    opt_seed_prop_with_default, opt_usize_prop,
};
use crate::layout_buffers::JsLayout2d;
use crate::solver_runner::{run_layout_in_place, run_steps_layout_in_place, step_layout_in_place};

fn parse_fixed_item(item: &JsValue) -> Result<(u32, f32, f32), JsValue> {
    if is_plain_js_object(item) {
        let node_v = get_prop(item, "node")?;
        let x_v = get_prop(item, "x")?;
        let y_v = get_prop(item, "y")?;
        let node = parse_non_negative_u32(
            node_v
                .as_f64()
                .ok_or_else(|| invalid_input_err("fixed.node must be a non-negative integer"))?,
            "fixed.node",
        )?;
        let xf = f64_to_f32_checked(
            x_v.as_f64()
                .ok_or_else(|| invalid_input_err("fixed.x must be a number"))?,
            "fixed.x",
        )?;
        let yf = f64_to_f32_checked(
            y_v.as_f64()
                .ok_or_else(|| invalid_input_err("fixed.y must be a number"))?,
            "fixed.y",
        )?;
        return Ok((node, xf, yf));
    }
    if js_sys::Array::is_array(item) {
        let arr: &js_sys::Array = wasm_bindgen::JsCast::unchecked_ref(item);
        if arr.length() != 3 {
            return Err(invalid_input_err(
                "fixed entry tuple must have length 3: [node, x, y]",
            ));
        }
        let node = parse_non_negative_u32(
            arr.get(0)
                .as_f64()
                .ok_or_else(|| invalid_input_err("fixed[0] (node) must be an integer"))?,
            "fixed.node",
        )?;
        let xf = f64_to_f32_checked(
            arr.get(1)
                .as_f64()
                .ok_or_else(|| invalid_input_err("fixed[1] (x) must be a number"))?,
            "fixed.x",
        )?;
        let yf = f64_to_f32_checked(
            arr.get(2)
                .as_f64()
                .ok_or_else(|| invalid_input_err("fixed[2] (y) must be a number"))?,
            "fixed.y",
        )?;
        return Ok((node, xf, yf));
    }
    Err(invalid_input_err(
        "fixed entries must be [node, x, y] tuples or { node, x, y } objects",
    ))
}

fn parse_relative_item(item: &JsValue, ctx: &str) -> Result<(u32, u32, f32), JsValue> {
    if is_plain_js_object(item) {
        let u_v = get_prop(item, "u")?;
        let v_v = get_prop(item, "v")?;
        let (u_val, v_val) = if !u_v.is_undefined() && !v_v.is_undefined() {
            (u_v, v_v)
        } else {
            let l_v = get_prop(item, "left")?;
            let r_v = get_prop(item, "right")?;
            if !l_v.is_undefined() && !r_v.is_undefined() {
                (l_v, r_v)
            } else {
                (get_prop(item, "top")?, get_prop(item, "bottom")?)
            }
        };
        let gap_v = get_prop(item, "gap")?;
        let u = parse_non_negative_u32(
            u_val
                .as_f64()
                .ok_or_else(|| invalid_input_err(format!("{ctx}.u must be an integer")))?,
            "u",
        )?;
        let v = parse_non_negative_u32(
            v_val
                .as_f64()
                .ok_or_else(|| invalid_input_err(format!("{ctx}.v must be an integer")))?,
            "v",
        )?;
        let gap = f64_to_f32_checked(
            gap_v
                .as_f64()
                .ok_or_else(|| invalid_input_err(format!("{ctx}.gap must be a number")))?,
            ctx,
        )?;
        return Ok((u, v, gap));
    }
    if js_sys::Array::is_array(item) {
        let arr: &js_sys::Array = wasm_bindgen::JsCast::unchecked_ref(item);
        if arr.length() != 3 {
            return Err(invalid_input_err(format!(
                "{ctx} entry tuple must have length 3: [u, v, gap]"
            )));
        }
        let u = parse_non_negative_u32(
            arr.get(0)
                .as_f64()
                .ok_or_else(|| invalid_input_err(format!("{ctx}[0] (u) must be an integer")))?,
            "u",
        )?;
        let v = parse_non_negative_u32(
            arr.get(1)
                .as_f64()
                .ok_or_else(|| invalid_input_err(format!("{ctx}[1] (v) must be an integer")))?,
            "v",
        )?;
        let gap = f64_to_f32_checked(
            arr.get(2)
                .as_f64()
                .ok_or_else(|| invalid_input_err(format!("{ctx}[2] (gap) must be a number")))?,
            ctx,
        )?;
        return Ok((u, v, gap));
    }
    Err(invalid_input_err(format!(
        "{ctx} entries must be [u, v, gap] tuples or {{ u, v, gap }} objects"
    )))
}

fn parse_alignment_groups(val: &JsValue, ctx: &str) -> Result<Vec<Vec<u32>>, JsValue> {
    if val.is_undefined() || val.is_null() {
        return Ok(Vec::new());
    }
    if val.is_string() || !val.is_object() {
        return Err(invalid_input_err(format!(
            "{ctx} must be an array of node-index arrays"
        )));
    }
    let iter = js_sys::try_iter(val)
        .map_err(|err| invalid_input_err(format!("failed to iterate {ctx}: {err:?}")))?
        .ok_or_else(|| invalid_input_err(format!("{ctx} must be an array of node-index arrays")))?;
    let mut groups = Vec::new();
    for item_res in iter {
        let item =
            item_res.map_err(|err| invalid_input_err(format!("failed to read {ctx}: {err:?}")))?;
        groups.push(parse_u32_sequence(&item, ctx)?);
    }
    Ok(groups)
}

fn parse_fcose_constraints(
    options: &JsValue,
    has_opts: bool,
    ctx: &str,
) -> Result<FcoseConstraints<f32>, JsValue> {
    let mut constraints = FcoseConstraints::<f32>::new();
    if !has_opts {
        return Ok(constraints);
    }
    let nested = get_prop(options, "constraints")?;
    let src = if nested.is_undefined() || nested.is_null() {
        options
    } else if is_plain_js_object(&nested) {
        &nested
    } else {
        return Err(invalid_input_err(format!(
            "{ctx}: options.constraints must be a plain object, null, or undefined"
        )));
    };

    let fixed_val = get_prop(src, "fixed")?;
    if !fixed_val.is_undefined() && !fixed_val.is_null() {
        if fixed_val.is_string() || !fixed_val.is_object() {
            return Err(invalid_input_err("constraints.fixed must be an array"));
        }
        let iter = js_sys::try_iter(&fixed_val)
            .map_err(|err| invalid_input_err(format!("failed to iterate fixed: {err:?}")))?
            .ok_or_else(|| invalid_input_err("constraints.fixed must be an array"))?;
        let mut list = Vec::new();
        for item_res in iter {
            let item = item_res
                .map_err(|err| invalid_input_err(format!("failed to read fixed: {err:?}")))?;
            list.push(parse_fixed_item(&item)?);
        }
        constraints = constraints.with_fixed(&list);
    }

    let h_align = parse_alignment_groups(
        &get_prop(src, "horizontalAlignments")?,
        "horizontalAlignments",
    )?;
    if !h_align.is_empty() {
        constraints = constraints.with_horizontal_alignments(&h_align);
    }

    let v_align =
        parse_alignment_groups(&get_prop(src, "verticalAlignments")?, "verticalAlignments")?;
    if !v_align.is_empty() {
        constraints = constraints.with_vertical_alignments(&v_align);
    }

    for (key, is_horiz) in [("relativeHorizontal", true), ("relativeVertical", false)] {
        let rel_val = get_prop(src, key)?;
        if !rel_val.is_undefined() && !rel_val.is_null() {
            if rel_val.is_string() || !rel_val.is_object() {
                return Err(invalid_input_err(format!("{key} must be an array")));
            }
            let iter = js_sys::try_iter(&rel_val)
                .map_err(|err| invalid_input_err(format!("failed to iterate {key}: {err:?}")))?
                .ok_or_else(|| invalid_input_err(format!("{key} must be an array")))?;
            let mut list = Vec::new();
            for item_res in iter {
                let item = item_res
                    .map_err(|err| invalid_input_err(format!("failed to read {key}: {err:?}")))?;
                list.push(parse_relative_item(&item, key)?);
            }
            constraints = if is_horiz {
                constraints.with_relative_horizontal(&list)
            } else {
                constraints.with_relative_vertical(&list)
            };
        }
    }

    Ok(constraints)
}

fn parse_fcose_config(
    options: &JsValue,
    has_opts: bool,
    ctx: &str,
) -> Result<FcoseConfig<f32>, JsValue> {
    let mut cfg = if has_opts {
        match opt_enum_prop::<JsFcoseQuality>(options, "quality", ctx)? {
            Some(q) => FcoseConfig::<f32>::from_quality(q.into()),
            None => FcoseConfig::<f32>::default(),
        }
    } else {
        FcoseConfig::<f32>::default()
    };

    if has_opts {
        cfg.seed = opt_seed_prop_with_default(options, cfg.seed)?;
        cfg.max_iterations = opt_usize_prop(options, "maxIterations", cfg.max_iterations)?;
        cfg.sampling_size = opt_usize_prop(options, "samplingSize", cfg.sampling_size)?;
        cfg.use_spectral_init = opt_bool_prop(options, "useSpectralInit", cfg.use_spectral_init)?;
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
        cfg.phase3_temperature_factor = opt_f32_prop(
            options,
            "phase3TemperatureFactor",
            cfg.phase3_temperature_factor,
        )?;
        cfg.cooling_factor = opt_f32_prop(options, "coolingFactor", cfg.cooling_factor)?;
        cfg.convergence_threshold =
            opt_f32_prop(options, "convergenceThreshold", cfg.convergence_threshold)?;
        cfg.max_displacement = opt_f32_prop(options, "maxDisplacement", cfg.max_displacement)?;
        if let Some(backend) =
            opt_enum_prop::<JsCoseRepulsionBackend>(options, "repulsionBackend", ctx)?
        {
            cfg.repulsion_backend = backend.into();
        }
    }
    cfg.validate().map_err(core_err_to_js)?;
    Ok(cfg)
}

/// One-shot Balcı & Doğrusöz (2022) `fCoSE` Phase I spectral draft + Phase II constraint
/// alignment generator (`f32`).
#[wasm_bindgen(js_name = FcoseDraftGenerator)]
#[derive(Debug, Clone)]
pub struct JsFcoseDraftGenerator {
    inner: FcoseDraftGenerator<f32>,
}

#[wasm_bindgen(js_class = FcoseDraftGenerator)]
impl JsFcoseDraftGenerator {
    /// Constructs a validated `FcoseDraftGenerator` from `graph` and optional `FcoseOptions`.
    #[wasm_bindgen(constructor)]
    pub fn new(graph: &JsGraph, options: &JsValue) -> Result<JsFcoseDraftGenerator, JsValue> {
        let has_opts = check_options_arg(options, "FcoseDraftGenerator")?;
        let cfg = parse_fcose_config(options, has_opts, "FcoseDraftGenerator")?;
        let hierarchy = parse_compound_hierarchy(graph.inner(), options, has_opts)?;
        let bounds = parse_compound_bounds(graph.inner().num_nodes(), options, has_opts)?;
        let constraints = parse_fcose_constraints(options, has_opts, "FcoseDraftGenerator")?;
        let inner =
            FcoseDraftGenerator::<f32>::new(graph.inner(), hierarchy, bounds, constraints, cfg)
                .map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    /// Generates the Phase I + Phase II constrained draft `Layout2d`.
    pub fn generate(&mut self) -> Result<JsLayout2d, JsValue> {
        let layout = self.inner.generate().map_err(core_err_to_js)?;
        Ok(JsLayout2d::from_layout2d(&layout))
    }

    /// Returns the most recently computed per-node bounding rectangles.
    #[wasm_bindgen(js_name = compoundBounds)]
    pub fn compound_bounds(&self) -> Result<js_sys::Array, JsValue> {
        compound_bounds_to_js(self.inner.compound_bounds())
    }

    /// Returns the expected vertex count.
    #[wasm_bindgen(getter, js_name = numNodes)]
    pub fn num_nodes(&self) -> usize {
        self.inner.num_nodes()
    }
}

/// Cooperative Balcı & Doğrusöz (2022) Fast Compound Spring Embedder (`fCoSE`) solver (`f32`).
#[wasm_bindgen(js_name = FcoseSolver)]
#[derive(Debug, Clone)]
pub struct JsFcoseSolver {
    inner: FcoseSolver<f32>,
}

#[wasm_bindgen(js_class = FcoseSolver)]
impl JsFcoseSolver {
    /// Constructs an `FcoseSolver` from `graph` and optional `FcoseOptions`.
    #[wasm_bindgen(constructor)]
    pub fn new(graph: &JsGraph, options: &JsValue) -> Result<JsFcoseSolver, JsValue> {
        let has_opts = check_options_arg(options, "FcoseSolver")?;
        let cfg = parse_fcose_config(options, has_opts, "FcoseSolver")?;
        let hierarchy = parse_compound_hierarchy(graph.inner(), options, has_opts)?;
        let bounds = parse_compound_bounds(graph.inner().num_nodes(), options, has_opts)?;
        let constraints = parse_fcose_constraints(options, has_opts, "FcoseSolver")?;
        let inner = FcoseSolver::<f32>::new(graph.inner(), hierarchy, bounds, constraints, cfg)
            .map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    /// Executes one Phase III constrained `fCoSE` iteration on `layout` in place.
    pub fn step(&mut self, layout: &mut JsLayout2d) -> Result<SolverStatus, JsValue> {
        step_layout_in_place(&mut self.inner, layout)
    }

    /// Executes up to `steps` Phase III constrained `fCoSE` iterations on `layout` in place.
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
            "FcoseSolver::run_steps",
        )
    }

    /// Runs Phase III constrained `fCoSE` optimization to completion on `layout` in place.
    pub fn run(&mut self, layout: &mut JsLayout2d) -> Result<SolverStatus, JsValue> {
        run_layout_in_place(
            self.inner.num_nodes(),
            &mut self.inner,
            layout,
            "FcoseSolver::run",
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

    /// Returns the number of Phase III iterations executed so far.
    #[wasm_bindgen(getter)]
    pub fn iteration(&self) -> usize {
        self.inner.iteration()
    }

    /// Returns the scheduled maximum Phase III iteration budget (`maxIterations`).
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

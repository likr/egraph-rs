//! Separation constraints, VPSC projection, cycle removal, and hierarchical layering bindings.

use egraph::core::{CoreError, Graph, NodeExtents2d};
use egraph::layout::{
    ConstraintProjector, LayeringMethod, SeparationConstraint, assign_layers, cycle_edges,
    generate_layered_constraints, project_clustered_rectangle_no_overlap_2d,
    project_rectangle_no_overlap_2d, remove_cycles, transitive_reduction,
};
use wasm_bindgen::prelude::*;

use crate::csr_graph::JsGraph;
use crate::enums::{LayeringMethod as JsLayeringMethod, LayoutAxis};
use crate::js_convert::{core_err_to_js, ffi_err_to_js, invalid_input_err, parse_non_negative_u32};
use crate::js_options::{
    check_options_arg, get_prop, is_plain_js_object, opt_enum_prop, opt_f64_prop, req_enum,
};
use crate::layout_buffers::JsLayout2d;

/// One-dimensional separation constraint enforcing `coord[left] + gap <= coord[right]`.
#[wasm_bindgen(js_name = SeparationConstraint)]
#[derive(Debug, Clone, PartialEq)]
pub struct JsSeparationConstraint {
    inner: SeparationConstraint<f32>,
}

#[wasm_bindgen(js_class = SeparationConstraint)]
impl JsSeparationConstraint {
    /// Creates a new `SeparationConstraint(left, right, gap)`.
    #[wasm_bindgen(constructor)]
    pub fn new(left: f64, right: f64, gap: f32) -> Result<JsSeparationConstraint, JsValue> {
        let l = parse_non_negative_u32(left, "left")?;
        let r = parse_non_negative_u32(right, "right")?;
        if !gap.is_finite() {
            return Err(core_err_to_js(CoreError::non_finite(
                "SeparationConstraint::gap",
            )));
        }
        let inner = SeparationConstraint::new(l, r, gap).map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    /// Returns the constrained left vertex index.
    #[wasm_bindgen(getter)]
    pub fn left(&self) -> u32 {
        self.inner.left
    }

    /// Returns the constrained right vertex index.
    #[wasm_bindgen(getter)]
    pub fn right(&self) -> u32 {
        self.inner.right
    }

    /// Returns the required minimum separation gap.
    #[wasm_bindgen(getter)]
    pub fn gap(&self) -> f32 {
        self.inner.gap
    }
}

fn parse_constraints(constraints: &JsValue) -> Result<Vec<SeparationConstraint<f32>>, JsValue> {
    if constraints.is_null()
        || constraints.is_undefined()
        || constraints.is_string()
        || !constraints.is_object()
    {
        return Err(invalid_input_err(
            "constraints must be an array or iterable of SeparationConstraint objects",
        ));
    }
    let iter = js_sys::try_iter(constraints)
        .map_err(|err| invalid_input_err(format!("failed to iterate constraints: {err:?}")))?
        .ok_or_else(|| {
            invalid_input_err("constraints must be an array or iterable of SeparationConstraint")
        })?;
    let mut out = Vec::new();
    for item_res in iter {
        let item = item_res
            .map_err(|err| invalid_input_err(format!("failed to read constraint item: {err:?}")))?;
        if item.is_null() || !item.is_object() {
            return Err(invalid_input_err(
                "each constraint entry must be a SeparationConstraint or { left, right, gap } object",
            ));
        }
        let left_val = get_prop(&item, "left")?;
        let right_val = get_prop(&item, "right")?;
        let gap_val = get_prop(&item, "gap")?;

        let left_f64 = left_val
            .as_f64()
            .ok_or_else(|| invalid_input_err("constraint.left must be a non-negative integer"))?;
        let right_f64 = right_val
            .as_f64()
            .ok_or_else(|| invalid_input_err("constraint.right must be a non-negative integer"))?;
        let gap_f64 = gap_val
            .as_f64()
            .ok_or_else(|| invalid_input_err("constraint.gap must be a finite number"))?;

        let left = parse_non_negative_u32(left_f64, "constraint.left")?;
        let right = parse_non_negative_u32(right_f64, "constraint.right")?;
        let gap = gap_f64 as f32;
        if !gap.is_finite() {
            return Err(core_err_to_js(CoreError::non_finite("constraint.gap")));
        }
        out.push(SeparationConstraint::new(left, right, gap).map_err(core_err_to_js)?);
    }
    Ok(out)
}

fn parse_axis(axis: &JsValue) -> Result<usize, JsValue> {
    let parsed = req_enum::<LayoutAxis>(axis, "projectLayoutAxis.axis")?;
    Ok(parsed as usize)
}

fn build_constraint_projector(
    num_nodes: usize,
    options: &JsValue,
    ctx: &str,
) -> Result<ConstraintProjector<f32>, JsValue> {
    let mut projector = ConstraintProjector::<f32>::new(num_nodes);
    if check_options_arg(options, ctx)? {
        let violation_tol = opt_f64_prop(options, "violationTol", projector.violation_tol())?;
        let split_lm_tol = opt_f64_prop(options, "splitLmTol", projector.split_lm_tol())?;
        projector
            .set_violation_tol(violation_tol)
            .map_err(core_err_to_js)?;
        projector
            .set_split_lm_tol(split_lm_tol)
            .map_err(core_err_to_js)?;
    }
    projector.validate().map_err(core_err_to_js)?;
    Ok(projector)
}

/// Projects `coords` (`Float32Array`) in place onto the feasible region defined by `constraints`.
#[wasm_bindgen(js_name = project1d)]
pub fn js_project_1d(
    coords: &mut [f32],
    constraints: &JsValue,
    options: &JsValue,
) -> Result<(), JsValue> {
    let parsed = parse_constraints(constraints)?;
    let mut projector = build_constraint_projector(coords.len(), options, "project1d")?;
    projector
        .project_1d(coords, &parsed)
        .map_err(core_err_to_js)
}

/// Projects axis `axis` (`0` / `"x"` or `1` / `"y"`) of `layout` in place onto `constraints`.
#[wasm_bindgen(js_name = projectLayoutAxis)]
pub fn js_project_layout_axis(
    layout: &mut JsLayout2d,
    axis: &JsValue,
    constraints: &JsValue,
    options: &JsValue,
) -> Result<(), JsValue> {
    let axis_idx = parse_axis(axis)?;
    let parsed = parse_constraints(constraints)?;
    let mut projector = build_constraint_projector(layout.len(), options, "projectLayoutAxis")?;
    let mut soa = layout.inner().to_layout2d();
    projector
        .project_layout_axis(&mut soa, axis_idx, &parsed)
        .map_err(core_err_to_js)?;
    layout
        .inner_mut()
        .copy_from_layout2d(&soa)
        .map_err(ffi_err_to_js)?;
    Ok(())
}

/// Generates hierarchical separation constraints `y[u] + gap <= y[v]` for directed edges
/// `(u, v)` spanning `layers[u] < layers[v]`.
#[wasm_bindgen(js_name = generateLayeredConstraints)]
pub fn js_generate_layered_constraints(
    graph: &JsGraph,
    layers: &[u32],
    min_layer_distance: Option<f32>,
) -> Result<Vec<JsSeparationConstraint>, JsValue> {
    let dist = min_layer_distance.unwrap_or(1.0);
    let raw = generate_layered_constraints(graph.inner(), layers, dist).map_err(core_err_to_js)?;
    Ok(raw
        .into_iter()
        .map(|inner| JsSeparationConstraint { inner })
        .collect())
}

/// Projects 2D rectangle positions in `layout` in place to eliminate all axis-aligned overlaps
/// while minimizing quadratic coordinate displacement.
#[wasm_bindgen(js_name = projectRectangleNoOverlap2d)]
pub fn js_project_rectangle_no_overlap_2d(
    layout: &mut JsLayout2d,
    half_widths: &[f32],
    half_heights: &[f32],
) -> Result<(), JsValue> {
    let extents = NodeExtents2d::new(half_widths, half_heights).map_err(core_err_to_js)?;
    let mut soa = layout.inner().to_layout2d();
    project_rectangle_no_overlap_2d(&mut soa, extents).map_err(core_err_to_js)?;
    layout
        .inner_mut()
        .copy_from_layout2d(&soa)
        .map_err(ffi_err_to_js)?;
    Ok(())
}

/// One-shot post-processing pass that eliminates overlaps between axis-aligned cluster bounding
/// boxes via rigid AABB VPSC in `layout` in place while preserving relative coordinates within
/// each cluster.
///
/// Note: This rigid AABB VPSC pass is distinct from Dwyer et al. (2006) iterative constrained
/// stress minimization (`IPSep-CoLa`).
#[wasm_bindgen(js_name = projectClusteredRectangleNoOverlap2d)]
pub fn js_project_clustered_rectangle_no_overlap_2d(
    layout: &mut JsLayout2d,
    labels: &[u32],
    half_widths: &[f32],
    half_heights: &[f32],
) -> Result<(), JsValue> {
    let extents = NodeExtents2d::new(half_widths, half_heights).map_err(core_err_to_js)?;
    let mut soa = layout.inner().to_layout2d();
    project_clustered_rectangle_no_overlap_2d(&mut soa, labels, extents).map_err(core_err_to_js)?;
    layout
        .inner_mut()
        .copy_from_layout2d(&soa)
        .map_err(ffi_err_to_js)?;
    Ok(())
}

fn csr_unit_to_f32(unit: &Graph<()>) -> Result<Graph<f32>, JsValue> {
    Graph::<f32>::from_csr(
        unit.indptr(),
        unit.indices(),
        None,
        unit.is_directed(),
        false,
    )
    .map_err(core_err_to_js)
}

/// Computes the exact transitive reduction of a directed acyclic `Graph`.
#[wasm_bindgen(js_name = transitiveReduction)]
pub fn js_transitive_reduction(graph: &JsGraph) -> Result<JsGraph, JsValue> {
    let reduced = transitive_reduction(graph.inner()).map_err(core_err_to_js)?;
    Ok(JsGraph::from_inner(csr_unit_to_f32(&reduced)?))
}

fn parse_layering_method(method_or_options: &JsValue) -> Result<LayeringMethod, JsValue> {
    if method_or_options.is_undefined() || method_or_options.is_null() {
        return Ok(LayeringMethod::LongestPath);
    }
    if is_plain_js_object(method_or_options) {
        return Ok(
            opt_enum_prop::<JsLayeringMethod>(method_or_options, "method", "assignLayers")?
                .unwrap_or(JsLayeringMethod::LongestPath)
                .into(),
        );
    }
    req_enum::<JsLayeringMethod>(method_or_options, "assignLayers.method").map(Into::into)
}

/// Identifies back-edges `(u, v)` whose reversal eliminates all directed cycles in `graph`,
/// returned as a flat interleaved `[u0, v0, u1, v1, ...]` `Uint32Array`.
#[wasm_bindgen(js_name = cycleEdges)]
pub fn js_cycle_edges(graph: &JsGraph) -> Result<Vec<u32>, JsValue> {
    let pairs = cycle_edges(graph.inner()).map_err(core_err_to_js)?;
    let mut flat = Vec::with_capacity(pairs.len() * 2);
    for (u, v) in pairs {
        flat.push(u);
        flat.push(v);
    }
    Ok(flat)
}

/// Constructs a directed acyclic `Graph` by reversing cycle-closing back-edges.
#[wasm_bindgen(js_name = removeCycles)]
pub fn js_remove_cycles(graph: &JsGraph) -> Result<JsGraph, JsValue> {
    let dag = remove_cycles(graph.inner()).map_err(core_err_to_js)?;
    Ok(JsGraph::from_inner(csr_unit_to_f32(&dag)?))
}

/// Assigns hierarchical layers (`0, 1, ...`) to all vertices of a directed `Graph`.
#[wasm_bindgen(js_name = assignLayers)]
pub fn js_assign_layers(graph: &JsGraph, method: &JsValue) -> Result<Vec<u32>, JsValue> {
    let m = parse_layering_method(method)?;
    assign_layers(graph.inner(), m).map_err(core_err_to_js)
}

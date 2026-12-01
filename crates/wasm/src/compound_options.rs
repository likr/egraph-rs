//! Shared compound-graph hierarchy, bounds, and cluster-parent augmentation helpers
//! for `CoseSolver`, `FcoseDraftGenerator`, and `FcoseSolver`.

use egraph::core::Graph;
use egraph::layout::{
    CompoundHierarchy, CompoundNodeBounds, CompoundRect, augment_graph_with_cluster_parents,
};
use wasm_bindgen::{JsCast, prelude::*};

use crate::csr_graph::JsGraph;
use crate::js_convert::{
    core_err_to_js, invalid_input_err, non_finite_err, parse_optional_f32_sequence,
    parse_u32_sequence, set_f64_prop, set_js_prop,
};
use crate::js_options::get_prop;

const DEFAULT_NODE_WIDTH: f64 = 30.0;
const DEFAULT_NODE_HEIGHT: f64 = 30.0;
const DEFAULT_PADDING: f64 = 10.0;

pub(crate) fn f64_to_f32_checked(val: f64, ctx: &str) -> Result<f32, JsValue> {
    let f = val as f32;
    if val.is_finite() && !f.is_finite() {
        return Err(non_finite_err(format!("{ctx} value {val} overflows f32")));
    }
    Ok(f)
}

pub(crate) fn opt_f32_prop(obj: &JsValue, key: &str, default: f32) -> Result<f32, JsValue> {
    let val = get_prop(obj, key)?;
    if val.is_undefined() || val.is_null() {
        return Ok(default);
    }
    let num = val
        .as_f64()
        .ok_or_else(|| invalid_input_err(format!("options.{key} must be a number")))?;
    f64_to_f32_checked(num, key)
}

pub(crate) fn parse_optional_parents(
    val: &JsValue,
    name: &str,
) -> Result<Option<Vec<Option<u32>>>, JsValue> {
    if val.is_undefined() || val.is_null() {
        return Ok(None);
    }
    if let Some(arr) = val.dyn_ref::<js_sys::Int32Array>() {
        let mut out = Vec::with_capacity(arr.length() as usize);
        for v in arr.to_vec() {
            if v == -1 {
                out.push(None);
            } else if v < -1 {
                return Err(invalid_input_err(format!(
                    "{name} entries must be -1 (root) or >= 0, got {v}"
                )));
            } else {
                out.push(Some(v as u32));
            }
        }
        return Ok(Some(out));
    }
    if let Some(arr) = val.dyn_ref::<js_sys::Uint32Array>() {
        let out = arr
            .to_vec()
            .into_iter()
            .map(|v| if v == u32::MAX { None } else { Some(v) })
            .collect();
        return Ok(Some(out));
    }
    if val.is_string() || !val.is_object() {
        return Err(invalid_input_err(format!(
            "{name} must be an Int32Array or array of integer | null"
        )));
    }
    let iter = js_sys::try_iter(val)
        .map_err(|err| invalid_input_err(format!("failed to iterate {name}: {err:?}")))?
        .ok_or_else(|| {
            invalid_input_err(format!(
                "{name} must be an Int32Array or array of integer | null"
            ))
        })?;
    let mut out = Vec::new();
    for item_res in iter {
        let item =
            item_res.map_err(|err| invalid_input_err(format!("failed to read {name}: {err:?}")))?;
        if item.is_null() || item.is_undefined() {
            out.push(None);
            continue;
        }
        let num = item
            .as_f64()
            .ok_or_else(|| invalid_input_err(format!("{name} entries must be integer or null")))?;
        if !num.is_finite() || num.fract() != 0.0 || num < -1.0 || num > (u32::MAX as f64) {
            return Err(invalid_input_err(format!(
                "{name} entries must be -1, null, or integer in [0, u32::MAX], got {num}"
            )));
        }
        if num == -1.0 {
            out.push(None);
        } else {
            out.push(Some(num as u32));
        }
    }
    Ok(Some(out))
}

pub(crate) fn parse_optional_compound_flags(
    val: &JsValue,
    name: &str,
) -> Result<Option<Vec<bool>>, JsValue> {
    if val.is_undefined() || val.is_null() {
        return Ok(None);
    }
    if let Some(arr) = val.dyn_ref::<js_sys::Uint8Array>() {
        return Ok(Some(arr.to_vec().into_iter().map(|b| b != 0).collect()));
    }
    if val.is_string() || !val.is_object() {
        return Err(invalid_input_err(format!(
            "{name} must be a boolean[] or Uint8Array"
        )));
    }
    let iter = js_sys::try_iter(val)
        .map_err(|err| invalid_input_err(format!("failed to iterate {name}: {err:?}")))?
        .ok_or_else(|| invalid_input_err(format!("{name} must be a boolean[] or Uint8Array")))?;
    let mut out = Vec::new();
    for item_res in iter {
        let item =
            item_res.map_err(|err| invalid_input_err(format!("failed to read {name}: {err:?}")))?;
        let b = item
            .as_bool()
            .ok_or_else(|| invalid_input_err(format!("{name} entries must be booleans")))?;
        out.push(b);
    }
    Ok(Some(out))
}

pub(crate) fn parse_compound_hierarchy(
    graph: &Graph<f32>,
    options: &JsValue,
    has_opts: bool,
) -> Result<CompoundHierarchy, JsValue> {
    if !has_opts {
        return Ok(CompoundHierarchy::flat(graph));
    }
    let parents = parse_optional_parents(&get_prop(options, "parents")?, "parents")?;
    let flags =
        parse_optional_compound_flags(&get_prop(options, "compoundFlags")?, "compoundFlags")?;

    match (parents, flags) {
        (Some(p), Some(f)) => {
            CompoundHierarchy::with_compound_flags(graph, &p, &f).map_err(core_err_to_js)
        }
        (None, Some(f)) => {
            let flat_parents = vec![None; graph.num_nodes()];
            CompoundHierarchy::with_compound_flags(graph, &flat_parents, &f).map_err(core_err_to_js)
        }
        (Some(p), None) => CompoundHierarchy::new(graph, &p).map_err(core_err_to_js),
        (None, None) => Ok(CompoundHierarchy::flat(graph)),
    }
}

pub(crate) fn parse_compound_bounds(
    num_nodes: usize,
    options: &JsValue,
    has_opts: bool,
) -> Result<CompoundNodeBounds<f32>, JsValue> {
    if !has_opts {
        return CompoundNodeBounds::uniform(
            num_nodes,
            DEFAULT_NODE_WIDTH as f32,
            DEFAULT_NODE_HEIGHT as f32,
        )
        .map_err(core_err_to_js);
    }

    let default_w = opt_f32_prop(options, "defaultNodeWidth", DEFAULT_NODE_WIDTH as f32)?;
    let default_h = opt_f32_prop(options, "defaultNodeHeight", DEFAULT_NODE_HEIGHT as f32)?;
    let widths = parse_optional_f32_sequence(&get_prop(options, "widths")?, "widths")?;
    let heights = parse_optional_f32_sequence(&get_prop(options, "heights")?, "heights")?;
    let padding = opt_f32_prop(options, "padding", DEFAULT_PADDING as f32)?;

    let mut bounds = match (widths, heights) {
        (Some(w), Some(h)) => CompoundNodeBounds::from_dimensions(&w, &h),
        (Some(w), None) => {
            let h = vec![default_h; num_nodes];
            CompoundNodeBounds::from_dimensions(&w, &h)
        }
        (None, Some(h)) => {
            let w = vec![default_w; num_nodes];
            CompoundNodeBounds::from_dimensions(&w, &h)
        }
        (None, None) => CompoundNodeBounds::uniform(num_nodes, default_w, default_h),
    }
    .map_err(core_err_to_js)?;

    bounds.set_padding(padding).map_err(core_err_to_js)?;
    Ok(bounds)
}

pub(crate) fn compound_bounds_to_js(rects: &[CompoundRect<f32>]) -> Result<js_sys::Array, JsValue> {
    let out = js_sys::Array::new_with_length(rects.len() as u32);
    for (idx, r) in rects.iter().enumerate() {
        let obj = js_sys::Object::new();
        set_f64_prop(&obj, "centerX", f64::from(r.center_x()))?;
        set_f64_prop(&obj, "centerY", f64::from(r.center_y()))?;
        set_f64_prop(&obj, "width", f64::from(r.width()))?;
        set_f64_prop(&obj, "height", f64::from(r.height()))?;
        set_f64_prop(&obj, "minX", f64::from(r.min_x()))?;
        set_f64_prop(&obj, "maxX", f64::from(r.max_x()))?;
        set_f64_prop(&obj, "minY", f64::from(r.min_y()))?;
        set_f64_prop(&obj, "maxY", f64::from(r.max_y()))?;
        out.set(idx as u32, obj.into());
    }
    Ok(out)
}

/// Appends one root-level compound parent node per distinct cluster ID in `clusterIds`
/// (in canonical first-appearance order) and returns `{ graph, parents }`.
#[wasm_bindgen(js_name = augmentGraphWithClusterParents)]
pub fn js_augment_graph_with_cluster_parents(
    graph: &JsGraph,
    cluster_ids: &JsValue,
) -> Result<JsValue, JsValue> {
    let parsed_clusters = parse_u32_sequence(cluster_ids, "clusterIds")?;
    let (out_graph, parents) = augment_graph_with_cluster_parents(graph.inner(), &parsed_clusters)
        .map_err(core_err_to_js)?;

    let mut parents_i32 = Vec::with_capacity(parents.len());
    for p_opt in parents {
        match p_opt {
            None => parents_i32.push(-1),
            Some(p) => {
                let p_i32 = i32::try_from(p)
                    .map_err(|_| invalid_input_err("augmented parent index exceeds Int32 range"))?;
                parents_i32.push(p_i32);
            }
        }
    }

    let obj = js_sys::Object::new();
    set_js_prop(&obj, "graph", &JsGraph::from_inner(out_graph).into())?;
    let parents_arr = js_sys::Int32Array::from(parents_i32.as_slice());
    set_js_prop(&obj, "parents", &parents_arr.into())?;
    Ok(obj.into())
}

//! WebAssembly bindings for N-D Classical MDS and distance/pivot MDS constructors.

use egraph::core::{Layout2d, LayoutGenerator, LayoutNd};
use egraph::linalg::{ClassicalMds, PivotMds, PivotMdsConfig};
use wasm_bindgen::prelude::*;

use crate::csr_graph::JsGraph;
use crate::js_convert::{
    core_err_to_js, invalid_input_err, parse_non_negative_usize, parse_optional_usize,
};
use crate::js_options::{check_options_arg, get_prop, opt_seed_prop_with_default, opt_usize_prop};
use crate::layout_buffers::{JsLayout2d, JsLayoutNd};

pub(crate) fn parse_optional_target_std(value: &JsValue) -> Result<Option<f64>, JsValue> {
    if value.is_undefined() {
        return Ok(Some(1.0));
    }
    if value.is_null() {
        return Ok(None);
    }
    if let Some(num) = value.as_f64() {
        return Ok(Some(num));
    }
    Err(invalid_input_err(
        "targetStd must be a positive finite number, null, or undefined",
    ))
}

/// Computes a `dims`-dimensional Classical MDS `LayoutNd` (`f32`, default `dims = 2`).
#[wasm_bindgen(js_name = classicalMds)]
pub fn js_classical_mds(graph: &JsGraph, dims: Option<f64>) -> Result<JsLayoutNd, JsValue> {
    let d = parse_optional_usize(dims, 2, "dims")?;
    let layout = ClassicalMds::<LayoutNd<f32>, f32>::new(graph.inner())
        .with_dims(d)
        .generate()
        .map_err(core_err_to_js)?;
    Ok(JsLayoutNd::from_inner(layout))
}

/// Computes a `dims`-dimensional Classical MDS `LayoutNd` (`f32`) from a flat `(numNodes, numNodes)`
/// row-major distance matrix.
#[wasm_bindgen(js_name = classicalMdsFromDistances)]
pub fn js_classical_mds_from_distances(
    distances_nn: &[f64],
    num_nodes: f64,
    dims: Option<f64>,
) -> Result<JsLayoutNd, JsValue> {
    let n = parse_non_negative_usize(num_nodes, "numNodes")?;
    let d = parse_optional_usize(dims, 2, "dims")?;
    let layout = ClassicalMds::<LayoutNd<f32>, f64>::from_distances(distances_nn, n)
        .with_dims(d)
        .generate()
        .map_err(core_err_to_js)?;
    Ok(JsLayoutNd::from_inner(layout))
}

/// Computes a 2D `Layout2d` (`f32`) via Core-First MaxMin PivotMDS.
#[wasm_bindgen(js_name = pivotMds)]
pub fn js_pivot_mds(graph: &JsGraph, options: &JsValue) -> Result<JsLayout2d, JsValue> {
    let mut cfg = PivotMdsConfig::default();
    if check_options_arg(options, "pivotMds")? {
        cfg.num_pivots = opt_usize_prop(options, "numPivots", cfg.num_pivots)?;
        cfg.seed = opt_seed_prop_with_default(options, cfg.seed)?;
        cfg.min_degree = opt_usize_prop(options, "minDegree", cfg.min_degree)?;
        cfg.tile_nodes = opt_usize_prop(options, "tileNodes", cfg.tile_nodes)?;
        let ts_val = get_prop(options, "targetStd")?;
        if !ts_val.is_undefined() {
            cfg.target_std = parse_optional_target_std(&ts_val)?;
        }
    }
    cfg.validate().map_err(core_err_to_js)?;
    let layout = PivotMds::<Layout2d<f32>, f32>::from_config(graph.inner(), cfg)
        .generate()
        .map_err(core_err_to_js)?;
    Ok(JsLayout2d::from_layout2d(&layout))
}

/// Computes a 2D `Layout2d` (`f32`) via PivotMDS from a flat `(numNodes, numPivots)` distance matrix.
#[wasm_bindgen(js_name = pivotMdsFromDistances)]
pub fn js_pivot_mds_from_distances(
    distances_nk: &[f64],
    num_nodes: f64,
    num_pivots: f64,
    options: &JsValue,
) -> Result<JsLayout2d, JsValue> {
    let n = parse_non_negative_usize(num_nodes, "numNodes")?;
    let k = parse_non_negative_usize(num_pivots, "numPivots")?;
    let def_cfg = PivotMdsConfig::default();
    let (t_std, seed_u64, tile_nodes) = if check_options_arg(options, "pivotMdsFromDistances")? {
        let ts_val = get_prop(options, "targetStd")?;
        (
            parse_optional_target_std(&ts_val)?,
            opt_seed_prop_with_default(options, def_cfg.seed)?,
            opt_usize_prop(options, "tileNodes", def_cfg.tile_nodes)?,
        )
    } else {
        (Some(1.0), def_cfg.seed, def_cfg.tile_nodes)
    };
    let cfg = def_cfg
        .with_num_pivots(k)
        .with_target_std(t_std)
        .with_seed(seed_u64)
        .with_tile_nodes(tile_nodes);
    cfg.validate().map_err(core_err_to_js)?;
    let layout = PivotMds::<Layout2d<f32>, f64>::from_distances(distances_nk, n, k)
        .with_target_std(cfg.target_std)
        .with_seed(cfg.seed)
        .with_tile_nodes(cfg.tile_nodes)
        .generate()
        .map_err(core_err_to_js)?;
    Ok(JsLayout2d::from_layout2d(&layout))
}

/// Computes a 2D `Layout2d` (`f32`) via PivotMDS from an explicit slice of `pivots`.
#[wasm_bindgen(js_name = pivotMdsWithPivots)]
pub fn js_pivot_mds_with_pivots(
    graph: &JsGraph,
    pivots: &[u32],
    options: &JsValue,
) -> Result<JsLayout2d, JsValue> {
    let def_cfg = PivotMdsConfig::default();
    let (t_std, seed_u64, tile_nodes) = if check_options_arg(options, "pivotMdsWithPivots")? {
        let ts_val = get_prop(options, "targetStd")?;
        (
            parse_optional_target_std(&ts_val)?,
            opt_seed_prop_with_default(options, def_cfg.seed)?,
            opt_usize_prop(options, "tileNodes", def_cfg.tile_nodes)?,
        )
    } else {
        (Some(1.0), def_cfg.seed, def_cfg.tile_nodes)
    };
    let layout = PivotMds::<Layout2d<f32>, f32>::new(graph.inner())
        .with_pivots(pivots)
        .with_target_std(t_std)
        .with_seed(seed_u64)
        .with_tile_nodes(tile_nodes)
        .generate()
        .map_err(core_err_to_js)?;
    Ok(JsLayout2d::from_layout2d(&layout))
}

/// Normalizes a 2D `Layout2d` in place using an explicit `LayoutNormalization` policy.
#[wasm_bindgen(js_name = normalizeLayout2dWithPolicy)]
pub fn js_normalize_layout_2d_with_policy(
    layout: &mut JsLayout2d,
    policy: &JsValue,
    seed: &JsValue,
) -> Result<(), JsValue> {
    let norm = crate::pluggable_policies::parse_layout_normalization(policy)?;
    let seed_u64 = crate::js_convert::parse_seed_u64(seed)?;
    let mut soa = layout.inner().to_layout2d();
    let mut normalizer =
        egraph::linalg::LayoutNormalizer::new(norm, seed_u64).map_err(core_err_to_js)?;
    egraph::core::LayoutTransform::apply(&mut normalizer, &mut soa).map_err(core_err_to_js)?;
    layout
        .inner_mut()
        .copy_from_layout2d(&soa)
        .map_err(crate::js_convert::ffi_err_to_js)?;
    Ok(())
}

/// Reweights graph edges by degree penalty `w'_uv = w_uv * (deg(u) * deg(v))^exponent`.
#[wasm_bindgen(js_name = reweightEdgesDegreePenalty)]
pub fn js_reweight_edges_degree_penalty(
    graph: &JsGraph,
    exponent: Option<f64>,
) -> Result<JsGraph, JsValue> {
    let reweighted =
        egraph::linalg::reweight_edges_degree_penalty(graph.inner(), exponent.unwrap_or(0.5))
            .map_err(core_err_to_js)?;
    let g_f32 = crate::js_convert::csr_f64_to_f32(&reweighted)?;
    Ok(JsGraph::from_inner(g_f32))
}

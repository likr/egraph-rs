//! Tarjan bridge detection and escape-gated bridge affinity/tether WebAssembly bindings.

use egraph::neighborhood::{
    BridgeCompReport, TarjanBridge, apply_escape_gated_bridge_compensation,
    build_escape_tether_weights, find_tarjan_bridges,
};
use wasm_bindgen::prelude::*;

use crate::csr_graph::JsGraph;
use crate::js_convert::core_err_to_js;
use crate::js_options::{check_options_arg, opt_f64_prop};
use crate::neighborhood_types::JsSparseProbabilities;

/// Canonical undirected Tarjan cut-edge (bridge) with its smaller separated component size.
#[wasm_bindgen(js_name = TarjanBridge)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JsTarjanBridge {
    inner: TarjanBridge,
}

#[wasm_bindgen(js_class = TarjanBridge)]
impl JsTarjanBridge {
    #[wasm_bindgen(getter)]
    pub fn u(&self) -> u32 {
        self.inner.u
    }

    #[wasm_bindgen(getter)]
    pub fn v(&self) -> u32 {
        self.inner.v
    }

    #[wasm_bindgen(getter, js_name = smallSide)]
    pub fn small_side(&self) -> usize {
        self.inner.small_side
    }
}

/// Summary report emitted by `applyEscapeGatedBridgeCompensation`.
#[wasm_bindgen(js_name = BridgeCompReport)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JsBridgeCompReport {
    inner: BridgeCompReport,
}

#[wasm_bindgen(js_class = BridgeCompReport)]
impl JsBridgeCompReport {
    #[wasm_bindgen(getter, js_name = totalBridges)]
    pub fn total_bridges(&self) -> usize {
        self.inner.total_bridges
    }

    #[wasm_bindgen(getter, js_name = boostedBridges)]
    pub fn boosted_bridges(&self) -> usize {
        self.inner.boosted_bridges
    }

    #[wasm_bindgen(getter, js_name = maxAppliedMult)]
    pub fn max_applied_mult(&self) -> f64 {
        self.inner.max_applied_mult
    }
}

/// Finds all undirected Tarjan cut-edges (bridges) in `graph` via an iterative DFS.
#[wasm_bindgen(js_name = findTarjanBridges)]
pub fn js_find_tarjan_bridges(graph: &JsGraph) -> Vec<JsTarjanBridge> {
    find_tarjan_bridges(graph.inner())
        .into_iter()
        .map(|inner| JsTarjanBridge { inner })
        .collect()
}

/// Applies escape-number-gated bridge compensation to `probs` in-place and renormalizes total sum.
#[wasm_bindgen(js_name = applyEscapeGatedBridgeCompensation)]
pub fn js_apply_escape_gated_bridge_compensation(
    probs: &mut JsSparseProbabilities,
    graph: &JsGraph,
    options: &JsValue,
) -> Result<JsBridgeCompReport, JsValue> {
    let mut b_target = 0.5_f64;
    let mut max_mult = 12.0_f64;
    if check_options_arg(options, "applyEscapeGatedBridgeCompensation")? {
        b_target = opt_f64_prop(options, "bTarget", b_target)?;
        max_mult = opt_f64_prop(options, "maxMult", max_mult)?;
    }
    let report = apply_escape_gated_bridge_compensation(
        probs.inner_mut(),
        graph.inner(),
        b_target,
        max_mult,
    )
    .map_err(core_err_to_js)?;
    Ok(JsBridgeCompReport { inner: report })
}

/// Builds escape-number-gated bridge tether weights aligned with `probs.indices()`.
#[wasm_bindgen(js_name = buildEscapeTetherWeights)]
pub fn js_build_escape_tether_weights(
    probs: &JsSparseProbabilities,
    graph: &JsGraph,
    options: &JsValue,
) -> Result<Vec<f32>, JsValue> {
    let mut b_thresh = 1.0_f64;
    let mut max_w = 1.0_f64;
    if check_options_arg(options, "buildEscapeTetherWeights")? {
        b_thresh = opt_f64_prop(options, "bThresh", b_thresh)?;
        max_w = opt_f64_prop(options, "maxW", max_w)?;
    }
    build_escape_tether_weights(probs.inner(), graph.inner(), b_thresh, max_w)
        .map_err(core_err_to_js)
}

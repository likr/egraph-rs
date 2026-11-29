//! Conformal `TsNetSolver` WebAssembly bindings: `FieldRepulsionKernel`,
//! `MetricAnchorWeighting`, `UnifiedMetricAnchor`, and `extract1hopTetherWeights`.

use egraph::layout::{
    FieldRepulsionKernel, MetricAnchorWeighting, UnifiedMetricAnchor, extract_1hop_tether_weights,
};
use wasm_bindgen::prelude::*;

use crate::csr_graph::JsCsrGraph;
use crate::js_convert::{
    core_err_to_js, invalid_input_err, parse_f64_sequence, parse_non_negative_usize,
    parse_u32_sequence,
};
use crate::js_options::{check_options_arg, get_prop, opt_f64_prop, opt_maybe_usize_prop};
use crate::neighborhood_types::JsSparseProbabilities;
use crate::pivot_dist_parse::{JsPivotDistBuf, parse_hop_pivot_distances, parse_pivot_distances};

/// Radial KL repulsion kernel family for `TsNetSolver`.
#[wasm_bindgen(js_name = FieldRepulsionKernel)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JsFieldRepulsionKernel {
    inner: FieldRepulsionKernel,
}

#[wasm_bindgen(js_class = FieldRepulsionKernel)]
impl JsFieldRepulsionKernel {
    /// Classic Student-t Cauchy kernel `(1 + r^2)^(-1)`.
    pub fn cauchy() -> Self {
        Self {
            inner: FieldRepulsionKernel::Cauchy,
        }
    }

    /// Generalized Box-Cox gamma-tail Cauchy kernel `(1 + r^2)^(-gamma)` (`gamma in (0.25, 6.0]`).
    #[wasm_bindgen(js_name = generalizedCauchy)]
    pub fn generalized_cauchy(gamma: f64) -> Result<JsFieldRepulsionKernel, JsValue> {
        let inner = FieldRepulsionKernel::GeneralizedCauchy { gamma };
        inner.validate().map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    /// Rational screened Cauchy kernel `(1 + r^2)^(-1) * (1 + r^2 / ell^2)^(-1)`.
    #[wasm_bindgen(js_name = screenedCauchy)]
    pub fn screened_cauchy(
        screen_frac: f64,
        min_screen: Option<f64>,
    ) -> Result<JsFieldRepulsionKernel, JsValue> {
        let inner = FieldRepulsionKernel::ScreenedCauchy {
            screen_frac,
            min_screen: min_screen.unwrap_or(2.0),
        };
        inner.validate().map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    #[wasm_bindgen(getter)]
    pub fn kind(&self) -> String {
        match self.inner {
            FieldRepulsionKernel::Cauchy => "cauchy",
            FieldRepulsionKernel::GeneralizedCauchy { .. } => "generalizedCauchy",
            FieldRepulsionKernel::ScreenedCauchy { .. } => "screenedCauchy",
            _ => "unknown",
        }
        .to_owned()
    }

    #[wasm_bindgen(getter)]
    pub fn gamma(&self) -> Option<f64> {
        match self.inner {
            FieldRepulsionKernel::GeneralizedCauchy { gamma } => Some(gamma),
            _ => None,
        }
    }

    #[wasm_bindgen(getter, js_name = screenFrac)]
    pub fn screen_frac(&self) -> Option<f64> {
        match self.inner {
            FieldRepulsionKernel::ScreenedCauchy { screen_frac, .. } => Some(screen_frac),
            _ => None,
        }
    }

    #[wasm_bindgen(getter, js_name = minScreen)]
    pub fn min_screen(&self) -> Option<f64> {
        match self.inner {
            FieldRepulsionKernel::ScreenedCauchy { min_screen, .. } => Some(min_screen),
            _ => None,
        }
    }
}

pub(crate) fn parse_field_repulsion_kernel(val: &JsValue) -> Result<FieldRepulsionKernel, JsValue> {
    if val.is_null() || val.is_undefined() || val.is_string() || !val.is_object() {
        return Err(invalid_input_err(
            "repulsionKernel must be a FieldRepulsionKernel instance or plain kernel object",
        ));
    }
    let kind_val = get_prop(val, "kind")?;
    let kind = kind_val
        .as_string()
        .ok_or_else(|| invalid_input_err("repulsionKernel.kind must be a string"))?;
    let kernel = match kind.as_str() {
        "cauchy" => FieldRepulsionKernel::Cauchy,
        "generalizedCauchy" | "generalized_cauchy" => {
            let gamma_val = get_prop(val, "gamma")?;
            if gamma_val.is_undefined() || gamma_val.is_null() {
                return Err(invalid_input_err(
                    "repulsionKernel generalizedCauchy requires gamma in (0.25, 6.0]",
                ));
            }
            let gamma = opt_f64_prop(val, "gamma", f64::NAN)?;
            FieldRepulsionKernel::GeneralizedCauchy { gamma }
        }
        "screenedCauchy" | "screened_cauchy" => {
            let sf_val = get_prop(val, "screenFrac")?;
            if sf_val.is_undefined() || sf_val.is_null() {
                return Err(invalid_input_err(
                    "repulsionKernel screenedCauchy requires screenFrac > 0.0",
                ));
            }
            let screen_frac = opt_f64_prop(val, "screenFrac", f64::NAN)?;
            let min_screen = opt_f64_prop(val, "minScreen", 2.0)?;
            FieldRepulsionKernel::ScreenedCauchy {
                screen_frac,
                min_screen,
            }
        }
        other => {
            return Err(invalid_input_err(format!(
                "unknown repulsionKernel.kind '{other}'; expected 'cauchy', 'generalizedCauchy', or 'screenedCauchy'"
            )));
        }
    };
    kernel.validate().map_err(core_err_to_js)?;
    Ok(kernel)
}

/// Distance weighting rule for `UnifiedMetricAnchor`.
#[wasm_bindgen(js_name = MetricAnchorWeighting)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JsMetricAnchorWeighting {
    inner: MetricAnchorWeighting,
}

#[wasm_bindgen(js_class = MetricAnchorWeighting)]
impl JsMetricAnchorWeighting {
    /// Symmetric inverse-square distance weighting `w(d) = 1 / d^2`.
    #[wasm_bindgen(js_name = balancedInvD2)]
    pub fn balanced_inv_d2() -> Self {
        Self {
            inner: MetricAnchorWeighting::BalancedInvD2,
        }
    }

    /// Pure inverse-power distance weighting `w(d) = 1 / d^power` (`power > 0`).
    #[wasm_bindgen(js_name = inversePower)]
    pub fn inverse_power(power: f64) -> Result<JsMetricAnchorWeighting, JsValue> {
        let inner = MetricAnchorWeighting::InversePower { power };
        inner.validate().map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    /// Smoothly distance-gated long-range metric weighting (`dGate >= 0`, `power > 0`).
    #[wasm_bindgen(js_name = longRangeGated)]
    pub fn long_range_gated(d_gate: f64, power: f64) -> Result<JsMetricAnchorWeighting, JsValue> {
        let inner = MetricAnchorWeighting::LongRangeGated { d_gate, power };
        inner.validate().map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    /// Scale-adaptive distance-gated weighting (`medianFrac >= 0`, `power > 0`).
    #[wasm_bindgen(js_name = relativeLongRangeGated)]
    pub fn relative_long_range_gated(
        median_frac: f64,
        power: f64,
    ) -> Result<JsMetricAnchorWeighting, JsValue> {
        let inner = MetricAnchorWeighting::RelativeLongRangeGated { median_frac, power };
        inner.validate().map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    #[wasm_bindgen(getter)]
    pub fn kind(&self) -> String {
        match self.inner {
            MetricAnchorWeighting::BalancedInvD2 => "balancedInvD2",
            MetricAnchorWeighting::InversePower { .. } => "inversePower",
            MetricAnchorWeighting::LongRangeGated { .. } => "longRangeGated",
            MetricAnchorWeighting::RelativeLongRangeGated { .. } => "relativeLongRangeGated",
            _ => "unknown",
        }
        .to_owned()
    }

    #[wasm_bindgen(getter)]
    pub fn power(&self) -> Option<f64> {
        match self.inner {
            MetricAnchorWeighting::InversePower { power }
            | MetricAnchorWeighting::LongRangeGated { power, .. }
            | MetricAnchorWeighting::RelativeLongRangeGated { power, .. } => Some(power),
            _ => None,
        }
    }

    #[wasm_bindgen(getter, js_name = dGate)]
    pub fn d_gate(&self) -> Option<f64> {
        match self.inner {
            MetricAnchorWeighting::LongRangeGated { d_gate, .. } => Some(d_gate),
            _ => None,
        }
    }

    #[wasm_bindgen(getter, js_name = medianFrac)]
    pub fn median_frac(&self) -> Option<f64> {
        match self.inner {
            MetricAnchorWeighting::RelativeLongRangeGated { median_frac, .. } => Some(median_frac),
            _ => None,
        }
    }
}

pub(crate) fn parse_metric_anchor_weighting(
    val: &JsValue,
) -> Result<MetricAnchorWeighting, JsValue> {
    if val.is_null() || val.is_undefined() || val.is_string() || !val.is_object() {
        return Err(invalid_input_err(
            "weighting must be a MetricAnchorWeighting instance or plain weighting object",
        ));
    }
    let kind_val = get_prop(val, "kind")?;
    let kind = kind_val
        .as_string()
        .ok_or_else(|| invalid_input_err("weighting.kind must be a string"))?;
    let w = match kind.as_str() {
        "balancedInvD2" | "balanced_inv_d2" => MetricAnchorWeighting::BalancedInvD2,
        "inversePower" | "inverse_power" => {
            let p_val = get_prop(val, "power")?;
            if p_val.is_undefined() || p_val.is_null() {
                return Err(invalid_input_err(
                    "weighting inversePower requires power > 0.0",
                ));
            }
            MetricAnchorWeighting::InversePower {
                power: opt_f64_prop(val, "power", f64::NAN)?,
            }
        }
        "longRangeGated" | "long_range_gated" => {
            let g_val = get_prop(val, "dGate")?;
            let p_val = get_prop(val, "power")?;
            if g_val.is_undefined() || g_val.is_null() || p_val.is_undefined() || p_val.is_null() {
                return Err(invalid_input_err(
                    "weighting longRangeGated requires dGate >= 0.0 and power > 0.0",
                ));
            }
            MetricAnchorWeighting::LongRangeGated {
                d_gate: opt_f64_prop(val, "dGate", f64::NAN)?,
                power: opt_f64_prop(val, "power", f64::NAN)?,
            }
        }
        "relativeLongRangeGated" | "relative_long_range_gated" => {
            let m_val = get_prop(val, "medianFrac")?;
            let p_val = get_prop(val, "power")?;
            if m_val.is_undefined() || m_val.is_null() || p_val.is_undefined() || p_val.is_null() {
                return Err(invalid_input_err(
                    "weighting relativeLongRangeGated requires medianFrac >= 0.0 and power > 0.0",
                ));
            }
            MetricAnchorWeighting::RelativeLongRangeGated {
                median_frac: opt_f64_prop(val, "medianFrac", f64::NAN)?,
                power: opt_f64_prop(val, "power", f64::NAN)?,
            }
        }
        other => {
            return Err(invalid_input_err(format!(
                "unknown weighting.kind '{other}'; expected 'balancedInvD2', 'inversePower', 'longRangeGated', or 'relativeLongRangeGated'"
            )));
        }
    };
    w.validate().map_err(core_err_to_js)?;
    Ok(w)
}

fn parse_anchor_pivot_opts(
    options: &JsValue,
    default_pivots: usize,
    ctx: &str,
) -> Result<(usize, MetricAnchorWeighting, f64), JsValue> {
    let mut num_anchor_pivots = default_pivots;
    let mut weighting = MetricAnchorWeighting::default();
    let mut soft_eps = 1e-4_f64;
    if check_options_arg(options, ctx)? {
        if let Some(h) = opt_maybe_usize_prop(options, "numAnchorPivots")? {
            num_anchor_pivots = h;
        }
        let w_val = get_prop(options, "weighting")?;
        if !w_val.is_undefined() && !w_val.is_null() {
            weighting = parse_metric_anchor_weighting(&w_val)?;
        }
        soft_eps = opt_f64_prop(options, "softEps", soft_eps)?;
    }
    Ok((num_anchor_pivots, weighting, soft_eps))
}

/// Persistent scale-aligned global metric skeleton anchor for conformal `TsNetSolver`.
#[wasm_bindgen(js_name = UnifiedMetricAnchor)]
#[derive(Debug, Clone)]
pub struct JsUnifiedMetricAnchor {
    inner: UnifiedMetricAnchor,
}

impl JsUnifiedMetricAnchor {
    pub(crate) fn inner(&self) -> &UnifiedMetricAnchor {
        &self.inner
    }
}

#[wasm_bindgen(js_class = UnifiedMetricAnchor)]
impl JsUnifiedMetricAnchor {
    /// Builds a `UnifiedMetricAnchor` from integer hop-distance pivot rows (`Uint32Array`/`Uint16Array`/`Uint8Array`).
    #[wasm_bindgen(js_name = fromHopPivots)]
    pub fn from_hop_pivots(
        num_nodes: f64,
        pivots: &JsValue,
        pivot_distances: &JsValue,
        options: &JsValue,
    ) -> Result<JsUnifiedMetricAnchor, JsValue> {
        let n = parse_non_negative_usize(num_nodes, "numNodes")?;
        let piv_vec = parse_u32_sequence(pivots, "pivots")?;
        let dist_buf = parse_hop_pivot_distances(pivot_distances, "pivotDistances")?;
        let (h, weighting, soft_eps) =
            parse_anchor_pivot_opts(options, piv_vec.len(), "UnifiedMetricAnchor.fromHopPivots")?;
        let inner = match &dist_buf {
            JsPivotDistBuf::U32(d) => {
                UnifiedMetricAnchor::from_hop_pivots(n, &piv_vec, d, h, weighting, soft_eps)
            }
            JsPivotDistBuf::U16(d) => {
                UnifiedMetricAnchor::from_hop_pivots_u16(n, &piv_vec, d, h, weighting, soft_eps)
            }
            JsPivotDistBuf::U8(d) => {
                UnifiedMetricAnchor::from_hop_pivots_u8(n, &piv_vec, d, h, weighting, soft_eps)
            }
            JsPivotDistBuf::F64(_) => unreachable!(),
        }
        .map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    /// Builds a `UnifiedMetricAnchor` from floating-point shortest-path pivot distances (`Infinity` unreachable).
    #[wasm_bindgen(js_name = fromF64Pivots)]
    pub fn from_f64_pivots(
        num_nodes: f64,
        pivots: &JsValue,
        pivot_distances: &JsValue,
        options: &JsValue,
    ) -> Result<JsUnifiedMetricAnchor, JsValue> {
        let n = parse_non_negative_usize(num_nodes, "numNodes")?;
        let piv_vec = parse_u32_sequence(pivots, "pivots")?;
        let dist_buf = parse_pivot_distances(pivot_distances, "pivotDistances")?;
        let dist_f64: Vec<f64> = match dist_buf {
            JsPivotDistBuf::F64(v) => v,
            JsPivotDistBuf::U32(v) => v
                .into_iter()
                .map(|d| {
                    if d == u32::MAX {
                        f64::INFINITY
                    } else {
                        f64::from(d)
                    }
                })
                .collect(),
            JsPivotDistBuf::U16(v) => v
                .into_iter()
                .map(|d| {
                    if d == u16::MAX {
                        f64::INFINITY
                    } else {
                        f64::from(d)
                    }
                })
                .collect(),
            JsPivotDistBuf::U8(v) => v
                .into_iter()
                .map(|d| {
                    if d == u8::MAX {
                        f64::INFINITY
                    } else {
                        f64::from(d)
                    }
                })
                .collect(),
        };
        let (h, weighting, soft_eps) =
            parse_anchor_pivot_opts(options, piv_vec.len(), "UnifiedMetricAnchor.fromF64Pivots")?;
        let inner =
            UnifiedMetricAnchor::from_f64_pivots(n, &piv_vec, &dist_f64, h, weighting, soft_eps)
                .map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    /// Builds a `UnifiedMetricAnchor` from a flat row-major `(numNodes, dim)` continuous embedding.
    #[wasm_bindgen(js_name = fromEmbeddingPivots)]
    pub fn from_embedding_pivots(
        embedding_row_major: &JsValue,
        num_nodes: f64,
        dim: f64,
        pivots: &JsValue,
        options: &JsValue,
    ) -> Result<JsUnifiedMetricAnchor, JsValue> {
        let n = parse_non_negative_usize(num_nodes, "numNodes")?;
        let d = parse_non_negative_usize(dim, "dim")?;
        let emb = parse_f64_sequence(embedding_row_major, "embeddingRowMajor")?;
        let piv_vec = parse_u32_sequence(pivots, "pivots")?;
        let mut h = piv_vec.len();
        let mut min_dist = 1e-4_f64;
        let mut power = 2.0_f64;
        let mut soft_eps = 1e-4_f64;
        if check_options_arg(options, "UnifiedMetricAnchor.fromEmbeddingPivots")? {
            if let Some(v) = opt_maybe_usize_prop(options, "numAnchorPivots")? {
                h = v;
            }
            min_dist = opt_f64_prop(options, "minDist", min_dist)?;
            power = opt_f64_prop(options, "power", power)?;
            soft_eps = opt_f64_prop(options, "softEps", soft_eps)?;
        }
        let inner = UnifiedMetricAnchor::from_embedding_pivots(
            n, d, &emb, &piv_vec, h, min_dist, power, soft_eps,
        )
        .map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    #[wasm_bindgen(getter, js_name = numNodes)]
    pub fn num_nodes(&self) -> usize {
        self.inner.num_nodes()
    }

    /// Returns the selected anchor pivot vertex indices (`Uint32Array`).
    pub fn pivots(&self) -> Vec<u32> {
        self.inner.pivots().to_vec()
    }

    /// Returns the flat pivot-major ideal distances (`Float32Array`, `<= 0.0` inactive).
    #[wasm_bindgen(js_name = pivotDistances)]
    pub fn pivot_distances(&self) -> Vec<f32> {
        self.inner.pivot_distances().to_vec()
    }

    /// Returns the flat pivot-major normalized anchor weights (`Float32Array`).
    pub fn weights(&self) -> Vec<f32> {
        self.inner.weights().to_vec()
    }

    #[wasm_bindgen(getter, js_name = softEps)]
    pub fn soft_eps(&self) -> f64 {
        self.inner.soft_eps()
    }

    #[wasm_bindgen(getter, js_name = scaleAlpha)]
    pub fn scale_alpha(&self) -> f64 {
        self.inner.scale_alpha()
    }

    #[wasm_bindgen(getter, js_name = sumWd2)]
    pub fn sum_wd2(&self) -> f64 {
        self.inner.sum_wd2()
    }

    #[wasm_bindgen(getter, js_name = activeFraction)]
    pub fn active_fraction(&self) -> f64 {
        self.inner.active_fraction()
    }
}

/// Computes continuous degree-normalized 1-hop slack-tether weights aligned with `probs.indices()`.
#[wasm_bindgen(js_name = extract1hopTetherWeights)]
pub fn js_extract_1hop_tether_weights(
    graph: &JsCsrGraph,
    probs: &JsSparseProbabilities,
    options: &JsValue,
) -> Result<Vec<f32>, JsValue> {
    let mut degree_exponent = 0.0_f64;
    if check_options_arg(options, "extract1hopTetherWeights")? {
        degree_exponent = opt_f64_prop(options, "degreeExponent", degree_exponent)?;
    }
    extract_1hop_tether_weights(graph.inner(), probs.inner(), degree_exponent)
        .map_err(core_err_to_js)
}

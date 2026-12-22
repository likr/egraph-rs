//! Pluggable policy value classes and plain-object parsers for WebAssembly bindings.

use egraph::layout::TwoHopRefinerStrategy;
use egraph::linalg::LayoutNormalization;
use egraph::neighborhood::{Hop2Budget, OneHopWeightingMode, RerankSearchMode};
use wasm_bindgen::prelude::*;

pub(crate) use crate::pluggable_fft_policies::{
    JsKernelCompensationPolicy, parse_ibfft_grid_policy, parse_kernel_compensation_policy,
    parse_kernel_softening_policy,
};

use crate::js_convert::{core_err_to_js, invalid_input_err};
use crate::js_options::{get_prop, is_plain_js_object, opt_f64_prop, opt_usize_prop};

pub(crate) fn get_kind_str(val: &JsValue, ctx: &str) -> Result<String, JsValue> {
    if !is_plain_js_object(val) {
        return Err(invalid_input_err(format!(
            "{ctx} must be a policy instance or plain object with a 'kind' field"
        )));
    }
    get_prop(val, "kind")?
        .as_string()
        .ok_or_else(|| invalid_input_err(format!("{ctx}.kind must be a string")))
}

/// Pluggable 2-hop probability mass budget policy for row-normalized 1+2-hop affinities.
#[wasm_bindgen(js_name = Hop2Budget)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JsHop2Budget {
    pub(crate) inner: Hop2Budget,
}

#[wasm_bindgen(js_class = Hop2Budget)]
impl JsHop2Budget {
    pub fn uncapped() -> Self {
        Self {
            inner: Hop2Budget::Uncapped,
        }
    }

    pub fn capped(alpha: f64) -> Result<JsHop2Budget, JsValue> {
        let inner = Hop2Budget::Capped { alpha };
        inner.validate().map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    pub fn pure(alpha: f64) -> Result<JsHop2Budget, JsValue> {
        let inner = Hop2Budget::Pure { alpha };
        inner.validate().map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    #[wasm_bindgen(getter)]
    pub fn kind(&self) -> String {
        match self.inner {
            Hop2Budget::Uncapped => "uncapped",
            Hop2Budget::Capped { .. } => "capped",
            Hop2Budget::Pure { .. } => "pure",
            _ => "unknown",
        }
        .to_owned()
    }

    #[wasm_bindgen(getter)]
    pub fn alpha(&self) -> Option<f64> {
        match self.inner {
            Hop2Budget::Capped { alpha } | Hop2Budget::Pure { alpha } => Some(alpha),
            _ => None,
        }
    }
}

pub(crate) fn parse_hop2_budget(val: &JsValue) -> Result<Hop2Budget, JsValue> {
    let kind = get_kind_str(val, "hop2Budget")?;
    let budget = match kind.as_str() {
        "uncapped" => Hop2Budget::Uncapped,
        "capped" => Hop2Budget::Capped {
            alpha: opt_f64_prop(val, "alpha", f64::NAN)?,
        },
        "pure" => Hop2Budget::Pure {
            alpha: opt_f64_prop(val, "alpha", f64::NAN)?,
        },
        other => {
            return Err(invalid_input_err(format!(
                "unknown hop2Budget.kind '{other}'; expected 'uncapped', 'capped', or 'pure'"
            )));
        }
    };
    budget.validate().map_err(core_err_to_js)?;
    Ok(budget)
}

/// Pluggable 1-hop edge weighting policy for row-normalized 1+2-hop affinities.
#[wasm_bindgen(js_name = OneHopWeightingMode)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JsOneHopWeightingMode {
    pub(crate) inner: OneHopWeightingMode,
}

#[wasm_bindgen(js_class = OneHopWeightingMode)]
impl JsOneHopWeightingMode {
    pub fn uniform() -> Self {
        Self {
            inner: OneHopWeightingMode::Uniform,
        }
    }

    #[wasm_bindgen(js_name = endpointSymNorm)]
    pub fn endpoint_sym_norm(exp: f64) -> Result<JsOneHopWeightingMode, JsValue> {
        let inner = OneHopWeightingMode::EndpointSymNorm { exp };
        inner.validate().map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    #[wasm_bindgen(getter)]
    pub fn kind(&self) -> String {
        match self.inner {
            OneHopWeightingMode::Uniform => "uniform",
            OneHopWeightingMode::EndpointSymNorm { .. } => "endpointSymNorm",
            _ => "unknown",
        }
        .to_owned()
    }

    #[wasm_bindgen(getter)]
    pub fn exp(&self) -> Option<f64> {
        match self.inner {
            OneHopWeightingMode::EndpointSymNorm { exp } => Some(exp),
            _ => None,
        }
    }
}

pub(crate) fn parse_one_hop_weighting_mode(val: &JsValue) -> Result<OneHopWeightingMode, JsValue> {
    let kind = get_kind_str(val, "oneHopWeighting")?;
    let mode = match kind.as_str() {
        "uniform" => OneHopWeightingMode::Uniform,
        "endpointSymNorm" => OneHopWeightingMode::EndpointSymNorm {
            exp: opt_f64_prop(val, "exp", f64::NAN)?,
        },
        other => {
            return Err(invalid_input_err(format!(
                "unknown oneHopWeighting.kind '{other}'; expected 'uniform' or 'endpointSymNorm'"
            )));
        }
    };
    mode.validate().map_err(core_err_to_js)?;
    Ok(mode)
}

/// Pluggable 2-hop expansion strategy for `SpatialIntruderRefiner`.
#[wasm_bindgen(js_name = TwoHopRefinerStrategy)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JsTwoHopRefinerStrategy {
    pub(crate) inner: TwoHopRefinerStrategy,
}

#[wasm_bindgen(js_class = TwoHopRefinerStrategy)]
impl JsTwoHopRefinerStrategy {
    #[wasm_bindgen(js_name = exactNonHubCsr)]
    pub fn exact_non_hub_csr(non_hub_degree_threshold: Option<usize>) -> Self {
        Self {
            inner: TwoHopRefinerStrategy::ExactNonHubCsr {
                non_hub_degree_threshold,
            },
        }
    }

    #[wasm_bindgen(js_name = sampledCapped)]
    pub fn sampled_capped(
        max_2hop_per_node: usize,
        non_hub_degree_threshold: Option<usize>,
    ) -> Result<JsTwoHopRefinerStrategy, JsValue> {
        let inner = TwoHopRefinerStrategy::SampledCapped {
            max_2hop_per_node,
            non_hub_degree_threshold,
        };
        inner.validate().map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    #[wasm_bindgen(js_name = oneHopOnly)]
    pub fn one_hop_only() -> Self {
        Self {
            inner: TwoHopRefinerStrategy::OneHopOnly,
        }
    }

    #[wasm_bindgen(getter)]
    pub fn kind(&self) -> String {
        match self.inner {
            TwoHopRefinerStrategy::ExactNonHubCsr { .. } => "exactNonHubCsr",
            TwoHopRefinerStrategy::SampledCapped { .. } => "sampledCapped",
            TwoHopRefinerStrategy::OneHopOnly => "oneHopOnly",
            _ => "unknown",
        }
        .to_owned()
    }

    #[wasm_bindgen(getter, js_name = nonHubDegreeThreshold)]
    pub fn non_hub_degree_threshold(&self) -> Option<usize> {
        match self.inner {
            TwoHopRefinerStrategy::ExactNonHubCsr {
                non_hub_degree_threshold,
            }
            | TwoHopRefinerStrategy::SampledCapped {
                non_hub_degree_threshold,
                ..
            } => non_hub_degree_threshold,
            _ => None,
        }
    }

    #[wasm_bindgen(getter, js_name = max2hopPerNode)]
    pub fn max_2hop_per_node(&self) -> Option<usize> {
        match self.inner {
            TwoHopRefinerStrategy::SampledCapped {
                max_2hop_per_node, ..
            } => Some(max_2hop_per_node),
            _ => None,
        }
    }
}

pub(crate) fn parse_two_hop_refiner_strategy(
    val: &JsValue,
) -> Result<TwoHopRefinerStrategy, JsValue> {
    let kind = get_kind_str(val, "twoHopStrategy")?;
    let strategy = match kind.as_str() {
        "exactNonHubCsr" => TwoHopRefinerStrategy::ExactNonHubCsr {
            non_hub_degree_threshold: crate::js_options::opt_maybe_usize_prop(
                val,
                "nonHubDegreeThreshold",
            )?,
        },
        "sampledCapped" => TwoHopRefinerStrategy::SampledCapped {
            max_2hop_per_node: opt_usize_prop(val, "max2hopPerNode", 32)?,
            non_hub_degree_threshold: crate::js_options::opt_maybe_usize_prop(
                val,
                "nonHubDegreeThreshold",
            )?,
        },
        "oneHopOnly" => TwoHopRefinerStrategy::OneHopOnly,
        other => {
            return Err(invalid_input_err(format!(
                "unknown twoHopStrategy.kind '{other}'; expected 'exactNonHubCsr', 'sampledCapped', or 'oneHopOnly'"
            )));
        }
    };
    strategy.validate().map_err(core_err_to_js)?;
    Ok(strategy)
}

/// Pluggable search strategy for `buildRerankKnn` and `buildHybridAdaptiveKnn`.
#[wasm_bindgen(js_name = RerankSearchMode)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JsRerankSearchMode {
    pub(crate) inner: RerankSearchMode,
}

#[wasm_bindgen(js_class = RerankSearchMode)]
impl JsRerankSearchMode {
    pub fn exact() -> Self {
        Self {
            inner: RerankSearchMode::Exact,
        }
    }

    pub fn kdtree(
        coarse_dim: Option<usize>,
        rerank_factor: Option<usize>,
    ) -> Result<JsRerankSearchMode, JsValue> {
        let inner = RerankSearchMode::KdTree {
            coarse_dim: coarse_dim.unwrap_or(10),
            rerank_factor: rerank_factor.unwrap_or(16),
        };
        inner.validate().map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    #[wasm_bindgen(getter)]
    pub fn kind(&self) -> String {
        match self.inner {
            RerankSearchMode::Exact => "exact",
            RerankSearchMode::KdTree { .. } => "kdtree",
            _ => "unknown",
        }
        .to_owned()
    }

    #[wasm_bindgen(getter, js_name = coarseDim)]
    pub fn coarse_dim(&self) -> Option<usize> {
        match self.inner {
            RerankSearchMode::KdTree { coarse_dim, .. } => Some(coarse_dim),
            _ => None,
        }
    }

    #[wasm_bindgen(getter, js_name = rerankFactor)]
    pub fn rerank_factor(&self) -> Option<usize> {
        match self.inner {
            RerankSearchMode::KdTree { rerank_factor, .. } => Some(rerank_factor),
            _ => None,
        }
    }
}

pub(crate) fn parse_rerank_search_mode(val: &JsValue) -> Result<RerankSearchMode, JsValue> {
    let kind = get_kind_str(val, "searchMode")?;
    let mode = match kind.as_str() {
        "exact" => RerankSearchMode::Exact,
        "kdtree" => RerankSearchMode::KdTree {
            coarse_dim: opt_usize_prop(val, "coarseDim", 10)?,
            rerank_factor: opt_usize_prop(val, "rerankFactor", 16)?,
        },
        other => {
            return Err(invalid_input_err(format!(
                "unknown searchMode.kind '{other}'; expected 'exact' or 'kdtree'"
            )));
        }
    };
    mode.validate().map_err(core_err_to_js)?;
    Ok(mode)
}

/// Pluggable coordinate normalization policy for `normalizeLayout2dWithPolicy`.
#[wasm_bindgen(js_name = LayoutNormalization)]
#[derive(Debug, Clone, PartialEq)]
pub struct JsLayoutNormalization {
    pub(crate) inner: LayoutNormalization,
}

#[wasm_bindgen(js_class = LayoutNormalization)]
impl JsLayoutNormalization {
    pub fn none() -> Self {
        Self {
            inner: LayoutNormalization::None,
        }
    }

    #[wasm_bindgen(js_name = isotropicStd)]
    pub fn isotropic_std(target_std: Option<f64>) -> Result<JsLayoutNormalization, JsValue> {
        let inner = LayoutNormalization::IsotropicStd {
            target_std: target_std.unwrap_or(1.0),
        };
        inner.validate().map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    #[wasm_bindgen(js_name = robustQuantile)]
    pub fn robust_quantile(
        target_std: Option<f64>,
        quantile: Option<f64>,
    ) -> Result<JsLayoutNormalization, JsValue> {
        let inner = LayoutNormalization::RobustQuantile {
            target_std: target_std.unwrap_or(1.0),
            quantile: quantile.unwrap_or(0.95),
        };
        inner.validate().map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    #[wasm_bindgen(js_name = perAxisRobustQuantile)]
    pub fn per_axis_robust_quantile(
        target_std: Option<f64>,
        quantile: Option<f64>,
    ) -> Result<JsLayoutNormalization, JsValue> {
        let inner = LayoutNormalization::PerAxisRobustQuantile {
            target_std: target_std.unwrap_or(1.0),
            quantile: quantile.unwrap_or(0.95),
        };
        inner.validate().map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    #[wasm_bindgen(getter)]
    pub fn kind(&self) -> String {
        match self.inner {
            LayoutNormalization::None => "none",
            LayoutNormalization::IsotropicStd { .. } => "isotropicStd",
            LayoutNormalization::RobustQuantile { .. } => "robustQuantile",
            LayoutNormalization::PerAxisRobustQuantile { .. } => "perAxisRobustQuantile",
            _ => "unknown",
        }
        .to_owned()
    }
}

pub(crate) fn parse_layout_normalization(val: &JsValue) -> Result<LayoutNormalization, JsValue> {
    let kind = get_kind_str(val, "normalization")?;
    let norm = match kind.as_str() {
        "none" => LayoutNormalization::None,
        "isotropicStd" => LayoutNormalization::IsotropicStd {
            target_std: opt_f64_prop(val, "targetStd", 1.0)?,
        },
        "robustQuantile" => LayoutNormalization::RobustQuantile {
            target_std: opt_f64_prop(val, "targetStd", 1.0)?,
            quantile: opt_f64_prop(val, "quantile", 0.95)?,
        },
        "perAxisRobustQuantile" => LayoutNormalization::PerAxisRobustQuantile {
            target_std: opt_f64_prop(val, "targetStd", 1.0)?,
            quantile: opt_f64_prop(val, "quantile", 0.95)?,
        },
        other => {
            return Err(invalid_input_err(format!(
                "unknown normalization.kind '{other}'"
            )));
        }
    };
    norm.validate().map_err(core_err_to_js)?;
    Ok(norm)
}

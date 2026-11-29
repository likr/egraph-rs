//! Hub-damping policy wrapper (`IbUmapHubDamping`) and JS option parser for WebAssembly `IbUmapSolver`.

use egraph::layout::IbUmapHubDamping;
use wasm_bindgen::prelude::*;

use crate::js_convert::{core_err_to_js, invalid_input_err, parse_f64_sequence};
use crate::js_options::{get_prop, opt_f64_prop};

/// Per-vertex hub-damping policy for `IbUmapSolver`.
#[wasm_bindgen(js_name = IbUmapHubDamping)]
#[derive(Debug, Clone, PartialEq)]
pub struct JsIbUmapHubDamping {
    inner: IbUmapHubDamping,
}

#[wasm_bindgen(js_class = IbUmapHubDamping)]
impl JsIbUmapHubDamping {
    /// Disable hub damping (`eta_i = 1.0`).
    pub fn none() -> Self {
        Self {
            inner: IbUmapHubDamping::None,
        }
    }

    /// Classic inverse-degree hub damping (`eta_i = 1 / max(deg(i), 1)`).
    #[wasm_bindgen(js_name = inverseDegree)]
    pub fn inverse_degree() -> Self {
        Self {
            inner: IbUmapHubDamping::InverseDegree,
        }
    }

    /// Median-row-sum hub damping preserving unit step sizes on typical vertices.
    #[wasm_bindgen(js_name = medianRowSum)]
    pub fn median_row_sum() -> Self {
        Self {
            inner: IbUmapHubDamping::MedianRowSum,
        }
    }

    /// Generalized inverse-degree power hub damping (`eta_i = max(deg(i), 1)^(-exponent)`).
    #[wasm_bindgen(js_name = inverseDegreePower)]
    pub fn inverse_degree_power(exponent: f64) -> Result<JsIbUmapHubDamping, JsValue> {
        let inner = IbUmapHubDamping::InverseDegreePower { exponent };
        inner.validate().map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    /// Explicit caller-supplied per-vertex hub damping factors `eta_i >= 0.0`.
    pub fn explicit(hub_eta: &JsValue) -> Result<JsIbUmapHubDamping, JsValue> {
        let values = parse_f64_sequence(hub_eta, "hubEta")?;
        let inner = IbUmapHubDamping::Explicit(values);
        inner.validate().map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    #[wasm_bindgen(getter)]
    pub fn kind(&self) -> String {
        match &self.inner {
            IbUmapHubDamping::None => "none",
            IbUmapHubDamping::InverseDegree => "inverseDegree",
            IbUmapHubDamping::MedianRowSum => "medianRowSum",
            IbUmapHubDamping::InverseDegreePower { .. } => "inverseDegreePower",
            IbUmapHubDamping::Explicit(_) => "explicit",
            _ => "unknown",
        }
        .to_owned()
    }

    #[wasm_bindgen(getter)]
    pub fn exponent(&self) -> Option<f64> {
        match &self.inner {
            IbUmapHubDamping::InverseDegreePower { exponent } => Some(*exponent),
            _ => None,
        }
    }

    #[wasm_bindgen(getter, js_name = hubEta)]
    pub fn hub_eta(&self) -> Option<Vec<f64>> {
        match &self.inner {
            IbUmapHubDamping::Explicit(values) => Some(values.clone()),
            _ => None,
        }
    }
}

/// Parses either a `JsIbUmapHubDamping` instance or a plain `{ kind, ... }` object into `IbUmapHubDamping`.
pub(crate) fn parse_ib_umap_hub_damping(val: &JsValue) -> Result<IbUmapHubDamping, JsValue> {
    if val.is_null() || val.is_undefined() || val.is_string() || !val.is_object() {
        return Err(invalid_input_err(
            "hubDampingMode must be an IbUmapHubDamping instance or plain policy object",
        ));
    }
    let kind_val = get_prop(val, "kind")?;
    let kind = kind_val
        .as_string()
        .ok_or_else(|| invalid_input_err("hubDampingMode.kind must be a string"))?;
    let mode = match kind.as_str() {
        "none" => IbUmapHubDamping::None,
        "inverseDegree" | "inverse_degree" => IbUmapHubDamping::InverseDegree,
        "medianRowSum" | "median_row_sum" => IbUmapHubDamping::MedianRowSum,
        "inverseDegreePower" | "inverse_degree_power" => {
            let exp_val = get_prop(val, "exponent")?;
            if exp_val.is_undefined() || exp_val.is_null() {
                return Err(invalid_input_err(
                    "hubDampingMode inverseDegreePower requires finite exponent >= 0.0",
                ));
            }
            let exponent = opt_f64_prop(val, "exponent", f64::NAN)?;
            IbUmapHubDamping::InverseDegreePower { exponent }
        }
        "explicit" => {
            let eta_val = get_prop(val, "hubEta")?;
            let values = parse_f64_sequence(&eta_val, "hubDampingMode.hubEta")?;
            IbUmapHubDamping::Explicit(values)
        }
        other => {
            return Err(invalid_input_err(format!(
                "unknown hubDampingMode.kind '{other}'; expected 'none', 'inverseDegree', 'medianRowSum', 'inverseDegreePower', or 'explicit'"
            )));
        }
    };
    mode.validate().map_err(core_err_to_js)?;
    Ok(mode)
}

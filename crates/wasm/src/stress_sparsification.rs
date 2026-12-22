//! Opt-in pair sparsification policy (`StressSparsificationPolicy`) for `StressMajorizationSolver`.

use egraph::layout::{StressMajorizationConfig, StressSparsificationPolicy};
use wasm_bindgen::prelude::*;

use crate::js_convert::{core_err_to_js, invalid_input_err};
use crate::js_options::{
    check_options_arg, get_prop, is_plain_js_object, opt_f64_prop, opt_seed_prop_with_default,
};

/// Opt-in pair sparsification policy for `StressMajorizationSolver`.
#[wasm_bindgen(js_name = StressSparsificationPolicy)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JsStressSparsificationPolicy {
    pub(crate) inner: StressSparsificationPolicy,
}

fn validate_sparsification(inner: StressSparsificationPolicy) -> Result<(), JsValue> {
    StressMajorizationConfig::new()
        .with_sparsification(inner)
        .validate()
        .map_err(core_err_to_js)
}

#[wasm_bindgen(js_class = StressSparsificationPolicy)]
impl JsStressSparsificationPolicy {
    pub fn none() -> Self {
        Self {
            inner: StressSparsificationPolicy::None,
        }
    }

    #[wasm_bindgen(js_name = pureResistance)]
    pub fn pure_resistance(options: &JsValue) -> Result<JsStressSparsificationPolicy, JsValue> {
        let mut epsilon = 0.2_f64;
        let mut seed = 42_u64;
        if check_options_arg(options, "StressSparsificationPolicy.pureResistance")? {
            epsilon = opt_f64_prop(options, "epsilon", epsilon)?;
            seed = opt_seed_prop_with_default(options, seed)?;
        }
        let inner = StressSparsificationPolicy::PureResistance { epsilon, seed };
        validate_sparsification(inner)?;
        Ok(Self { inner })
    }

    #[wasm_bindgen(js_name = dualLeverage)]
    pub fn dual_leverage(options: &JsValue) -> Result<JsStressSparsificationPolicy, JsValue> {
        let mut epsilon = 0.2_f64;
        let mut seed = 42_u64;
        if check_options_arg(options, "StressSparsificationPolicy.dualLeverage")? {
            epsilon = opt_f64_prop(options, "epsilon", epsilon)?;
            seed = opt_seed_prop_with_default(options, seed)?;
        }
        let inner = StressSparsificationPolicy::DualLeverage { epsilon, seed };
        validate_sparsification(inner)?;
        Ok(Self { inner })
    }

    #[wasm_bindgen(getter)]
    pub fn kind(&self) -> String {
        match self.inner {
            StressSparsificationPolicy::None => "none",
            StressSparsificationPolicy::PureResistance { .. } => "pureResistance",
            StressSparsificationPolicy::DualLeverage { .. } => "dualLeverage",
            _ => "unknown",
        }
        .to_owned()
    }

    #[wasm_bindgen(getter)]
    pub fn epsilon(&self) -> Option<f64> {
        match self.inner {
            StressSparsificationPolicy::PureResistance { epsilon, .. }
            | StressSparsificationPolicy::DualLeverage { epsilon, .. } => Some(epsilon),
            _ => None,
        }
    }

    #[wasm_bindgen(getter)]
    pub fn seed(&self) -> Option<u64> {
        match self.inner {
            StressSparsificationPolicy::PureResistance { seed, .. }
            | StressSparsificationPolicy::DualLeverage { seed, .. } => Some(seed),
            _ => None,
        }
    }
}

pub(crate) fn parse_stress_sparsification_policy(
    val: &JsValue,
) -> Result<StressSparsificationPolicy, JsValue> {
    if !is_plain_js_object(val) {
        return Err(invalid_input_err(
            "sparsification must be a StressSparsificationPolicy instance or plain object",
        ));
    }
    let kind = get_prop(val, "kind")?
        .as_string()
        .ok_or_else(|| invalid_input_err("sparsification.kind must be a string"))?;
    let policy = match kind.as_str() {
        "none" => StressSparsificationPolicy::None,
        "pureResistance" => StressSparsificationPolicy::PureResistance {
            epsilon: opt_f64_prop(val, "epsilon", 0.2)?,
            seed: opt_seed_prop_with_default(val, 42)?,
        },
        "dualLeverage" => StressSparsificationPolicy::DualLeverage {
            epsilon: opt_f64_prop(val, "epsilon", 0.2)?,
            seed: opt_seed_prop_with_default(val, 42)?,
        },
        other => {
            return Err(invalid_input_err(format!(
                "unknown sparsification.kind '{other}'; expected 'none', 'pureResistance', or 'dualLeverage'"
            )));
        }
    };
    validate_sparsification(policy)?;
    Ok(policy)
}

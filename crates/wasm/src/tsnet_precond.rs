//! Secant-Laplacian preconditioned ARN (`FieldAccelPolicy`), scale-normalized polish
//! (`ScaleNormalizedPolishConfig`), and `EVR2`-gated BSM / $\gamma$ helpers.

use egraph::layout::{
    Evr2GatedBsmSchedule, FieldAccelPolicy, ScaleNormalizedPolishConfig, evr2_gamma_target,
    evr2_gated_bsm_schedule_with_params,
};
use wasm_bindgen::prelude::*;

use crate::js_convert::{core_err_to_js, invalid_input_err, parse_f64_sequence};
use crate::js_options::{
    check_options_arg, get_prop, is_plain_js_object, opt_bool_prop, opt_f64_prop, opt_usize_prop,
};
use crate::tsnet_conformal::JsMetricAnchorWeighting;

/// Opt-in optimization acceleration policy for `TsNetSolver`.
#[wasm_bindgen(js_name = FieldAccelPolicy)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JsFieldAccelPolicy {
    inner: FieldAccelPolicy,
}

#[wasm_bindgen(js_class = FieldAccelPolicy)]
impl JsFieldAccelPolicy {
    /// Legacy heavy-ball momentum with optional Jacobi preconditioning.
    #[wasm_bindgen(js_name = legacyJacobs)]
    pub fn legacy_jacobs() -> Self {
        Self {
            inner: FieldAccelPolicy::LegacyJacobs,
        }
    }

    /// Cluster-Safe Bounded-Spectrum Chebyshev + Velocity-Gradient Adaptive-Restart Nesterov (`CSafe-BCheb-ARN`).
    #[wasm_bindgen(js_name = csafeBcheb5Arn)]
    pub fn csafe_bcheb5_arn(options: &JsValue) -> Result<JsFieldAccelPolicy, JsValue> {
        let mut k_cheb = 5usize;
        let mut lambda0 = 0.04_f64;
        let mut virial_init = true;
        if check_options_arg(options, "FieldAccelPolicy.csafeBcheb5Arn")? {
            k_cheb = opt_usize_prop(options, "kCheb", k_cheb)?;
            lambda0 = opt_f64_prop(options, "lambda0", lambda0)?;
            virial_init = opt_bool_prop(options, "virialInit", virial_init)?;
        }
        let inner = FieldAccelPolicy::CSafeBChebArn {
            k_cheb,
            lambda0,
            virial_init,
        };
        inner.validate().map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    /// Cluster-Safe Jacobi-PCG + Velocity-Gradient Adaptive-Restart Nesterov (`CSafe-PCG-ARN`).
    #[wasm_bindgen(js_name = csafePcgArn)]
    pub fn csafe_pcg_arn(options: &JsValue) -> Result<JsFieldAccelPolicy, JsValue> {
        let mut k_cg = 5usize;
        let mut virial_init = true;
        if check_options_arg(options, "FieldAccelPolicy.csafePcgArn")? {
            k_cg = opt_usize_prop(options, "kCg", k_cg)?;
            virial_init = opt_bool_prop(options, "virialInit", virial_init)?;
        }
        let inner = FieldAccelPolicy::CSafePcgArn { k_cg, virial_init };
        inner.validate().map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    #[wasm_bindgen(getter)]
    pub fn kind(&self) -> String {
        match self.inner {
            FieldAccelPolicy::LegacyJacobs => "legacyJacobs",
            FieldAccelPolicy::CSafeBChebArn { .. } => "csafeBchebArn",
            FieldAccelPolicy::CSafePcgArn { .. } => "csafePcgArn",
            _ => "unknown",
        }
        .to_owned()
    }

    #[wasm_bindgen(getter, js_name = kCheb)]
    pub fn k_cheb(&self) -> Option<usize> {
        match self.inner {
            FieldAccelPolicy::CSafeBChebArn { k_cheb, .. } => Some(k_cheb),
            _ => None,
        }
    }

    #[wasm_bindgen(getter, js_name = kCg)]
    pub fn k_cg(&self) -> Option<usize> {
        match self.inner {
            FieldAccelPolicy::CSafePcgArn { k_cg, .. } => Some(k_cg),
            _ => None,
        }
    }

    #[wasm_bindgen(getter)]
    pub fn lambda0(&self) -> Option<f64> {
        match self.inner {
            FieldAccelPolicy::CSafeBChebArn { lambda0, .. } => Some(lambda0),
            _ => None,
        }
    }

    #[wasm_bindgen(getter, js_name = virialInit)]
    pub fn virial_init(&self) -> bool {
        match self.inner {
            FieldAccelPolicy::LegacyJacobs => false,
            FieldAccelPolicy::CSafeBChebArn { virial_init, .. }
            | FieldAccelPolicy::CSafePcgArn { virial_init, .. } => virial_init,
            _ => false,
        }
    }
}

pub(crate) fn parse_field_accel_policy(val: &JsValue) -> Result<FieldAccelPolicy, JsValue> {
    if !is_plain_js_object(val) {
        return Err(invalid_input_err(
            "accelPolicy must be a FieldAccelPolicy instance or plain policy object",
        ));
    }
    let kind_val = get_prop(val, "kind")?;
    let kind = kind_val
        .as_string()
        .ok_or_else(|| invalid_input_err("accelPolicy.kind must be a string"))?;
    let policy = match kind.as_str() {
        "legacyJacobs" => FieldAccelPolicy::LegacyJacobs,
        "csafeBchebArn" | "csafeBcheb5Arn" => FieldAccelPolicy::CSafeBChebArn {
            k_cheb: opt_usize_prop(val, "kCheb", 5)?,
            lambda0: opt_f64_prop(val, "lambda0", 0.04)?,
            virial_init: opt_bool_prop(val, "virialInit", true)?,
        },
        "csafePcgArn" => FieldAccelPolicy::CSafePcgArn {
            k_cg: opt_usize_prop(val, "kCg", 5)?,
            virial_init: opt_bool_prop(val, "virialInit", true)?,
        },
        other => {
            return Err(invalid_input_err(format!(
                "unknown accelPolicy.kind '{other}'; expected 'legacyJacobs', 'csafeBchebArn', or 'csafePcgArn'"
            )));
        }
    };
    policy.validate().map_err(core_err_to_js)?;
    Ok(policy)
}

/// Scale-Normalized `(b, gamma)` Variational Late-Stage Polish configuration.
#[wasm_bindgen(js_name = ScaleNormalizedPolishConfig)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JsScaleNormalizedPolishConfig {
    inner: ScaleNormalizedPolishConfig,
}

#[wasm_bindgen(js_class = ScaleNormalizedPolishConfig)]
impl JsScaleNormalizedPolishConfig {
    #[wasm_bindgen(constructor)]
    pub fn new(options: &JsValue) -> Result<JsScaleNormalizedPolishConfig, JsValue> {
        let def = ScaleNormalizedPolishConfig::default();
        let mut inner = def;
        if check_options_arg(options, "ScaleNormalizedPolishConfig")? {
            inner.attr_b = opt_f64_prop(options, "attrB", def.attr_b)?;
            inner.gamma_end = opt_f64_prop(options, "gammaEnd", def.gamma_end)?;
            inner.polish_frac = opt_f64_prop(options, "polishFrac", def.polish_frac)?;
        }
        inner.validate().map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    #[wasm_bindgen(getter, js_name = attrB)]
    pub fn attr_b(&self) -> f64 {
        self.inner.attr_b
    }

    #[wasm_bindgen(getter, js_name = gammaEnd)]
    pub fn gamma_end(&self) -> f64 {
        self.inner.gamma_end
    }

    #[wasm_bindgen(getter, js_name = polishFrac)]
    pub fn polish_frac(&self) -> f64 {
        self.inner.polish_frac
    }
}

pub(crate) fn parse_scale_normalized_polish_config(
    val: &JsValue,
) -> Result<ScaleNormalizedPolishConfig, JsValue> {
    if !is_plain_js_object(val) {
        return Err(invalid_input_err(
            "scaleNormalizedPolish must be a ScaleNormalizedPolishConfig instance or plain object",
        ));
    }
    let def = ScaleNormalizedPolishConfig::default();
    let cfg = ScaleNormalizedPolishConfig::new()
        .with_attr_b(opt_f64_prop(val, "attrB", def.attr_b)?)
        .with_gamma_end(opt_f64_prop(val, "gammaEnd", def.gamma_end)?)
        .with_polish_frac(opt_f64_prop(val, "polishFrac", def.polish_frac)?);
    cfg.validate().map_err(core_err_to_js)?;
    Ok(cfg)
}

/// Caller-side `EVR2`-gated `RelativeLongRangeGated` Soft-BSM schedule.
#[wasm_bindgen(js_name = Evr2GatedBsmSchedule)]
#[derive(Debug, Clone, PartialEq)]
pub struct JsEvr2GatedBsmSchedule {
    inner: Evr2GatedBsmSchedule,
}

#[wasm_bindgen(js_class = Evr2GatedBsmSchedule)]
impl JsEvr2GatedBsmSchedule {
    #[wasm_bindgen(getter)]
    pub fn gate(&self) -> f64 {
        self.inner.gate
    }

    #[wasm_bindgen(getter, js_name = lambdaS1)]
    pub fn lambda_s1(&self) -> f64 {
        self.inner.lambda_s1
    }

    #[wasm_bindgen(getter, js_name = lambdaS2)]
    pub fn lambda_s2(&self) -> f64 {
        self.inner.lambda_s2
    }

    #[wasm_bindgen(getter, js_name = lambdaS3)]
    pub fn lambda_s3(&self) -> f64 {
        self.inner.lambda_s3
    }

    #[wasm_bindgen(getter)]
    pub fn weighting(&self) -> JsMetricAnchorWeighting {
        JsMetricAnchorWeighting::from_inner(self.inner.weighting)
    }
}

/// Computes the caller-side `EVR2`-gated `RelativeLongRangeGated` Soft-BSM schedule.
#[wasm_bindgen(js_name = evr2GatedBsmSchedule)]
pub fn js_evr2_gated_bsm_schedule(
    evr2_ghost_free: f64,
    options: &JsValue,
) -> Result<JsEvr2GatedBsmSchedule, JsValue> {
    let mut low_evr2 = 0.30_f64;
    let mut span_evr2 = 0.45_f64;
    let mut max_lambdas = [0.25_f64, 0.12_f64, 0.06_f64];
    let mut median_frac = 0.4_f64;
    let mut power = 1.0_f64;
    if check_options_arg(options, "evr2GatedBsmSchedule")? {
        low_evr2 = opt_f64_prop(options, "lowEvr2", low_evr2)?;
        span_evr2 = opt_f64_prop(options, "spanEvr2", span_evr2)?;
        let ml_val = get_prop(options, "maxLambdas")?;
        if !ml_val.is_undefined() && !ml_val.is_null() {
            let seq = parse_f64_sequence(&ml_val, "maxLambdas")?;
            if seq.len() != 3 {
                return Err(invalid_input_err(format!(
                    "evr2GatedBsmSchedule.maxLambdas must have length 3, got {}",
                    seq.len()
                )));
            }
            max_lambdas = [seq[0], seq[1], seq[2]];
        }
        median_frac = opt_f64_prop(options, "medianFrac", median_frac)?;
        power = opt_f64_prop(options, "power", power)?;
    }
    let inner = evr2_gated_bsm_schedule_with_params(
        evr2_ghost_free,
        low_evr2,
        span_evr2,
        max_lambdas,
        median_frac,
        power,
    )
    .map_err(core_err_to_js)?;
    Ok(JsEvr2GatedBsmSchedule { inner })
}

/// Computes the caller-side `EVR2`-gated late-stage repulsion tail exponent `gammaEnd`.
#[wasm_bindgen(js_name = evr2GammaTarget)]
pub fn js_evr2_gamma_target(evr2_ghost_free: f64) -> Result<f64, JsValue> {
    evr2_gamma_target(evr2_ghost_free).map_err(core_err_to_js)
}

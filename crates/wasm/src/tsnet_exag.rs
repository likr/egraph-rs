//! Opt-in exaggeration schedule (`ExaggerationSchedulePolicy`), release damping
//! (`ExaggerationReleasePolicy`), spectral critical exaggeration, and stage-annealing helpers.

use egraph::layout::{
    ExaggerationReleasePolicy, ExaggerationSchedulePolicy, TsNetConfig,
    compute_critical_exaggeration, critically_damped_release_step,
};
use egraph::neighborhood::Hop2Budget;
use wasm_bindgen::prelude::*;

use crate::csr_graph::JsGraph;
use crate::js_convert::{core_err_to_js, invalid_input_err};
use crate::js_options::{get_prop, is_plain_js_object, opt_f64_prop};
use crate::neighborhood_types::JsSparseProbabilities;
use crate::pluggable_policies::parse_hop2_budget;
use crate::tsnet::TsNetInner;

/// Explicit early-exaggeration schedule policy for `TsNetSolver`.
#[wasm_bindgen(js_name = ExaggerationSchedulePolicy)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JsExaggerationSchedulePolicy {
    pub(crate) inner: ExaggerationSchedulePolicy,
}

#[wasm_bindgen(js_class = ExaggerationSchedulePolicy)]
impl JsExaggerationSchedulePolicy {
    #[wasm_bindgen(js_name = fixedStages)]
    pub fn fixed_stages() -> Self {
        Self {
            inner: ExaggerationSchedulePolicy::FixedStages,
        }
    }

    #[wasm_bindgen(js_name = spectralBelowCritical)]
    pub fn spectral_below_critical(
        margin: Option<f64>,
    ) -> Result<JsExaggerationSchedulePolicy, JsValue> {
        let inner = ExaggerationSchedulePolicy::SpectralBelowCritical {
            margin: margin.unwrap_or(0.1),
        };
        inner.validate().map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    #[wasm_bindgen(getter)]
    pub fn kind(&self) -> String {
        match self.inner {
            ExaggerationSchedulePolicy::FixedStages => "fixedStages",
            ExaggerationSchedulePolicy::SpectralBelowCritical { .. } => "spectralBelowCritical",
            _ => "unknown",
        }
        .to_owned()
    }

    #[wasm_bindgen(getter)]
    pub fn margin(&self) -> Option<f64> {
        match self.inner {
            ExaggerationSchedulePolicy::SpectralBelowCritical { margin } => Some(margin),
            _ => None,
        }
    }
}

/// Explicit stage-transition exaggeration release damping policy for `TsNetSolver`.
#[wasm_bindgen(js_name = ExaggerationReleasePolicy)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JsExaggerationReleasePolicy {
    pub(crate) inner: ExaggerationReleasePolicy,
}

#[wasm_bindgen(js_class = ExaggerationReleasePolicy)]
impl JsExaggerationReleasePolicy {
    pub fn standard() -> Self {
        Self {
            inner: ExaggerationReleasePolicy::Standard,
        }
    }

    #[wasm_bindgen(js_name = criticallyDampedZetaOne)]
    pub fn critically_damped_zeta_one() -> Self {
        Self {
            inner: ExaggerationReleasePolicy::CriticallyDampedZetaOne,
        }
    }

    #[wasm_bindgen(getter)]
    pub fn kind(&self) -> String {
        match self.inner {
            ExaggerationReleasePolicy::Standard => "standard",
            ExaggerationReleasePolicy::CriticallyDampedZetaOne => "criticallyDampedZetaOne",
            _ => "unknown",
        }
        .to_owned()
    }
}

pub(crate) fn parse_exaggeration_schedule_policy(
    val: &JsValue,
) -> Result<ExaggerationSchedulePolicy, JsValue> {
    if !is_plain_js_object(val) {
        return Err(invalid_input_err(
            "exaggerationSchedule must be an ExaggerationSchedulePolicy instance or plain object",
        ));
    }
    let kind = get_prop(val, "kind")?
        .as_string()
        .ok_or_else(|| invalid_input_err("exaggerationSchedule.kind must be a string"))?;
    let policy = match kind.as_str() {
        "fixedStages" => ExaggerationSchedulePolicy::FixedStages,
        "spectralBelowCritical" => ExaggerationSchedulePolicy::SpectralBelowCritical {
            margin: opt_f64_prop(val, "margin", 0.1)?,
        },
        other => {
            return Err(invalid_input_err(format!(
                "unknown exaggerationSchedule.kind '{other}'; expected 'fixedStages' or 'spectralBelowCritical'"
            )));
        }
    };
    policy.validate().map_err(core_err_to_js)?;
    Ok(policy)
}

pub(crate) fn parse_exaggeration_release_policy(
    val: &JsValue,
) -> Result<ExaggerationReleasePolicy, JsValue> {
    if !is_plain_js_object(val) {
        return Err(invalid_input_err(
            "releaseDamping must be an ExaggerationReleasePolicy instance or plain object",
        ));
    }
    let kind = get_prop(val, "kind")?
        .as_string()
        .ok_or_else(|| invalid_input_err("releaseDamping.kind must be a string"))?;
    let policy = match kind.as_str() {
        "standard" => ExaggerationReleasePolicy::Standard,
        "criticallyDampedZetaOne" => ExaggerationReleasePolicy::CriticallyDampedZetaOne,
        other => {
            return Err(invalid_input_err(format!(
                "unknown releaseDamping.kind '{other}'; expected 'standard' or 'criticallyDampedZetaOne'"
            )));
        }
    };
    policy.validate().map_err(core_err_to_js)?;
    Ok(policy)
}

pub(crate) fn amari_alpha_from_inner(inner: &TsNetInner) -> Option<f64> {
    match inner {
        TsNetInner::Dim2(s) => s.config().amari_alpha(),
        TsNetInner::Dim3(s) => s.config().amari_alpha(),
        TsNetInner::DimN(s) => s.config().amari_alpha(),
        TsNetInner::Manifold(s) => s.config().amari_alpha(),
    }
}

pub(crate) fn exag_schedule_from_inner(inner: &TsNetInner) -> JsExaggerationSchedulePolicy {
    let policy = match inner {
        TsNetInner::Dim2(s) => s.config().exaggeration_schedule(),
        TsNetInner::Dim3(s) => s.config().exaggeration_schedule(),
        TsNetInner::DimN(s) => s.config().exaggeration_schedule(),
        TsNetInner::Manifold(s) => s.config().exaggeration_schedule(),
    };
    JsExaggerationSchedulePolicy { inner: policy }
}

pub(crate) fn release_damping_from_inner(inner: &TsNetInner) -> JsExaggerationReleasePolicy {
    let policy = match inner {
        TsNetInner::Dim2(s) => s.config().release_damping(),
        TsNetInner::Dim3(s) => s.config().release_damping(),
        TsNetInner::DimN(s) => s.config().release_damping(),
        TsNetInner::Manifold(s) => s.config().release_damping(),
    };
    JsExaggerationReleasePolicy { inner: policy }
}

/// Computes `1 / ((N - 1) * lambda_2(L_P))` for symmetric joint probabilities `probs`.
#[wasm_bindgen(js_name = computeCriticalExaggeration)]
pub fn js_compute_critical_exaggeration(
    graph: &JsGraph,
    probs: &JsSparseProbabilities,
) -> Result<f64, JsValue> {
    compute_critical_exaggeration(graph.inner(), probs.inner()).map_err(core_err_to_js)
}

/// Advances one critically damped (`zeta = 1`) release filter step, returning `[xNext, vNext]`.
#[wasm_bindgen(js_name = criticallyDampedReleaseStep)]
pub fn js_critically_damped_release_step(
    x: f64,
    v: f64,
    x_target: f64,
    omega0: f64,
    dt: f64,
) -> Result<Vec<f64>, JsValue> {
    if !x.is_finite()
        || !v.is_finite()
        || !x_target.is_finite()
        || !omega0.is_finite()
        || !dt.is_finite()
    {
        return Err(invalid_input_err(
            "criticallyDampedReleaseStep arguments must be finite",
        ));
    }
    if omega0 < 0.0 || dt < 0.0 {
        return Err(invalid_input_err(
            "criticallyDampedReleaseStep omega0 and dt must be >= 0.0",
        ));
    }
    let (xn, vn) = critically_damped_release_step(x, v, x_target, omega0, dt);
    Ok(vec![xn, vn])
}

pub(crate) fn apply_stage_annealing_options(
    options: &JsValue,
    cfg: &mut TsNetConfig,
) -> Result<(), JsValue> {
    if options.is_undefined() || options.is_null() {
        return Ok(());
    }
    let sw2_val = get_prop(options, "stageW2")?;
    if !sw2_val.is_undefined() && !sw2_val.is_null() {
        let iter = js_sys::try_iter(&sw2_val)
            .map_err(|err| invalid_input_err(format!("failed to iterate stageW2: {err:?}")))?
            .ok_or_else(|| invalid_input_err("stageW2 must be an array of (number | null)"))?;
        let mut vals = Vec::with_capacity(cfg.stages.len());
        for item_res in iter {
            let item = item_res
                .map_err(|err| invalid_input_err(format!("failed to read stageW2: {err:?}")))?;
            if item.is_null() || item.is_undefined() {
                vals.push(None);
            } else {
                let v = item
                    .as_f64()
                    .ok_or_else(|| invalid_input_err("stageW2 entries must be number or null"))?;
                vals.push(Some(v));
            }
        }
        if vals.len() != cfg.stages.len() {
            return Err(invalid_input_err(format!(
                "stageW2 length ({}) must match stages length ({})",
                vals.len(),
                cfg.stages.len()
            )));
        }
        for (stage, w) in cfg.stages.iter_mut().zip(vals) {
            stage.w2 = w;
        }
    }
    let shb_val = get_prop(options, "stageHop2Budgets")?;
    if !shb_val.is_undefined() && !shb_val.is_null() {
        let iter = js_sys::try_iter(&shb_val)
            .map_err(|err| {
                invalid_input_err(format!("failed to iterate stageHop2Budgets: {err:?}"))
            })?
            .ok_or_else(|| {
                invalid_input_err("stageHop2Budgets must be an array of (Hop2Budget | null)")
            })?;
        let mut vals: Vec<Option<Hop2Budget>> = Vec::with_capacity(cfg.stages.len());
        for item_res in iter {
            let item = item_res.map_err(|err| {
                invalid_input_err(format!("failed to read stageHop2Budgets: {err:?}"))
            })?;
            if item.is_null() || item.is_undefined() {
                vals.push(None);
            } else {
                vals.push(Some(parse_hop2_budget(&item)?));
            }
        }
        if vals.len() != cfg.stages.len() {
            return Err(invalid_input_err(format!(
                "stageHop2Budgets length ({}) must match stages length ({})",
                vals.len(),
                cfg.stages.len()
            )));
        }
        for (stage, b) in cfg.stages.iter_mut().zip(vals) {
            stage.hop2_budget = b;
        }
    }
    cfg.validate().map_err(core_err_to_js)?;
    Ok(())
}

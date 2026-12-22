//! Option, stage, and `(target, backend)` parsers for `TsNetSolver`.

use egraph::layout::{
    TsNetConfig, TsNetStage,
    neighbor::{
        BarnesHut as NeighborBarnesHut, Exact as NeighborExact, FitFft, LinearFft, TsNetBackend2d,
        TsNetBackend3d,
    },
};
use egraph::neighborhood::{Hop2Budget, SymmetrizationMode, TwoHopSamplingMode};
use egraph::spatial::KernelCompensationPolicy;
use wasm_bindgen::{JsCast, prelude::*};

use crate::enums::{
    EntropyKernel as JsEntropyKernel, TargetKind, TsNetBackend,
    TwoHopSamplingMode as JsTwoHopSamplingMode,
};
use crate::js_convert::{
    core_err_to_js, invalid_input_err, parse_non_negative_usize, unsupported_err,
};
use crate::js_options::{
    check_options_arg, get_prop, is_plain_js_object, opt_bool_prop, opt_enum_prop, opt_f64_prop,
    opt_seed_prop_with_default, opt_target_kind, opt_usize_prop, parse_enum_value,
};
use crate::pluggable_policies::{parse_hop2_budget, parse_kernel_compensation_policy};
use crate::t_fdp::parse_ibfft_from_options;
use crate::tsnet_conformal::parse_field_repulsion_kernel;
use crate::tsnet_precond::{parse_field_accel_policy, parse_scale_normalized_polish_config};

pub(crate) enum TsNetBackendChoice {
    Dim2(TsNetBackend2d),
    Dim3(TsNetBackend3d),
    DimN(NeighborExact),
    Manifold(NeighborExact),
}

pub(crate) fn tsnet_resolved_backend_2d(backend: &TsNetBackend2d) -> TsNetBackend {
    match backend {
        TsNetBackend2d::Exact(_) => TsNetBackend::Exact,
        TsNetBackend2d::BarnesHut(_) => TsNetBackend::BarnesHut,
        TsNetBackend2d::FitFft(_) => TsNetBackend::FitFft,
        TsNetBackend2d::LinearFft(_) => TsNetBackend::LinearFft,
        _ => TsNetBackend::LinearFft,
    }
}

pub(crate) fn tsnet_resolved_backend_3d(backend: &TsNetBackend3d) -> TsNetBackend {
    match backend {
        TsNetBackend3d::Exact(_) => TsNetBackend::Exact,
        TsNetBackend3d::BarnesHut(_) => TsNetBackend::BarnesHut,
        _ => TsNetBackend::BarnesHut,
    }
}

pub(crate) fn parse_stage_iterations_val(
    si_val: &JsValue,
    expected_len: Option<usize>,
) -> Result<Vec<usize>, JsValue> {
    let mut vals = Vec::with_capacity(expected_len.unwrap_or(3));
    if let Some(arr) = si_val.dyn_ref::<js_sys::Uint32Array>() {
        for v in arr.to_vec() {
            vals.push(v as usize);
        }
    } else if !si_val.is_string() && si_val.is_object() {
        let iter = js_sys::try_iter(si_val)
            .map_err(|err| {
                invalid_input_err(format!("failed to iterate stageIterations: {err:?}"))
            })?
            .ok_or_else(|| invalid_input_err("stageIterations must be an integer array"))?;
        for item_res in iter {
            let item = item_res.map_err(|err| {
                invalid_input_err(format!("failed to read stageIterations: {err:?}"))
            })?;
            let num = item
                .as_f64()
                .ok_or_else(|| invalid_input_err("stageIterations entries must be integers"))?;
            vals.push(parse_non_negative_usize(num, "stageIterations")?);
        }
    } else {
        return Err(invalid_input_err(
            "stageIterations must be an integer array",
        ));
    }
    if vals.is_empty() {
        return Err(invalid_input_err("stageIterations must not be empty"));
    }
    if let Some(exp) = expected_len
        && vals.len() != exp
    {
        return Err(invalid_input_err(format!(
            "stageIterations must have length {exp}, got {}",
            vals.len()
        )));
    }
    Ok(vals)
}

pub(crate) fn parse_stages_array(stages: &JsValue) -> Result<Vec<TsNetStage>, JsValue> {
    if stages.is_null()
        || stages.is_undefined()
        || stages.is_string()
        || !stages.is_object()
        || stages.is_instance_of::<js_sys::Set>()
        || stages.is_instance_of::<js_sys::Map>()
    {
        return Err(invalid_input_err(
            "stages must be an array or iterable of TsNetStage objects",
        ));
    }
    let iter = js_sys::try_iter(stages)
        .map_err(|err| invalid_input_err(format!("failed to iterate stages: {err:?}")))?
        .ok_or_else(|| {
            invalid_input_err("stages must be an array or iterable of TsNetStage objects")
        })?;
    let mut out = Vec::new();
    for item_res in iter {
        let item = item_res
            .map_err(|err| invalid_input_err(format!("failed to read stage item: {err:?}")))?;
        if !is_plain_js_object(&item) {
            return Err(invalid_input_err(
                "each stage entry must be a TsNetStage or plain stage object",
            ));
        }
        let iters = opt_usize_prop(&item, "iterations", 0)?;
        let exagg = opt_f64_prop(&item, "exaggeration", 1.0)?;
        let lambda_kl = opt_f64_prop(&item, "lambdaKl", 1.0)?;
        let lambda_c = opt_f64_prop(&item, "lambdaC", 0.0)?;
        let lambda_r = opt_f64_prop(&item, "lambdaR", 0.0)?;
        let lambda_metric = opt_f64_prop(&item, "lambdaMetric", 0.0)?;
        let coercive_1hop = opt_f64_prop(&item, "coercive1hop", 0.0)?;
        let spring_1hop = opt_f64_prop(&item, "spring1hop", 0.0)?;
        let spring_deadzone = opt_f64_prop(&item, "springDeadzone", 0.0)?;
        let learning_rate = opt_override_f64_prop(&item, "learningRate", None)?;
        let momentum = opt_override_f64_prop(&item, "momentum", None)?;
        let use_coarse_2hop = opt_bool_prop(&item, "useCoarse2hop", false)?;
        let w2 = opt_override_f64_prop(&item, "w2", None)?;
        let hb_val = get_prop(&item, "hop2Budget")?;
        let hop2_budget = if hb_val.is_undefined() || hb_val.is_null() {
            None
        } else {
            Some(parse_hop2_budget(&hb_val)?)
        };
        let stage = TsNetStage::new()
            .with_iterations(iters)
            .with_exaggeration(exagg)
            .with_lambda_kl(lambda_kl)
            .with_lambda_c(lambda_c)
            .with_lambda_r(lambda_r)
            .with_lambda_metric(lambda_metric)
            .with_coercive_1hop(coercive_1hop)
            .with_spring_1hop(spring_1hop)
            .with_spring_deadzone(spring_deadzone)
            .with_learning_rate(learning_rate)
            .with_momentum(momentum)
            .with_coarse_2hop(use_coarse_2hop)
            .with_w2(w2)
            .with_hop2_budget(hop2_budget);
        stage
            .validate()
            .map_err(crate::js_convert::core_err_to_js)?;
        out.push(stage);
    }
    Ok(out)
}

pub(crate) fn parse_sampling_mode_from_options(
    options: &JsValue,
    default: TwoHopSamplingMode,
) -> Result<TwoHopSamplingMode, JsValue> {
    if let Some(m) = opt_enum_prop::<JsTwoHopSamplingMode>(options, "mode", "TsNetSolver")? {
        return Ok(m.into());
    }
    Ok(default)
}

pub(crate) fn opt_override_usize_prop(
    obj: &JsValue,
    key: &str,
    default: Option<usize>,
) -> Result<Option<usize>, JsValue> {
    let val = get_prop(obj, key)?;
    if val.is_undefined() {
        return Ok(default);
    }
    if val.is_null() {
        return Ok(None);
    }
    let num = val
        .as_f64()
        .ok_or_else(|| invalid_input_err(format!("options.{key} must be an integer number")))?;
    parse_non_negative_usize(num, key).map(Some)
}

pub(crate) fn opt_override_f64_prop(
    obj: &JsValue,
    key: &str,
    default: Option<f64>,
) -> Result<Option<f64>, JsValue> {
    let val = get_prop(obj, key)?;
    if val.is_undefined() {
        return Ok(default);
    }
    if val.is_null() {
        return Ok(None);
    }
    val.as_f64()
        .map(Some)
        .ok_or_else(|| invalid_input_err(format!("options.{key} must be a number")))
}

pub(crate) fn parse_tsnet_options(
    options: &JsValue,
    ctx: &str,
) -> Result<(TsNetConfig, TargetKind, TsNetBackendChoice), JsValue> {
    parse_tsnet_options_with_base(options, ctx, TsNetConfig::pure_2hop(), false)
}

pub(crate) fn parse_tsnet_options_with_base(
    options: &JsValue,
    ctx: &str,
    base_cfg: TsNetConfig,
    allow_variable_stages: bool,
) -> Result<(TsNetConfig, TargetKind, TsNetBackendChoice), JsValue> {
    let mut cfg = base_cfg;
    let has_opts = check_options_arg(options, ctx)?;
    let target = if has_opts {
        opt_target_kind(options, ctx)?
    } else {
        TargetKind::Layout2d
    };
    let backend_opt = if has_opts {
        opt_enum_prop::<TsNetBackend>(options, "backend", ctx)?
    } else {
        None
    };
    let mut bh_cfg = NeighborBarnesHut::default();
    let mut exact_cfg = NeighborExact::default();
    let mut kernel_cache_tol = FitFft::default().kernel_cache_tolerance;
    let mut kernel_comp = KernelCompensationPolicy::None;
    let ibfft_cfg = if has_opts {
        bh_cfg.theta = opt_f64_prop(options, "theta", bh_cfg.theta)?;
        bh_cfg.quadtree_max_depth =
            opt_usize_prop(options, "quadtreeMaxDepth", bh_cfg.quadtree_max_depth)?;
        bh_cfg.coincident_dist_sq =
            opt_f64_prop(options, "coincidentDistSq", bh_cfg.coincident_dist_sq)?;
        exact_cfg.min_total_z = opt_f64_prop(options, "minTotalZ", exact_cfg.min_total_z)?;
        exact_cfg.entropy_min_dist =
            opt_f64_prop(options, "entropyMinDist", exact_cfg.entropy_min_dist)?;
        kernel_cache_tol = opt_f64_prop(options, "kernelCacheTolerance", kernel_cache_tol)?;
        let kc_val = get_prop(options, "kernelCompensation")?;
        if !kc_val.is_undefined() && !kc_val.is_null() {
            kernel_comp = parse_kernel_compensation_policy(&kc_val)?;
        }
        parse_ibfft_from_options(options)?
    } else {
        Default::default()
    };
    bh_cfg.validate().map_err(core_err_to_js)?;
    exact_cfg.validate().map_err(core_err_to_js)?;

    let backend_choice = match (target, backend_opt) {
        (TargetKind::Layout2d, None | Some(TsNetBackend::LinearFft)) => {
            let lin_fft = LinearFft::new()
                .with_ibfft(ibfft_cfg)
                .with_kernel_cache_tolerance(kernel_cache_tol)
                .with_kernel_compensation(kernel_comp);
            lin_fft.validate().map_err(core_err_to_js)?;
            TsNetBackendChoice::Dim2(TsNetBackend2d::LinearFft(lin_fft))
        }
        (TargetKind::Layout2d, Some(TsNetBackend::Exact)) => {
            TsNetBackendChoice::Dim2(TsNetBackend2d::Exact(exact_cfg))
        }
        (TargetKind::Layout2d, Some(TsNetBackend::BarnesHut)) => {
            TsNetBackendChoice::Dim2(TsNetBackend2d::BarnesHut(bh_cfg))
        }
        (TargetKind::Layout2d, Some(TsNetBackend::FitFft)) => {
            let fit_fft = FitFft::new()
                .with_ibfft(ibfft_cfg)
                .with_kernel_cache_tolerance(kernel_cache_tol)
                .with_kernel_compensation(kernel_comp);
            fit_fft.validate().map_err(core_err_to_js)?;
            TsNetBackendChoice::Dim2(TsNetBackend2d::FitFft(fit_fft))
        }
        (TargetKind::Layout3d, None | Some(TsNetBackend::BarnesHut)) => {
            TsNetBackendChoice::Dim3(TsNetBackend3d::BarnesHut(bh_cfg))
        }
        (TargetKind::Layout3d, Some(TsNetBackend::Exact)) => {
            TsNetBackendChoice::Dim3(TsNetBackend3d::Exact(exact_cfg))
        }
        (TargetKind::Layout3d, Some(b)) => {
            return Err(unsupported_err(format!(
                "TsNetSolver target Layout3d does not support 2D backend {b:?}"
            )));
        }
        (TargetKind::LayoutNd, None | Some(TsNetBackend::Exact)) => {
            TsNetBackendChoice::DimN(exact_cfg)
        }
        (TargetKind::LayoutNd, Some(b)) => {
            return Err(unsupported_err(format!(
                "TsNetSolver target LayoutNd only supports TsNetBackend.Exact, got {b:?}"
            )));
        }
        (TargetKind::Manifold2d, None | Some(TsNetBackend::Exact)) => {
            TsNetBackendChoice::Manifold(exact_cfg)
        }
        (TargetKind::Manifold2d, Some(b)) => {
            return Err(unsupported_err(format!(
                "TsNetSolver target Manifold2d only supports TsNetBackend.Exact, got {b:?}"
            )));
        }
    };

    if has_opts {
        cfg.perplexity_c = opt_f64_prop(options, "perplexityC", cfg.perplexity_c)?;
        cfg.min_perplexity = opt_f64_prop(options, "minPerplexity", cfg.min_perplexity)?;
        cfg.max_perplexity = opt_f64_prop(options, "maxPerplexity", cfg.max_perplexity)?;
        cfg.power = opt_f64_prop(options, "power", cfg.power)?;
        cfg.sigma_iters = opt_usize_prop(options, "sigmaIters", cfg.sigma_iters)?;
        cfg.sigma_tolerance = opt_f64_prop(options, "sigmaTolerance", cfg.sigma_tolerance)?;
        if opt_bool_prop(options, "rowNormalize", false)? {
            cfg.symmetrization = SymmetrizationMode::RowNormalized;
        }
        cfg.jacobi_precondition =
            opt_bool_prop(options, "jacobiPrecondition", cfg.jacobi_precondition)?;

        let stages_val = get_prop(options, "stages")?;
        let has_explicit_stages = !stages_val.is_undefined() && !stages_val.is_null();
        if has_explicit_stages {
            cfg.stages = parse_stages_array(&stages_val)?;
        } else {
            let si_val = get_prop(options, "stageIterations")?;
            if !si_val.is_undefined() && !si_val.is_null() {
                let expected = if allow_variable_stages {
                    None
                } else {
                    Some(cfg.stages.len())
                };
                let iters = parse_stage_iterations_val(&si_val, expected)?;
                if iters.len() == cfg.stages.len() {
                    for (stage, iter_count) in cfg.stages.iter_mut().zip(iters) {
                        stage.iterations = iter_count;
                    }
                } else {
                    let mut new_stages = Vec::with_capacity(iters.len());
                    for (idx, iter_count) in iters.into_iter().enumerate() {
                        let mut st = cfg
                            .stages
                            .get(idx)
                            .or_else(|| cfg.stages.last())
                            .cloned()
                            .unwrap_or_default();
                        st.iterations = iter_count;
                        new_stages.push(st);
                    }
                    cfg.stages = new_stages;
                }
            }
            let exagg_val = get_prop(options, "exaggeration")?;
            if !exagg_val.is_undefined() && !exagg_val.is_null() {
                let exagg = opt_f64_prop(options, "exaggeration", 1.0)?;
                let s0 = cfg.stages.get_mut(0).ok_or_else(|| {
                    invalid_input_err("exaggeration requires at least 1 optimization stage")
                })?;
                s0.exaggeration = exagg;
            }
            let lc1_val = get_prop(options, "lambdaCStage1")?;
            if !lc1_val.is_undefined() && !lc1_val.is_null() {
                let lc1 = opt_f64_prop(options, "lambdaCStage1", 0.0)?;
                let s0 = cfg.stages.get_mut(0).ok_or_else(|| {
                    invalid_input_err("lambdaCStage1 requires at least 1 optimization stage")
                })?;
                s0.lambda_c = lc1;
            }
            let lc2_val = get_prop(options, "lambdaCStage2")?;
            if !lc2_val.is_undefined() && !lc2_val.is_null() {
                let lc2 = opt_f64_prop(options, "lambdaCStage2", 0.0)?;
                let s1 = cfg.stages.get_mut(1).ok_or_else(|| {
                    invalid_input_err("lambdaCStage2 requires at least 2 optimization stages")
                })?;
                s1.lambda_c = lc2;
            }
            let lr2_val = get_prop(options, "lambdaRStage2")?;
            if !lr2_val.is_undefined() && !lr2_val.is_null() {
                let lr2 = opt_f64_prop(options, "lambdaRStage2", 0.0)?;
                let s1 = cfg.stages.get_mut(1).ok_or_else(|| {
                    invalid_input_err("lambdaRStage2 requires at least 2 optimization stages")
                })?;
                s1.lambda_r = lr2;
            }
            let lc3_val = get_prop(options, "lambdaCStage3")?;
            if !lc3_val.is_undefined() && !lc3_val.is_null() {
                let lc3 = opt_f64_prop(options, "lambdaCStage3", 0.0)?;
                let n_stages = cfg.stages.len();
                let s2 = cfg.stages.get_mut(2).ok_or_else(|| {
                    invalid_input_err(format!(
                        "lambdaCStage3 requires at least 3 stages, got {n_stages}"
                    ))
                })?;
                s2.lambda_c = lc3;
            }
            let lr3_val = get_prop(options, "lambdaRStage3")?;
            if !lr3_val.is_undefined() && !lr3_val.is_null() {
                let lr3 = opt_f64_prop(options, "lambdaRStage3", 0.0)?;
                let n_stages = cfg.stages.len();
                let s2 = cfg.stages.get_mut(2).ok_or_else(|| {
                    invalid_input_err(format!(
                        "lambdaRStage3 requires at least 3 stages, got {n_stages}"
                    ))
                })?;
                s2.lambda_r = lr3;
            }
        }
        let lr_val = get_prop(options, "learningRate")?;
        if !lr_val.is_undefined() && !lr_val.is_null() {
            cfg.learning_rate = opt_f64_prop(options, "learningRate", cfg.learning_rate)?;
            if !has_explicit_stages {
                for stage in &mut cfg.stages {
                    stage.learning_rate = None;
                }
            }
        }
        let mom_val = get_prop(options, "momentum")?;
        if !mom_val.is_undefined() && !mom_val.is_null() {
            cfg.momentum = opt_f64_prop(options, "momentum", cfg.momentum)?;
            if !has_explicit_stages {
                for stage in &mut cfg.stages {
                    stage.momentum = None;
                }
            }
        }
        cfg.epsilon_r = opt_f64_prop(options, "epsilonR", cfg.epsilon_r)?;
        let rk_val = get_prop(options, "repulsionKernel")?;
        if !rk_val.is_undefined() && !rk_val.is_null() {
            cfg.repulsion_kernel = parse_field_repulsion_kernel(&rk_val)?;
        }
        cfg.final_lr_floor = opt_f64_prop(options, "finalLrFloor", cfg.final_lr_floor)?;
        cfg.alpha_update_interval =
            opt_usize_prop(options, "alphaUpdateInterval", cfg.alpha_update_interval)?;
        cfg.min_lambda_sum = opt_f64_prop(options, "minLambdaSum", cfg.min_lambda_sum)?;
        cfg.lr_warmup_steps = opt_usize_prop(options, "lrWarmupSteps", cfg.lr_warmup_steps)?;
        cfg.max_step_norm = opt_override_f64_prop(options, "maxStepNorm", cfg.max_step_norm)?;
        cfg.adaptive_gains = opt_bool_prop(options, "adaptiveGains", cfg.adaptive_gains)?;
        let ek_val = get_prop(options, "entropyKernel")?;
        if !ek_val.is_undefined() && !ek_val.is_null() {
            let ek: JsEntropyKernel = parse_enum_value(&ek_val, &format!("{ctx}.entropyKernel"))?;
            cfg.entropy_kernel = ek.into();
        }
        cfg.continuous_exag_cosine =
            opt_bool_prop(options, "continuousExagCosine", cfg.continuous_exag_cosine)?;
        cfg.stage3_decay_tether_to_zero = opt_bool_prop(
            options,
            "stage3DecayTetherToZero",
            cfg.stage3_decay_tether_to_zero,
        )?;
        cfg.coarse_max_2hop_per_node = opt_override_usize_prop(
            options,
            "coarseMax2hopPerNode",
            cfg.coarse_max_2hop_per_node,
        )?;
        let ap_val = get_prop(options, "accelPolicy")?;
        if !ap_val.is_undefined() && !ap_val.is_null() {
            cfg.accel_policy = parse_field_accel_policy(&ap_val)?;
        }
        let pol_val = get_prop(options, "scaleNormalizedPolish")?;
        if !pol_val.is_undefined() && !pol_val.is_null() {
            cfg.polish_config = Some(parse_scale_normalized_polish_config(&pol_val)?);
        }
        cfg.seed = opt_seed_prop_with_default(options, cfg.seed)?;
    }
    cfg.validate().map_err(core_err_to_js)?;

    Ok((cfg, target, backend_choice))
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

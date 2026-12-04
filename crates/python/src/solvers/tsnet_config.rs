//! Backend resolution, stage/cap validation, and `TsNetConfig` builders for `TsNetSolver`.

use egraph::layout::neighbor::{BarnesHut as NeighborBarnesHut, Exact as NeighborExact};
use egraph::layout::{
    Auto2d, Auto3d, FitFft, LinearFft, TsNetBackend2d, TsNetBackend3d, TsNetConfig,
};
use egraph::neighborhood::SymmetrizationMode;
use egraph::spatial::{EntropyKernel, IbFftConfig, InterpolationOrder};
use numpy::{PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

use crate::enums::{PyTargetKind, PyTsNetBackend};
use crate::errors::{
    core_error_to_py, dimension_mismatch_err, invalid_input_err, unsupported_operation_err,
};
use crate::ffi_convert::{extract_non_negative_usize, is_non_sequence_container};

pub(super) enum ResolvedTsNetBackend {
    L2(TsNetBackend2d),
    L3(TsNetBackend3d),
    Nd(NeighborExact),
    M2(NeighborExact),
}

pub(super) struct TsNetBackendOpts {
    pub(super) exact_threshold: usize,
    pub(super) min_total_z: f64,
    pub(super) entropy_min_dist: f64,
    pub(super) quadtree_max_depth: usize,
    pub(super) coincident_dist_sq: f64,
}

pub(super) fn parse_stage_iterations_len(
    obj: &Bound<'_, PyAny>,
    expected_len: usize,
) -> PyResult<Vec<usize>> {
    if is_non_sequence_container(obj) {
        return Err(PyTypeError::new_err(format!(
            "stage_iterations must be a sequence of {expected_len} positive integers"
        )));
    }
    if let Ok(arr) = obj.cast::<PyUntypedArray>()
        && arr.ndim() != 1
    {
        return Err(dimension_mismatch_err(format!(
            "stage_iterations must be a 1D sequence of {expected_len} positive integers, got {}D",
            arr.ndim()
        )));
    }
    let iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err(format!(
            "stage_iterations must be a sequence of {expected_len} positive integers"
        ))
    })?;
    let mut vals = Vec::with_capacity(expected_len);
    for item_res in iter {
        let item = item_res?;
        let val = extract_non_negative_usize(&item, "stage_iterations entry")?;
        if val == 0 {
            return Err(invalid_input_err(
                "stage_iterations entries must be positive (>= 1)",
            ));
        }
        vals.push(val);
    }
    if vals.len() != expected_len {
        return Err(dimension_mismatch_err(format!(
            "stage_iterations must have length {expected_len}, got {}",
            vals.len()
        )));
    }
    Ok(vals)
}

fn parse_stage_two_hop_caps(
    obj: &Bound<'_, PyAny>,
    expected_len: usize,
) -> PyResult<Vec<Option<usize>>> {
    if is_non_sequence_container(obj) {
        return Err(PyTypeError::new_err(format!(
            "stage_two_hop_caps must be a sequence of {expected_len} entries (int | None)"
        )));
    }
    if let Ok(arr) = obj.cast::<PyUntypedArray>()
        && arr.ndim() != 1
    {
        return Err(dimension_mismatch_err(format!(
            "stage_two_hop_caps must be a 1D sequence of {expected_len} entries, got {}D",
            arr.ndim()
        )));
    }
    let iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err(format!(
            "stage_two_hop_caps must be a sequence of {expected_len} entries (int | None)"
        ))
    })?;
    let mut vals = Vec::with_capacity(expected_len);
    for item_res in iter {
        let item = item_res?;
        if item.is_none() {
            vals.push(None);
        } else {
            vals.push(Some(extract_non_negative_usize(
                &item,
                "stage_two_hop_caps entry",
            )?));
        }
    }
    if vals.len() != expected_len {
        return Err(dimension_mismatch_err(format!(
            "stage_two_hop_caps must have length {expected_len}, got {}",
            vals.len()
        )));
    }
    Ok(vals)
}

#[inline]
fn cap_le(a: Option<usize>, b: Option<usize>) -> bool {
    match (a, b) {
        (Some(x), Some(y)) => x <= y,
        (Some(_), None) | (None, None) => true,
        (None, Some(_)) => false,
    }
}

pub(super) fn resolve_stage_two_hop_caps(
    cfg: &mut TsNetConfig,
    default_max_2hop: Option<usize>,
    caps_obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<usize>> {
    let Some(obj) = caps_obj else {
        return Ok(default_max_2hop);
    };
    if obj.is_none() {
        return Ok(default_max_2hop);
    }
    let caps = parse_stage_two_hop_caps(obj, cfg.stages.len())?;
    if caps.is_empty() {
        return Ok(default_max_2hop);
    }
    for pair in caps.windows(2) {
        if !cap_le(pair[0], pair[1]) {
            return Err(invalid_input_err(
                "stage_two_hop_caps must be monotonically non-decreasing across stages (with None as uncapped)",
            ));
        }
    }
    let transitions = caps.windows(2).filter(|pair| pair[0] != pair[1]).count();
    match transitions {
        0 => {
            cfg.coarse_max_2hop_per_node = None;
            for stage in &mut cfg.stages {
                stage.use_coarse_2hop = false;
            }
            Ok(caps[0])
        }
        1 => {
            let coarse_cap = caps[0];
            let fine_cap = caps[caps.len() - 1];
            cfg.coarse_max_2hop_per_node = coarse_cap;
            for (stage, &cap) in cfg.stages.iter_mut().zip(caps.iter()) {
                stage.use_coarse_2hop = cap == coarse_cap;
            }
            Ok(fine_cap)
        }
        _ => Err(invalid_input_err(
            "stage_two_hop_caps supports at most two distinct cap levels (coarse prefix followed by fine suffix)",
        )),
    }
}

pub(super) fn validate_and_resolve_tsnet_backend(
    target: PyTargetKind,
    choice: PyTsNetBackend,
    theta: f64,
    ibfft: IbFftConfig,
    backend_opts: &TsNetBackendOpts,
) -> PyResult<ResolvedTsNetBackend> {
    let bh = NeighborBarnesHut::new(theta)
        .with_quadtree_max_depth(backend_opts.quadtree_max_depth)
        .with_coincident_dist_sq(backend_opts.coincident_dist_sq);
    bh.validate().map_err(core_error_to_py)?;
    let exact = NeighborExact::new()
        .with_min_total_z(backend_opts.min_total_z)
        .with_entropy_min_dist(backend_opts.entropy_min_dist);
    exact.validate().map_err(core_error_to_py)?;
    ibfft.validate().map_err(core_error_to_py)?;
    match target {
        PyTargetKind::Layout2d => {
            let b = match choice {
                PyTsNetBackend::Auto | PyTsNetBackend::Auto2d => TsNetBackend2d::Auto(
                    Auto2d::new()
                        .with_exact_threshold(backend_opts.exact_threshold)
                        .with_ibfft(ibfft),
                ),
                PyTsNetBackend::Auto3d => {
                    return Err(unsupported_operation_err(
                        "TsNetBackend.Auto3d only supports TargetKind.Layout3d; use TsNetBackend.Auto or TsNetBackend.Auto2d for TargetKind.Layout2d",
                    ));
                }
                PyTsNetBackend::Exact => TsNetBackend2d::Exact(exact),
                PyTsNetBackend::BarnesHut => TsNetBackend2d::BarnesHut(bh),
                PyTsNetBackend::FitFft => TsNetBackend2d::FitFft(FitFft::new().with_ibfft(ibfft)),
                PyTsNetBackend::LinearFft => {
                    TsNetBackend2d::LinearFft(LinearFft::new().with_ibfft(ibfft))
                }
            };
            Ok(ResolvedTsNetBackend::L2(b))
        }
        PyTargetKind::Layout3d => {
            let b = match choice {
                PyTsNetBackend::Auto | PyTsNetBackend::Auto3d => TsNetBackend3d::Auto(
                    Auto3d::new()
                        .with_exact_threshold(backend_opts.exact_threshold)
                        .with_barnes_hut(bh),
                ),
                PyTsNetBackend::Auto2d => {
                    return Err(unsupported_operation_err(
                        "TsNetBackend.Auto2d only supports TargetKind.Layout2d; use TsNetBackend.Auto or TsNetBackend.Auto3d for TargetKind.Layout3d",
                    ));
                }
                PyTsNetBackend::Exact => TsNetBackend3d::Exact(exact),
                PyTsNetBackend::BarnesHut => TsNetBackend3d::BarnesHut(bh),
                PyTsNetBackend::FitFft | PyTsNetBackend::LinearFft => {
                    return Err(unsupported_operation_err(
                        "FFT tsNET backends (TsNetBackend.FitFft / TsNetBackend.LinearFft) only support TargetKind.Layout2d; use Auto, Auto3d, BarnesHut, or Exact for TargetKind.Layout3d",
                    ));
                }
            };
            Ok(ResolvedTsNetBackend::L3(b))
        }
        PyTargetKind::LayoutNd => match choice {
            PyTsNetBackend::Auto | PyTsNetBackend::Exact => Ok(ResolvedTsNetBackend::Nd(exact)),
            PyTsNetBackend::Auto2d
            | PyTsNetBackend::Auto3d
            | PyTsNetBackend::BarnesHut
            | PyTsNetBackend::FitFft
            | PyTsNetBackend::LinearFft => Err(unsupported_operation_err(
                "tsNET with TargetKind.LayoutNd only supports TsNetBackend.Exact (or Auto) repulsion; use TargetKind.Layout2d or TargetKind.Layout3d for spatial/FFT approximations",
            )),
        },
        PyTargetKind::Manifold2d => match choice {
            PyTsNetBackend::Auto | PyTsNetBackend::Exact => Ok(ResolvedTsNetBackend::M2(exact)),
            PyTsNetBackend::Auto2d
            | PyTsNetBackend::Auto3d
            | PyTsNetBackend::BarnesHut
            | PyTsNetBackend::FitFft
            | PyTsNetBackend::LinearFft => Err(unsupported_operation_err(
                "tsNET with TargetKind.Manifold2d only supports TsNetBackend.Exact (or Auto) geodesic repulsion; use TargetKind.Layout2d or TargetKind.Layout3d for spatial/FFT approximations",
            )),
        },
    }
}

pub(super) struct TsNetStageOpts<'a, 'py> {
    pub(super) stage_iterations: Option<&'a Bound<'py, PyAny>>,
    pub(super) exaggeration: Option<f64>,
    pub(super) lambda_c_stage1: Option<f64>,
    pub(super) lambda_c_stage2: Option<f64>,
    pub(super) lambda_r_stage2: Option<f64>,
    pub(super) lambda_c_stage3: Option<f64>,
    pub(super) lambda_r_stage3: Option<f64>,
    pub(super) learning_rate: Option<f64>,
    pub(super) learning_rate_divisor: Option<f64>,
    pub(super) jacobi_precondition: Option<bool>,
    pub(super) momentum: Option<f64>,
    pub(super) epsilon_r: Option<f64>,
    pub(super) final_lr_floor: Option<f64>,
    pub(super) theta: f64,
    pub(super) intervals: usize,
    pub(super) interpolation_order: Option<usize>,
    pub(super) min_grid_dim: usize,
    pub(super) max_grid_dim: usize,
    pub(super) min_lambda_sum: Option<f64>,
    pub(super) lr_warmup_steps: Option<usize>,
    pub(super) max_step_norm: Option<Option<f64>>,
    pub(super) adaptive_gains: Option<bool>,
    pub(super) entropy_kernel: Option<EntropyKernel>,
    pub(super) kernel_cache_tolerance: Option<f64>,
    pub(super) backend_opts: TsNetBackendOpts,
    pub(super) seed: u64,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_tsnet_config_and_backend(
    base_cfg: TsNetConfig,
    target: PyTargetKind,
    backend: PyTsNetBackend,
    perplexity_c: Option<f64>,
    min_perplexity: Option<f64>,
    max_perplexity: Option<f64>,
    power: Option<f64>,
    sigma_iters: Option<usize>,
    sigma_tolerance: Option<f64>,
    row_normalize: Option<bool>,
    opts: TsNetStageOpts<'_, '_>,
) -> PyResult<(TsNetConfig, ResolvedTsNetBackend)> {
    let order = match opts.interpolation_order {
        Some(ord) => InterpolationOrder::from_order(ord).map_err(core_error_to_py)?,
        None => IbFftConfig::default().order,
    };
    let ibfft = IbFftConfig::default()
        .with_order(order)
        .with_intervals(opts.intervals)
        .with_min_grid_dim(opts.min_grid_dim)
        .with_max_grid_dim(opts.max_grid_dim);
    let resolved =
        validate_and_resolve_tsnet_backend(target, backend, opts.theta, ibfft, &opts.backend_opts)?;
    let mut stages = base_cfg.stages.clone();
    if let Some(obj) = opts.stage_iterations
        && !obj.is_none()
    {
        let iters = parse_stage_iterations_len(obj, stages.len())?;
        for (stage, &it) in stages.iter_mut().zip(iters.iter()) {
            stage.iterations = it;
        }
    }
    if let Some(ex) = opts.exaggeration
        && let Some(s0) = stages.get_mut(0)
    {
        s0.exaggeration = ex;
    }
    if let Some(lc1) = opts.lambda_c_stage1
        && let Some(s0) = stages.get_mut(0)
    {
        s0.lambda_c = lc1;
    }
    if let Some(lc2) = opts.lambda_c_stage2
        && let Some(s1) = stages.get_mut(1)
    {
        s1.lambda_c = lc2;
    }
    if let Some(lr2) = opts.lambda_r_stage2
        && let Some(s1) = stages.get_mut(1)
    {
        s1.lambda_r = lr2;
    }
    if let Some(lc3) = opts.lambda_c_stage3
        && let Some(s2) = stages.get_mut(2)
    {
        s2.lambda_c = lc3;
    }
    if let Some(lr3) = opts.lambda_r_stage3
        && let Some(s2) = stages.get_mut(2)
    {
        s2.lambda_r = lr3;
    }
    if opts.momentum.is_some() {
        for stage in &mut stages {
            stage.momentum = None;
        }
    }
    let sym = match row_normalize {
        Some(true) => SymmetrizationMode::RowNormalized,
        Some(false) => SymmetrizationMode::StandardTsne,
        None => base_cfg.symmetrization,
    };
    let cfg = base_cfg
        .clone()
        .with_perplexity_c(perplexity_c.unwrap_or(base_cfg.perplexity_c))
        .with_min_perplexity(min_perplexity.unwrap_or(base_cfg.min_perplexity))
        .with_max_perplexity(max_perplexity.unwrap_or(base_cfg.max_perplexity))
        .with_power(power.unwrap_or(base_cfg.power))
        .with_sigma_iters(sigma_iters.unwrap_or(base_cfg.sigma_iters))
        .with_sigma_tolerance(sigma_tolerance.unwrap_or(base_cfg.sigma_tolerance))
        .with_symmetrization(sym)
        .with_stages(stages)
        .with_learning_rate(opts.learning_rate.or(base_cfg.learning_rate))
        .with_learning_rate_divisor(
            opts.learning_rate_divisor
                .unwrap_or(base_cfg.learning_rate_divisor),
        )
        .with_jacobi_precondition(
            opts.jacobi_precondition
                .unwrap_or(base_cfg.jacobi_precondition),
        )
        .with_momentum(opts.momentum.unwrap_or(base_cfg.momentum))
        .with_epsilon_r(opts.epsilon_r.unwrap_or(base_cfg.epsilon_r))
        .with_final_lr_floor(opts.final_lr_floor.unwrap_or(base_cfg.final_lr_floor))
        .with_min_lambda_sum(opts.min_lambda_sum.unwrap_or(base_cfg.min_lambda_sum))
        .with_lr_warmup_steps(opts.lr_warmup_steps.unwrap_or(base_cfg.lr_warmup_steps))
        .with_max_step_norm(match opts.max_step_norm {
            Some(explicit) => explicit,
            None => base_cfg.max_step_norm,
        })
        .with_adaptive_gains(opts.adaptive_gains.unwrap_or(base_cfg.adaptive_gains))
        .with_entropy_kernel(opts.entropy_kernel.or(base_cfg.entropy_kernel))
        .with_kernel_cache_tolerance(
            opts.kernel_cache_tolerance
                .unwrap_or(base_cfg.kernel_cache_tolerance),
        )
        .with_seed(opts.seed);
    cfg.validate().map_err(core_error_to_py)?;
    Ok((cfg, resolved))
}

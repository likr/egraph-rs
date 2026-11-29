//! Constructor builders for `GuMapSolver`.

use egraph::layout::{GuMapConfig, GuMapSolver};
use egraph::neighborhood::DogVaradhanConfig;
use pyo3::prelude::*;

use crate::csr_graph::PyGraph;
use crate::enums::PyTargetKind;
use crate::errors::core_error_to_py;
use crate::ffi_convert::{ScalarDtype, StrictF64, StrictUsize};
use crate::neighborhood::{PyDogVaradhanLandmarks, PyKnnGraph, PySparseProbabilities};

use super::gumap::{GuMapInner, PyGuMapSolver};
use super::layout_dispatch::dispatch_riemannian_target;

pub(super) struct GuMapConfigOpts {
    pub(super) iterations: usize,
    pub(super) negative_sample_rate: usize,
    pub(super) learning_rate: f64,
    pub(super) min_dist: f64,
    pub(super) spread: f64,
    pub(super) a: Option<f64>,
    pub(super) b: Option<f64>,
    pub(super) sigma_iters: usize,
    pub(super) sigma_tolerance: f64,
    pub(super) symmetric_negative: bool,
    pub(super) tier2_margin: f64,
    pub(super) min_dist_sq_clamp: f64,
    pub(super) repulsive_dist_sq_eps: f64,
    pub(super) grad_clamp: f64,
    pub(super) eps_dist: f64,
    pub(super) seed: u64,
}

fn build_gumap_config(opts: &GuMapConfigOpts) -> PyResult<GuMapConfig> {
    let mut cfg = GuMapConfig::new()
        .with_iterations(opts.iterations)
        .with_negative_sample_rate(opts.negative_sample_rate)
        .with_learning_rate(opts.learning_rate)
        .with_min_dist(opts.min_dist)
        .with_spread(opts.spread)
        .with_a(opts.a)
        .with_b(opts.b)
        .with_sigma_iters(opts.sigma_iters)
        .with_sigma_tolerance(opts.sigma_tolerance)
        .with_symmetric_negative(opts.symmetric_negative)
        .with_seed(opts.seed);
    cfg.tier2_margin = opts.tier2_margin;
    cfg.min_dist_sq_clamp = opts.min_dist_sq_clamp;
    cfg.repulsive_dist_sq_eps = opts.repulsive_dist_sq_eps;
    cfg.grad_clamp = opts.grad_clamp;
    cfg.eps_dist = opts.eps_dist;
    cfg.validate().map_err(core_error_to_py)?;
    Ok(cfg)
}

pub(super) fn build_gumap_from_fuzzy_set(
    py: Python<'_>,
    probs: &PySparseProbabilities,
    target: PyTargetKind,
    opts: &GuMapConfigOpts,
    dtype: ScalarDtype,
) -> PyResult<PyGuMapSolver> {
    let cfg = build_gumap_config(opts)?;
    let probs_ref = probs.inner();
    let inner = py
        .detach(|| {
            dispatch_riemannian_target!(
                GuMapInner,
                target,
                dtype,
                GuMapSolver::from_fuzzy_set_ref(probs_ref, cfg)
            )
        })
        .map_err(core_error_to_py)?;
    Ok(PyGuMapSolver::from_inner(inner))
}

pub(super) fn build_gumap_from_knn(
    py: Python<'_>,
    knn: &PyKnnGraph,
    target: PyTargetKind,
    opts: &GuMapConfigOpts,
    dtype: ScalarDtype,
) -> PyResult<PyGuMapSolver> {
    let cfg = build_gumap_config(opts)?;
    let knn_ref = knn.inner();
    let inner = py
        .detach(|| {
            dispatch_riemannian_target!(
                GuMapInner,
                target,
                dtype,
                GuMapSolver::from_knn(knn_ref, cfg)
            )
        })
        .map_err(core_error_to_py)?;
    Ok(PyGuMapSolver::from_inner(inner))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_gumap_from_graph_dog(
    py: Python<'_>,
    graph: &PyGraph,
    max_2hop_per_node: StrictUsize,
    target: PyTargetKind,
    degree: Option<StrictUsize>,
    num_landmarks: StrictUsize,
    degree_normalize: bool,
    p_exp: StrictF64,
    eps_psd: StrictF64,
    t_coarse: StrictF64,
    t1: Option<StrictF64>,
    t2: Option<StrictF64>,
    alpha: Option<StrictF64>,
    beta_floor: Option<StrictF64>,
    min_degree: StrictUsize,
    jl_dim: StrictUsize,
    opts: &GuMapConfigOpts,
    dtype: ScalarDtype,
) -> PyResult<PyGuMapSolver> {
    let cfg = build_gumap_config(opts)?;
    let dog_cfg = DogVaradhanConfig::new()
        .with_t1(t1.map(|v| v.0))
        .with_t2(t2.map(|v| v.0))
        .with_alpha(alpha.map(|v| v.0))
        .with_beta_floor(beta_floor.map(|v| v.0))
        .with_degree(degree.map(|v| v.0))
        .with_n_landmarks(num_landmarks.0)
        .with_min_degree(min_degree.0)
        .with_jl_dim(jl_dim.0)
        .with_eps_psd(eps_psd.0)
        .with_degree_normalize(degree_normalize)
        .with_p_exp(p_exp.0)
        .with_t_coarse(t_coarse.0)
        .with_seed(opts.seed);
    let g = graph.inner();
    let inner = py
        .detach(|| {
            dispatch_riemannian_target!(
                GuMapInner,
                target,
                dtype,
                GuMapSolver::from_graph_dog(&*g, max_2hop_per_node.0, &dog_cfg, cfg)
            )
        })
        .map_err(core_error_to_py)?;
    Ok(PyGuMapSolver::from_inner(inner))
}

pub(super) fn build_gumap_from_landmarks(
    py: Python<'_>,
    graph: &PyGraph,
    landmarks: &PyDogVaradhanLandmarks,
    max_2hop_per_node: StrictUsize,
    target: PyTargetKind,
    opts: &GuMapConfigOpts,
    dtype: ScalarDtype,
) -> PyResult<PyGuMapSolver> {
    let cfg = build_gumap_config(opts)?;
    let g = graph.inner();
    let lm = landmarks.inner();
    let inner = py
        .detach(|| {
            dispatch_riemannian_target!(
                GuMapInner,
                target,
                dtype,
                GuMapSolver::from_landmarks(&*g, lm, max_2hop_per_node.0, cfg)
            )
        })
        .map_err(core_error_to_py)?;
    Ok(PyGuMapSolver::from_inner(inner))
}

//! AMG-PCG-preconditioned Generalized Davidson Laplacian eigensolver Python binding.

use egraph::linalg::{
    AmgPcgConfig, GeneralizedDavidsonEigen, smallest_sym_laplacian_eigenpairs_amg as core_amg_eig,
};
use numpy::ndarray::Array2;
use numpy::{PyArray1, PyArray2};
use pyo3::prelude::*;

use super::amg_helpers::build_amg_pcg_config;
use crate::csr_graph::PyGraph;
use crate::enums::PyAmgCyclePolicy;
use crate::errors::{core_error_to_py, dimension_mismatch_err};
use crate::ffi_convert::{StrictF64, StrictU64, StrictUsize};

type EigenpairsReturn<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
    bool,
);

/// Compute the smallest `n_modes` nontrivial eigenpairs of `L_sym` using AMG-PCG-preconditioned
/// block Generalized Davidson with explicit `v0 = D^{1/2} 1` deflation.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(
    signature = (
        graph,
        n_modes = StrictUsize(16),
        *,
        shift = StrictF64(1e-4),
        tol = StrictF64(GeneralizedDavidsonEigen::default().tol),
        max_iterations = StrictUsize(GeneralizedDavidsonEigen::default().max_iters),
        subspace_dim = GeneralizedDavidsonEigen::default().subspace_dim.map(StrictUsize),
        block_size = GeneralizedDavidsonEigen::default().block_size.map(StrictUsize),
        rel_scale_floor = StrictF64(GeneralizedDavidsonEigen::default().rel_scale_floor),
        seed = StrictU64(GeneralizedDavidsonEigen::default().seed),
        amg_rel_tol = StrictF64(1e-2),
        amg_abs_tol = StrictF64(0.0),
        amg_max_iterations = StrictUsize(8),
        theta = StrictF64(AmgPcgConfig::default().theta),
        max_levels = StrictUsize(AmgPcgConfig::default().max_levels),
        max_coarse_size = StrictUsize(AmgPcgConfig::default().max_coarse_size),
        pre_sweeps = StrictUsize(AmgPcgConfig::default().pre_sweeps),
        post_sweeps = StrictUsize(AmgPcgConfig::default().post_sweeps),
        max_agg_size = StrictUsize(AmgPcgConfig::default().max_agg_size),
        diag_eps = StrictF64(AmgPcgConfig::default().diag_eps),
        eig_eps = StrictF64(AmgPcgConfig::default().eig_eps),
        sym_tol = StrictF64(AmgPcgConfig::default().sym_tol),
        randomize_ties = AmgPcgConfig::default().randomize_ties,
        residual_recompute_interval = StrictUsize(AmgPcgConfig::default().residual_recompute_interval),
        stalled_coarsest_sgs_sweeps = StrictUsize(AmgPcgConfig::default().stalled_coarsest_sgs_sweeps),
        smoother_diag_eps = StrictF64(AmgPcgConfig::default().smoother_diag_eps),
        jacobi_coarsest_max_sweeps = StrictUsize(AmgPcgConfig::default().jacobi_coarsest_max_sweeps),
        jacobi_coarsest_tol = StrictF64(AmgPcgConfig::default().jacobi_coarsest_tol),
        cycle_policy = None,
    ),
    text_signature = "(graph, n_modes=16, *, shift=1e-4, tol=1e-4, max_iterations=40, subspace_dim=None, block_size=None, rel_scale_floor=1e-6, seed=42, amg_rel_tol=1e-2, amg_abs_tol=0.0, amg_max_iterations=8, theta=0.25, max_levels=32, max_coarse_size=64, pre_sweeps=1, post_sweeps=1, max_agg_size=8, diag_eps=1e-14, eig_eps=1e-12, sym_tol=1e-10, randomize_ties=False, residual_recompute_interval=50, stalled_coarsest_sgs_sweeps=10, smoother_diag_eps=1e-30, jacobi_coarsest_max_sweeps=120, jacobi_coarsest_tol=1e-12, cycle_policy=None)"
)]
fn smallest_sym_laplacian_eigenpairs_amg<'py>(
    py: Python<'py>,
    graph: &PyGraph,
    n_modes: StrictUsize,
    shift: StrictF64,
    tol: StrictF64,
    max_iterations: StrictUsize,
    subspace_dim: Option<StrictUsize>,
    block_size: Option<StrictUsize>,
    rel_scale_floor: StrictF64,
    seed: StrictU64,
    amg_rel_tol: StrictF64,
    amg_abs_tol: StrictF64,
    amg_max_iterations: StrictUsize,
    theta: StrictF64,
    max_levels: StrictUsize,
    max_coarse_size: StrictUsize,
    pre_sweeps: StrictUsize,
    post_sweeps: StrictUsize,
    max_agg_size: StrictUsize,
    diag_eps: StrictF64,
    eig_eps: StrictF64,
    sym_tol: StrictF64,
    randomize_ties: bool,
    residual_recompute_interval: StrictUsize,
    stalled_coarsest_sgs_sweeps: StrictUsize,
    smoother_diag_eps: StrictF64,
    jacobi_coarsest_max_sweeps: StrictUsize,
    jacobi_coarsest_tol: StrictF64,
    cycle_policy: Option<PyAmgCyclePolicy>,
) -> PyResult<EigenpairsReturn<'py>> {
    let davidson_cfg = GeneralizedDavidsonEigen::new(tol.0, max_iterations.0, seed.0)
        .with_subspace_dim(subspace_dim.map(|v| v.0))
        .with_block_size(block_size.map(|v| v.0))
        .with_rel_scale_floor(rel_scale_floor.0);
    davidson_cfg.validate().map_err(core_error_to_py)?;
    let amg_cfg = build_amg_pcg_config(
        amg_rel_tol,
        amg_abs_tol,
        amg_max_iterations,
        theta,
        max_levels,
        max_coarse_size,
        pre_sweeps,
        post_sweeps,
        max_agg_size,
        diag_eps,
        eig_eps,
        sym_tol,
        seed,
        randomize_ties,
        residual_recompute_interval,
        stalled_coarsest_sgs_sweeps,
        smoother_diag_eps,
        jacobi_coarsest_max_sweeps,
        jacobi_coarsest_tol,
        cycle_policy,
    )?;
    let g = graph.inner();
    let res = py
        .detach(|| core_amg_eig(&*g, n_modes.0, shift.0, &davidson_cfg, amg_cfg))
        .map_err(core_error_to_py)?;
    let vectors_arr = Array2::from_shape_vec((res.num_nodes, res.num_modes), res.vectors)
        .map_err(|e| dimension_mismatch_err(e.to_string()))?;
    Ok((
        PyArray1::from_vec(py, res.lambdas),
        PyArray2::from_owned_array(py, vectors_arr),
        PyArray1::from_vec(py, res.inv_sqrt_deg),
        res.used_dense_fallback,
    ))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(smallest_sym_laplacian_eigenpairs_amg, m)?)?;
    Ok(())
}

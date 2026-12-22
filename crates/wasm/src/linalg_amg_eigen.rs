//! WebAssembly binding for AMG-PCG-preconditioned block Generalized Davidson Laplacian eigensolver.

use egraph::linalg::{
    AmgPcgConfig, GeneralizedDavidsonEigen, smallest_sym_laplacian_eigenpairs_amg,
};
use wasm_bindgen::prelude::*;

use crate::csr_graph::JsGraph;
use crate::enums::AmgCyclePolicy;
use crate::js_convert::core_err_to_js;
use crate::js_options::{
    check_options_arg, opt_bool_prop, opt_enum_prop, opt_f64_prop, opt_maybe_usize_prop,
    opt_seed_prop_with_default, opt_usize_prop,
};
use crate::linalg_matrix::JsEigenResult;

/// Computes the smallest `nModes` nontrivial eigenpairs of $L_{\mathrm{sym}}$ using
/// AMG-PCG-preconditioned block Generalized Davidson with explicit $v_0 = D^{1/2}\mathbf{1}$ deflation.
#[wasm_bindgen(js_name = smallestSymLaplacianEigenpairsAmg)]
pub fn js_smallest_sym_laplacian_eigenpairs_amg(
    graph: &JsGraph,
    options: &JsValue,
) -> Result<JsEigenResult, JsValue> {
    let mut n_modes = 16usize;
    let mut shift = 1e-4_f64;
    let mut davidson_cfg = GeneralizedDavidsonEigen::default();
    let mut amg_cfg = AmgPcgConfig::default()
        .with_rel_tol(1e-2)
        .with_max_iterations(8);

    if check_options_arg(options, "smallestSymLaplacianEigenpairsAmg")? {
        n_modes = opt_usize_prop(options, "nModes", n_modes)?;
        shift = opt_f64_prop(options, "shift", shift)?;
        let seed = opt_seed_prop_with_default(options, davidson_cfg.seed)?;
        let tol = opt_f64_prop(options, "tol", davidson_cfg.tol)?;
        let max_iters = opt_usize_prop(options, "maxIterations", davidson_cfg.max_iters)?;
        let subspace_dim = opt_maybe_usize_prop(options, "subspaceDim")?;
        let block_size = opt_maybe_usize_prop(options, "blockSize")?;
        let rel_scale_floor = opt_f64_prop(options, "relScaleFloor", davidson_cfg.rel_scale_floor)?;
        davidson_cfg = GeneralizedDavidsonEigen::new(tol, max_iters, seed)
            .with_subspace_dim(subspace_dim)
            .with_block_size(block_size)
            .with_rel_scale_floor(rel_scale_floor);

        amg_cfg.rel_tol = opt_f64_prop(options, "amgRelTol", amg_cfg.rel_tol)?;
        amg_cfg.abs_tol = opt_f64_prop(options, "amgAbsTol", amg_cfg.abs_tol)?;
        amg_cfg.max_iterations =
            opt_usize_prop(options, "amgMaxIterations", amg_cfg.max_iterations)?;
        amg_cfg.theta = opt_f64_prop(options, "theta", amg_cfg.theta)?;
        amg_cfg.max_levels = opt_usize_prop(options, "maxLevels", amg_cfg.max_levels)?;
        amg_cfg.max_coarse_size =
            opt_usize_prop(options, "maxCoarseSize", amg_cfg.max_coarse_size)?;
        amg_cfg.pre_sweeps = opt_usize_prop(options, "preSweeps", amg_cfg.pre_sweeps)?;
        amg_cfg.post_sweeps = opt_usize_prop(options, "postSweeps", amg_cfg.post_sweeps)?;
        amg_cfg.max_agg_size = opt_usize_prop(options, "maxAggSize", amg_cfg.max_agg_size)?;
        amg_cfg.diag_eps = opt_f64_prop(options, "diagEps", amg_cfg.diag_eps)?;
        amg_cfg.eig_eps = opt_f64_prop(options, "eigEps", amg_cfg.eig_eps)?;
        amg_cfg.sym_tol = opt_f64_prop(options, "symTol", amg_cfg.sym_tol)?;
        amg_cfg.seed = seed;
        amg_cfg.randomize_ties = opt_bool_prop(options, "randomizeTies", amg_cfg.randomize_ties)?;
        amg_cfg.residual_recompute_interval = opt_usize_prop(
            options,
            "amgResidualRecomputeInterval",
            amg_cfg.residual_recompute_interval,
        )?;
        amg_cfg.stalled_coarsest_sgs_sweeps = opt_usize_prop(
            options,
            "amgStalledCoarsestSgsSweeps",
            amg_cfg.stalled_coarsest_sgs_sweeps,
        )?;
        amg_cfg.smoother_diag_eps =
            opt_f64_prop(options, "amgSmootherDiagEps", amg_cfg.smoother_diag_eps)?;
        amg_cfg.jacobi_coarsest_max_sweeps = opt_usize_prop(
            options,
            "amgJacobiCoarsestMaxSweeps",
            amg_cfg.jacobi_coarsest_max_sweeps,
        )?;
        amg_cfg.jacobi_coarsest_tol =
            opt_f64_prop(options, "amgJacobiCoarsestTol", amg_cfg.jacobi_coarsest_tol)?;
        if let Some(cp) = opt_enum_prop::<AmgCyclePolicy>(
            options,
            "cyclePolicy",
            "smallestSymLaplacianEigenpairsAmg",
        )? {
            amg_cfg.cycle_policy = cp.into();
        }
    }

    davidson_cfg.validate().map_err(core_err_to_js)?;
    amg_cfg.validate().map_err(core_err_to_js)?;
    let inner = smallest_sym_laplacian_eigenpairs_amg(
        graph.inner(),
        n_modes,
        shift,
        &davidson_cfg,
        amg_cfg,
    )
    .map_err(core_err_to_js)?;
    Ok(JsEigenResult::from_inner(inner))
}

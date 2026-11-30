//! WebAssembly bindings for $O(|E|)$ Chebyshev heat diffusion and DoG Johnson-Lindenstrauss embeddings.

use crate::csr_graph::JsGraph;
use crate::js_convert::{
    core_err_to_js, invalid_input_err, non_finite_err, parse_non_negative_usize,
    parse_optional_f64_sequence,
};
use crate::js_options::{
    check_options_arg, get_prop, opt_bool_prop, opt_f64_prop, opt_maybe_f64_prop,
    opt_maybe_usize_prop, opt_seed_prop_with_default, opt_usize_prop,
};
use crate::linalg_matrix::JsCsrMatrix;
use egraph::linalg::{
    ChebyshevDogConfig, ChebyshevWorkspace, SpectrumEstimateConfig,
    adaptive_chebyshev_degree_scaled, build_dog_terms, compute_chebyshev_bandpass_coefficients,
    project_psd_spectral_filter, spectral_moment_stats, symmetric_normalized_laplacian,
};
use wasm_bindgen::prelude::*;

/// Applies Chebyshev heat diffusion $\exp(-t L_{\mathrm{sym}})$ to a row-major `(numNodes, numCols)` buffer.
#[wasm_bindgen(js_name = chebyshevHeatSpmv)]
pub fn js_chebyshev_heat_spmv(
    graph: &JsGraph,
    vectors: &[f64],
    num_cols: f64,
    t: f64,
    options: &JsValue,
) -> Result<Vec<f64>, JsValue> {
    let ncols = parse_non_negative_usize(num_cols, "numCols")?;
    let dog_def = ChebyshevDogConfig::default();
    let ws_def = ChebyshevWorkspace::default();
    let (lmax, deg_opt, tail_l1_tol, tile_cols) =
        if check_options_arg(options, "chebyshevHeatSpmv")? {
            (
                opt_f64_prop(options, "lambdaMax", dog_def.lambda_max)?,
                opt_maybe_usize_prop(options, "degree")?,
                opt_f64_prop(options, "tailL1Tol", ws_def.tail_l1_tol())?,
                opt_usize_prop(options, "tileCols", ws_def.tile_cols())?,
            )
        } else {
            (
                dog_def.lambda_max,
                None,
                ws_def.tail_l1_tol(),
                ws_def.tile_cols(),
            )
        };
    let deg = deg_opt.unwrap_or_else(|| adaptive_chebyshev_degree_scaled(t, lmax));
    if vectors.iter().any(|v| !v.is_finite()) {
        return Err(non_finite_err("vectors must contain only finite values"));
    }
    let n = graph.inner().num_nodes();
    let total = n
        .checked_mul(ncols)
        .ok_or_else(|| invalid_input_err("chebyshevHeatSpmv matrix size overflow"))?;
    let mut ws = ChebyshevWorkspace::with_capacity(total)
        .with_tail_l1_tol(tail_l1_tol)
        .with_tile_cols(tile_cols);
    ws.validate().map_err(core_err_to_js)?;
    let coeffs =
        compute_chebyshev_bandpass_coefficients(&[(1.0, t)], lmax, deg).map_err(core_err_to_js)?;
    let mut out = vec![0.0_f64; total];
    let (l_sym, _) = symmetric_normalized_laplacian(graph.inner());
    ws.apply_batch_with_lambda_max(&l_sym, lmax, &coeffs, vectors, &mut out, ncols)
        .map_err(core_err_to_js)?;
    Ok(out)
}

/// Applies Chebyshev heat diffusion $\exp(-t A)$ to a row-major `(numNodes, numCols)` buffer
/// for an arbitrary symmetric PSD `CsrMatrix` with dynamic `[0, lambdaMax]` scaling.
#[wasm_bindgen(js_name = chebyshevHeatSpmvMatrix)]
pub fn js_chebyshev_heat_spmv_matrix(
    matrix: &JsCsrMatrix,
    vectors: &[f64],
    num_cols: f64,
    t: f64,
    options: &JsValue,
) -> Result<Vec<f64>, JsValue> {
    let ncols = parse_non_negative_usize(num_cols, "numCols")?;
    let mut spec_cfg = SpectrumEstimateConfig::default();
    let ws_def = ChebyshevWorkspace::default();
    let (deg, lambda_max, tail_l1_tol, tile_cols) =
        if check_options_arg(options, "chebyshevHeatSpmvMatrix")? {
            spec_cfg.lanczos_steps =
                opt_usize_prop(options, "lanczosSteps", spec_cfg.lanczos_steps)?;
            spec_cfg.lanczos_safety_factor =
                opt_f64_prop(options, "safetyFactor", spec_cfg.lanczos_safety_factor)?;
            spec_cfg.seed = opt_seed_prop_with_default(options, spec_cfg.seed)?;
            (
                opt_maybe_usize_prop(options, "degree")?,
                opt_maybe_f64_prop(options, "lambdaMax")?,
                opt_f64_prop(options, "tailL1Tol", ws_def.tail_l1_tol())?,
                opt_usize_prop(options, "tileCols", ws_def.tile_cols())?,
            )
        } else {
            (None, None, ws_def.tail_l1_tol(), ws_def.tile_cols())
        };
    spec_cfg.validate().map_err(core_err_to_js)?;
    if vectors.iter().any(|v| !v.is_finite()) {
        return Err(non_finite_err("vectors must contain only finite values"));
    }
    let n = matrix.inner().num_nodes();
    let total = n
        .checked_mul(ncols)
        .ok_or_else(|| invalid_input_err("chebyshevHeatSpmvMatrix size overflow"))?;
    let mut out = vec![0.0_f64; total];
    let mut ws = ChebyshevWorkspace::with_capacity(total)
        .with_tail_l1_tol(tail_l1_tol)
        .with_tile_cols(tile_cols);
    ws.validate().map_err(core_err_to_js)?;
    ws.apply_heat_dynamic(
        matrix.inner(),
        vectors,
        &mut out,
        ncols,
        t,
        deg,
        lambda_max,
        spec_cfg.lanczos_steps,
        spec_cfg.lanczos_safety_factor,
        spec_cfg.seed,
    )
    .map_err(core_err_to_js)?;
    Ok(out)
}

/// Computes a deterministic R1/R2 regularized DoG JL spectral embedding `(numNodes, jlDim)`
/// on an arbitrary symmetric PSD `CsrMatrix` with dynamic `[0, lambdaMax]` scaling.
#[wasm_bindgen(js_name = chebyshevDogJlEmbeddingMatrix)]
pub fn js_chebyshev_dog_jl_embedding_matrix(
    matrix: &JsCsrMatrix,
    options: &JsValue,
) -> Result<Vec<f64>, JsValue> {
    let mut spec_cfg = SpectrumEstimateConfig::default();
    let dog_def = ChebyshevDogConfig::default();
    let (
        jl_dim_val,
        deg,
        seed_u64,
        eps_psd_val,
        t1,
        t2,
        alpha,
        lambda_max,
        tail_l1_tol,
        tile_cols,
        scale_vec,
    ) = if check_options_arg(options, "chebyshevDogJlEmbeddingMatrix")? {
        let sv_val = get_prop(options, "scaleVec")?;
        spec_cfg.lanczos_steps = opt_usize_prop(options, "lanczosSteps", spec_cfg.lanczos_steps)?;
        spec_cfg.lanczos_safety_factor =
            opt_f64_prop(options, "safetyFactor", spec_cfg.lanczos_safety_factor)?;
        let seed_v = opt_seed_prop_with_default(options, dog_def.seed)?;
        spec_cfg.seed = seed_v;
        (
            opt_usize_prop(options, "jlDim", dog_def.jl_dim)?,
            opt_maybe_usize_prop(options, "degree")?,
            seed_v,
            opt_f64_prop(options, "epsPsd", dog_def.eps_psd)?,
            opt_maybe_f64_prop(options, "t1")?,
            opt_maybe_f64_prop(options, "t2")?,
            opt_maybe_f64_prop(options, "alpha")?,
            opt_maybe_f64_prop(options, "lambdaMax")?,
            opt_f64_prop(options, "tailL1Tol", dog_def.tail_l1_tol)?,
            opt_usize_prop(options, "tileCols", dog_def.tile_cols)?,
            parse_optional_f64_sequence(&sv_val, "scaleVec")?,
        )
    } else {
        (
            dog_def.jl_dim,
            None,
            dog_def.seed,
            dog_def.eps_psd,
            None,
            None,
            None,
            None,
            dog_def.tail_l1_tol,
            dog_def.tile_cols,
            None,
        )
    };
    spec_cfg.validate().map_err(core_err_to_js)?;

    let mat = matrix.inner();
    let n = mat.num_nodes();
    let s = if n > 0 {
        let n_f = n as f64;
        let mu1 = mat.trace() / n_f;
        let frob_sq: f64 = mat.values().iter().map(|&v| v * v).sum();
        (frob_sq / n_f - mu1 * mu1).max(1e-6).sqrt()
    } else {
        1e-3
    };
    let t1_eff = t1.unwrap_or(1.0 / (1.0 + s));
    let t2_eff = t2.unwrap_or(4.0 / (1.0 + s));
    let alpha_eff = alpha.unwrap_or((1.0 - s).max(0.0));
    let base_terms = build_dog_terms(t1_eff, t2_eff, alpha_eff, 0.0).map_err(core_err_to_js)?;
    let mut ws = ChebyshevWorkspace::with_capacity(n.saturating_mul(jl_dim_val))
        .with_tail_l1_tol(tail_l1_tol)
        .with_tile_cols(tile_cols);
    ws.validate().map_err(core_err_to_js)?;
    let (out, _) = ws
        .compute_dog_jl_dynamic(
            mat,
            &base_terms,
            lambda_max,
            deg,
            jl_dim_val,
            eps_psd_val,
            spec_cfg.lanczos_steps,
            spec_cfg.lanczos_safety_factor,
            seed_u64,
            scale_vec.as_deref(),
        )
        .map_err(core_err_to_js)?;
    Ok(out)
}

/// Computes a deterministic R1/R2 regularized DoG JL spectral embedding `(numNodes, jlDim)`.
#[wasm_bindgen(js_name = chebyshevDogJlEmbedding)]
pub fn js_chebyshev_dog_jl_embedding(
    graph: &JsGraph,
    options: &JsValue,
) -> Result<Vec<f64>, JsValue> {
    let dog_def = ChebyshevDogConfig::default();
    let (jl_dim_val, deg, seed_u64, deg_norm, eps_psd_val, t1, t2, alpha, tail_l1_tol, tile_cols) =
        if check_options_arg(options, "chebyshevDogJlEmbedding")? {
            (
                opt_usize_prop(options, "jlDim", dog_def.jl_dim)?,
                opt_usize_prop(options, "degree", 25)?,
                opt_seed_prop_with_default(options, dog_def.seed)?,
                opt_bool_prop(options, "degreeNormalize", true)?,
                opt_f64_prop(options, "epsPsd", dog_def.eps_psd)?,
                opt_maybe_f64_prop(options, "t1")?,
                opt_maybe_f64_prop(options, "t2")?,
                opt_maybe_f64_prop(options, "alpha")?,
                opt_f64_prop(options, "tailL1Tol", dog_def.tail_l1_tol)?,
                opt_usize_prop(options, "tileCols", dog_def.tile_cols)?,
            )
        } else {
            (
                dog_def.jl_dim,
                25,
                dog_def.seed,
                true,
                dog_def.eps_psd,
                None,
                None,
                None,
                dog_def.tail_l1_tol,
                dog_def.tile_cols,
            )
        };

    let mut ws = ChebyshevWorkspace::new()
        .with_tail_l1_tol(tail_l1_tol)
        .with_tile_cols(tile_cols);
    ws.validate().map_err(core_err_to_js)?;

    let stats = spectral_moment_stats(graph.inner());
    let s = stats.sigma_lambda;
    let t1_eff = t1.unwrap_or(1.0 / (1.0 + s));
    let t2_eff = t2.unwrap_or(4.0 / (1.0 + s));
    let alpha_eff = alpha.unwrap_or((1.0 - s).max(0.0));

    let base_terms = build_dog_terms(t1_eff, t2_eff, alpha_eff, 0.0).map_err(core_err_to_js)?;
    let (terms_psd, _delta_psd, _h_min) =
        project_psd_spectral_filter(&base_terms, dog_def.lambda_max, deg, eps_psd_val)
            .map_err(core_err_to_js)?;

    let (l_sym, inv_sqrt_deg) = symmetric_normalized_laplacian(graph.inner());
    ws.compute_kernel_jl_embedding(
        &l_sym,
        &terms_psd,
        dog_def.lambda_max,
        deg,
        jl_dim_val,
        seed_u64,
        deg_norm.then_some(inv_sqrt_deg.as_slice()),
    )
    .map_err(core_err_to_js)
}

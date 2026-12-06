//! WebAssembly bindings for regularized DoG Varadhan landmark tables and parameter estimation.

use crate::csr_graph::JsGraph;
use crate::js_convert::{core_err_to_js, invalid_input_err};
use crate::js_options::{
    check_options_arg, opt_f64_prop, opt_maybe_f64_prop, opt_seed_prop_with_default,
    opt_usize_prop, parse_dog_config_from_options,
};
use crate::linalg_matrix::JsCsrMatrix;
use egraph::linalg::SpectrumEstimateConfig;
use egraph::neighborhood::{
    DogVaradhanConfig, DogVaradhanLandmarks, DogVaradhanParamEstimate, DogVaradhanStats,
    RhghLandmarkStats, compute_regularized_dog_varadhan_landmarks,
    compute_regularized_dog_varadhan_landmarks_from_matrix, estimate_dog_varadhan_params,
    estimate_dog_varadhan_params_from_matrix,
};
use wasm_bindgen::prelude::*;

#[derive(Debug, Clone, PartialEq)]
struct DogStatsSummary {
    t1: f64,
    t2: f64,
    alpha: f64,
    delta_psd: f64,
    beta_eff: f64,
    beta_recommended: f64,
    degree: usize,
    coarse_degree: usize,
    used_coarse_scaffold: bool,
}

impl From<&DogVaradhanStats> for DogStatsSummary {
    fn from(s: &DogVaradhanStats) -> Self {
        Self {
            t1: s.t1,
            t2: s.t2,
            alpha: s.alpha,
            delta_psd: s.delta_psd,
            beta_eff: s.beta_eff,
            beta_recommended: s.beta_recommended,
            degree: s.degree,
            coarse_degree: s.coarse_degree,
            used_coarse_scaffold: s.used_coarse_scaffold,
        }
    }
}

/// Pure application-side estimate of DoG Varadhan diffusion/degree parameters.
#[wasm_bindgen(js_name = DogVaradhanParamEstimate)]
#[derive(Debug, Clone, PartialEq)]
pub struct JsDogVaradhanParamEstimate {
    inner: DogVaradhanParamEstimate,
}

#[wasm_bindgen(js_class = DogVaradhanParamEstimate)]
impl JsDogVaradhanParamEstimate {
    #[wasm_bindgen(getter, js_name = lambdaMax)]
    pub fn lambda_max(&self) -> f64 {
        self.inner.lambda_max
    }
    #[wasm_bindgen(getter)]
    pub fn t1(&self) -> f64 {
        self.inner.t1
    }
    #[wasm_bindgen(getter)]
    pub fn t2(&self) -> f64 {
        self.inner.t2
    }
    #[wasm_bindgen(getter)]
    pub fn alpha(&self) -> f64 {
        self.inner.alpha
    }
    #[wasm_bindgen(getter)]
    pub fn degree(&self) -> usize {
        self.inner.degree
    }
    #[wasm_bindgen(getter, js_name = coarseDegree)]
    pub fn coarse_degree(&self) -> usize {
        self.inner.coarse_degree
    }
    #[wasm_bindgen(getter, js_name = tCoarse)]
    pub fn t_coarse(&self) -> f64 {
        self.inner.t_coarse
    }
}

/// Precomputed regularized DoG Varadhan landmark tables and R1/R2 regularization diagnostics.
#[wasm_bindgen(js_name = DogVaradhanLandmarks)]
#[derive(Debug, Clone, PartialEq)]
pub struct JsDogVaradhanLandmarks {
    inner: DogVaradhanLandmarks,
    stats: DogStatsSummary,
}

impl JsDogVaradhanLandmarks {
    /// Returns a shared reference to the underlying `egraph_neighborhood::DogVaradhanLandmarks`.
    pub fn inner(&self) -> &DogVaradhanLandmarks {
        &self.inner
    }

    pub(crate) fn from_rhgh_parts(inner: DogVaradhanLandmarks, rhgh: &RhghLandmarkStats) -> Self {
        let stats = DogStatsSummary {
            t1: rhgh.gamma,
            t2: rhgh.gamma,
            alpha: rhgh.p_exp,
            delta_psd: 0.0,
            beta_eff: 0.0,
            beta_recommended: 0.0,
            degree: 0,
            coarse_degree: 0,
            used_coarse_scaffold: false,
        };
        Self { inner, stats }
    }
}

#[wasm_bindgen(js_class = DogVaradhanLandmarks)]
impl JsDogVaradhanLandmarks {
    #[wasm_bindgen(getter, js_name = numNodes)]
    pub fn num_nodes(&self) -> usize {
        self.inner.num_nodes()
    }

    #[wasm_bindgen(getter, js_name = numLandmarks)]
    pub fn num_landmarks(&self) -> usize {
        self.inner.num_landmarks()
    }

    pub fn landmarks(&self) -> Vec<u32> {
        self.inner.landmarks().to_vec()
    }

    pub fn table(&self) -> Vec<f64> {
        self.inner.d_dog().to_vec()
    }

    #[wasm_bindgen(js_name = coarseTable)]
    pub fn coarse_table(&self) -> Option<Vec<f64>> {
        self.inner.d_coarse().map(|slice| slice.to_vec())
    }

    #[wasm_bindgen(getter)]
    pub fn t1(&self) -> f64 {
        self.stats.t1
    }

    #[wasm_bindgen(getter)]
    pub fn t2(&self) -> f64 {
        self.stats.t2
    }

    #[wasm_bindgen(getter)]
    pub fn alpha(&self) -> f64 {
        self.stats.alpha
    }

    #[wasm_bindgen(getter, js_name = deltaPsd)]
    pub fn delta_psd(&self) -> f64 {
        self.stats.delta_psd
    }

    #[wasm_bindgen(getter, js_name = betaEff)]
    pub fn beta_eff(&self) -> f64 {
        self.stats.beta_eff
    }

    #[wasm_bindgen(getter, js_name = betaRecommended)]
    pub fn beta_recommended(&self) -> f64 {
        self.stats.beta_recommended
    }

    #[wasm_bindgen(getter)]
    pub fn degree(&self) -> usize {
        self.stats.degree
    }

    #[wasm_bindgen(getter, js_name = coarseDegree)]
    pub fn coarse_degree(&self) -> usize {
        self.stats.coarse_degree
    }

    #[wasm_bindgen(getter, js_name = usedCoarseScaffold)]
    pub fn used_coarse_scaffold(&self) -> bool {
        self.stats.used_coarse_scaffold
    }

    #[wasm_bindgen(js_name = altDistances)]
    pub fn alt_distances(&self, u: &[u32], v: &[u32]) -> Result<Vec<f64>, JsValue> {
        self.inner.alt_pair_distances(u, v).map_err(core_err_to_js)
    }
}

/// Estimates spectral-moment DoG Varadhan parameters explicitly for `graph`.
#[wasm_bindgen(js_name = estimateDogVaradhanParams)]
pub fn js_estimate_dog_varadhan_params(
    graph: &JsGraph,
    options: &JsValue,
) -> Result<JsDogVaradhanParamEstimate, JsValue> {
    let def = DogVaradhanConfig::default();
    let mut lambda_max = def.lambda_max;
    let mut t_coarse = def.t_coarse;
    if check_options_arg(options, "estimateDogVaradhanParams")? {
        lambda_max = opt_f64_prop(options, "lambdaMax", lambda_max)?;
        t_coarse = opt_f64_prop(options, "tCoarse", t_coarse)?;
    }
    let inner = estimate_dog_varadhan_params(graph.inner(), lambda_max, t_coarse)
        .map_err(core_err_to_js)?;
    Ok(JsDogVaradhanParamEstimate { inner })
}

/// Estimates spectral-moment DoG Varadhan parameters explicitly for a symmetric PSD `CsrMatrix`.
#[wasm_bindgen(js_name = estimateDogVaradhanParamsFromMatrix)]
pub fn js_estimate_dog_varadhan_params_from_matrix(
    graph: &JsGraph,
    matrix: &JsCsrMatrix,
    options: &JsValue,
) -> Result<JsDogVaradhanParamEstimate, JsValue> {
    let mut t_coarse = DogVaradhanConfig::default().t_coarse;
    let mut spec_cfg = SpectrumEstimateConfig::default();
    if check_options_arg(options, "estimateDogVaradhanParamsFromMatrix")? {
        t_coarse = opt_f64_prop(options, "tCoarse", t_coarse)?;
        spec_cfg.lanczos_steps = opt_usize_prop(options, "lanczosSteps", spec_cfg.lanczos_steps)?;
        spec_cfg.lanczos_safety_factor =
            opt_f64_prop(options, "safetyFactor", spec_cfg.lanczos_safety_factor)?;
        spec_cfg.seed = opt_seed_prop_with_default(options, spec_cfg.seed)?;
    }
    let inner = estimate_dog_varadhan_params_from_matrix(
        graph.inner(),
        matrix.inner(),
        &spec_cfg,
        t_coarse,
    )
    .map_err(core_err_to_js)?;
    Ok(JsDogVaradhanParamEstimate { inner })
}

/// Computes regularized DoG Varadhan landmark tables and optional coarse heat scaffold.
#[wasm_bindgen(js_name = computeRegularizedDogVaradhanLandmarks)]
pub fn js_compute_regularized_dog_varadhan_landmarks(
    graph: &JsGraph,
    options: &JsValue,
) -> Result<JsDogVaradhanLandmarks, JsValue> {
    let cfg = parse_dog_config_from_options(options, "computeRegularizedDogVaradhanLandmarks")?;
    let (inner, stats) =
        compute_regularized_dog_varadhan_landmarks(graph.inner(), &cfg).map_err(core_err_to_js)?;
    Ok(JsDogVaradhanLandmarks {
        inner,
        stats: DogStatsSummary::from(&stats),
    })
}

/// Computes regularized DoG Varadhan landmark tables from a custom symmetric PSD `CsrMatrix`
/// using an explicit `options.lambdaMax` spectral upper bound.
#[wasm_bindgen(js_name = computeRegularizedDogVaradhanLandmarksFromMatrix)]
pub fn js_compute_regularized_dog_varadhan_landmarks_from_matrix(
    graph: &JsGraph,
    matrix: &JsCsrMatrix,
    options: &JsValue,
) -> Result<JsDogVaradhanLandmarks, JsValue> {
    let cfg =
        parse_dog_config_from_options(options, "computeRegularizedDogVaradhanLandmarksFromMatrix")?;
    let lambda_max = if check_options_arg(
        options,
        "computeRegularizedDogVaradhanLandmarksFromMatrix",
    )? {
        opt_maybe_f64_prop(options, "lambdaMax")?
    } else {
        None
    }
    .ok_or_else(|| {
        invalid_input_err(
            "computeRegularizedDogVaradhanLandmarksFromMatrix requires explicit options.lambdaMax",
        )
    })?;
    let (inner, stats) = compute_regularized_dog_varadhan_landmarks_from_matrix(
        graph.inner(),
        matrix.inner(),
        lambda_max,
        &cfg,
    )
    .map_err(core_err_to_js)?;
    Ok(JsDogVaradhanLandmarks {
        inner,
        stats: DogStatsSummary::from(&stats),
    })
}

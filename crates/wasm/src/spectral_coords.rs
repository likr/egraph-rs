//! WebAssembly bindings for spectral coordinate transforms (`SpectralFilter`,
//! `SpectralCoordsConfig`, `SpectralCoordsReport`, and `SpectralCoords`).

use egraph::core::{CoreError, Graph, LayoutNd};
use egraph::linalg::{SpectralCoords, SpectralCoordsConfig, SpectralCoordsReport, SpectralFilter};
use wasm_bindgen::prelude::*;

use crate::csr_graph::JsGraph;
use crate::js_convert::{
    core_err_to_js, invalid_input_err, non_finite_err, parse_non_negative_usize,
};
use crate::js_options::{
    check_options_arg, get_prop, is_plain_js_object, opt_bool_prop, opt_f64_prop, opt_usize_prop,
};
use crate::layout_buffers::{JsLayout2d, JsLayoutNd};
use crate::linalg_matrix::JsEigenResult;

/// Spectral eigenvalue weighting filter applied to smallest nontrivial eigenpairs of $L_{\mathrm{sym}}$.
#[wasm_bindgen(js_name = SpectralFilter)]
#[derive(Debug, Clone, PartialEq)]
pub struct JsSpectralFilter {
    inner: SpectralFilter,
}

#[wasm_bindgen(js_class = SpectralFilter)]
impl JsSpectralFilter {
    /// Koren (2005) generalized eigenvectors: $w_k = 1.0$.
    pub fn koren() -> Self {
        Self {
            inner: SpectralFilter::Koren,
        }
    }

    /// Truncated effective resistance (RDMDS): $w_k = \lambda_k^{-1/2}$.
    pub fn resistance() -> Self {
        Self {
            inner: SpectralFilter::Resistance,
        }
    }

    /// Fractional regularized biharmonic (BFSR): $w_k = (\lambda_k^\alpha + c_\tau \lambda_1)^{-1/2}$.
    #[wasm_bindgen(js_name = biharmonicFractional)]
    pub fn biharmonic_fractional(alpha: f64, c_tau: f64) -> Result<JsSpectralFilter, JsValue> {
        let inner = SpectralFilter::BiharmonicFractional { alpha, c_tau };
        inner.validate().map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    /// Discrete-time normalized Laplacian heat/diffusion map: $w_k = \exp(-t \lambda_k)$.
    #[wasm_bindgen(js_name = diffusionMap)]
    pub fn diffusion_map(time: f64) -> Result<JsSpectralFilter, JsValue> {
        let inner = SpectralFilter::DiffusionMap { time };
        inner.validate().map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    #[wasm_bindgen(getter)]
    pub fn kind(&self) -> String {
        match self.inner {
            SpectralFilter::Koren => "koren",
            SpectralFilter::Resistance => "resistance",
            SpectralFilter::BiharmonicFractional { .. } => "biharmonicFractional",
            SpectralFilter::DiffusionMap { .. } => "diffusionMap",
            _ => "unknown",
        }
        .to_owned()
    }

    #[wasm_bindgen(getter)]
    pub fn alpha(&self) -> Option<f64> {
        match self.inner {
            SpectralFilter::BiharmonicFractional { alpha, .. } => Some(alpha),
            _ => None,
        }
    }

    #[wasm_bindgen(getter, js_name = cTau)]
    pub fn c_tau(&self) -> Option<f64> {
        match self.inner {
            SpectralFilter::BiharmonicFractional { c_tau, .. } => Some(c_tau),
            _ => None,
        }
    }

    #[wasm_bindgen(getter)]
    pub fn time(&self) -> Option<f64> {
        match self.inner {
            SpectralFilter::DiffusionMap { time } => Some(time),
            _ => None,
        }
    }
}

pub(crate) fn parse_spectral_filter(val: &JsValue) -> Result<SpectralFilter, JsValue> {
    if !is_plain_js_object(val) {
        return Err(invalid_input_err(
            "filter must be a SpectralFilter instance or plain filter object",
        ));
    }
    let kind_val = get_prop(val, "kind")?;
    let kind = kind_val
        .as_string()
        .ok_or_else(|| invalid_input_err("filter.kind must be a string"))?;
    let filter = match kind.as_str() {
        "koren" => SpectralFilter::Koren,
        "resistance" => SpectralFilter::Resistance,
        "biharmonicFractional" => {
            let a_val = get_prop(val, "alpha")?;
            let c_val = get_prop(val, "cTau")?;
            if a_val.is_undefined() || a_val.is_null() || c_val.is_undefined() || c_val.is_null() {
                return Err(invalid_input_err(
                    "filter biharmonicFractional requires alpha > 0 and cTau >= 0",
                ));
            }
            SpectralFilter::BiharmonicFractional {
                alpha: opt_f64_prop(val, "alpha", f64::NAN)?,
                c_tau: opt_f64_prop(val, "cTau", f64::NAN)?,
            }
        }
        "diffusionMap" => {
            let t_val = get_prop(val, "time")?;
            if t_val.is_undefined() || t_val.is_null() {
                return Err(invalid_input_err("filter diffusionMap requires time > 0"));
            }
            SpectralFilter::DiffusionMap {
                time: opt_f64_prop(val, "time", f64::NAN)?,
            }
        }
        other => {
            return Err(invalid_input_err(format!(
                "unknown filter.kind '{other}'; expected 'koren', 'resistance', 'biharmonicFractional', or 'diffusionMap'"
            )));
        }
    };
    filter.validate().map_err(core_err_to_js)?;
    Ok(filter)
}

/// Configuration for `SpectralCoords.fromEigenpairs`.
#[wasm_bindgen(js_name = SpectralCoordsConfig)]
#[derive(Debug, Clone, PartialEq)]
pub struct JsSpectralCoordsConfig {
    inner: SpectralCoordsConfig,
}

fn parse_spectral_coords_config_obj(
    options: &JsValue,
    ctx: &str,
) -> Result<SpectralCoordsConfig, JsValue> {
    let mut cfg = SpectralCoordsConfig::default();
    if check_options_arg(options, ctx)? {
        cfg.num_modes = opt_usize_prop(options, "numModes", cfg.num_modes)?;
        let f_val = get_prop(options, "filter")?;
        if !f_val.is_undefined() && !f_val.is_null() {
            cfg.filter = parse_spectral_filter(&f_val)?;
        }
        cfg.zero_tol = opt_f64_prop(options, "zeroTol", cfg.zero_tol)?;
        cfg.eps = opt_f64_prop(options, "eps", cfg.eps)?;
        cfg.apply_deg_inv_sqrt = opt_bool_prop(options, "applyDegInvSqrt", cfg.apply_deg_inv_sqrt)?;
        cfg.include_trivial_mode =
            opt_bool_prop(options, "includeTrivialMode", cfg.include_trivial_mode)?;
        cfg.scale_one_hop_median =
            opt_bool_prop(options, "scaleOneHopMedian", cfg.scale_one_hop_median)?;
    }
    cfg.validate().map_err(core_err_to_js)?;
    Ok(cfg)
}

#[wasm_bindgen(js_class = SpectralCoordsConfig)]
impl JsSpectralCoordsConfig {
    /// Creates a validated `SpectralCoordsConfig` from optional configuration properties.
    #[wasm_bindgen(constructor)]
    pub fn new(options: &JsValue) -> Result<JsSpectralCoordsConfig, JsValue> {
        let inner = parse_spectral_coords_config_obj(options, "SpectralCoordsConfig")?;
        Ok(Self { inner })
    }

    #[wasm_bindgen(getter, js_name = numModes)]
    pub fn num_modes(&self) -> usize {
        self.inner.num_modes
    }

    #[wasm_bindgen(getter)]
    pub fn filter(&self) -> JsSpectralFilter {
        JsSpectralFilter {
            inner: self.inner.filter.clone(),
        }
    }

    #[wasm_bindgen(getter, js_name = zeroTol)]
    pub fn zero_tol(&self) -> f64 {
        self.inner.zero_tol
    }

    #[wasm_bindgen(getter)]
    pub fn eps(&self) -> f64 {
        self.inner.eps
    }

    #[wasm_bindgen(getter, js_name = applyDegInvSqrt)]
    pub fn apply_deg_inv_sqrt(&self) -> bool {
        self.inner.apply_deg_inv_sqrt
    }

    #[wasm_bindgen(getter, js_name = includeTrivialMode)]
    pub fn include_trivial_mode(&self) -> bool {
        self.inner.include_trivial_mode
    }

    #[wasm_bindgen(getter, js_name = scaleOneHopMedian)]
    pub fn scale_one_hop_median(&self) -> bool {
        self.inner.scale_one_hop_median
    }
}

/// Summary diagnostics produced when constructing `SpectralCoords`.
#[wasm_bindgen(js_name = SpectralCoordsReport)]
#[derive(Debug, Clone, PartialEq)]
pub struct JsSpectralCoordsReport {
    inner: SpectralCoordsReport,
}

#[wasm_bindgen(js_class = SpectralCoordsReport)]
impl JsSpectralCoordsReport {
    #[wasm_bindgen(getter, js_name = numNodes)]
    pub fn num_nodes(&self) -> usize {
        self.inner.num_nodes
    }

    #[wasm_bindgen(getter, js_name = requestedModes)]
    pub fn requested_modes(&self) -> usize {
        self.inner.requested_modes
    }

    #[wasm_bindgen(getter, js_name = usedModes)]
    pub fn used_modes(&self) -> usize {
        self.inner.used_modes
    }

    #[wasm_bindgen(getter, js_name = lambdasUsed)]
    pub fn lambdas_used(&self) -> Vec<f64> {
        self.inner.lambdas_used.clone()
    }

    #[wasm_bindgen(getter, js_name = filterWeights)]
    pub fn filter_weights(&self) -> Vec<f64> {
        self.inner.filter_weights.clone()
    }

    #[wasm_bindgen(getter, js_name = rawOneHopMedian)]
    pub fn raw_one_hop_median(&self) -> Option<f64> {
        self.inner.raw_one_hop_median
    }

    #[wasm_bindgen(getter, js_name = appliedScale)]
    pub fn applied_scale(&self) -> f64 {
        self.inner.applied_scale
    }
}

/// Row-major spectral embedding coordinates constructed from $L_{\mathrm{sym}}$ eigenpairs.
#[wasm_bindgen(js_name = SpectralCoords)]
#[derive(Debug, Clone, PartialEq)]
pub struct JsSpectralCoords {
    inner: SpectralCoords,
}

impl JsSpectralCoords {
    /// Builds filtered `SpectralCoords` from `eigen`, optional `graph`, and optional `config`.
    pub fn from_eigenpairs(
        eigen: &JsEigenResult,
        graph: Option<&JsGraph>,
        config: &JsValue,
    ) -> Result<JsSpectralCoords, JsValue> {
        let cfg = parse_spectral_coords_config_obj(config, "SpectralCoords.fromEigenpairs")?;
        let eig = eigen.core_eigen_result()?;
        let inner = match graph {
            Some(g) => SpectralCoords::from_eigenpairs(eig, Some(g.inner()), &cfg),
            None => SpectralCoords::from_eigenpairs(eig, None::<&Graph<f64>>, &cfg),
        }
        .map_err(core_err_to_js)?;
        Ok(Self { inner })
    }
}

#[wasm_bindgen(js_class = SpectralCoords)]
impl JsSpectralCoords {
    #[wasm_bindgen(js_name = _fromEigenpairsNoGraph)]
    pub fn from_eigenpairs_no_graph(
        eigen: &JsEigenResult,
        config: &JsValue,
    ) -> Result<JsSpectralCoords, JsValue> {
        Self::from_eigenpairs(eigen, None, config)
    }

    #[wasm_bindgen(js_name = _fromEigenpairsWithGraph)]
    pub fn from_eigenpairs_with_graph(
        eigen: &JsEigenResult,
        graph: &JsGraph,
        config: &JsValue,
    ) -> Result<JsSpectralCoords, JsValue> {
        Self::from_eigenpairs(eigen, Some(graph), config)
    }

    /// Row-major spectral coordinates of shape `(numNodes, dim)` (`Float64Array`).
    #[wasm_bindgen(getter)]
    pub fn coords(&self) -> Vec<f64> {
        self.inner.coords.clone()
    }

    /// Number of vertices.
    #[wasm_bindgen(getter, js_name = numNodes)]
    pub fn num_nodes(&self) -> usize {
        self.inner.num_nodes
    }

    /// Embedding dimensionality (`usedModes`).
    #[wasm_bindgen(getter)]
    pub fn dim(&self) -> usize {
        self.inner.dim
    }

    /// Construction diagnostics and filter metadata.
    #[wasm_bindgen(getter)]
    pub fn report(&self) -> JsSpectralCoordsReport {
        JsSpectralCoordsReport {
            inner: self.inner.report.clone(),
        }
    }

    /// Returns the coordinate slice of length `dim` for vertex `index`.
    pub fn row(&self, index: f64) -> Result<Vec<f64>, JsValue> {
        let idx = parse_non_negative_usize(index, "index")?;
        if idx >= self.inner.num_nodes {
            return Err(core_err_to_js(CoreError::index_out_of_bounds(
                idx,
                self.inner.num_nodes,
                "SpectralCoords.row",
            )));
        }
        Ok(self.inner.row(idx).to_vec())
    }

    /// Returns the Euclidean spectral distance $\|z_u - z_v\|_2$.
    pub fn distance(&self, u: f64, v: f64) -> Result<f64, JsValue> {
        let ui = parse_non_negative_usize(u, "u")?;
        let vi = parse_non_negative_usize(v, "v")?;
        if ui >= self.inner.num_nodes {
            return Err(core_err_to_js(CoreError::index_out_of_bounds(
                ui,
                self.inner.num_nodes,
                "SpectralCoords.distance::u",
            )));
        }
        if vi >= self.inner.num_nodes {
            return Err(core_err_to_js(CoreError::index_out_of_bounds(
                vi,
                self.inner.num_nodes,
                "SpectralCoords.distance::v",
            )));
        }
        Ok(self.inner.distance(ui, vi))
    }

    /// Returns the squared Euclidean spectral distance $\|z_u - z_v\|_2^2$.
    #[wasm_bindgen(js_name = squaredDistance)]
    pub fn squared_distance(&self, u: f64, v: f64) -> Result<f64, JsValue> {
        let ui = parse_non_negative_usize(u, "u")?;
        let vi = parse_non_negative_usize(v, "v")?;
        if ui >= self.inner.num_nodes {
            return Err(core_err_to_js(CoreError::index_out_of_bounds(
                ui,
                self.inner.num_nodes,
                "SpectralCoords.squaredDistance::u",
            )));
        }
        if vi >= self.inner.num_nodes {
            return Err(core_err_to_js(CoreError::index_out_of_bounds(
                vi,
                self.inner.num_nodes,
                "SpectralCoords.squaredDistance::v",
            )));
        }
        Ok(self.inner.squared_distance(ui, vi))
    }

    /// Converts the leading 2 spectral modes into a `Layout2d` (`f32`), zero-padding if `dim < 2`.
    #[wasm_bindgen(js_name = toLayout2d)]
    pub fn to_layout_2d(&self) -> Result<JsLayout2d, JsValue> {
        let n = self.inner.num_nodes;
        let d = self.inner.dim;
        let mut flat = vec![0.0_f32; n * 2];
        for i in 0..n {
            if d >= 1 {
                let x = self.inner.coords[i * d];
                let xf = x as f32;
                if x.is_finite() && !xf.is_finite() {
                    return Err(non_finite_err(
                        "SpectralCoords.toLayout2d coordinate overflowed f32",
                    ));
                }
                flat[i * 2] = xf;
            }
            if d >= 2 {
                let y = self.inner.coords[i * d + 1];
                let yf = y as f32;
                if y.is_finite() && !yf.is_finite() {
                    return Err(non_finite_err(
                        "SpectralCoords.toLayout2d coordinate overflowed f32",
                    ));
                }
                flat[i * 2 + 1] = yf;
            }
        }
        JsLayout2d::from_coords(&flat)
    }

    /// Converts all `dim` spectral modes into a `LayoutNd` (`f32`), failing fast if `dim == 0`.
    #[wasm_bindgen(js_name = toLayoutNd)]
    pub fn to_layout_nd(&self) -> Result<JsLayoutNd, JsValue> {
        let mut coords_f32 = Vec::with_capacity(self.inner.coords.len());
        for &v in &self.inner.coords {
            let f = v as f32;
            if v.is_finite() && !f.is_finite() {
                return Err(non_finite_err(
                    "SpectralCoords.toLayoutNd coordinate overflowed f32",
                ));
            }
            coords_f32.push(f);
        }
        let inner =
            LayoutNd::<f32>::from_flat_vec(self.inner.num_nodes, self.inner.dim, coords_f32)
                .map_err(core_err_to_js)?;
        Ok(JsLayoutNd::from_inner(inner))
    }
}

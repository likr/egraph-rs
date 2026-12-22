//! WebAssembly bindings for Grid-based Cluster Area Faithfulness (`G-CAF`).

use crate::js_convert::{
    core_err_to_js, parse_optional_f64_sequence, parse_u32_sequence, set_f64_prop, set_js_prop,
};
use crate::js_options::{check_options_arg, get_prop, opt_f64_prop, opt_usize_prop};
use crate::layout_buffers::JsLayout2d;
use egraph::metrics::{
    ClusterAreaConfig, ClusterAreaDetail, ClusterAreaReport,
    cluster_area_faithfulness_detail_with_weights, cluster_area_faithfulness_with_weights,
};
use wasm_bindgen::prelude::*;

/// Grid-based Cluster Area Faithfulness (`G-CAF`) summary and optional per-cluster
/// diagnostics returned by `clusterAreaFaithfulnessDetail` and `MetricReport.clusterAreaReport`.
#[wasm_bindgen(js_name = ClusterAreaReport)]
#[derive(Debug, Clone, PartialEq)]
pub struct JsClusterAreaReport {
    report: ClusterAreaReport,
    detail: Option<ClusterAreaDetail>,
}

impl JsClusterAreaReport {
    pub(crate) fn from_report(report: ClusterAreaReport) -> Self {
        Self {
            report,
            detail: None,
        }
    }

    pub(crate) fn from_detail(detail: ClusterAreaDetail) -> Self {
        Self {
            report: detail.report.clone(),
            detail: Some(detail),
        }
    }
}

#[wasm_bindgen(js_class = ClusterAreaReport)]
impl JsClusterAreaReport {
    #[wasm_bindgen(getter)]
    pub fn caf(&self) -> f64 {
        self.report.caf
    }

    #[wasm_bindgen(getter, js_name = cafRaw)]
    pub fn caf_raw(&self) -> f64 {
        self.report.caf_raw
    }

    #[wasm_bindgen(getter, js_name = purityAdj)]
    pub fn purity_adj(&self) -> f64 {
        self.report.purity_adj
    }

    #[wasm_bindgen(getter, js_name = propVis)]
    pub fn prop_vis(&self) -> f64 {
        self.report.prop_vis
    }

    #[wasm_bindgen(getter, js_name = resDensity)]
    pub fn res_density(&self) -> f64 {
        self.report.res_density
    }

    #[wasm_bindgen(getter, js_name = resDeconv)]
    pub fn res_deconv(&self) -> f64 {
        self.report.res_deconv
    }

    #[wasm_bindgen(getter, js_name = resCombined)]
    pub fn res_combined(&self) -> f64 {
        self.report.res_combined
    }

    #[wasm_bindgen(getter, js_name = spatialCoherence)]
    pub fn spatial_coherence(&self) -> f64 {
        self.report.spatial_coherence
    }

    #[wasm_bindgen(getter, js_name = inFrac)]
    pub fn in_frac(&self) -> f64 {
        self.report.in_frac
    }

    #[wasm_bindgen(getter, js_name = effectiveBoundaryR95)]
    pub fn effective_boundary_r95(&self) -> f64 {
        self.report.effective_boundary_r95
    }

    #[wasm_bindgen(getter, js_name = gEff)]
    pub fn g_eff(&self) -> usize {
        self.report.g_eff
    }

    #[wasm_bindgen(getter, js_name = numClusters)]
    pub fn num_clusters(&self) -> usize {
        self.report.num_clusters
    }

    #[wasm_bindgen(getter, js_name = numNodes)]
    pub fn num_nodes(&self) -> usize {
        self.report.num_nodes
    }

    #[wasm_bindgen(js_name = clusterIds)]
    pub fn cluster_ids(&self) -> Option<Vec<u32>> {
        self.detail.as_ref().map(|d| d.cluster_ids.clone())
    }

    pub fn counts(&self) -> Option<Vec<u32>> {
        self.detail
            .as_ref()
            .map(|d| d.counts.iter().map(|&c| c as u32).collect())
    }

    pub fn p(&self) -> Option<Vec<f64>> {
        self.detail.as_ref().map(|d| d.p.clone())
    }

    pub fn q(&self) -> Option<Vec<f64>> {
        self.detail.as_ref().map(|d| d.q.clone())
    }

    pub fn purity(&self) -> Option<Vec<f64>> {
        self.detail.as_ref().map(|d| d.purity.clone())
    }

    pub fn resolution(&self) -> Option<Vec<f64>> {
        self.detail.as_ref().map(|d| d.resolution.clone())
    }

    #[wasm_bindgen(js_name = resDensityPerCluster)]
    pub fn res_density_per_cluster(&self) -> Option<Vec<f64>> {
        self.detail.as_ref().map(|d| d.res_density.clone())
    }

    #[wasm_bindgen(js_name = resDeconvPerCluster)]
    pub fn res_deconv_per_cluster(&self) -> Option<Vec<f64>> {
        self.detail.as_ref().map(|d| d.res_deconv.clone())
    }

    #[wasm_bindgen(js_name = cafPerCluster)]
    pub fn caf_per_cluster(&self) -> Option<Vec<f64>> {
        self.detail.as_ref().map(|d| d.caf_per_cluster.clone())
    }

    pub fn coherence(&self) -> Option<Vec<f64>> {
        self.detail.as_ref().map(|d| d.coherence.clone())
    }

    /// Converts summary and optional per-cluster diagnostics into a plain JavaScript object without `serde`.
    #[wasm_bindgen(js_name = toRecord)]
    pub fn to_record(&self) -> Result<js_sys::Object, JsValue> {
        let obj = js_sys::Object::new();
        let r = &self.report;
        for (k, v) in [
            ("caf", r.caf),
            ("cafRaw", r.caf_raw),
            ("purityAdj", r.purity_adj),
            ("propVis", r.prop_vis),
            ("resDensity", r.res_density),
            ("resDeconv", r.res_deconv),
            ("resCombined", r.res_combined),
            ("spatialCoherence", r.spatial_coherence),
            ("inFrac", r.in_frac),
            ("effectiveBoundaryR95", r.effective_boundary_r95),
            ("gEff", r.g_eff as f64),
            ("numClusters", r.num_clusters as f64),
            ("numNodes", r.num_nodes as f64),
        ] {
            set_f64_prop(&obj, k, v)?;
        }
        if let Some(d) = &self.detail {
            let counts_u32: Vec<u32> = d.counts.iter().map(|&c| c as u32).collect();
            for (k, arr) in [
                ("uniqueLabels", d.cluster_ids.as_slice()),
                ("counts", counts_u32.as_slice()),
            ] {
                set_js_prop(&obj, k, &js_sys::Uint32Array::from(arr).into())?;
            }
            for (k, arr) in [
                ("p", d.p.as_slice()),
                ("q", d.q.as_slice()),
                ("purity", d.purity.as_slice()),
                ("resolution", d.resolution.as_slice()),
                ("resDensityPerCluster", d.res_density.as_slice()),
                ("resDeconvPerCluster", d.res_deconv.as_slice()),
                ("cafPerCluster", d.caf_per_cluster.as_slice()),
                ("coherence", d.coherence.as_slice()),
            ] {
                set_js_prop(&obj, k, &js_sys::Float64Array::from(arr).into())?;
            }
        }
        Ok(obj)
    }
}

pub(crate) struct ParsedClusterAreaOptions {
    cfg: ClusterAreaConfig,
    node_weights: Option<Vec<f64>>,
    cluster_weights: Option<Vec<f64>>,
}

pub(crate) fn parse_cluster_area_options(
    options: &JsValue,
    ctx: &str,
) -> Result<ParsedClusterAreaOptions, JsValue> {
    let mut cfg = ClusterAreaConfig::default();
    let mut nw = None;
    let mut cw = None;
    if check_options_arg(options, ctx)? {
        cfg.g_max = opt_usize_prop(options, "gMax", cfg.g_max)?;
        cfg.sigma_cells = opt_f64_prop(options, "sigmaCells", cfg.sigma_cells)?;
        cfg.kappa = opt_f64_prop(options, "kappa", cfg.kappa)?;
        cfg.tau_frac = opt_f64_prop(options, "tauFrac", cfg.tau_frac)?;
        cfg.boundary_r95 = opt_f64_prop(options, "boundaryR95", cfg.boundary_r95)?;
        cfg.stevens_gamma = opt_f64_prop(options, "stevensGamma", cfg.stevens_gamma)?;
        cfg.max_grid_bins = opt_usize_prop(options, "maxGridBins", cfg.max_grid_bins)?;
        cfg.coh_dominance_min = opt_f64_prop(options, "cohDominanceMin", cfg.coh_dominance_min)?;
        nw = parse_optional_f64_sequence(&get_prop(options, "nodeWeights")?, "nodeWeights")?;
        cw = parse_optional_f64_sequence(&get_prop(options, "clusterWeights")?, "clusterWeights")?;
    }
    cfg.validate().map_err(core_err_to_js)?;
    Ok(ParsedClusterAreaOptions {
        cfg,
        node_weights: nw,
        cluster_weights: cw,
    })
}

/// Computes Grid-based Cluster Area Faithfulness (`G-CAF`) in `[0.0, 1.0]`.
#[wasm_bindgen(js_name = clusterAreaFaithfulness)]
pub fn js_cluster_area_faithfulness(
    layout: &JsLayout2d,
    labels: &JsValue,
    options: &JsValue,
) -> Result<f64, JsValue> {
    let parsed_labels = parse_u32_sequence(labels, "labels")?;
    let opts = parse_cluster_area_options(options, "clusterAreaFaithfulness")?;
    let soa = layout.inner().to_layout2d();
    cluster_area_faithfulness_with_weights(
        &soa,
        &parsed_labels,
        &opts.cfg,
        opts.node_weights.as_deref(),
        opts.cluster_weights.as_deref(),
    )
    .map(|r| r.caf)
    .map_err(core_err_to_js)
}

/// Computes Grid-based Cluster Area Faithfulness (`G-CAF`) with per-cluster diagnostics ([`ClusterAreaReport`]).
#[wasm_bindgen(js_name = clusterAreaFaithfulnessDetail)]
pub fn js_cluster_area_faithfulness_detail(
    layout: &JsLayout2d,
    labels: &JsValue,
    options: &JsValue,
) -> Result<JsClusterAreaReport, JsValue> {
    let parsed_labels = parse_u32_sequence(labels, "labels")?;
    let opts = parse_cluster_area_options(options, "clusterAreaFaithfulnessDetail")?;
    let soa = layout.inner().to_layout2d();
    let detail = cluster_area_faithfulness_detail_with_weights(
        &soa,
        &parsed_labels,
        &opts.cfg,
        opts.node_weights.as_deref(),
        opts.cluster_weights.as_deref(),
    )
    .map_err(core_err_to_js)?;
    Ok(JsClusterAreaReport::from_detail(detail))
}

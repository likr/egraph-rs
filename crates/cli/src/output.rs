use egraph::metrics::{ClusterAreaDetail, ClusterAreaReport, LayoutDegeneracy, MetricReport};
use serde::Serialize;

use crate::args::{
    ClusterMethod, ClusterRefineArg, InitMethod, LayoutMethod, ManifoldArg, OverlapRemovalArg,
};

/// JSON output payload for `egraph layout`.
#[derive(Debug, Serialize)]
pub struct LayoutOutput {
    pub source: String,
    pub method: LayoutMethod,
    pub init: InitMethod,
    pub dims: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub manifold: Option<ManifoldArg>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub manifold_scale: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub torus_aspect: Option<f64>,
    pub seed: u64,
    pub num_nodes: usize,
    pub num_edges: usize,
    pub refined: bool,
    pub cluster_refine: ClusterRefineArg,
    pub prism_applied: bool,
    pub prism_overlaps_remaining: Option<usize>,
    pub overlap_removal: OverlapRemovalArg,
    pub overlaps_remaining: Option<usize>,
    pub elapsed_ms: f64,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub coords: Vec<[f64; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub coords_nd: Option<Vec<Vec<f64>>>,
}

/// Per-cluster G-CAF diagnostics serialized when `--gcaf-detail` is enabled.
#[derive(Debug, Serialize)]
pub struct GcafDetailOutput {
    pub cluster_ids: Vec<u32>,
    pub counts: Vec<usize>,
    pub p: Vec<f64>,
    pub q: Vec<f64>,
    pub purity: Vec<f64>,
    pub resolution: Vec<f64>,
    pub res_density: Vec<f64>,
    pub res_deconv: Vec<f64>,
    pub caf_per_cluster: Vec<f64>,
    pub coherence: Vec<f64>,
}

impl From<ClusterAreaDetail> for GcafDetailOutput {
    fn from(detail: ClusterAreaDetail) -> Self {
        Self {
            cluster_ids: detail.cluster_ids,
            counts: detail.counts,
            p: detail.p,
            q: detail.q,
            purity: detail.purity,
            resolution: detail.resolution,
            res_density: detail.res_density,
            res_deconv: detail.res_deconv,
            caf_per_cluster: detail.caf_per_cluster,
            coherence: detail.coherence,
        }
    }
}

/// Detailed layout degeneracy diagnostics serialized when `layout-degeneracy` is evaluated.
#[derive(Debug, Serialize)]
pub struct LayoutDegeneracyDetailOutput {
    pub num_nodes: usize,
    pub num_edges: usize,
    pub duplicate_nodes_f32: usize,
    pub duplicate_ratio_f32: f64,
    pub duplicate_nodes_f64: usize,
    pub duplicate_ratio_f64: f64,
    pub excess_duplicate_ratio: f64,
    pub near_collision_ratio: f64,
    pub zero_length_edges: usize,
    pub zero_length_edge_ratio: f64,
    pub bbox_width: f64,
    pub bbox_height: f64,
    pub is_bbox_degenerate: bool,
}

impl From<LayoutDegeneracy> for LayoutDegeneracyDetailOutput {
    fn from(deg: LayoutDegeneracy) -> Self {
        Self {
            num_nodes: deg.num_nodes,
            num_edges: deg.num_edges,
            duplicate_nodes_f32: deg.duplicate_nodes_f32,
            duplicate_ratio_f32: deg.duplicate_ratio_f32,
            duplicate_nodes_f64: deg.duplicate_nodes_f64,
            duplicate_ratio_f64: deg.duplicate_ratio_f64,
            excess_duplicate_ratio: deg.excess_duplicate_ratio,
            near_collision_ratio: deg.near_collision_ratio,
            zero_length_edges: deg.zero_length_edges,
            zero_length_edge_ratio: deg.zero_length_edge_ratio,
            bbox_width: deg.bbox_width,
            bbox_height: deg.bbox_height,
            is_bbox_degenerate: deg.is_bbox_degenerate,
        }
    }
}

/// Structured G-CAF summary sub-report serialized when `cluster-area-faithfulness` (`gcaf`) is evaluated.
#[derive(Debug, Serialize)]
pub struct ClusterAreaReportOutput {
    pub caf: f64,
    pub purity_adj: f64,
    pub prop_vis: f64,
    pub res_density: f64,
    pub res_deconv: f64,
    pub res_combined: f64,
    pub spatial_coherence: f64,
    pub in_frac: f64,
    pub effective_boundary_r95: f64,
    pub g_eff: usize,
    pub num_clusters: usize,
    pub num_nodes: usize,
}

impl From<ClusterAreaReport> for ClusterAreaReportOutput {
    fn from(report: ClusterAreaReport) -> Self {
        Self {
            caf: report.caf,
            purity_adj: report.purity_adj,
            prop_vis: report.prop_vis,
            res_density: report.res_density,
            res_deconv: report.res_deconv,
            res_combined: report.res_combined,
            spatial_coherence: report.spatial_coherence,
            in_frac: report.in_frac,
            effective_boundary_r95: report.effective_boundary_r95,
            g_eff: report.g_eff,
            num_clusters: report.num_clusters,
            num_nodes: report.num_nodes,
        }
    }
}

/// JSON output payload for `egraph metrics`.
#[derive(Debug, Serialize)]
pub struct MetricsOutput {
    pub source: String,
    pub num_nodes: usize,
    pub num_edges: usize,
    pub elapsed_ms: f64,
    pub scale_normalized_stress: Option<f64>,
    pub sampled_scale_normalized_stress: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub geodesic_distortion: Option<f64>,
    pub crossing_number: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub crossing_edges_count: Option<usize>,
    pub crossing_angle: Option<f64>,
    pub sampled_crossing_number: Option<f64>,
    pub crosslessness: Option<f64>,
    pub sampled_crosslessness: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub torus_crossing_number: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub crossing_edges_torus_count: Option<usize>,
    pub neighborhood_preservation_1hop: Option<f64>,
    pub neighborhood_preservation_2hop: Option<f64>,
    pub sampled_np1: Option<f64>,
    pub sampled_np2: Option<f64>,
    pub gabriel_graph_property: Option<f64>,
    pub node_resolution: Option<f64>,
    /// Eades et al. (2017) unweighted shape-based `S_RNG` (distinct from Hong et al. 2022 `dRNG` and Fang et al. 2025 `dcRNG`).
    pub relative_neighborhood_preservation: Option<f64>,
    /// Eades et al. (2017) unweighted shape-based `S_GG` (distinct from Hong et al. 2022 `dGG` and Fang et al. 2025 `dcGG`).
    pub gabriel_graph_preservation: Option<f64>,
    /// Hong et al. (2022) degree-aware shape-based `dRNG` Mean Jaccard Similarity (`Q_{dRNG}`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub degree_relative_neighborhood_preservation: Option<f64>,
    /// Hong et al. (2022) degree-aware shape-based `dGG` Mean Jaccard Similarity (`Q_{dGG}`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub degree_gabriel_graph_preservation: Option<f64>,
    /// Fang et al. (2025) degree-constrained shape-based `dcRNG` Mean Jaccard Similarity (`Q_{dcRNG}`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub degree_constrained_relative_neighborhood_preservation: Option<f64>,
    /// Fang et al. (2025) degree-constrained shape-based `dcGG` Mean Jaccard Similarity (`Q_{dcGG}`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub degree_constrained_gabriel_graph_preservation: Option<f64>,
    pub aspect_ratio: Option<f64>,
    pub angular_resolution: Option<f64>,
    pub minimum_angle: Option<f64>,
    pub minimum_angle_a1: Option<f64>,
    pub layout_degeneracy: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub layout_degeneracy_detail: Option<LayoutDegeneracyDetailOutput>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub degeneracy_excess_duplicate_ratio: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub degeneracy_near_collision_ratio: Option<f64>,
    pub ideal_edge_lengths: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prism_sigma_dist: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prism_sigma_disp: Option<f64>,
    pub adjusted_patch_nig: Option<f64>,
    pub cluster_area_faithfulness: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cluster_area_report: Option<ClusterAreaReportOutput>,
    pub gcaf_purity_adj: Option<f64>,
    pub gcaf_prop_vis: Option<f64>,
    pub gcaf_res_density: Option<f64>,
    pub gcaf_res_deconv: Option<f64>,
    pub gcaf_res_combined: Option<f64>,
    pub gcaf_spatial_coherence: Option<f64>,
    pub gcaf_in_frac: Option<f64>,
    pub gcaf_num_clusters: Option<usize>,
    pub effective_boundary_r95: Option<f64>,
    pub g_eff: Option<usize>,
    pub gcaf_detail: Option<GcafDetailOutput>,
    pub landmark_stratified_rta: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub distance_consistency: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub distribution_consistency: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub class_density_measure: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub histogram_density_measure: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sepme_knng: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sepme_rng: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sepme_gab: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sepme_gong: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub neighborhood_hit: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub silhouette_score: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub calinski_harabasz_score: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub davies_bouldin_score: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cq_kmeans_ari: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cq_kmeans_ami: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cq_hac_hom: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cq_hac_ami: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pairwise_distance_overlap_error: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sprawlter_nn: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nor_oo_nni: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nor_sp_ch_a: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nor_gs_bb_iar: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nor_nm_dm_imse: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nor_el_rsd: Option<f64>,
}

impl MetricsOutput {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_report(
        source: String,
        num_nodes: usize,
        num_edges: usize,
        elapsed_ms: f64,
        report: MetricReport,
        degeneracy: Option<LayoutDegeneracy>,
        gcaf_report: Option<ClusterAreaReport>,
        gcaf_detail: Option<ClusterAreaDetail>,
    ) -> Self {
        let crossing_edges_count = report.crossing_edges.as_ref().map(Vec::len);
        let crossing_edges_torus_count = report.crossing_edges_torus.as_ref().map(Vec::len);
        let baselines = report.baseline_metrics().cloned();
        let effective_degeneracy = degeneracy.or(report.layout_degeneracy_detail);
        let effective_gcaf_report = gcaf_report.or(report.cluster_area_report);
        Self {
            source,
            num_nodes,
            num_edges,
            elapsed_ms,
            scale_normalized_stress: report.scale_normalized_stress,
            sampled_scale_normalized_stress: report.sampled_scale_normalized_stress,
            geodesic_distortion: report.geodesic_distortion,
            crossing_number: report.crossing_number,
            crossing_edges_count,
            crossing_angle: report.crossing_angle,
            sampled_crossing_number: report.sampled_crossing_number,
            crosslessness: report.crosslessness,
            sampled_crosslessness: report.sampled_crosslessness,
            torus_crossing_number: report.torus_crossing_number,
            crossing_edges_torus_count,
            neighborhood_preservation_1hop: report.neighborhood_preservation_1hop,
            neighborhood_preservation_2hop: report.neighborhood_preservation_2hop,
            sampled_np1: report.sampled_np1,
            sampled_np2: report.sampled_np2,
            gabriel_graph_property: report.gabriel_graph_property,
            node_resolution: report.node_resolution,
            relative_neighborhood_preservation: report.relative_neighborhood_preservation,
            gabriel_graph_preservation: report.gabriel_graph_preservation,
            degree_relative_neighborhood_preservation: report
                .degree_relative_neighborhood_preservation,
            degree_gabriel_graph_preservation: report.degree_gabriel_graph_preservation,
            degree_constrained_relative_neighborhood_preservation: report
                .degree_constrained_relative_neighborhood_preservation,
            degree_constrained_gabriel_graph_preservation: report
                .degree_constrained_gabriel_graph_preservation,
            aspect_ratio: report.aspect_ratio,
            angular_resolution: report.angular_resolution,
            minimum_angle: report.minimum_angle,
            minimum_angle_a1: report.minimum_angle_a1,
            layout_degeneracy: report.layout_degeneracy,
            degeneracy_excess_duplicate_ratio: effective_degeneracy
                .as_ref()
                .map(|d| d.excess_duplicate_ratio),
            degeneracy_near_collision_ratio: effective_degeneracy
                .as_ref()
                .map(|d| d.near_collision_ratio),
            layout_degeneracy_detail: effective_degeneracy.map(LayoutDegeneracyDetailOutput::from),
            ideal_edge_lengths: report.ideal_edge_lengths,
            prism_sigma_dist: report.prism_sigma_dist,
            prism_sigma_disp: report.prism_sigma_disp,
            adjusted_patch_nig: report.adjusted_patch_nig,
            cluster_area_faithfulness: effective_gcaf_report
                .as_ref()
                .map(|r| r.caf)
                .or(report.cluster_area_faithfulness),
            gcaf_purity_adj: effective_gcaf_report.as_ref().map(|r| r.purity_adj),
            gcaf_prop_vis: effective_gcaf_report.as_ref().map(|r| r.prop_vis),
            gcaf_res_density: effective_gcaf_report.as_ref().map(|r| r.res_density),
            gcaf_res_deconv: effective_gcaf_report.as_ref().map(|r| r.res_deconv),
            gcaf_res_combined: effective_gcaf_report.as_ref().map(|r| r.res_combined),
            gcaf_spatial_coherence: effective_gcaf_report.as_ref().map(|r| r.spatial_coherence),
            gcaf_in_frac: effective_gcaf_report.as_ref().map(|r| r.in_frac),
            gcaf_num_clusters: effective_gcaf_report.as_ref().map(|r| r.num_clusters),
            effective_boundary_r95: effective_gcaf_report
                .as_ref()
                .map(|r| r.effective_boundary_r95),
            g_eff: effective_gcaf_report.as_ref().map(|r| r.g_eff),
            cluster_area_report: effective_gcaf_report.map(ClusterAreaReportOutput::from),
            gcaf_detail: gcaf_detail.map(GcafDetailOutput::from),
            landmark_stratified_rta: report.landmark_stratified_rta,
            distance_consistency: baselines.as_ref().and_then(|b| b.distance_consistency),
            distribution_consistency: baselines.as_ref().and_then(|b| b.distribution_consistency),
            class_density_measure: baselines.as_ref().and_then(|b| b.class_density_measure),
            histogram_density_measure: baselines.as_ref().and_then(|b| b.histogram_density_measure),
            sepme_knng: baselines.as_ref().and_then(|b| b.sepme_knng),
            sepme_rng: baselines.as_ref().and_then(|b| b.sepme_rng),
            sepme_gab: baselines.as_ref().and_then(|b| b.sepme_gab),
            sepme_gong: baselines.as_ref().and_then(|b| b.sepme_gong),
            neighborhood_hit: baselines.as_ref().and_then(|b| b.neighborhood_hit),
            silhouette_score: baselines.as_ref().and_then(|b| b.silhouette_score),
            calinski_harabasz_score: baselines.as_ref().and_then(|b| b.calinski_harabasz_score),
            davies_bouldin_score: baselines.as_ref().and_then(|b| b.davies_bouldin_score),
            cq_kmeans_ari: baselines.as_ref().and_then(|b| b.cq_kmeans_ari),
            cq_kmeans_ami: baselines.as_ref().and_then(|b| b.cq_kmeans_ami),
            cq_hac_hom: baselines.as_ref().and_then(|b| b.cq_hac_hom),
            cq_hac_ami: baselines.as_ref().and_then(|b| b.cq_hac_ami),
            pairwise_distance_overlap_error: baselines
                .as_ref()
                .and_then(|b| b.pairwise_distance_overlap_error),
            sprawlter_nn: baselines.as_ref().and_then(|b| b.sprawlter_nn),
            nor_oo_nni: baselines.as_ref().and_then(|b| b.nor_oo_nni),
            nor_sp_ch_a: baselines.as_ref().and_then(|b| b.nor_sp_ch_a),
            nor_gs_bb_iar: baselines.as_ref().and_then(|b| b.nor_gs_bb_iar),
            nor_nm_dm_imse: baselines.as_ref().and_then(|b| b.nor_nm_dm_imse),
            nor_el_rsd: baselines.as_ref().and_then(|b| b.nor_el_rsd),
        }
    }
}

/// JSON output payload for `egraph cluster`.
#[derive(Debug, Serialize)]
pub struct ClusterOutput {
    pub source: String,
    pub method: ClusterMethod,
    pub seed: u64,
    pub num_nodes: usize,
    pub num_edges: usize,
    pub num_clusters: usize,
    pub modularity: Option<f64>,
    pub quality: Option<f64>,
    pub inertia: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub passes: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub iterations: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub converged: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eigen_iterations: Option<usize>,
    pub elapsed_ms: f64,
    pub labels: Vec<u32>,
}

/// JSON output payload for `egraph bench`.
#[derive(Debug, Serialize)]
pub struct BenchOutput {
    pub source: String,
    pub method: LayoutMethod,
    pub init: InitMethod,
    pub dims: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub manifold: Option<ManifoldArg>,
    pub seed: u64,
    pub num_nodes: usize,
    pub num_edges: usize,
    pub init_ms: f64,
    pub layout_ms: f64,
    pub metrics_ms: f64,
    pub total_ms: f64,
    pub scale_normalized_stress: Option<f64>,
    pub sampled_scale_normalized_stress: Option<f64>,
    pub crossing_number: Option<usize>,
    pub neighborhood_preservation_1hop: Option<f64>,
    pub neighborhood_preservation_2hop: Option<f64>,
}

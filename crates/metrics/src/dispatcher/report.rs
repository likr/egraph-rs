use egraph_metrics_cluster::ClusterAreaReport;
use egraph_metrics_geometry::{CrossingPair, LayoutDegeneracy, TorusCrossing};

pub(super) use super::report_accessors::RequestedFlags;

/// Individual quality metric selectors passed to [`super::evaluate_metrics`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MetricTarget {
    /// Exact closed-form Scale-Normalized Stress (`SNS`).
    ScaleNormalizedStress,
    /// $O(kN)$ degree-stratified pivot-sampled Scale-Normalized Stress (`SNS`).
    SampledScaleNormalizedStress,
    /// Miller et al. (2024) Eq. (2) Geodesic Distortion without post-hoc rescaling
    /// (supported on [`egraph_core::ManifoldLayout2d`]).
    GeodesicDistortion,
    /// Exact sweep-line edge crossing count.
    CrossingNumber,
    /// Exact sweep-line list of non-adjacent crossing edge pairs.
    CrossingEdges,
    /// Exact sweep-line edge crossing-angle penalty ($\sum \cos^2(\theta)$).
    CrossingAngle,
    /// $O(\text{num\_samples})$ deterministic sampled crossing count.
    SampledCrossingNumber,
    /// DRGraph Eq. (17) exact crosslessness $1 - \sqrt{c / c_{\max}} \in [0.0, 1.0]$.
    Crosslessness,
    /// DRGraph Eq. (17) sampled crosslessness $1 - \sqrt{\hat{c} / c_{\max}} \in [0.0, 1.0]$.
    SampledCrosslessness,
    /// Exact edge crossing count on a 2D torus (`ManifoldKind::Torus2d`).
    TorusCrossingNumber,
    /// Exact list of crossing edge sub-segment pairs on a 2D torus (`ManifoldKind::Torus2d`).
    CrossingEdgesTorus,
    /// 1-hop neighborhood preservation (`NP1`, micro-averaged).
    NeighborhoodPreservation1Hop,
    /// 1-hop neighborhood preservation (`NP1_macro`, per-vertex macro-averaged Jaccard).
    NeighborhoodPreservation1HopMacro,
    /// 2-hop neighborhood preservation (`NP2`).
    NeighborhoodPreservation2Hop,
    /// $O(\text{np\_num\_samples} \cdot k \log N)$ deterministic sampled 1-hop neighborhood preservation (`Sampled NP1`, micro-averaged).
    SampledNp1,
    /// $O(\text{np\_num\_samples} \cdot k \log N)$ deterministic sampled macro-averaged 1-hop neighborhood preservation (`Sampled NP1_macro`).
    SampledNp1Macro,
    /// $O(\text{np\_num\_samples} \cdot k \log N)$ deterministic sampled 2-hop neighborhood preservation (`Sampled NP2`).
    SampledNp2,
    /// Gabriel graph property violation sum.
    GabrielGraphProperty,
    /// One-sided hinge node-resolution violation sum.
    NodeResolution,
    /// Eades et al. (2017) unweighted shape-based 1-hop vs RNG Mean Jaccard Similarity (`S_RNG`;
    /// distinct from Hong et al. 2022 `dRNG` and Fang et al. 2025 `dcRNG`).
    RelativeNeighborhoodPreservation,
    /// Eades et al. (2017) unweighted shape-based 1-hop vs Gabriel Graph Mean Jaccard Similarity (`S_GG`;
    /// distinct from Hong et al. 2022 `dGG` and Fang et al. 2025 `dcGG`).
    GabrielGraphPreservation,
    /// Hong et al. (2022) degree-aware shape-based 1-hop vs `dRNG` Mean Jaccard Similarity (`Q_{dRNG}`).
    DegreeRelativeNeighborhoodPreservation,
    /// Deterministic vertex-sampled Hong et al. (2022) `dRNG` preservation (`Sampled Q_{dRNG}`).
    SampledDegreeRelativeNeighborhoodPreservation,
    /// Hong et al. (2022) degree-aware shape-based 1-hop vs `dGG` Mean Jaccard Similarity (`Q_{dGG}`).
    DegreeGabrielGraphPreservation,
    /// Fang et al. (2025) degree-constrained shape-based 1-hop vs `dcRNG` Mean Jaccard Similarity (`Q_{dcRNG}`).
    DegreeConstrainedRelativeNeighborhoodPreservation,
    /// Fang et al. (2025) degree-constrained shape-based 1-hop vs `dcGG` Mean Jaccard Similarity (`Q_{dcGG}`).
    DegreeConstrainedGabrielGraphPreservation,
    /// PCA singular-value aspect ratio ($\sigma_2 / \sigma_1$).
    AspectRatio,
    /// Exponential angular-resolution penalty at shared vertices.
    AngularResolution,
    /// DRGraph Eq. (19) strict minimum-angle resolution (`A2`, zero-length edges penalize vertex to `0.0`).
    MinimumAngle,
    /// DRGraph Eq. (19) minimum-angle resolution (`A1`, `atan2(0, 0) = 0.0`).
    MinimumAngleA1,
    /// Scalar layout-degeneracy summary in `[0.0, 1.0]` combining duplicate ratio, zero-length edge ratio, and bbox collapse.
    LayoutDegeneracy,
    /// Weighted or unit ideal edge-length relative squared error.
    IdealEdgeLengths,
    /// PRISM layout-preservation distortion ($\sigma_{\mathrm{dist}}, \sigma_{\mathrm{disp}}$);
    /// requires `original_layout` in [`super::MetricInputs`].
    PrismDistortion,
    /// Adjusted Patch Normalized Information Gain (`Adjusted Patch-NIG`); requires `labels`.
    AdjustedPatchNig,
    /// Grid-based Cluster Area Faithfulness (`G-CAF`); requires `labels`.
    ClusterAreaFaithfulness,
    /// Landmark-Stratified Random Triplet Accuracy (`L-Stratified-RTA`).
    LandmarkStratifiedRta,
    /// Distance Consistency (`DSC`); requires `labels`.
    #[cfg(feature = "eval-baselines")]
    #[cfg_attr(docsrs, doc(cfg(feature = "eval-baselines")))]
    DistanceConsistency,
    /// Distribution Consistency (`DC`); requires `labels`.
    #[cfg(feature = "eval-baselines")]
    #[cfg_attr(docsrs, doc(cfg(feature = "eval-baselines")))]
    DistributionConsistency,
    /// Class Density Measure (`CDM`); requires `labels`.
    #[cfg(feature = "eval-baselines")]
    #[cfg_attr(docsrs, doc(cfg(feature = "eval-baselines")))]
    ClassDensityMeasure,
    /// 2D Histogram Density Measure (`2D-HDM`); requires `labels`.
    #[cfg(feature = "eval-baselines")]
    #[cfg_attr(docsrs, doc(cfg(feature = "eval-baselines")))]
    HistogramDensityMeasure,
    /// SepMe $k$-NN graph DIR CPT; requires `labels`.
    #[cfg(feature = "eval-baselines")]
    #[cfg_attr(docsrs, doc(cfg(feature = "eval-baselines")))]
    SepmeKnng,
    /// SepMe Relative Neighborhood Graph DIR CPT; requires `labels`.
    #[cfg(feature = "eval-baselines")]
    #[cfg_attr(docsrs, doc(cfg(feature = "eval-baselines")))]
    SepmeRng,
    /// SepMe Gabriel Graph DIR CPT; requires `labels`.
    #[cfg(feature = "eval-baselines")]
    #[cfg_attr(docsrs, doc(cfg(feature = "eval-baselines")))]
    SepmeGab,
    /// SepMe $\gamma$-Observable Neighbor Graph DIR CPT; requires `labels`.
    #[cfg(feature = "eval-baselines")]
    #[cfg_attr(docsrs, doc(cfg(feature = "eval-baselines")))]
    SepmeGong,
    /// Neighborhood Hit ($M_{\mathrm{NH}}$); requires `labels`.
    #[cfg(feature = "eval-baselines")]
    #[cfg_attr(docsrs, doc(cfg(feature = "eval-baselines")))]
    NeighborhoodHit,
    /// Silhouette coefficient; requires `labels`.
    #[cfg(feature = "eval-baselines")]
    #[cfg_attr(docsrs, doc(cfg(feature = "eval-baselines")))]
    SilhouetteScore,
    /// Calinski-Harabasz Index; requires `labels`.
    #[cfg(feature = "eval-baselines")]
    #[cfg_attr(docsrs, doc(cfg(feature = "eval-baselines")))]
    CalinskiHarabaszScore,
    /// Davies-Bouldin Index; requires `labels`.
    #[cfg(feature = "eval-baselines")]
    #[cfg_attr(docsrs, doc(cfg(feature = "eval-baselines")))]
    DaviesBouldinScore,
    /// $k$-means Cluster Quality (`CQ-kmeans` ARI); requires `labels`.
    #[cfg(feature = "eval-baselines")]
    #[cfg_attr(docsrs, doc(cfg(feature = "eval-baselines")))]
    CqKmeansAri,
    /// $k$-means Cluster Quality (`CQ-kmeans` AMI); requires `labels`.
    #[cfg(feature = "eval-baselines")]
    #[cfg_attr(docsrs, doc(cfg(feature = "eval-baselines")))]
    CqKmeansAmi,
    /// Average-linkage HAC Cluster Quality (`CQ-HAC` Homogeneity); requires `labels`.
    #[cfg(feature = "eval-baselines")]
    #[cfg_attr(docsrs, doc(cfg(feature = "eval-baselines")))]
    CqHacHom,
    /// Average-linkage HAC Cluster Quality (`CQ-HAC` AMI); requires `labels`.
    #[cfg(feature = "eval-baselines")]
    #[cfg_attr(docsrs, doc(cfg(feature = "eval-baselines")))]
    CqHacAmi,
    /// Pairwise Distance-Overlap Error (`PDOE`); requires `labels`.
    #[cfg(feature = "eval-baselines")]
    #[cfg_attr(docsrs, doc(cfg(feature = "eval-baselines")))]
    PairwiseDistanceOverlapError,
    /// Sprawlter-NN composite overlap clutter measure using per-node `sprawlter_extents` or uniform `sprawlter_node_radius`.
    #[cfg(feature = "eval-baselines")]
    #[cfg_attr(docsrs, doc(cfg(feature = "eval-baselines")))]
    SprawlterNn,
    /// Chen et al. (2020) 5-metric Node Overlap Removal (`NOR`) summary;
    /// requires `original_layout` in [`super::MetricInputs`].
    #[cfg(feature = "eval-baselines")]
    #[cfg_attr(docsrs, doc(cfg(feature = "eval-baselines")))]
    NorMetrics,
}

/// Optional cluster/separation/NOR baseline sub-report populated when `eval-baselines` targets
/// are requested in [`super::evaluate_metrics`].
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ClusterBaselineReport {
    /// Distance Consistency (`DSC`).
    pub distance_consistency: Option<f64>,
    /// Distribution Consistency (`DC`).
    pub distribution_consistency: Option<f64>,
    /// Class Density Measure (`CDM`).
    pub class_density_measure: Option<f64>,
    /// 2D Histogram Density Measure (`2D-HDM`).
    pub histogram_density_measure: Option<f64>,
    /// SepMe $k$-NN graph DIR CPT.
    pub sepme_knng: Option<f64>,
    /// SepMe Relative Neighborhood Graph DIR CPT.
    pub sepme_rng: Option<f64>,
    /// SepMe Gabriel Graph DIR CPT.
    pub sepme_gab: Option<f64>,
    /// SepMe $\gamma$-Observable Neighbor Graph DIR CPT.
    pub sepme_gong: Option<f64>,
    /// Neighborhood Hit ($M_{\mathrm{NH}}$).
    pub neighborhood_hit: Option<f64>,
    /// Silhouette coefficient.
    pub silhouette_score: Option<f64>,
    /// Calinski-Harabasz Index.
    pub calinski_harabasz_score: Option<f64>,
    /// Davies-Bouldin Index.
    pub davies_bouldin_score: Option<f64>,
    /// $k$-means Cluster Quality ARI.
    pub cq_kmeans_ari: Option<f64>,
    /// $k$-means Cluster Quality AMI.
    pub cq_kmeans_ami: Option<f64>,
    /// Average-linkage HAC Cluster Quality Homogeneity.
    pub cq_hac_hom: Option<f64>,
    /// Average-linkage HAC Cluster Quality AMI.
    pub cq_hac_ami: Option<f64>,
    /// Pairwise Distance-Overlap Error (`PDOE`).
    pub pairwise_distance_overlap_error: Option<f64>,
    /// Sprawlter-NN composite overlap clutter measure.
    pub sprawlter_nn: Option<f64>,
    /// NOR Object Overlap (`OO-NNI`).
    pub nor_oo_nni: Option<f64>,
    /// NOR Spread Minimization (`SP-CH-A`).
    pub nor_sp_ch_a: Option<f64>,
    /// NOR Global Shape (`GS-BB-IAR`).
    pub nor_gs_bb_iar: Option<f64>,
    /// NOR Node Movement (`NM-DM-IMSE`).
    pub nor_nm_dm_imse: Option<f64>,
    /// NOR Edge Length Preservation (`EL-RSD`).
    pub nor_el_rsd: Option<f64>,
}

/// Selective evaluation report containing `Some(...)` strictly for requested [`MetricTarget`]s.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MetricReport {
    /// Exact closed-form Scale-Normalized Stress (`SNS`).
    pub scale_normalized_stress: Option<f64>,
    /// Pivot-sampled Scale-Normalized Stress (`SNS`).
    pub sampled_scale_normalized_stress: Option<f64>,
    /// Geodesic distortion on `ManifoldLayout2d`.
    pub geodesic_distortion: Option<f64>,
    /// Exact sweep-line edge crossing count.
    pub crossing_number: Option<usize>,
    /// Exact sweep-line list of non-adjacent crossing edge pairs.
    pub crossing_edges: Option<Vec<CrossingPair>>,
    /// Exact sweep-line edge crossing-angle penalty.
    pub crossing_angle: Option<f64>,
    /// Sampled edge crossing count estimate.
    pub sampled_crossing_number: Option<f64>,
    /// Exact crosslessness score.
    pub crosslessness: Option<f64>,
    /// Sampled crosslessness score.
    pub sampled_crosslessness: Option<f64>,
    /// Exact torus edge crossing count.
    pub torus_crossing_number: Option<usize>,
    /// Exact torus crossing edge sub-segment pairs.
    pub crossing_edges_torus: Option<Vec<TorusCrossing>>,
    /// 1-hop neighborhood preservation (`NP1`, micro-averaged).
    pub neighborhood_preservation_1hop: Option<f64>,
    /// 1-hop neighborhood preservation (`NP1_macro`, per-vertex macro-averaged).
    pub neighborhood_preservation_1hop_macro: Option<f64>,
    /// 2-hop neighborhood preservation (`NP2`).
    pub neighborhood_preservation_2hop: Option<f64>,
    /// Sampled 1-hop neighborhood preservation (`Sampled NP1`, micro-averaged).
    pub sampled_np1: Option<f64>,
    /// Sampled macro-averaged 1-hop neighborhood preservation (`Sampled NP1_macro`).
    pub sampled_np1_macro: Option<f64>,
    /// Sampled 2-hop neighborhood preservation (`Sampled NP2`).
    pub sampled_np2: Option<f64>,
    /// Gabriel graph property violation sum.
    pub gabriel_graph_property: Option<f64>,
    /// One-sided hinge node-resolution violation sum.
    pub node_resolution: Option<f64>,
    /// Unweighted shape-based `S_RNG` Mean Jaccard Similarity.
    pub relative_neighborhood_preservation: Option<f64>,
    /// Unweighted shape-based `S_GG` Mean Jaccard Similarity.
    pub gabriel_graph_preservation: Option<f64>,
    /// Hong et al. (2022) degree-aware shape-based `dRNG` Mean Jaccard Similarity (`Q_{dRNG}`).
    pub degree_relative_neighborhood_preservation: Option<f64>,
    /// Deterministic vertex-sampled Hong et al. (2022) `dRNG` preservation (`Sampled Q_{dRNG}`).
    pub sampled_degree_relative_neighborhood_preservation: Option<f64>,
    /// Hong et al. (2022) degree-aware shape-based `dGG` Mean Jaccard Similarity (`Q_{dGG}`).
    pub degree_gabriel_graph_preservation: Option<f64>,
    /// Fang et al. (2025) degree-constrained shape-based `dcRNG` Mean Jaccard Similarity (`Q_{dcRNG}`).
    pub degree_constrained_relative_neighborhood_preservation: Option<f64>,
    /// Fang et al. (2025) degree-constrained shape-based `dcGG` Mean Jaccard Similarity (`Q_{dcGG}`).
    pub degree_constrained_gabriel_graph_preservation: Option<f64>,
    /// PCA singular-value aspect ratio.
    pub aspect_ratio: Option<f64>,
    /// Exponential angular-resolution penalty.
    pub angular_resolution: Option<f64>,
    /// DRGraph Eq. (19) strict minimum-angle resolution (`A2`).
    pub minimum_angle: Option<f64>,
    /// DRGraph Eq. (19) minimum-angle resolution (`A1`).
    pub minimum_angle_a1: Option<f64>,
    /// Scalar layout-degeneracy summary in `[0.0, 1.0]`.
    pub layout_degeneracy: Option<f64>,
    /// Detailed coordinate-collapse and zero-length edge degeneracy diagnostics.
    pub layout_degeneracy_detail: Option<LayoutDegeneracy>,
    /// Weighted or unit ideal edge-length relative squared error.
    pub ideal_edge_lengths: Option<f64>,
    /// PRISM distance distortion ($\sigma_{\mathrm{dist}}$).
    pub prism_sigma_dist: Option<f64>,
    /// PRISM Procrustes dissimilarity ($\sigma_{\mathrm{disp}}$).
    pub prism_sigma_disp: Option<f64>,
    /// Adjusted Patch Normalized Information Gain.
    pub adjusted_patch_nig: Option<f64>,
    /// Grid-based Cluster Area Faithfulness (`G-CAF`).
    pub cluster_area_faithfulness: Option<f64>,
    /// Detailed Grid-based Cluster Area Faithfulness (`G-CAF`) sub-report.
    pub cluster_area_report: Option<ClusterAreaReport>,
    /// Landmark-Stratified Random Triplet Accuracy (`L-Stratified-RTA`).
    pub landmark_stratified_rta: Option<f64>,
    pub(super) baselines: Option<ClusterBaselineReport>,
}

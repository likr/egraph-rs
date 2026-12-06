use super::report::{ClusterBaselineReport, MetricReport, MetricTarget};

impl ClusterBaselineReport {
    /// Creates an empty [`ClusterBaselineReport`] with all fields set to `None`.
    pub fn new() -> Self {
        Self::default()
    }
}

impl MetricReport {
    /// Creates an empty [`MetricReport`] with all fields set to `None`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the detailed coordinate/edge degeneracy diagnostics when
    /// [`MetricTarget::LayoutDegeneracy`] was evaluated.
    #[inline]
    pub fn layout_degeneracy_detail(&self) -> Option<&egraph_metrics_geometry::LayoutDegeneracy> {
        self.layout_degeneracy_detail.as_ref()
    }

    /// Returns the full Grid-based Cluster Area Faithfulness (`G-CAF`) report when
    /// [`MetricTarget::ClusterAreaFaithfulness`] was evaluated.
    #[inline]
    pub fn cluster_area_report(&self) -> Option<&egraph_metrics_cluster::ClusterAreaReport> {
        self.cluster_area_report.as_ref()
    }

    /// Returns the Hong et al. (2022) degree-aware `dRNG` preservation score (`Q_{dRNG}`) when
    /// [`MetricTarget::DegreeRelativeNeighborhoodPreservation`] was evaluated.
    #[inline]
    pub fn degree_relative_neighborhood_preservation(&self) -> Option<f64> {
        self.degree_relative_neighborhood_preservation
    }

    /// Returns the deterministic vertex-sampled `dRNG` preservation score (`Sampled Q_{dRNG}`)
    /// when [`MetricTarget::SampledDegreeRelativeNeighborhoodPreservation`] was evaluated.
    #[inline]
    pub fn sampled_degree_relative_neighborhood_preservation(&self) -> Option<f64> {
        self.sampled_degree_relative_neighborhood_preservation
    }

    /// Returns the Hong et al. (2022) degree-aware `dGG` preservation score (`Q_{dGG}`) when
    /// [`MetricTarget::DegreeGabrielGraphPreservation`] was evaluated.
    #[inline]
    pub fn degree_gabriel_graph_preservation(&self) -> Option<f64> {
        self.degree_gabriel_graph_preservation
    }

    /// Returns the Fang et al. (2025) degree-constrained `dcRNG` preservation score (`Q_{dcRNG}`)
    /// when [`MetricTarget::DegreeConstrainedRelativeNeighborhoodPreservation`] was evaluated.
    #[inline]
    pub fn degree_constrained_relative_neighborhood_preservation(&self) -> Option<f64> {
        self.degree_constrained_relative_neighborhood_preservation
    }

    /// Returns the Fang et al. (2025) degree-constrained `dcGG` preservation score (`Q_{dcGG}`)
    /// when [`MetricTarget::DegreeConstrainedGabrielGraphPreservation`] was evaluated.
    #[inline]
    pub fn degree_constrained_gabriel_graph_preservation(&self) -> Option<f64> {
        self.degree_constrained_gabriel_graph_preservation
    }

    /// Returns the cluster/separation/NOR baseline sub-report when `eval-baselines` targets
    /// were requested and evaluated.
    #[inline]
    pub fn baseline_metrics(&self) -> Option<&ClusterBaselineReport> {
        self.baselines.as_ref()
    }

    #[cfg(feature = "eval-baselines")]
    #[inline]
    pub(super) fn set_baselines(&mut self, baselines: ClusterBaselineReport) {
        self.baselines = Some(baselines);
    }
}

#[derive(Default)]
pub(super) struct RequestedFlags {
    pub(super) sns: bool,
    pub(super) sampled_sns: bool,
    pub(super) geodesic_distortion: bool,
    pub(super) crossing_number: bool,
    pub(super) crossing_edges: bool,
    pub(super) crossing_angle: bool,
    pub(super) sampled_crossing_number: bool,
    pub(super) crosslessness: bool,
    pub(super) sampled_crosslessness: bool,
    pub(super) torus_crossing_number: bool,
    pub(super) crossing_edges_torus: bool,
    pub(super) np1: bool,
    pub(super) np1_macro: bool,
    pub(super) np2: bool,
    pub(super) sampled_np1: bool,
    pub(super) sampled_np1_macro: bool,
    pub(super) sampled_np2: bool,
    pub(super) gabriel_property: bool,
    pub(super) node_resolution: bool,
    pub(super) s_rng: bool,
    pub(super) s_gg: bool,
    pub(super) d_rng: bool,
    pub(super) sampled_d_rng: bool,
    pub(super) d_gg: bool,
    pub(super) dc_rng: bool,
    pub(super) dc_gg: bool,
    pub(super) aspect_ratio: bool,
    pub(super) angular_resolution: bool,
    pub(super) minimum_angle: bool,
    pub(super) minimum_angle_a1: bool,
    pub(super) layout_degeneracy: bool,
    pub(super) ideal_edge_lengths: bool,
    pub(super) prism_distortion: bool,
    pub(super) adjusted_patch_nig: bool,
    pub(super) cluster_area_faithfulness: bool,
    pub(super) landmark_stratified_rta: bool,
    #[cfg(feature = "eval-baselines")]
    pub(super) distance_consistency: bool,
    #[cfg(feature = "eval-baselines")]
    pub(super) distribution_consistency: bool,
    #[cfg(feature = "eval-baselines")]
    pub(super) class_density_measure: bool,
    #[cfg(feature = "eval-baselines")]
    pub(super) histogram_density_measure: bool,
    #[cfg(feature = "eval-baselines")]
    pub(super) sepme_knng: bool,
    #[cfg(feature = "eval-baselines")]
    pub(super) sepme_rng: bool,
    #[cfg(feature = "eval-baselines")]
    pub(super) sepme_gab: bool,
    #[cfg(feature = "eval-baselines")]
    pub(super) sepme_gong: bool,
    #[cfg(feature = "eval-baselines")]
    pub(super) neighborhood_hit: bool,
    #[cfg(feature = "eval-baselines")]
    pub(super) silhouette_score: bool,
    #[cfg(feature = "eval-baselines")]
    pub(super) calinski_harabasz_score: bool,
    #[cfg(feature = "eval-baselines")]
    pub(super) davies_bouldin_score: bool,
    #[cfg(feature = "eval-baselines")]
    pub(super) cq_kmeans_ari: bool,
    #[cfg(feature = "eval-baselines")]
    pub(super) cq_kmeans_ami: bool,
    #[cfg(feature = "eval-baselines")]
    pub(super) cq_hac_hom: bool,
    #[cfg(feature = "eval-baselines")]
    pub(super) cq_hac_ami: bool,
    #[cfg(feature = "eval-baselines")]
    pub(super) pairwise_distance_overlap_error: bool,
    #[cfg(feature = "eval-baselines")]
    pub(super) sprawlter_nn: bool,
    #[cfg(feature = "eval-baselines")]
    pub(super) nor_metrics: bool,
}

impl RequestedFlags {
    pub(super) fn from_targets(targets: &[MetricTarget]) -> Self {
        let mut flags = Self::default();
        for &target in targets {
            match target {
                MetricTarget::ScaleNormalizedStress => flags.sns = true,
                MetricTarget::SampledScaleNormalizedStress => flags.sampled_sns = true,
                MetricTarget::GeodesicDistortion => flags.geodesic_distortion = true,
                MetricTarget::CrossingNumber => flags.crossing_number = true,
                MetricTarget::CrossingEdges => flags.crossing_edges = true,
                MetricTarget::CrossingAngle => flags.crossing_angle = true,
                MetricTarget::SampledCrossingNumber => flags.sampled_crossing_number = true,
                MetricTarget::Crosslessness => flags.crosslessness = true,
                MetricTarget::SampledCrosslessness => flags.sampled_crosslessness = true,
                MetricTarget::TorusCrossingNumber => flags.torus_crossing_number = true,
                MetricTarget::CrossingEdgesTorus => flags.crossing_edges_torus = true,
                MetricTarget::NeighborhoodPreservation1Hop => flags.np1 = true,
                MetricTarget::NeighborhoodPreservation1HopMacro => flags.np1_macro = true,
                MetricTarget::NeighborhoodPreservation2Hop => flags.np2 = true,
                MetricTarget::SampledNp1 => flags.sampled_np1 = true,
                MetricTarget::SampledNp1Macro => flags.sampled_np1_macro = true,
                MetricTarget::SampledNp2 => flags.sampled_np2 = true,
                MetricTarget::GabrielGraphProperty => flags.gabriel_property = true,
                MetricTarget::NodeResolution => flags.node_resolution = true,
                MetricTarget::RelativeNeighborhoodPreservation => flags.s_rng = true,
                MetricTarget::GabrielGraphPreservation => flags.s_gg = true,
                MetricTarget::DegreeRelativeNeighborhoodPreservation => flags.d_rng = true,
                MetricTarget::SampledDegreeRelativeNeighborhoodPreservation => {
                    flags.sampled_d_rng = true;
                }
                MetricTarget::DegreeGabrielGraphPreservation => flags.d_gg = true,
                MetricTarget::DegreeConstrainedRelativeNeighborhoodPreservation => {
                    flags.dc_rng = true;
                }
                MetricTarget::DegreeConstrainedGabrielGraphPreservation => flags.dc_gg = true,
                MetricTarget::AspectRatio => flags.aspect_ratio = true,
                MetricTarget::AngularResolution => flags.angular_resolution = true,
                MetricTarget::MinimumAngle => flags.minimum_angle = true,
                MetricTarget::MinimumAngleA1 => flags.minimum_angle_a1 = true,
                MetricTarget::LayoutDegeneracy => flags.layout_degeneracy = true,
                MetricTarget::IdealEdgeLengths => flags.ideal_edge_lengths = true,
                MetricTarget::PrismDistortion => flags.prism_distortion = true,
                MetricTarget::AdjustedPatchNig => flags.adjusted_patch_nig = true,
                MetricTarget::ClusterAreaFaithfulness => flags.cluster_area_faithfulness = true,
                MetricTarget::LandmarkStratifiedRta => flags.landmark_stratified_rta = true,
                #[cfg(feature = "eval-baselines")]
                MetricTarget::DistanceConsistency => flags.distance_consistency = true,
                #[cfg(feature = "eval-baselines")]
                MetricTarget::DistributionConsistency => flags.distribution_consistency = true,
                #[cfg(feature = "eval-baselines")]
                MetricTarget::ClassDensityMeasure => flags.class_density_measure = true,
                #[cfg(feature = "eval-baselines")]
                MetricTarget::HistogramDensityMeasure => flags.histogram_density_measure = true,
                #[cfg(feature = "eval-baselines")]
                MetricTarget::SepmeKnng => flags.sepme_knng = true,
                #[cfg(feature = "eval-baselines")]
                MetricTarget::SepmeRng => flags.sepme_rng = true,
                #[cfg(feature = "eval-baselines")]
                MetricTarget::SepmeGab => flags.sepme_gab = true,
                #[cfg(feature = "eval-baselines")]
                MetricTarget::SepmeGong => flags.sepme_gong = true,
                #[cfg(feature = "eval-baselines")]
                MetricTarget::NeighborhoodHit => flags.neighborhood_hit = true,
                #[cfg(feature = "eval-baselines")]
                MetricTarget::SilhouetteScore => flags.silhouette_score = true,
                #[cfg(feature = "eval-baselines")]
                MetricTarget::CalinskiHarabaszScore => flags.calinski_harabasz_score = true,
                #[cfg(feature = "eval-baselines")]
                MetricTarget::DaviesBouldinScore => flags.davies_bouldin_score = true,
                #[cfg(feature = "eval-baselines")]
                MetricTarget::CqKmeansAri => flags.cq_kmeans_ari = true,
                #[cfg(feature = "eval-baselines")]
                MetricTarget::CqKmeansAmi => flags.cq_kmeans_ami = true,
                #[cfg(feature = "eval-baselines")]
                MetricTarget::CqHacHom => flags.cq_hac_hom = true,
                #[cfg(feature = "eval-baselines")]
                MetricTarget::CqHacAmi => flags.cq_hac_ami = true,
                #[cfg(feature = "eval-baselines")]
                MetricTarget::PairwiseDistanceOverlapError => {
                    flags.pairwise_distance_overlap_error = true;
                }
                #[cfg(feature = "eval-baselines")]
                MetricTarget::SprawlterNn => flags.sprawlter_nn = true,
                #[cfg(feature = "eval-baselines")]
                MetricTarget::NorMetrics => flags.nor_metrics = true,
            }
        }
        flags
    }

    #[cfg(feature = "eval-baselines")]
    #[inline]
    pub(super) fn has_any_baseline(&self) -> bool {
        self.distance_consistency
            || self.distribution_consistency
            || self.class_density_measure
            || self.histogram_density_measure
            || self.sepme_knng
            || self.sepme_rng
            || self.sepme_gab
            || self.sepme_gong
            || self.neighborhood_hit
            || self.silhouette_score
            || self.calinski_harabasz_score
            || self.davies_bouldin_score
            || self.cq_kmeans_ari
            || self.cq_kmeans_ami
            || self.cq_hac_hom
            || self.cq_hac_ami
            || self.pairwise_distance_overlap_error
            || self.sprawlter_nn
            || self.nor_metrics
    }

    #[inline]
    pub(super) fn needs_spatial_index(&self) -> bool {
        let base = self.np1
            || self.np1_macro
            || self.np2
            || self.sampled_np1
            || self.sampled_np1_macro
            || self.sampled_np2
            || self.gabriel_property
            || self.node_resolution
            || self.s_rng
            || self.s_gg
            || self.d_rng
            || self.sampled_d_rng
            || self.d_gg
            || self.dc_rng
            || self.dc_gg
            || self.layout_degeneracy;
        #[cfg(feature = "eval-baselines")]
        {
            base || self.sepme_knng
                || self.sepme_rng
                || self.sepme_gab
                || self.sepme_gong
                || self.neighborhood_hit
        }
        #[cfg(not(feature = "eval-baselines"))]
        {
            base
        }
    }
}

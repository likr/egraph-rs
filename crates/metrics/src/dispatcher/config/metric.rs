use egraph_metrics_cluster::ClusterAreaConfig;
use egraph_metrics_geometry::RtaWeighting;

use super::baseline::ClusterBaselineConfig;

/// Configuration parameters for parameterized targets in [`crate::evaluate_metrics`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct MetricConfig {
    /// Number of deterministic degree-stratified BFS pivot sources for `SampledScaleNormalizedStress`.
    pub sns_num_pivots: usize,
    /// Explicit RNG seed for `SampledScaleNormalizedStress`.
    pub sns_seed: u64,
    /// Number of deterministic samples for `SampledCrossingNumber` and `SampledCrosslessness`.
    pub crossing_num_samples: usize,
    /// Explicit RNG seed for `SampledCrossingNumber` and `SampledCrosslessness`.
    pub crossing_seed: u64,
    /// Number of deterministic vertex samples for `SampledNp1` and `SampledNp2`.
    pub np_num_samples: usize,
    /// Explicit RNG seed for `SampledNp1` and `SampledNp2`.
    pub np_seed: u64,
    /// Unit target edge-length scale factor in `IdealEdgeLengths` (uniform length on unweighted graphs, weight multiplier on weighted graphs).
    pub ideal_edge_length: f64,
    /// Number of Core-First MaxMin shortest-path landmarks for `LandmarkStratifiedRta`.
    pub rta_num_landmarks: usize,
    /// Total triplet sample budget across octave strata for `LandmarkStratifiedRta`.
    pub rta_num_triplets: usize,
    /// Minimum vertex degree preference for MaxMin landmark selection in `LandmarkStratifiedRta`.
    pub rta_min_degree: usize,
    /// Explicit RNG seed for `LandmarkStratifiedRta`.
    pub rta_seed: u64,
    /// Octave-stratum aggregation weighting for `LandmarkStratifiedRta`.
    pub rta_weighting: RtaWeighting,
    /// Half-width patch radius (side `2 * r`) for `AdjustedPatchNig`.
    pub patch_nig_radius: usize,
    /// Equal-aspect canvas size in pixels for `AdjustedPatchNig`.
    pub patch_nig_canvas_size: usize,
    /// Equal-aspect viewport padding fraction in `[0.0, 0.5)` for `AdjustedPatchNig`.
    pub patch_nig_pad_frac: f64,
    /// Explicit RNG seed for the permutation null in `AdjustedPatchNig`.
    pub patch_nig_seed: u64,
    /// Number of angular sectors for 2D proximity pruning in `S_RNG`, `S_GG`, `dRNG`, `dGG`,
    /// `dcRNG`, and `dcGG` (`>= 1`, default `16`).
    pub proximity_num_sectors: usize,
    /// Relative tolerance for distance-matrix symmetry checks (`>= 0.0`, default `1e-9`).
    pub distance_symmetry_tol: f64,
    /// Configuration parameters for `ClusterAreaFaithfulness` (`G-CAF`).
    pub cluster_area: ClusterAreaConfig,
    /// Configuration parameters for `eval-baselines` cluster/separation/Sprawlter targets.
    pub cluster_baselines: ClusterBaselineConfig,
}

impl Default for MetricConfig {
    fn default() -> Self {
        Self {
            sns_num_pivots: 64,
            sns_seed: 42,
            crossing_num_samples: 4096,
            crossing_seed: 42,
            np_num_samples: 4096,
            np_seed: 42,
            ideal_edge_length: 1.0,
            rta_num_landmarks: 64,
            rta_num_triplets: 1_000_000,
            rta_min_degree: 2,
            rta_seed: 42,
            rta_weighting: RtaWeighting::MicroPopulation,
            patch_nig_radius: 8,
            patch_nig_canvas_size: 2048,
            patch_nig_pad_frac: 0.04,
            patch_nig_seed: 42,
            proximity_num_sectors: 16,
            distance_symmetry_tol: 1e-9,
            cluster_area: ClusterAreaConfig::default(),
            cluster_baselines: ClusterBaselineConfig::default(),
        }
    }
}

impl MetricConfig {
    /// Creates a new [`MetricConfig`] initialized to [`Self::default`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the number of deterministic pivots for `SampledScaleNormalizedStress`.
    #[inline]
    pub fn with_sns_num_pivots(mut self, sns_num_pivots: usize) -> Self {
        self.sns_num_pivots = sns_num_pivots;
        self
    }

    /// Sets the explicit RNG seed for `SampledScaleNormalizedStress`.
    #[inline]
    pub fn with_sns_seed(mut self, sns_seed: u64) -> Self {
        self.sns_seed = sns_seed;
        self
    }

    /// Sets the number of deterministic edge-pair samples for `SampledCrossingNumber` and `SampledCrosslessness`.
    #[inline]
    pub fn with_crossing_num_samples(mut self, crossing_num_samples: usize) -> Self {
        self.crossing_num_samples = crossing_num_samples;
        self
    }

    /// Sets the explicit RNG seed for `SampledCrossingNumber` and `SampledCrosslessness`.
    #[inline]
    pub fn with_crossing_seed(mut self, crossing_seed: u64) -> Self {
        self.crossing_seed = crossing_seed;
        self
    }

    /// Sets the number of deterministic vertex samples for `SampledNp1` and `SampledNp2`.
    #[inline]
    pub fn with_np_num_samples(mut self, np_num_samples: usize) -> Self {
        self.np_num_samples = np_num_samples;
        self
    }

    /// Sets the explicit RNG seed for `SampledNp1` and `SampledNp2`.
    #[inline]
    pub fn with_np_seed(mut self, np_seed: u64) -> Self {
        self.np_seed = np_seed;
        self
    }

    /// Sets the unit target edge-length scale factor for `IdealEdgeLengths`.
    #[inline]
    pub fn with_ideal_edge_length(mut self, ideal_edge_length: f64) -> Self {
        self.ideal_edge_length = ideal_edge_length;
        self
    }

    /// Sets the number of MaxMin shortest-path landmarks for `LandmarkStratifiedRta`.
    #[inline]
    pub fn with_rta_num_landmarks(mut self, rta_num_landmarks: usize) -> Self {
        self.rta_num_landmarks = rta_num_landmarks;
        self
    }

    /// Sets the triplet sample budget for `LandmarkStratifiedRta`.
    #[inline]
    pub fn with_rta_num_triplets(mut self, rta_num_triplets: usize) -> Self {
        self.rta_num_triplets = rta_num_triplets;
        self
    }

    /// Sets the minimum vertex degree preference for `LandmarkStratifiedRta`.
    #[inline]
    pub fn with_rta_min_degree(mut self, rta_min_degree: usize) -> Self {
        self.rta_min_degree = rta_min_degree;
        self
    }

    /// Sets the explicit RNG seed for `LandmarkStratifiedRta`.
    #[inline]
    pub fn with_rta_seed(mut self, rta_seed: u64) -> Self {
        self.rta_seed = rta_seed;
        self
    }

    /// Sets the octave-stratum aggregation weighting for `LandmarkStratifiedRta`.
    #[inline]
    pub fn with_rta_weighting(mut self, rta_weighting: RtaWeighting) -> Self {
        self.rta_weighting = rta_weighting;
        self
    }

    /// Sets the half-width patch radius for `AdjustedPatchNig`.
    #[inline]
    pub fn with_patch_nig_radius(mut self, patch_nig_radius: usize) -> Self {
        self.patch_nig_radius = patch_nig_radius;
        self
    }

    /// Sets the equal-aspect canvas size in pixels for `AdjustedPatchNig`.
    #[inline]
    pub fn with_patch_nig_canvas_size(mut self, patch_nig_canvas_size: usize) -> Self {
        self.patch_nig_canvas_size = patch_nig_canvas_size;
        self
    }

    /// Sets the viewport padding fraction for `AdjustedPatchNig`.
    #[inline]
    pub fn with_patch_nig_pad_frac(mut self, patch_nig_pad_frac: f64) -> Self {
        self.patch_nig_pad_frac = patch_nig_pad_frac;
        self
    }

    /// Sets the explicit RNG seed for `AdjustedPatchNig`.
    #[inline]
    pub fn with_patch_nig_seed(mut self, patch_nig_seed: u64) -> Self {
        self.patch_nig_seed = patch_nig_seed;
        self
    }

    /// Sets the angular sector count `proximity_num_sectors` for 2D proximity pruning.
    #[inline]
    pub fn with_proximity_num_sectors(mut self, proximity_num_sectors: usize) -> Self {
        self.proximity_num_sectors = proximity_num_sectors;
        self
    }

    /// Sets the relative tolerance `distance_symmetry_tol` for distance-matrix symmetry validation.
    #[inline]
    pub fn with_distance_symmetry_tol(mut self, distance_symmetry_tol: f64) -> Self {
        self.distance_symmetry_tol = distance_symmetry_tol;
        self
    }

    /// Sets the configuration parameters for `ClusterAreaFaithfulness` (`G-CAF`).
    #[inline]
    pub fn with_cluster_area(mut self, cluster_area: ClusterAreaConfig) -> Self {
        self.cluster_area = cluster_area;
        self
    }

    /// Sets the configuration parameters for `eval-baselines` cluster/separation/Sprawlter targets.
    #[inline]
    pub fn with_cluster_baselines(mut self, cluster_baselines: ClusterBaselineConfig) -> Self {
        self.cluster_baselines = cluster_baselines;
        self
    }
}

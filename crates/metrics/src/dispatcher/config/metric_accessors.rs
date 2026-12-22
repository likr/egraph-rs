use egraph_core::{CoreError, CoreResult};
use egraph_metrics_cluster::ClusterAreaConfig;
use egraph_metrics_geometry::RtaWeighting;

use super::baseline::ClusterBaselineConfig;
use super::metric::MetricConfig;

impl MetricConfig {
    /// Returns the number of deterministic pivots for `SampledScaleNormalizedStress`.
    #[inline]
    pub fn sns_num_pivots(&self) -> usize {
        self.sns_num_pivots
    }

    /// Returns the explicit RNG seed for `SampledScaleNormalizedStress`.
    #[inline]
    pub fn sns_seed(&self) -> u64 {
        self.sns_seed
    }

    /// Returns the number of edge-pair samples for `SampledCrossingNumber` and `SampledCrosslessness`.
    #[inline]
    pub fn crossing_num_samples(&self) -> usize {
        self.crossing_num_samples
    }

    /// Returns the explicit RNG seed for `SampledCrossingNumber` and `SampledCrosslessness`.
    #[inline]
    pub fn crossing_seed(&self) -> u64 {
        self.crossing_seed
    }

    /// Returns the number of vertex samples for `SampledNp1` and `SampledNp2`.
    #[inline]
    pub fn np_num_samples(&self) -> usize {
        self.np_num_samples
    }

    /// Returns the explicit RNG seed for `SampledNp1` and `SampledNp2`.
    #[inline]
    pub fn np_seed(&self) -> u64 {
        self.np_seed
    }

    /// Returns the unit target edge-length scale factor for `IdealEdgeLengths`.
    #[inline]
    pub fn ideal_edge_length(&self) -> f64 {
        self.ideal_edge_length
    }

    /// Returns the number of MaxMin shortest-path landmarks for `LandmarkStratifiedRta`.
    #[inline]
    pub fn rta_num_landmarks(&self) -> usize {
        self.rta_num_landmarks
    }

    /// Returns the triplet sample budget for `LandmarkStratifiedRta`.
    #[inline]
    pub fn rta_num_triplets(&self) -> usize {
        self.rta_num_triplets
    }

    /// Returns the minimum vertex degree preference for `LandmarkStratifiedRta`.
    #[inline]
    pub fn rta_min_degree(&self) -> usize {
        self.rta_min_degree
    }

    /// Returns the explicit RNG seed for `LandmarkStratifiedRta`.
    #[inline]
    pub fn rta_seed(&self) -> u64 {
        self.rta_seed
    }

    /// Returns the octave-stratum aggregation weighting for `LandmarkStratifiedRta`.
    #[inline]
    pub fn rta_weighting(&self) -> RtaWeighting {
        self.rta_weighting
    }

    /// Returns the half-width patch radius for `AdjustedPatchNig`.
    #[inline]
    pub fn patch_nig_radius(&self) -> usize {
        self.patch_nig_radius
    }

    /// Returns the equal-aspect canvas size in pixels for `AdjustedPatchNig`.
    #[inline]
    pub fn patch_nig_canvas_size(&self) -> usize {
        self.patch_nig_canvas_size
    }

    /// Returns the viewport padding fraction for `AdjustedPatchNig`.
    #[inline]
    pub fn patch_nig_pad_frac(&self) -> f64 {
        self.patch_nig_pad_frac
    }

    /// Returns the explicit RNG seed for `AdjustedPatchNig`.
    #[inline]
    pub fn patch_nig_seed(&self) -> u64 {
        self.patch_nig_seed
    }

    /// Returns the angular sector count `proximity_num_sectors` for 2D proximity pruning.
    #[inline]
    pub fn proximity_num_sectors(&self) -> usize {
        self.proximity_num_sectors
    }

    /// Returns the relative tolerance `distance_symmetry_tol` for distance-matrix symmetry validation.
    #[inline]
    pub fn distance_symmetry_tol(&self) -> f64 {
        self.distance_symmetry_tol
    }

    /// Returns the configuration parameters for `ClusterAreaFaithfulness` (`G-CAF`).
    #[inline]
    pub fn cluster_area(&self) -> &ClusterAreaConfig {
        &self.cluster_area
    }

    /// Returns the configuration parameters for `eval-baselines` cluster/separation/Sprawlter targets.
    #[inline]
    pub fn cluster_baselines(&self) -> &ClusterBaselineConfig {
        &self.cluster_baselines
    }

    /// Returns the configuration parameters for `eval-baselines` cluster/separation/Sprawlter targets.
    #[inline]
    pub fn baseline_config(&self) -> &ClusterBaselineConfig {
        &self.cluster_baselines
    }

    /// Validates and sets `sns_num_pivots`, rolling back on error.
    pub fn set_sns_num_pivots(&mut self, sns_num_pivots: usize) -> CoreResult<&mut Self> {
        let prev = self.sns_num_pivots;
        self.sns_num_pivots = sns_num_pivots;
        if let Err(err) = self.validate() {
            self.sns_num_pivots = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates configuration and sets `sns_seed`, rolling back on error.
    pub fn set_sns_seed(&mut self, sns_seed: u64) -> CoreResult<&mut Self> {
        let prev = self.sns_seed;
        self.sns_seed = sns_seed;
        if let Err(err) = self.validate() {
            self.sns_seed = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `crossing_num_samples`, rolling back on error.
    pub fn set_crossing_num_samples(
        &mut self,
        crossing_num_samples: usize,
    ) -> CoreResult<&mut Self> {
        let prev = self.crossing_num_samples;
        self.crossing_num_samples = crossing_num_samples;
        if let Err(err) = self.validate() {
            self.crossing_num_samples = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates configuration and sets `crossing_seed`, rolling back on error.
    pub fn set_crossing_seed(&mut self, crossing_seed: u64) -> CoreResult<&mut Self> {
        let prev = self.crossing_seed;
        self.crossing_seed = crossing_seed;
        if let Err(err) = self.validate() {
            self.crossing_seed = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `np_num_samples`, rolling back on error.
    pub fn set_np_num_samples(&mut self, np_num_samples: usize) -> CoreResult<&mut Self> {
        let prev = self.np_num_samples;
        self.np_num_samples = np_num_samples;
        if let Err(err) = self.validate() {
            self.np_num_samples = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates configuration and sets `np_seed`, rolling back on error.
    pub fn set_np_seed(&mut self, np_seed: u64) -> CoreResult<&mut Self> {
        let prev = self.np_seed;
        self.np_seed = np_seed;
        if let Err(err) = self.validate() {
            self.np_seed = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `ideal_edge_length`, rolling back on error.
    pub fn set_ideal_edge_length(&mut self, ideal_edge_length: f64) -> CoreResult<&mut Self> {
        let prev = self.ideal_edge_length;
        self.ideal_edge_length = ideal_edge_length;
        if let Err(err) = self.validate() {
            self.ideal_edge_length = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `rta_num_landmarks`, rolling back on error.
    pub fn set_rta_num_landmarks(&mut self, rta_num_landmarks: usize) -> CoreResult<&mut Self> {
        let prev = self.rta_num_landmarks;
        self.rta_num_landmarks = rta_num_landmarks;
        if let Err(err) = self.validate() {
            self.rta_num_landmarks = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `rta_num_triplets`, rolling back on error.
    pub fn set_rta_num_triplets(&mut self, rta_num_triplets: usize) -> CoreResult<&mut Self> {
        let prev = self.rta_num_triplets;
        self.rta_num_triplets = rta_num_triplets;
        if let Err(err) = self.validate() {
            self.rta_num_triplets = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates configuration and sets `rta_min_degree`, rolling back on error.
    pub fn set_rta_min_degree(&mut self, rta_min_degree: usize) -> CoreResult<&mut Self> {
        let prev = self.rta_min_degree;
        self.rta_min_degree = rta_min_degree;
        if let Err(err) = self.validate() {
            self.rta_min_degree = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates configuration and sets `rta_seed`, rolling back on error.
    pub fn set_rta_seed(&mut self, rta_seed: u64) -> CoreResult<&mut Self> {
        let prev = self.rta_seed;
        self.rta_seed = rta_seed;
        if let Err(err) = self.validate() {
            self.rta_seed = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates configuration and sets `rta_weighting`, rolling back on error.
    pub fn set_rta_weighting(&mut self, rta_weighting: RtaWeighting) -> CoreResult<&mut Self> {
        let prev = self.rta_weighting;
        self.rta_weighting = rta_weighting;
        if let Err(err) = self.validate() {
            self.rta_weighting = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `patch_nig_radius`, rolling back on error.
    pub fn set_patch_nig_radius(&mut self, patch_nig_radius: usize) -> CoreResult<&mut Self> {
        let prev = self.patch_nig_radius;
        self.patch_nig_radius = patch_nig_radius;
        if let Err(err) = self.validate() {
            self.patch_nig_radius = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `patch_nig_canvas_size`, rolling back on error.
    pub fn set_patch_nig_canvas_size(
        &mut self,
        patch_nig_canvas_size: usize,
    ) -> CoreResult<&mut Self> {
        let prev = self.patch_nig_canvas_size;
        self.patch_nig_canvas_size = patch_nig_canvas_size;
        if let Err(err) = self.validate() {
            self.patch_nig_canvas_size = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `patch_nig_pad_frac`, rolling back on error.
    pub fn set_patch_nig_pad_frac(&mut self, patch_nig_pad_frac: f64) -> CoreResult<&mut Self> {
        let prev = self.patch_nig_pad_frac;
        self.patch_nig_pad_frac = patch_nig_pad_frac;
        if let Err(err) = self.validate() {
            self.patch_nig_pad_frac = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates configuration and sets `patch_nig_seed`, rolling back on error.
    pub fn set_patch_nig_seed(&mut self, patch_nig_seed: u64) -> CoreResult<&mut Self> {
        let prev = self.patch_nig_seed;
        self.patch_nig_seed = patch_nig_seed;
        if let Err(err) = self.validate() {
            self.patch_nig_seed = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `proximity_num_sectors`, rolling back on error.
    pub fn set_proximity_num_sectors(
        &mut self,
        proximity_num_sectors: usize,
    ) -> CoreResult<&mut Self> {
        let prev = self.proximity_num_sectors;
        self.proximity_num_sectors = proximity_num_sectors;
        if let Err(err) = self.validate() {
            self.proximity_num_sectors = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `distance_symmetry_tol`, rolling back on error.
    pub fn set_distance_symmetry_tol(
        &mut self,
        distance_symmetry_tol: f64,
    ) -> CoreResult<&mut Self> {
        let prev = self.distance_symmetry_tol;
        self.distance_symmetry_tol = distance_symmetry_tol;
        if let Err(err) = self.validate() {
            self.distance_symmetry_tol = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `cluster_area`, rolling back on error.
    pub fn set_cluster_area(&mut self, cluster_area: ClusterAreaConfig) -> CoreResult<&mut Self> {
        let prev = self.cluster_area.clone();
        self.cluster_area = cluster_area;
        if let Err(err) = self.validate() {
            self.cluster_area = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `cluster_baselines`, rolling back on error.
    pub fn set_cluster_baselines(
        &mut self,
        cluster_baselines: ClusterBaselineConfig,
    ) -> CoreResult<&mut Self> {
        let prev = self.cluster_baselines.clone();
        self.cluster_baselines = cluster_baselines;
        if let Err(err) = self.validate() {
            self.cluster_baselines = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `cluster_baselines`, rolling back on error.
    #[inline]
    pub fn set_baseline_config(&mut self, cfg: ClusterBaselineConfig) -> CoreResult<&mut Self> {
        self.set_cluster_baselines(cfg)
    }

    /// Validates all configuration parameters.
    pub fn validate(&self) -> CoreResult<()> {
        if self.sns_num_pivots == 0 {
            return Err(CoreError::invalid_input("sns_num_pivots must be >= 1"));
        }
        if self.crossing_num_samples == 0 {
            return Err(CoreError::invalid_input(
                "crossing_num_samples must be >= 1",
            ));
        }
        if self.np_num_samples == 0 {
            return Err(CoreError::invalid_input("np_num_samples must be >= 1"));
        }
        if !self.ideal_edge_length.is_finite() {
            return Err(CoreError::non_finite("MetricConfig::ideal_edge_length"));
        }
        if self.ideal_edge_length <= 0.0 {
            return Err(CoreError::invalid_input(
                "ideal_edge_length must be strictly positive",
            ));
        }
        if self.rta_num_landmarks == 0 {
            return Err(CoreError::invalid_input("rta_num_landmarks must be >= 1"));
        }
        if self.rta_num_triplets == 0 {
            return Err(CoreError::invalid_input("rta_num_triplets must be >= 1"));
        }
        if self.patch_nig_radius == 0 {
            return Err(CoreError::invalid_input("patch_nig_radius must be >= 1"));
        }
        if self.patch_nig_canvas_size == 0 {
            return Err(CoreError::invalid_input(
                "patch_nig_canvas_size must be >= 1",
            ));
        }
        if !self.patch_nig_pad_frac.is_finite() {
            return Err(CoreError::non_finite("MetricConfig::patch_nig_pad_frac"));
        }
        if !(0.0..0.5).contains(&self.patch_nig_pad_frac) {
            return Err(CoreError::invalid_input(
                "patch_nig_pad_frac must be in [0.0, 0.5)",
            ));
        }
        if self.proximity_num_sectors == 0 {
            return Err(CoreError::invalid_input(
                "proximity_num_sectors must be >= 1",
            ));
        }
        if !self.distance_symmetry_tol.is_finite() {
            return Err(CoreError::non_finite("MetricConfig::distance_symmetry_tol"));
        }
        if self.distance_symmetry_tol < 0.0 {
            return Err(CoreError::invalid_input(
                "distance_symmetry_tol must be >= 0.0",
            ));
        }
        self.cluster_area.validate()?;
        self.cluster_baselines.validate()?;
        Ok(())
    }
}

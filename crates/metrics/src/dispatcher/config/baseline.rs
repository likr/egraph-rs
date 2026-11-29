use egraph_core::{CoreError, CoreResult};

/// Configuration parameters for `eval-baselines` cluster separation, CVI, and Sprawlter targets.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct ClusterBaselineConfig {
    /// Neighborhood size `k` for `SepmeKnng` (must be `>= 1`; default `2`).
    pub sepme_knng_k: usize,
    /// Neighborhood size `k` for `NeighborhoodHit` (must be `>= 1`; default `7`).
    pub neighborhood_hit_k: usize,
    /// Grid resolution for `DistributionConsistency` (must be `>= 1`; default `20`).
    pub dc_grid_size: usize,
    /// Grid resolution for `ClassDensityMeasure` and `HistogramDensityMeasure` (must be `>= 1`; default `64`).
    pub cdm_grid_size: usize,
    /// Optional Gaussian KDE bandwidth for `ClassDensityMeasure` (`None` uses `1.5 / cdm_grid_size as f64`).
    pub cdm_bandwidth: Option<f64>,
    /// Histogram bin count for `PairwiseDistanceOverlapError` (must be `>= 1`; default `100`).
    pub num_bins: usize,
    /// Observable angle parameter `gamma` in `[0.0, 1.0]` for `SepmeGong` (default `0.35`).
    pub gong_gamma: f64,
    /// Number of $k$-means++ initializations for `CqKmeans*` (must be `>= 1`; default `5`).
    pub kmeans_n_init: usize,
    /// Maximum Lloyd iterations for `CqKmeans*` (must be `>= 1`; default `100`).
    pub kmeans_max_iters: usize,
    /// Deterministic RNG seed for `CqKmeans*` (default `42`).
    pub seed: u64,
    /// Uniform square half-extent radius for `SprawlterNn` via the dispatcher (default `1.0`).
    pub sprawlter_node_radius: f64,
}

impl Default for ClusterBaselineConfig {
    fn default() -> Self {
        Self {
            sepme_knng_k: 2,
            neighborhood_hit_k: 7,
            dc_grid_size: 20,
            cdm_grid_size: 64,
            cdm_bandwidth: None,
            num_bins: 100,
            gong_gamma: 0.35,
            kmeans_n_init: 5,
            kmeans_max_iters: 100,
            seed: 42,
            sprawlter_node_radius: 1.0,
        }
    }
}

impl ClusterBaselineConfig {
    /// Creates a new [`ClusterBaselineConfig`] initialized to [`Self::default`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the neighborhood size `k` for `SepmeKnng`.
    #[inline]
    pub fn sepme_knng_k(&self) -> usize {
        self.sepme_knng_k
    }

    /// Returns the neighborhood size `k` for `NeighborhoodHit`.
    #[inline]
    pub fn neighborhood_hit_k(&self) -> usize {
        self.neighborhood_hit_k
    }

    /// Returns the grid resolution for `DistributionConsistency`.
    #[inline]
    pub fn dc_grid_size(&self) -> usize {
        self.dc_grid_size
    }

    /// Returns the grid resolution for `ClassDensityMeasure` and `HistogramDensityMeasure`.
    #[inline]
    pub fn cdm_grid_size(&self) -> usize {
        self.cdm_grid_size
    }

    /// Returns the optional Gaussian KDE bandwidth for `ClassDensityMeasure`.
    #[inline]
    pub fn cdm_bandwidth(&self) -> Option<f64> {
        self.cdm_bandwidth
    }

    /// Returns the histogram bin count for `PairwiseDistanceOverlapError`.
    #[inline]
    pub fn num_bins(&self) -> usize {
        self.num_bins
    }

    /// Returns the observable angle parameter `gong_gamma`.
    #[inline]
    pub fn gong_gamma(&self) -> f64 {
        self.gong_gamma
    }

    /// Returns the number of $k$-means++ initializations `kmeans_n_init`.
    #[inline]
    pub fn kmeans_n_init(&self) -> usize {
        self.kmeans_n_init
    }

    /// Returns the maximum Lloyd iterations `kmeans_max_iters`.
    #[inline]
    pub fn kmeans_max_iters(&self) -> usize {
        self.kmeans_max_iters
    }

    /// Returns the deterministic RNG `seed`.
    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Returns the uniform square half-extent radius `sprawlter_node_radius`.
    #[inline]
    pub fn sprawlter_node_radius(&self) -> f64 {
        self.sprawlter_node_radius
    }

    /// Sets the neighborhood size `k` for `SepmeKnng`.
    #[inline]
    pub fn with_sepme_knng_k(mut self, sepme_knng_k: usize) -> Self {
        self.sepme_knng_k = sepme_knng_k;
        self
    }

    /// Sets the neighborhood size `k` for `NeighborhoodHit`.
    #[inline]
    pub fn with_neighborhood_hit_k(mut self, neighborhood_hit_k: usize) -> Self {
        self.neighborhood_hit_k = neighborhood_hit_k;
        self
    }

    /// Sets the grid resolution for `DistributionConsistency`.
    #[inline]
    pub fn with_dc_grid_size(mut self, dc_grid_size: usize) -> Self {
        self.dc_grid_size = dc_grid_size;
        self
    }

    /// Sets the grid resolution for `ClassDensityMeasure` and `HistogramDensityMeasure`.
    #[inline]
    pub fn with_cdm_grid_size(mut self, cdm_grid_size: usize) -> Self {
        self.cdm_grid_size = cdm_grid_size;
        self
    }

    /// Sets the optional Gaussian KDE bandwidth for `ClassDensityMeasure`.
    #[inline]
    pub fn with_cdm_bandwidth(mut self, cdm_bandwidth: Option<f64>) -> Self {
        self.cdm_bandwidth = cdm_bandwidth;
        self
    }

    /// Sets the histogram bin count for `PairwiseDistanceOverlapError`.
    #[inline]
    pub fn with_num_bins(mut self, num_bins: usize) -> Self {
        self.num_bins = num_bins;
        self
    }

    /// Sets the observable angle parameter `gamma` in `[0.0, 1.0]` for `SepmeGong`.
    #[inline]
    pub fn with_gong_gamma(mut self, gong_gamma: f64) -> Self {
        self.gong_gamma = gong_gamma;
        self
    }

    /// Sets the number of $k$-means++ initializations for `CqKmeans*`.
    #[inline]
    pub fn with_kmeans_n_init(mut self, kmeans_n_init: usize) -> Self {
        self.kmeans_n_init = kmeans_n_init;
        self
    }

    /// Sets the maximum Lloyd iterations for `CqKmeans*`.
    #[inline]
    pub fn with_kmeans_max_iters(mut self, kmeans_max_iters: usize) -> Self {
        self.kmeans_max_iters = kmeans_max_iters;
        self
    }

    /// Sets the deterministic RNG seed for `CqKmeans*`.
    #[inline]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Sets the uniform square half-extent radius for `SprawlterNn` and `NorMetrics`.
    #[inline]
    pub fn with_sprawlter_node_radius(mut self, sprawlter_node_radius: f64) -> Self {
        self.sprawlter_node_radius = sprawlter_node_radius;
        self
    }

    /// Validates and sets `sepme_knng_k`, rolling back on error.
    pub fn set_sepme_knng_k(&mut self, sepme_knng_k: usize) -> CoreResult<&mut Self> {
        let prev = self.sepme_knng_k;
        self.sepme_knng_k = sepme_knng_k;
        if let Err(err) = self.validate() {
            self.sepme_knng_k = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `neighborhood_hit_k`, rolling back on error.
    pub fn set_neighborhood_hit_k(&mut self, neighborhood_hit_k: usize) -> CoreResult<&mut Self> {
        let prev = self.neighborhood_hit_k;
        self.neighborhood_hit_k = neighborhood_hit_k;
        if let Err(err) = self.validate() {
            self.neighborhood_hit_k = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `dc_grid_size`, rolling back on error.
    pub fn set_dc_grid_size(&mut self, dc_grid_size: usize) -> CoreResult<&mut Self> {
        let prev = self.dc_grid_size;
        self.dc_grid_size = dc_grid_size;
        if let Err(err) = self.validate() {
            self.dc_grid_size = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `cdm_grid_size`, rolling back on error.
    pub fn set_cdm_grid_size(&mut self, cdm_grid_size: usize) -> CoreResult<&mut Self> {
        let prev = self.cdm_grid_size;
        self.cdm_grid_size = cdm_grid_size;
        if let Err(err) = self.validate() {
            self.cdm_grid_size = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `cdm_bandwidth`, rolling back on error.
    pub fn set_cdm_bandwidth(&mut self, cdm_bandwidth: Option<f64>) -> CoreResult<&mut Self> {
        let prev = self.cdm_bandwidth;
        self.cdm_bandwidth = cdm_bandwidth;
        if let Err(err) = self.validate() {
            self.cdm_bandwidth = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `num_bins`, rolling back on error.
    pub fn set_num_bins(&mut self, num_bins: usize) -> CoreResult<&mut Self> {
        let prev = self.num_bins;
        self.num_bins = num_bins;
        if let Err(err) = self.validate() {
            self.num_bins = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `gong_gamma`, rolling back on error.
    pub fn set_gong_gamma(&mut self, gong_gamma: f64) -> CoreResult<&mut Self> {
        let prev = self.gong_gamma;
        self.gong_gamma = gong_gamma;
        if let Err(err) = self.validate() {
            self.gong_gamma = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `kmeans_n_init`, rolling back on error.
    pub fn set_kmeans_n_init(&mut self, kmeans_n_init: usize) -> CoreResult<&mut Self> {
        let prev = self.kmeans_n_init;
        self.kmeans_n_init = kmeans_n_init;
        if let Err(err) = self.validate() {
            self.kmeans_n_init = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `kmeans_max_iters`, rolling back on error.
    pub fn set_kmeans_max_iters(&mut self, kmeans_max_iters: usize) -> CoreResult<&mut Self> {
        let prev = self.kmeans_max_iters;
        self.kmeans_max_iters = kmeans_max_iters;
        if let Err(err) = self.validate() {
            self.kmeans_max_iters = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates configuration and sets `seed`, rolling back on error.
    pub fn set_seed(&mut self, seed: u64) -> CoreResult<&mut Self> {
        let prev = self.seed;
        self.seed = seed;
        if let Err(err) = self.validate() {
            self.seed = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `sprawlter_node_radius`, rolling back on error.
    pub fn set_sprawlter_node_radius(
        &mut self,
        sprawlter_node_radius: f64,
    ) -> CoreResult<&mut Self> {
        let prev = self.sprawlter_node_radius;
        self.sprawlter_node_radius = sprawlter_node_radius;
        if let Err(err) = self.validate() {
            self.sprawlter_node_radius = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates all cluster-baseline configuration parameters.
    pub fn validate(&self) -> CoreResult<()> {
        if self.sepme_knng_k == 0 {
            return Err(CoreError::invalid_input(
                "ClusterBaselineConfig::sepme_knng_k must be >= 1",
            ));
        }
        if self.neighborhood_hit_k == 0 {
            return Err(CoreError::invalid_input(
                "ClusterBaselineConfig::neighborhood_hit_k must be >= 1",
            ));
        }
        if self.dc_grid_size == 0 {
            return Err(CoreError::invalid_input(
                "ClusterBaselineConfig::dc_grid_size must be >= 1",
            ));
        }
        if self.cdm_grid_size == 0 {
            return Err(CoreError::invalid_input(
                "ClusterBaselineConfig::cdm_grid_size must be >= 1",
            ));
        }
        if let Some(bw) = self.cdm_bandwidth {
            if !bw.is_finite() {
                return Err(CoreError::non_finite(
                    "ClusterBaselineConfig::cdm_bandwidth",
                ));
            }
            if bw <= 0.0 {
                return Err(CoreError::invalid_input(
                    "ClusterBaselineConfig::cdm_bandwidth must be strictly positive",
                ));
            }
        }
        if self.num_bins == 0 {
            return Err(CoreError::invalid_input(
                "ClusterBaselineConfig::num_bins must be >= 1",
            ));
        }
        if !self.gong_gamma.is_finite() {
            return Err(CoreError::non_finite("ClusterBaselineConfig::gong_gamma"));
        }
        if !(0.0..=1.0).contains(&self.gong_gamma) {
            return Err(CoreError::invalid_input(
                "ClusterBaselineConfig::gong_gamma must be in [0.0, 1.0]",
            ));
        }
        if self.kmeans_n_init == 0 {
            return Err(CoreError::invalid_input(
                "ClusterBaselineConfig::kmeans_n_init must be >= 1",
            ));
        }
        if self.kmeans_max_iters == 0 {
            return Err(CoreError::invalid_input(
                "ClusterBaselineConfig::kmeans_max_iters must be >= 1",
            ));
        }
        if !self.sprawlter_node_radius.is_finite() {
            return Err(CoreError::non_finite(
                "ClusterBaselineConfig::sprawlter_node_radius",
            ));
        }
        if self.sprawlter_node_radius <= 0.0 {
            return Err(CoreError::invalid_input(
                "ClusterBaselineConfig::sprawlter_node_radius must be strictly positive",
            ));
        }
        Ok(())
    }
}

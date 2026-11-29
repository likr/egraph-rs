use egraph_core::{CoreError, CoreResult};

/// Geometric clustering backend used by [`ClusterRefineSolver`](super::ClusterRefineSolver).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ClusterRefineMethod {
    /// Cai et al. (2024) Algorithm 1: $k$-means++ geometric partitioning + Voronoi exit shift.
    #[default]
    Kmeans,
    /// Cai et al. (2024) Algorithm 2: average-linkage (UPGMA) HAC + nearest-target-vertex shift.
    Hac,
}

/// Configuration for [`ClusterRefineSolver`](super::ClusterRefineSolver) and
/// [`refine_cluster_layout`](super::refine_cluster_layout).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct ClusterRefineConfig {
    /// Geometric clustering and vertex shift strategy (`default: ClusterRefineMethod::Kmeans`).
    pub method: ClusterRefineMethod,
    /// Maximum outer refinement iterations (`default: 10`).
    pub max_iterations: usize,
    /// Number of K-Means++ initializations per round (`default: 5`).
    pub kmeans_n_init: usize,
    /// Maximum Lloyd iterations per K-Means++ initialization (`default: 100`).
    pub kmeans_max_iters: usize,
    /// Interpolation factor toward the computed target coordinate (`default: 1.0`).
    pub shift_step: f64,
    /// Fractional clearance past the Voronoi boundary toward the target centroid (`default: 0.1`).
    pub margin: f64,
    /// Deterministic explicit RNG seed (`default: 42`).
    pub seed: u64,
    /// Geometric degeneracy epsilon for Voronoi exit and HAC step direction checks (`>= 0.0`, `default: 1e-12`).
    pub geom_eps: f64,
}

impl Default for ClusterRefineConfig {
    fn default() -> Self {
        Self {
            method: ClusterRefineMethod::Kmeans,
            max_iterations: 10,
            kmeans_n_init: 5,
            kmeans_max_iters: 100,
            shift_step: 1.0,
            margin: 0.1,
            seed: 42,
            geom_eps: 1e-12,
        }
    }
}

impl ClusterRefineConfig {
    /// Creates a new [`ClusterRefineConfig`] initialized to [`Self::default`].
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the geometric clustering backend `method`.
    #[inline]
    pub fn method(&self) -> ClusterRefineMethod {
        self.method
    }

    /// Returns the maximum outer refinement `max_iterations`.
    #[inline]
    pub fn max_iterations(&self) -> usize {
        self.max_iterations
    }

    /// Returns the number of K-Means++ initializations `kmeans_n_init` per round.
    #[inline]
    pub fn kmeans_n_init(&self) -> usize {
        self.kmeans_n_init
    }

    /// Returns the maximum Lloyd iterations `kmeans_max_iters` per initialization.
    #[inline]
    pub fn kmeans_max_iters(&self) -> usize {
        self.kmeans_max_iters
    }

    /// Returns the interpolation factor `shift_step`.
    #[inline]
    pub fn shift_step(&self) -> f64 {
        self.shift_step
    }

    /// Returns the fractional Voronoi boundary clearance `margin`.
    #[inline]
    pub fn margin(&self) -> f64 {
        self.margin
    }

    /// Returns the deterministic explicit PRNG `seed`.
    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Returns the geometric degeneracy epsilon `geom_eps`.
    #[inline]
    pub fn geom_eps(&self) -> f64 {
        self.geom_eps
    }

    /// Sets the geometric clustering backend `method`.
    #[inline]
    pub fn with_method(mut self, method: ClusterRefineMethod) -> Self {
        self.method = method;
        self
    }

    /// Sets the maximum outer refinement `max_iterations`.
    #[inline]
    pub fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Sets the number of K-Means++ initializations `kmeans_n_init` per round.
    #[inline]
    pub fn with_kmeans_n_init(mut self, kmeans_n_init: usize) -> Self {
        self.kmeans_n_init = kmeans_n_init;
        self
    }

    /// Sets the maximum Lloyd iterations `kmeans_max_iters` per initialization.
    #[inline]
    pub fn with_kmeans_max_iters(mut self, kmeans_max_iters: usize) -> Self {
        self.kmeans_max_iters = kmeans_max_iters;
        self
    }

    /// Sets the interpolation factor `shift_step` toward the computed target coordinate.
    #[inline]
    pub fn with_shift_step(mut self, shift_step: f64) -> Self {
        self.shift_step = shift_step;
        self
    }

    /// Sets the fractional Voronoi boundary clearance `margin`.
    #[inline]
    pub fn with_margin(mut self, margin: f64) -> Self {
        self.margin = margin;
        self
    }

    /// Sets the deterministic explicit PRNG `seed`.
    #[inline]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Sets the geometric degeneracy epsilon `geom_eps >= 0.0`.
    #[inline]
    pub fn with_geom_eps(mut self, geom_eps: f64) -> Self {
        self.geom_eps = geom_eps;
        self
    }

    /// Validates and sets `method`, rolling back on error.
    pub fn set_method(&mut self, method: ClusterRefineMethod) -> CoreResult<&mut Self> {
        let prev = self.method;
        self.method = method;
        if let Err(err) = self.validate() {
            self.method = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `max_iterations`, rolling back on error.
    pub fn set_max_iterations(&mut self, max_iterations: usize) -> CoreResult<&mut Self> {
        let prev = self.max_iterations;
        self.max_iterations = max_iterations;
        if let Err(err) = self.validate() {
            self.max_iterations = prev;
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

    /// Validates and sets `shift_step`, rolling back on error.
    pub fn set_shift_step(&mut self, shift_step: f64) -> CoreResult<&mut Self> {
        let prev = self.shift_step;
        self.shift_step = shift_step;
        if let Err(err) = self.validate() {
            self.shift_step = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `margin`, rolling back on error.
    pub fn set_margin(&mut self, margin: f64) -> CoreResult<&mut Self> {
        let prev = self.margin;
        self.margin = margin;
        if let Err(err) = self.validate() {
            self.margin = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `seed`, rolling back on error.
    pub fn set_seed(&mut self, seed: u64) -> CoreResult<&mut Self> {
        let prev = self.seed;
        self.seed = seed;
        if let Err(err) = self.validate() {
            self.seed = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `geom_eps`, rolling back on error.
    pub fn set_geom_eps(&mut self, geom_eps: f64) -> CoreResult<&mut Self> {
        let prev = self.geom_eps;
        self.geom_eps = geom_eps;
        if let Err(err) = self.validate() {
            self.geom_eps = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates all cluster refinement hyperparameters.
    pub fn validate(&self) -> CoreResult<()> {
        if self.kmeans_n_init == 0 {
            return Err(CoreError::invalid_input("kmeans_n_init must be >= 1"));
        }
        if self.kmeans_max_iters == 0 {
            return Err(CoreError::invalid_input("kmeans_max_iters must be >= 1"));
        }
        if !self.shift_step.is_finite() {
            return Err(CoreError::non_finite("ClusterRefineConfig::shift_step"));
        }
        if self.shift_step < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "shift_step must be >= 0.0, got {}",
                self.shift_step
            )));
        }
        if !self.margin.is_finite() {
            return Err(CoreError::non_finite("ClusterRefineConfig::margin"));
        }
        if self.margin < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "margin must be >= 0.0, got {}",
                self.margin
            )));
        }
        if !self.geom_eps.is_finite() {
            return Err(CoreError::non_finite("ClusterRefineConfig::geom_eps"));
        }
        if self.geom_eps < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "geom_eps must be >= 0.0, got {}",
                self.geom_eps
            )));
        }
        Ok(())
    }
}

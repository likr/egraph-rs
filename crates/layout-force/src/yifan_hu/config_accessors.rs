//! Getters, builders, and checked setters for [`YifanHuConfig`].

use egraph_core::CoreResult;

use super::config::YifanHuConfig;

impl YifanHuConfig {
    /// Returns the maximum iterations per multilevel scale.
    #[inline]
    pub fn max_iterations_per_level(&self) -> usize {
        self.max_iterations_per_level
    }

    /// Returns the initial step size multiplier relative to level optimal distance.
    #[inline]
    pub fn step_size(&self) -> f64 {
        self.step_size
    }

    /// Returns the adaptive step cooling/expansion ratio in `(0.0, 1.0)`.
    #[inline]
    pub fn step_ratio(&self) -> f64 {
        self.step_ratio
    }

    /// Returns the repulsion strength coefficient `relative_strength`.
    #[inline]
    pub fn relative_strength(&self) -> f64 {
        self.relative_strength
    }

    /// Returns the optional explicit finest-level optimal distance $K_0$.
    #[inline]
    pub fn optimal_distance(&self) -> Option<f64> {
        self.optimal_distance
    }

    /// Returns the minimum graph size threshold at which coarsening stops.
    #[inline]
    pub fn min_coarsen_size(&self) -> usize {
        self.min_coarsen_size
    }

    /// Returns the coarsening reduction ratio threshold in `(0.0, 1.0]`.
    #[inline]
    pub fn min_coarsen_ratio(&self) -> f64 {
        self.min_coarsen_ratio
    }

    /// Returns the convergence displacement tolerance relative to $K_{\text{level}}$.
    #[inline]
    pub fn convergence_tolerance(&self) -> f64 {
        self.convergence_tolerance
    }

    /// Returns the maximum number of multilevel coarsening hierarchy levels.
    #[inline]
    pub fn max_coarsen_levels(&self) -> usize {
        self.max_coarsen_levels
    }

    /// Returns the prolongation radial jitter factor.
    #[inline]
    pub fn prolongation_jitter_factor(&self) -> f64 {
        self.prolongation_jitter_factor
    }

    /// Returns the deterministic explicit RNG seed for prolongation jitter.
    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Sets the maximum iterations per multilevel scale.
    pub fn with_max_iterations_per_level(mut self, max_iterations_per_level: usize) -> Self {
        self.max_iterations_per_level = max_iterations_per_level;
        self
    }

    /// Sets the initial step size multiplier relative to level optimal distance.
    pub fn with_step_size(mut self, step_size: f64) -> Self {
        self.step_size = step_size;
        self
    }

    /// Sets the adaptive step cooling/expansion ratio in `(0.0, 1.0)`.
    pub fn with_step_ratio(mut self, step_ratio: f64) -> Self {
        self.step_ratio = step_ratio;
        self
    }

    /// Sets the repulsion strength coefficient `relative_strength`.
    pub fn with_relative_strength(mut self, relative_strength: f64) -> Self {
        self.relative_strength = relative_strength;
        self
    }

    /// Sets the optional explicit finest-level optimal distance $K_0$.
    pub fn with_optimal_distance(mut self, optimal_distance: Option<f64>) -> Self {
        self.optimal_distance = optimal_distance;
        self
    }

    /// Sets the minimum graph size threshold at which coarsening stops.
    pub fn with_min_coarsen_size(mut self, min_coarsen_size: usize) -> Self {
        self.min_coarsen_size = min_coarsen_size;
        self
    }

    /// Sets the coarsening reduction ratio threshold in `(0.0, 1.0]`.
    pub fn with_min_coarsen_ratio(mut self, min_coarsen_ratio: f64) -> Self {
        self.min_coarsen_ratio = min_coarsen_ratio;
        self
    }

    /// Sets the convergence displacement tolerance relative to $K_{\text{level}}$.
    pub fn with_convergence_tolerance(mut self, convergence_tolerance: f64) -> Self {
        self.convergence_tolerance = convergence_tolerance;
        self
    }

    /// Sets the maximum number of multilevel coarsening hierarchy levels.
    pub fn with_max_coarsen_levels(mut self, max_coarsen_levels: usize) -> Self {
        self.max_coarsen_levels = max_coarsen_levels;
        self
    }

    /// Sets the prolongation radial jitter factor.
    pub fn with_prolongation_jitter_factor(mut self, prolongation_jitter_factor: f64) -> Self {
        self.prolongation_jitter_factor = prolongation_jitter_factor;
        self
    }

    /// Sets the deterministic explicit RNG seed for prolongation jitter.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Validates and sets `max_iterations_per_level`, rolling back on error.
    pub fn set_max_iterations_per_level(
        &mut self,
        max_iterations_per_level: usize,
    ) -> CoreResult<&mut Self> {
        let prev = self.max_iterations_per_level;
        self.max_iterations_per_level = max_iterations_per_level;
        if let Err(err) = self.validate() {
            self.max_iterations_per_level = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `step_size`, rolling back on error.
    pub fn set_step_size(&mut self, step_size: f64) -> CoreResult<&mut Self> {
        let prev = self.step_size;
        self.step_size = step_size;
        if let Err(err) = self.validate() {
            self.step_size = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `step_ratio`, rolling back on error.
    pub fn set_step_ratio(&mut self, step_ratio: f64) -> CoreResult<&mut Self> {
        let prev = self.step_ratio;
        self.step_ratio = step_ratio;
        if let Err(err) = self.validate() {
            self.step_ratio = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `relative_strength`, rolling back on error.
    pub fn set_relative_strength(&mut self, relative_strength: f64) -> CoreResult<&mut Self> {
        let prev = self.relative_strength;
        self.relative_strength = relative_strength;
        if let Err(err) = self.validate() {
            self.relative_strength = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `optimal_distance`, rolling back on error.
    pub fn set_optimal_distance(&mut self, optimal_distance: Option<f64>) -> CoreResult<&mut Self> {
        let prev = self.optimal_distance;
        self.optimal_distance = optimal_distance;
        if let Err(err) = self.validate() {
            self.optimal_distance = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `min_coarsen_size`, rolling back on error.
    pub fn set_min_coarsen_size(&mut self, min_coarsen_size: usize) -> CoreResult<&mut Self> {
        let prev = self.min_coarsen_size;
        self.min_coarsen_size = min_coarsen_size;
        if let Err(err) = self.validate() {
            self.min_coarsen_size = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `min_coarsen_ratio`, rolling back on error.
    pub fn set_min_coarsen_ratio(&mut self, min_coarsen_ratio: f64) -> CoreResult<&mut Self> {
        let prev = self.min_coarsen_ratio;
        self.min_coarsen_ratio = min_coarsen_ratio;
        if let Err(err) = self.validate() {
            self.min_coarsen_ratio = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `convergence_tolerance`, rolling back on error.
    pub fn set_convergence_tolerance(
        &mut self,
        convergence_tolerance: f64,
    ) -> CoreResult<&mut Self> {
        let prev = self.convergence_tolerance;
        self.convergence_tolerance = convergence_tolerance;
        if let Err(err) = self.validate() {
            self.convergence_tolerance = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `max_coarsen_levels`, rolling back on error.
    pub fn set_max_coarsen_levels(&mut self, max_coarsen_levels: usize) -> CoreResult<&mut Self> {
        let prev = self.max_coarsen_levels;
        self.max_coarsen_levels = max_coarsen_levels;
        if let Err(err) = self.validate() {
            self.max_coarsen_levels = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `prolongation_jitter_factor`, rolling back on error.
    pub fn set_prolongation_jitter_factor(
        &mut self,
        prolongation_jitter_factor: f64,
    ) -> CoreResult<&mut Self> {
        let prev = self.prolongation_jitter_factor;
        self.prolongation_jitter_factor = prolongation_jitter_factor;
        if let Err(err) = self.validate() {
            self.prolongation_jitter_factor = prev;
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
}

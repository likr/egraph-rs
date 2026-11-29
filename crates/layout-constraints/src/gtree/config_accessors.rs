//! Getters and checked setters for [`GTreeConfig`].

use egraph_core::CoreResult;

use super::config::GTreeConfig;

impl GTreeConfig {
    /// Returns the maximum number of outer GTree iterations.
    #[inline]
    pub fn max_iterations(&self) -> usize {
        self.max_iterations
    }

    /// Returns the extra minimum clearance added between rectangle borders.
    #[inline]
    pub fn padding(&self) -> f64 {
        self.padding
    }

    /// Returns the optional compact per-step expansion cap $t_{\max} > 1.0$.
    #[inline]
    pub fn compact_t_max(&self) -> Option<f64> {
        self.compact_t_max
    }

    /// Returns the explicit deterministic seed used for coincident-point jitter.
    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Returns the minimum pairwise distance threshold for coincident-point jitter.
    #[inline]
    pub fn min_edge_dist(&self) -> f64 {
        self.min_edge_dist
    }

    /// Returns the maximum Stage-2 sweep-MST cleanup rounds after `max_iterations`.
    #[inline]
    pub fn max_stage2_final_iters(&self) -> usize {
        self.max_stage2_final_iters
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

    /// Validates and sets `padding`, rolling back on error.
    pub fn set_padding(&mut self, padding: f64) -> CoreResult<&mut Self> {
        let prev = self.padding;
        self.padding = padding;
        if let Err(err) = self.validate() {
            self.padding = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `compact_t_max`, rolling back on error.
    pub fn set_compact_t_max(&mut self, compact_t_max: Option<f64>) -> CoreResult<&mut Self> {
        let prev = self.compact_t_max;
        self.compact_t_max = compact_t_max;
        if let Err(err) = self.validate() {
            self.compact_t_max = prev;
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

    /// Validates and sets `min_edge_dist`, rolling back on error.
    pub fn set_min_edge_dist(&mut self, min_edge_dist: f64) -> CoreResult<&mut Self> {
        let prev = self.min_edge_dist;
        self.min_edge_dist = min_edge_dist;
        if let Err(err) = self.validate() {
            self.min_edge_dist = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `max_stage2_final_iters`, rolling back on error.
    pub fn set_max_stage2_final_iters(
        &mut self,
        max_stage2_final_iters: usize,
    ) -> CoreResult<&mut Self> {
        let prev = self.max_stage2_final_iters;
        self.max_stage2_final_iters = max_stage2_final_iters;
        if let Err(err) = self.validate() {
            self.max_stage2_final_iters = prev;
            return Err(err);
        }
        Ok(self)
    }
}

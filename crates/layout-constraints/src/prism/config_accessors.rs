//! Getters and checked setters for [`PrismConfig`].

use egraph_core::CoreResult;

use super::config::PrismConfig;

impl PrismConfig {
    /// Returns the maximum number of PRISM proximity-stress rounds.
    #[inline]
    pub fn max_iterations(&self) -> usize {
        self.max_iterations
    }

    /// Returns the maximum per-round edge expansion factor $s_{\max} > 1.0$.
    #[inline]
    pub fn max_scale_factor(&self) -> f64 {
        self.max_scale_factor
    }

    /// Returns the maximum inner PCG iterations per linear solve.
    #[inline]
    pub fn cg_max_iters(&self) -> usize {
        self.cg_max_iters
    }

    /// Returns the relative residual tolerance for inner PCG.
    #[inline]
    pub fn cg_tolerance(&self) -> f64 {
        self.cg_tolerance
    }

    /// Returns the extra minimum clearance added between rectangle borders.
    #[inline]
    pub fn padding(&self) -> f64 {
        self.padding
    }

    /// Returns the explicit deterministic seed used for coincident-point jitter.
    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Returns the minimum pairwise edge distance threshold.
    #[inline]
    pub fn min_edge_dist(&self) -> f64 {
        self.min_edge_dist
    }

    /// Returns the minimum spring-weight distance floor.
    #[inline]
    pub fn min_weight_dist(&self) -> f64 {
        self.min_weight_dist
    }

    /// Returns the number of inner majorization iterations per round.
    #[inline]
    pub fn inner_majorization_iters(&self) -> usize {
        self.inner_majorization_iters
    }

    /// Returns the multiplicative weight boost for overlapping pairs.
    #[inline]
    pub fn overlap_weight_boost(&self) -> f64 {
        self.overlap_weight_boost
    }

    /// Returns the Symmetric SSOR relaxation parameter `ssor_omega`.
    #[inline]
    pub fn ssor_omega(&self) -> f64 {
        self.ssor_omega
    }

    /// Returns the minimum target distance ratio for overlapping pairs.
    #[inline]
    pub fn overlap_micro_dist_ratio(&self) -> f64 {
        self.overlap_micro_dist_ratio
    }

    /// Returns the stall streak threshold before deterministic QPSC fallback.
    #[inline]
    pub fn stall_no_improve_streak(&self) -> usize {
        self.stall_no_improve_streak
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

    /// Validates and sets `max_scale_factor`, rolling back on error.
    pub fn set_max_scale_factor(&mut self, max_scale_factor: f64) -> CoreResult<&mut Self> {
        let prev = self.max_scale_factor;
        self.max_scale_factor = max_scale_factor;
        if let Err(err) = self.validate() {
            self.max_scale_factor = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `cg_max_iters`, rolling back on error.
    pub fn set_cg_max_iters(&mut self, cg_max_iters: usize) -> CoreResult<&mut Self> {
        let prev = self.cg_max_iters;
        self.cg_max_iters = cg_max_iters;
        if let Err(err) = self.validate() {
            self.cg_max_iters = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `cg_tolerance`, rolling back on error.
    pub fn set_cg_tolerance(&mut self, cg_tolerance: f64) -> CoreResult<&mut Self> {
        let prev = self.cg_tolerance;
        self.cg_tolerance = cg_tolerance;
        if let Err(err) = self.validate() {
            self.cg_tolerance = prev;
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

    /// Validates and sets `min_weight_dist`, rolling back on error.
    pub fn set_min_weight_dist(&mut self, min_weight_dist: f64) -> CoreResult<&mut Self> {
        let prev = self.min_weight_dist;
        self.min_weight_dist = min_weight_dist;
        if let Err(err) = self.validate() {
            self.min_weight_dist = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `inner_majorization_iters`, rolling back on error.
    pub fn set_inner_majorization_iters(
        &mut self,
        inner_majorization_iters: usize,
    ) -> CoreResult<&mut Self> {
        let prev = self.inner_majorization_iters;
        self.inner_majorization_iters = inner_majorization_iters;
        if let Err(err) = self.validate() {
            self.inner_majorization_iters = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `overlap_weight_boost`, rolling back on error.
    pub fn set_overlap_weight_boost(&mut self, overlap_weight_boost: f64) -> CoreResult<&mut Self> {
        let prev = self.overlap_weight_boost;
        self.overlap_weight_boost = overlap_weight_boost;
        if let Err(err) = self.validate() {
            self.overlap_weight_boost = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `ssor_omega`, rolling back on error.
    pub fn set_ssor_omega(&mut self, ssor_omega: f64) -> CoreResult<&mut Self> {
        let prev = self.ssor_omega;
        self.ssor_omega = ssor_omega;
        if let Err(err) = self.validate() {
            self.ssor_omega = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `overlap_micro_dist_ratio`, rolling back on error.
    pub fn set_overlap_micro_dist_ratio(
        &mut self,
        overlap_micro_dist_ratio: f64,
    ) -> CoreResult<&mut Self> {
        let prev = self.overlap_micro_dist_ratio;
        self.overlap_micro_dist_ratio = overlap_micro_dist_ratio;
        if let Err(err) = self.validate() {
            self.overlap_micro_dist_ratio = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `stall_no_improve_streak`, rolling back on error.
    pub fn set_stall_no_improve_streak(
        &mut self,
        stall_no_improve_streak: usize,
    ) -> CoreResult<&mut Self> {
        let prev = self.stall_no_improve_streak;
        self.stall_no_improve_streak = stall_no_improve_streak;
        if let Err(err) = self.validate() {
            self.stall_no_improve_streak = prev;
            return Err(err);
        }
        Ok(self)
    }
}

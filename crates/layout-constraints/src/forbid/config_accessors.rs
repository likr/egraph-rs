//! Getters and checked setters for [`ForbidConfig`].

use egraph_core::CoreResult;

use super::config::{ForbidConfig, ForbidVariant};

impl ForbidConfig {
    /// Returns the FORBID variant.
    #[inline]
    pub fn variant(&self) -> ForbidVariant {
        self.variant
    }

    /// Returns the maximum number of binary-search scaling iterations.
    #[inline]
    pub fn max_scale_iters(&self) -> usize {
        self.max_scale_iters
    }

    /// Returns the maximum SGD2 iterations per scaling pass.
    #[inline]
    pub fn sgd_iterations(&self) -> usize {
        self.sgd_iterations
    }

    /// Returns the number of nearest neighbors per node in `SparseForbid`.
    #[inline]
    pub fn sparse_k(&self) -> usize {
        self.sparse_k
    }

    /// Returns the exponent multiplier $k$ in overlap pair weights.
    #[inline]
    pub fn overlap_weight_k(&self) -> f64 {
        self.overlap_weight_k
    }

    /// Returns the binary-search stopping width `scale_step`.
    #[inline]
    pub fn scale_step(&self) -> f64 {
        self.scale_step
    }

    /// Returns the extra minimum clearance added between rectangle borders.
    #[inline]
    pub fn padding(&self) -> f64 {
        self.padding
    }

    /// Returns the explicit deterministic seed.
    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Returns the minimum edge distance floor for original-layout spring weights.
    #[inline]
    pub fn min_edge_dist(&self) -> f64 {
        self.min_edge_dist
    }

    /// Returns the minimum target distance floor for overlapping pairs.
    #[inline]
    pub fn min_target_dist(&self) -> f64 {
        self.min_target_dist
    }

    /// Returns the minimum step-size factor `sgd2_eps` in the SGD2 schedule.
    #[inline]
    pub fn sgd2_eps(&self) -> f64 {
        self.sgd2_eps
    }

    /// Validates and sets `variant`, rolling back on error.
    pub fn set_variant(&mut self, variant: ForbidVariant) -> CoreResult<&mut Self> {
        let prev = self.variant;
        self.variant = variant;
        if let Err(err) = self.validate() {
            self.variant = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `max_scale_iters`, rolling back on error.
    pub fn set_max_scale_iters(&mut self, max_scale_iters: usize) -> CoreResult<&mut Self> {
        let prev = self.max_scale_iters;
        self.max_scale_iters = max_scale_iters;
        if let Err(err) = self.validate() {
            self.max_scale_iters = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `sgd_iterations`, rolling back on error.
    pub fn set_sgd_iterations(&mut self, sgd_iterations: usize) -> CoreResult<&mut Self> {
        let prev = self.sgd_iterations;
        self.sgd_iterations = sgd_iterations;
        if let Err(err) = self.validate() {
            self.sgd_iterations = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `sparse_k`, rolling back on error.
    pub fn set_sparse_k(&mut self, sparse_k: usize) -> CoreResult<&mut Self> {
        let prev = self.sparse_k;
        self.sparse_k = sparse_k;
        if let Err(err) = self.validate() {
            self.sparse_k = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `overlap_weight_k`, rolling back on error.
    pub fn set_overlap_weight_k(&mut self, overlap_weight_k: f64) -> CoreResult<&mut Self> {
        let prev = self.overlap_weight_k;
        self.overlap_weight_k = overlap_weight_k;
        if let Err(err) = self.validate() {
            self.overlap_weight_k = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `scale_step`, rolling back on error.
    pub fn set_scale_step(&mut self, scale_step: f64) -> CoreResult<&mut Self> {
        let prev = self.scale_step;
        self.scale_step = scale_step;
        if let Err(err) = self.validate() {
            self.scale_step = prev;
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

    /// Validates and sets `min_target_dist`, rolling back on error.
    pub fn set_min_target_dist(&mut self, min_target_dist: f64) -> CoreResult<&mut Self> {
        let prev = self.min_target_dist;
        self.min_target_dist = min_target_dist;
        if let Err(err) = self.validate() {
            self.min_target_dist = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `sgd2_eps`, rolling back on error.
    pub fn set_sgd2_eps(&mut self, sgd2_eps: f64) -> CoreResult<&mut Self> {
        let prev = self.sgd2_eps;
        self.sgd2_eps = sgd2_eps;
        if let Err(err) = self.validate() {
            self.sgd2_eps = prev;
            return Err(err);
        }
        Ok(self)
    }
}

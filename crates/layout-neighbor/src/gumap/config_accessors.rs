use egraph_core::CoreResult;

use super::config::GuMapConfig;

impl GuMapConfig {
    /// Returns the total number of optimization iterations.
    #[inline]
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// Returns the number of negative samples drawn per attractive edge.
    #[inline]
    pub fn negative_sample_rate(&self) -> usize {
        self.negative_sample_rate
    }

    /// Returns the initial SGD learning rate.
    #[inline]
    pub fn learning_rate(&self) -> f64 {
        self.learning_rate
    }

    /// Returns the target minimum separation `min_dist`.
    #[inline]
    pub fn min_dist(&self) -> f64 {
        self.min_dist
    }

    /// Returns the effective scale/spread parameter `spread`.
    #[inline]
    pub fn spread(&self) -> f64 {
        self.spread
    }

    /// Returns optional explicit UMAP curve parameter `a`.
    #[inline]
    pub fn a(&self) -> Option<f64> {
        self.a
    }

    /// Returns optional explicit UMAP curve parameter `b`.
    #[inline]
    pub fn b(&self) -> Option<f64> {
        self.b
    }

    /// Returns the maximum binary-search iterations `sigma_iters`.
    #[inline]
    pub fn sigma_iters(&self) -> usize {
        self.sigma_iters
    }

    /// Returns the convergence tolerance `sigma_tolerance`.
    #[inline]
    pub fn sigma_tolerance(&self) -> f64 {
        self.sigma_tolerance
    }

    /// Returns whether negative-sample repulsion symmetrically updates both endpoints.
    #[inline]
    pub fn symmetric_negative(&self) -> bool {
        self.symmetric_negative
    }

    /// Returns the priority margin multiplier separating 1-hop and 2-hop tiers.
    #[inline]
    pub fn tier2_margin(&self) -> f64 {
        self.tier2_margin
    }

    /// Returns the minimum squared-distance clamp floor inside UMAP force kernels.
    #[inline]
    pub fn min_dist_sq_clamp(&self) -> f64 {
        self.min_dist_sq_clamp
    }

    /// Returns the repulsive distance-squared softening epsilon.
    #[inline]
    pub fn repulsive_dist_sq_eps(&self) -> f64 {
        self.repulsive_dist_sq_eps
    }

    /// Returns the symmetric gradient clamping bound `grad_clamp`.
    #[inline]
    pub fn grad_clamp(&self) -> f64 {
        self.grad_clamp
    }

    /// Returns the minimum landmark ALT distance floor `eps_dist`.
    #[inline]
    pub fn eps_dist(&self) -> f64 {
        self.eps_dist
    }

    /// Returns the deterministic RNG seed.
    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Sets total optimization iterations.
    pub fn with_iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    /// Sets the number of negative samples drawn per attractive edge.
    pub fn with_negative_sample_rate(mut self, negative_sample_rate: usize) -> Self {
        self.negative_sample_rate = negative_sample_rate;
        self
    }

    /// Sets the initial SGD learning rate.
    pub fn with_learning_rate(mut self, learning_rate: f64) -> Self {
        self.learning_rate = learning_rate;
        self
    }

    /// Sets the target minimum separation `min_dist`.
    pub fn with_min_dist(mut self, min_dist: f64) -> Self {
        self.min_dist = min_dist;
        self
    }

    /// Sets the effective scale/spread parameter `spread`.
    pub fn with_spread(mut self, spread: f64) -> Self {
        self.spread = spread;
        self
    }

    /// Sets optional explicit UMAP curve parameter `a`.
    pub fn with_a(mut self, a: Option<f64>) -> Self {
        self.a = a;
        self
    }

    /// Sets optional explicit UMAP curve parameter `b`.
    pub fn with_b(mut self, b: Option<f64>) -> Self {
        self.b = b;
        self
    }

    /// Sets the maximum binary-search iterations `sigma_iters`.
    pub fn with_sigma_iters(mut self, sigma_iters: usize) -> Self {
        self.sigma_iters = sigma_iters;
        self
    }

    /// Sets the convergence tolerance `sigma_tolerance`.
    pub fn with_sigma_tolerance(mut self, sigma_tolerance: f64) -> Self {
        self.sigma_tolerance = sigma_tolerance;
        self
    }

    /// Enables or disables symmetric negative-sample updates.
    pub fn with_symmetric_negative(mut self, symmetric_negative: bool) -> Self {
        self.symmetric_negative = symmetric_negative;
        self
    }

    /// Sets the priority margin multiplier separating 1-hop and 2-hop tiers.
    pub fn with_tier2_margin(mut self, tier2_margin: f64) -> Self {
        self.tier2_margin = tier2_margin;
        self
    }

    /// Sets the minimum squared-distance clamp floor inside UMAP force kernels.
    pub fn with_min_dist_sq_clamp(mut self, min_dist_sq_clamp: f64) -> Self {
        self.min_dist_sq_clamp = min_dist_sq_clamp;
        self
    }

    /// Sets the repulsive distance-squared softening epsilon.
    pub fn with_repulsive_dist_sq_eps(mut self, repulsive_dist_sq_eps: f64) -> Self {
        self.repulsive_dist_sq_eps = repulsive_dist_sq_eps;
        self
    }

    /// Sets the symmetric gradient clamping bound `grad_clamp`.
    pub fn with_grad_clamp(mut self, grad_clamp: f64) -> Self {
        self.grad_clamp = grad_clamp;
        self
    }

    /// Sets the minimum landmark ALT distance floor `eps_dist`.
    pub fn with_eps_dist(mut self, eps_dist: f64) -> Self {
        self.eps_dist = eps_dist;
        self
    }

    /// Sets the deterministic RNG seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Validates and updates `iterations`, rolling back on error.
    pub fn set_iterations(&mut self, iterations: usize) -> CoreResult<&mut Self> {
        let prev = self.iterations;
        self.iterations = iterations;
        if let Err(err) = self.validate() {
            self.iterations = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `negative_sample_rate`, rolling back on error.
    pub fn set_negative_sample_rate(
        &mut self,
        negative_sample_rate: usize,
    ) -> CoreResult<&mut Self> {
        let prev = self.negative_sample_rate;
        self.negative_sample_rate = negative_sample_rate;
        if let Err(err) = self.validate() {
            self.negative_sample_rate = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `learning_rate`, rolling back on error.
    pub fn set_learning_rate(&mut self, learning_rate: f64) -> CoreResult<&mut Self> {
        let prev = self.learning_rate;
        self.learning_rate = learning_rate;
        if let Err(err) = self.validate() {
            self.learning_rate = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `min_dist`, rolling back on error.
    pub fn set_min_dist(&mut self, min_dist: f64) -> CoreResult<&mut Self> {
        let prev = self.min_dist;
        self.min_dist = min_dist;
        if let Err(err) = self.validate() {
            self.min_dist = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `spread`, rolling back on error.
    pub fn set_spread(&mut self, spread: f64) -> CoreResult<&mut Self> {
        let prev = self.spread;
        self.spread = spread;
        if let Err(err) = self.validate() {
            self.spread = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `a`, rolling back on error.
    pub fn set_a(&mut self, a: Option<f64>) -> CoreResult<&mut Self> {
        let prev = self.a;
        self.a = a;
        if let Err(err) = self.validate() {
            self.a = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `b`, rolling back on error.
    pub fn set_b(&mut self, b: Option<f64>) -> CoreResult<&mut Self> {
        let prev = self.b;
        self.b = b;
        if let Err(err) = self.validate() {
            self.b = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `sigma_iters`, rolling back on error.
    pub fn set_sigma_iters(&mut self, sigma_iters: usize) -> CoreResult<&mut Self> {
        let prev = self.sigma_iters;
        self.sigma_iters = sigma_iters;
        if let Err(err) = self.validate() {
            self.sigma_iters = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `sigma_tolerance`, rolling back on error.
    pub fn set_sigma_tolerance(&mut self, sigma_tolerance: f64) -> CoreResult<&mut Self> {
        let prev = self.sigma_tolerance;
        self.sigma_tolerance = sigma_tolerance;
        if let Err(err) = self.validate() {
            self.sigma_tolerance = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `symmetric_negative`, rolling back on error.
    pub fn set_symmetric_negative(&mut self, symmetric_negative: bool) -> CoreResult<&mut Self> {
        let prev = self.symmetric_negative;
        self.symmetric_negative = symmetric_negative;
        if let Err(err) = self.validate() {
            self.symmetric_negative = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `tier2_margin`, rolling back on error.
    pub fn set_tier2_margin(&mut self, tier2_margin: f64) -> CoreResult<&mut Self> {
        let prev = self.tier2_margin;
        self.tier2_margin = tier2_margin;
        if let Err(err) = self.validate() {
            self.tier2_margin = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `min_dist_sq_clamp`, rolling back on error.
    pub fn set_min_dist_sq_clamp(&mut self, min_dist_sq_clamp: f64) -> CoreResult<&mut Self> {
        let prev = self.min_dist_sq_clamp;
        self.min_dist_sq_clamp = min_dist_sq_clamp;
        if let Err(err) = self.validate() {
            self.min_dist_sq_clamp = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `repulsive_dist_sq_eps`, rolling back on error.
    pub fn set_repulsive_dist_sq_eps(
        &mut self,
        repulsive_dist_sq_eps: f64,
    ) -> CoreResult<&mut Self> {
        let prev = self.repulsive_dist_sq_eps;
        self.repulsive_dist_sq_eps = repulsive_dist_sq_eps;
        if let Err(err) = self.validate() {
            self.repulsive_dist_sq_eps = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `grad_clamp`, rolling back on error.
    pub fn set_grad_clamp(&mut self, grad_clamp: f64) -> CoreResult<&mut Self> {
        let prev = self.grad_clamp;
        self.grad_clamp = grad_clamp;
        if let Err(err) = self.validate() {
            self.grad_clamp = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `eps_dist`, rolling back on error.
    pub fn set_eps_dist(&mut self, eps_dist: f64) -> CoreResult<&mut Self> {
        let prev = self.eps_dist;
        self.eps_dist = eps_dist;
        if let Err(err) = self.validate() {
            self.eps_dist = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `seed`, rolling back on error.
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

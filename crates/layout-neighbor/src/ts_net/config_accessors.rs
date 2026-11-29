use egraph_core::CoreResult;
use egraph_neighborhood::SymmetrizationMode;
use egraph_spatial_fft::FieldRepulsionKernel;

use super::config::{TsNetConfig, TsNetStage};

impl TsNetConfig {
    /// Returns the node-wise 2-hop adaptive perplexity multiplier `perplexity_c`.
    #[inline]
    pub fn perplexity_c(&self) -> f64 {
        self.perplexity_c
    }

    /// Returns the minimum adaptive perplexity clamp `min_perplexity`.
    #[inline]
    pub fn min_perplexity(&self) -> f64 {
        self.min_perplexity
    }

    /// Returns the maximum adaptive perplexity clamp `max_perplexity`.
    #[inline]
    pub fn max_perplexity(&self) -> f64 {
        self.max_perplexity
    }

    /// Returns the normalized distance exponent `power`.
    #[inline]
    pub fn power(&self) -> f64 {
        self.power
    }

    /// Returns the maximum binary-search iterations `sigma_iters`.
    #[inline]
    pub fn sigma_iters(&self) -> usize {
        self.sigma_iters
    }

    /// Returns the perplexity binary-search tolerance `sigma_tolerance`.
    #[inline]
    pub fn sigma_tolerance(&self) -> f64 {
        self.sigma_tolerance
    }

    /// Returns the probability symmetrization strategy.
    #[inline]
    pub fn symmetrization(&self) -> SymmetrizationMode {
        self.symmetrization
    }

    /// Returns the optimization stages defined by this configuration.
    #[inline]
    pub fn stages(&self) -> &[TsNetStage] {
        &self.stages
    }

    /// Returns the explicit base learning rate override, if set.
    #[inline]
    pub fn learning_rate(&self) -> Option<f64> {
        self.learning_rate
    }

    /// Returns the automatic learning-rate divisor applied to `N`.
    #[inline]
    pub fn learning_rate_divisor(&self) -> f64 {
        self.learning_rate_divisor
    }

    /// Returns whether per-vertex Jacobi preconditioning is enabled.
    #[inline]
    pub fn jacobi_precondition(&self) -> bool {
        self.jacobi_precondition
    }

    /// Returns the velocity momentum factor.
    #[inline]
    pub fn momentum(&self) -> f64 {
        self.momentum
    }

    /// Returns the entropy softening constant `epsilon_r`.
    #[inline]
    pub fn epsilon_r(&self) -> f64 {
        self.epsilon_r
    }

    /// Returns the radial KL repulsion kernel family.
    #[inline]
    pub fn repulsion_kernel(&self) -> FieldRepulsionKernel {
        self.repulsion_kernel
    }

    /// Returns the cosine learning-rate decay floor factor.
    #[inline]
    pub fn final_lr_floor(&self) -> f64 {
        self.final_lr_floor
    }

    /// Returns the iteration interval between dynamic metric-anchor scale updates.
    #[inline]
    pub fn alpha_update_interval(&self) -> usize {
        self.alpha_update_interval
    }

    /// Returns the minimum stage weight sum floor `min_lambda_sum`.
    #[inline]
    pub fn min_lambda_sum(&self) -> f64 {
        self.min_lambda_sum
    }

    /// Returns the deterministic RNG seed.
    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Sets the node-wise 2-hop adaptive perplexity multiplier `perplexity_c`.
    pub fn with_perplexity_c(mut self, perplexity_c: f64) -> Self {
        self.perplexity_c = perplexity_c;
        self
    }

    /// Sets the minimum adaptive perplexity clamp `min_perplexity`.
    pub fn with_min_perplexity(mut self, min_perplexity: f64) -> Self {
        self.min_perplexity = min_perplexity;
        self
    }

    /// Sets the maximum adaptive perplexity clamp `max_perplexity`.
    pub fn with_max_perplexity(mut self, max_perplexity: f64) -> Self {
        self.max_perplexity = max_perplexity;
        self
    }

    /// Sets the normalized distance exponent `power`.
    pub fn with_power(mut self, power: f64) -> Self {
        self.power = power;
        self
    }

    /// Sets the maximum binary-search iterations `sigma_iters`.
    pub fn with_sigma_iters(mut self, sigma_iters: usize) -> Self {
        self.sigma_iters = sigma_iters;
        self
    }

    /// Sets the perplexity binary-search tolerance `sigma_tolerance`.
    pub fn with_sigma_tolerance(mut self, sigma_tolerance: f64) -> Self {
        self.sigma_tolerance = sigma_tolerance;
        self
    }

    /// Sets the probability symmetrization strategy.
    pub fn with_symmetrization(mut self, symmetrization: SymmetrizationMode) -> Self {
        self.symmetrization = symmetrization;
        self
    }

    /// Replaces the optimization schedule stages.
    pub fn with_stages(mut self, stages: Vec<TsNetStage>) -> Self {
        self.stages = stages;
        self
    }

    /// Sets an explicit base learning rate (`None` enables automatic $O(N)$ scaling).
    pub fn with_learning_rate(mut self, learning_rate: Option<f64>) -> Self {
        self.learning_rate = learning_rate;
        self
    }

    /// Sets the automatic learning-rate divisor applied to $N$.
    pub fn with_learning_rate_divisor(mut self, learning_rate_divisor: f64) -> Self {
        self.learning_rate_divisor = learning_rate_divisor;
        self
    }

    /// Enables or disables per-vertex Jacobi preconditioning.
    pub fn with_jacobi_precondition(mut self, jacobi_precondition: bool) -> Self {
        self.jacobi_precondition = jacobi_precondition;
        self
    }

    /// Sets the velocity momentum factor in `[0.0, 1.0)`.
    pub fn with_momentum(mut self, momentum: f64) -> Self {
        self.momentum = momentum;
        self
    }

    /// Sets the entropy softening constant `epsilon_r`.
    pub fn with_epsilon_r(mut self, epsilon_r: f64) -> Self {
        self.epsilon_r = epsilon_r;
        self
    }

    /// Sets the radial KL repulsion kernel family.
    pub fn with_repulsion_kernel(mut self, repulsion_kernel: FieldRepulsionKernel) -> Self {
        self.repulsion_kernel = repulsion_kernel;
        self
    }

    /// Sets the cosine learning-rate decay floor factor in `(0.0, 1.0]` for the final non-zero stage.
    pub fn with_final_lr_floor(mut self, final_lr_floor: f64) -> Self {
        self.final_lr_floor = final_lr_floor;
        self
    }

    /// Sets the iteration interval between metric-anchor scale $\alpha^*$ updates.
    pub fn with_alpha_update_interval(mut self, alpha_update_interval: usize) -> Self {
        self.alpha_update_interval = alpha_update_interval;
        self
    }

    /// Sets the minimum stage weight sum floor `min_lambda_sum`.
    pub fn with_min_lambda_sum(mut self, min_lambda_sum: f64) -> Self {
        self.min_lambda_sum = min_lambda_sum;
        self
    }

    /// Sets the deterministic RNG seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Validates and updates `perplexity_c`, rolling back on error.
    pub fn set_perplexity_c(&mut self, perplexity_c: f64) -> CoreResult<&mut Self> {
        let prev = self.perplexity_c;
        self.perplexity_c = perplexity_c;
        if let Err(err) = self.validate() {
            self.perplexity_c = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `min_perplexity`, rolling back on error.
    pub fn set_min_perplexity(&mut self, min_perplexity: f64) -> CoreResult<&mut Self> {
        let prev = self.min_perplexity;
        self.min_perplexity = min_perplexity;
        if let Err(err) = self.validate() {
            self.min_perplexity = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `max_perplexity`, rolling back on error.
    pub fn set_max_perplexity(&mut self, max_perplexity: f64) -> CoreResult<&mut Self> {
        let prev = self.max_perplexity;
        self.max_perplexity = max_perplexity;
        if let Err(err) = self.validate() {
            self.max_perplexity = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `power`, rolling back on error.
    pub fn set_power(&mut self, power: f64) -> CoreResult<&mut Self> {
        let prev = self.power;
        self.power = power;
        if let Err(err) = self.validate() {
            self.power = prev;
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

    /// Validates and updates `symmetrization`, rolling back on error.
    pub fn set_symmetrization(
        &mut self,
        symmetrization: SymmetrizationMode,
    ) -> CoreResult<&mut Self> {
        let prev = self.symmetrization;
        self.symmetrization = symmetrization;
        if let Err(err) = self.validate() {
            self.symmetrization = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `stages`, rolling back on error.
    pub fn set_stages(&mut self, stages: Vec<TsNetStage>) -> CoreResult<&mut Self> {
        let prev = std::mem::replace(&mut self.stages, stages);
        if let Err(err) = self.validate() {
            self.stages = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `learning_rate`, rolling back on error.
    pub fn set_learning_rate(&mut self, learning_rate: Option<f64>) -> CoreResult<&mut Self> {
        let prev = self.learning_rate;
        self.learning_rate = learning_rate;
        if let Err(err) = self.validate() {
            self.learning_rate = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `learning_rate_divisor`, rolling back on error.
    pub fn set_learning_rate_divisor(
        &mut self,
        learning_rate_divisor: f64,
    ) -> CoreResult<&mut Self> {
        let prev = self.learning_rate_divisor;
        self.learning_rate_divisor = learning_rate_divisor;
        if let Err(err) = self.validate() {
            self.learning_rate_divisor = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `jacobi_precondition`, rolling back on error.
    pub fn set_jacobi_precondition(&mut self, jacobi_precondition: bool) -> CoreResult<&mut Self> {
        let prev = self.jacobi_precondition;
        self.jacobi_precondition = jacobi_precondition;
        if let Err(err) = self.validate() {
            self.jacobi_precondition = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `momentum`, rolling back on error.
    pub fn set_momentum(&mut self, momentum: f64) -> CoreResult<&mut Self> {
        let prev = self.momentum;
        self.momentum = momentum;
        if let Err(err) = self.validate() {
            self.momentum = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `epsilon_r`, rolling back on error.
    pub fn set_epsilon_r(&mut self, epsilon_r: f64) -> CoreResult<&mut Self> {
        let prev = self.epsilon_r;
        self.epsilon_r = epsilon_r;
        if let Err(err) = self.validate() {
            self.epsilon_r = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `repulsion_kernel`, rolling back on error.
    pub fn set_repulsion_kernel(
        &mut self,
        repulsion_kernel: FieldRepulsionKernel,
    ) -> CoreResult<&mut Self> {
        let prev = self.repulsion_kernel;
        self.repulsion_kernel = repulsion_kernel;
        if let Err(err) = self.validate() {
            self.repulsion_kernel = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `final_lr_floor`, rolling back on error.
    pub fn set_final_lr_floor(&mut self, final_lr_floor: f64) -> CoreResult<&mut Self> {
        let prev = self.final_lr_floor;
        self.final_lr_floor = final_lr_floor;
        if let Err(err) = self.validate() {
            self.final_lr_floor = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `alpha_update_interval`, rolling back on error.
    pub fn set_alpha_update_interval(
        &mut self,
        alpha_update_interval: usize,
    ) -> CoreResult<&mut Self> {
        let prev = self.alpha_update_interval;
        self.alpha_update_interval = alpha_update_interval;
        if let Err(err) = self.validate() {
            self.alpha_update_interval = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `min_lambda_sum`, rolling back on error.
    pub fn set_min_lambda_sum(&mut self, min_lambda_sum: f64) -> CoreResult<&mut Self> {
        let prev = self.min_lambda_sum;
        self.min_lambda_sum = min_lambda_sum;
        if let Err(err) = self.validate() {
            self.min_lambda_sum = prev;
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

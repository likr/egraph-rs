use egraph_neighborhood::SymmetrizationMode;
use egraph_spatial_fft::{EntropyKernel, FieldRepulsionKernel};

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

    /// Returns the number of Stage-1 linear learning-rate warmup iterations.
    #[inline]
    pub fn lr_warmup_steps(&self) -> usize {
        self.lr_warmup_steps
    }

    /// Returns the optional per-vertex step displacement norm ceiling `max_step_norm`.
    #[inline]
    pub fn max_step_norm(&self) -> Option<f64> {
        self.max_step_norm
    }

    /// Returns whether Jacobs (1988) adaptive learning-rate gains are enabled.
    #[inline]
    pub fn adaptive_gains(&self) -> bool {
        self.adaptive_gains
    }

    /// Returns the optional C2 entropy repulsion kernel override.
    #[inline]
    pub fn entropy_kernel(&self) -> Option<EntropyKernel> {
        self.entropy_kernel
    }

    /// Returns the relative tolerance for kernel forward-FFT caching.
    #[inline]
    pub fn kernel_cache_tolerance(&self) -> f64 {
        self.kernel_cache_tolerance
    }

    /// Returns the optional coarse-stage 2-hop cap per vertex.
    #[inline]
    pub fn coarse_max_2hop_per_node(&self) -> Option<usize> {
        self.coarse_max_2hop_per_node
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

    /// Sets the number of Stage-1 linear learning-rate warmup iterations.
    pub fn with_lr_warmup_steps(mut self, lr_warmup_steps: usize) -> Self {
        self.lr_warmup_steps = lr_warmup_steps;
        self
    }

    /// Sets the optional per-vertex step displacement norm ceiling `max_step_norm`.
    pub fn with_max_step_norm(mut self, max_step_norm: Option<f64>) -> Self {
        self.max_step_norm = max_step_norm;
        self
    }

    /// Enables or disables Jacobs (1988) per-coordinate adaptive learning-rate gains.
    pub fn with_adaptive_gains(mut self, adaptive_gains: bool) -> Self {
        self.adaptive_gains = adaptive_gains;
        self
    }

    /// Sets the optional C2 entropy repulsion kernel override (`None` uses backend default).
    pub fn with_entropy_kernel(mut self, entropy_kernel: Option<EntropyKernel>) -> Self {
        self.entropy_kernel = entropy_kernel;
        self
    }

    /// Sets the relative tolerance on FFT grid geometry for kernel forward-FFT caching
    /// (`0.0` disables kernel FFT caching).
    pub fn with_kernel_cache_tolerance(mut self, kernel_cache_tolerance: f64) -> Self {
        self.kernel_cache_tolerance = kernel_cache_tolerance;
        self
    }

    /// Sets the optional coarse-stage 2-hop cap per vertex.
    pub fn with_coarse_max_2hop_per_node(
        mut self,
        coarse_max_2hop_per_node: Option<usize>,
    ) -> Self {
        self.coarse_max_2hop_per_node = coarse_max_2hop_per_node;
        self
    }

    /// Sets the deterministic RNG seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

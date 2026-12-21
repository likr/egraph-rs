use egraph_neighborhood::SymmetrizationMode;
use egraph_spatial_fft::{EntropyKernel, FieldRepulsionKernel};

use super::config::{TsNetConfig, TsNetStage};
use super::edge_shard::TwoHopShardPolicy;
use super::scale_polish::ScaleNormalizedPolishConfig;
use super::secant_precond::FieldAccelPolicy;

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

    /// Returns the explicit base learning rate.
    #[inline]
    pub fn learning_rate(&self) -> f64 {
        self.learning_rate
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

    /// Returns the explicit C2 entropy repulsion kernel.
    #[inline]
    pub fn entropy_kernel(&self) -> EntropyKernel {
        self.entropy_kernel
    }

    /// Returns the cosine learning-rate decay floor factor.
    #[inline]
    pub fn final_lr_floor(&self) -> f64 {
        self.final_lr_floor
    }

    /// Returns whether Stage-0 exaggeration smoothly cosine-anneals to `1.0`.
    #[inline]
    pub fn continuous_exag_cosine(&self) -> bool {
        self.continuous_exag_cosine
    }

    /// Returns whether 1-hop tether weights linearly decay to `0.0` across the final stage.
    #[inline]
    pub fn stage3_decay_tether_to_zero(&self) -> bool {
        self.stage3_decay_tether_to_zero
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

    /// Returns the optional coarse-stage 2-hop cap per vertex.
    #[inline]
    pub fn coarse_max_2hop_per_node(&self) -> Option<usize> {
        self.coarse_max_2hop_per_node
    }

    /// Returns the stratified cyclic 2-hop edge sharding policy.
    #[inline]
    pub fn twohop_shard_policy(&self) -> TwoHopShardPolicy {
        self.twohop_shard_policy
    }

    /// Returns the optimization acceleration policy.
    #[inline]
    pub fn accel_policy(&self) -> FieldAccelPolicy {
        self.accel_policy
    }

    /// Returns the optional late-stage scale-normalized $(b, \gamma)$ polish configuration.
    #[inline]
    pub fn scale_normalized_polish(&self) -> Option<ScaleNormalizedPolishConfig> {
        self.polish_config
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

    /// Sets the explicit base learning rate (`> 0.0`).
    pub fn with_learning_rate(mut self, learning_rate: f64) -> Self {
        self.learning_rate = learning_rate;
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

    /// Sets the explicit C2 entropy repulsion kernel.
    pub fn with_entropy_kernel(mut self, entropy_kernel: EntropyKernel) -> Self {
        self.entropy_kernel = entropy_kernel;
        self
    }

    /// Sets the cosine learning-rate decay floor factor in `(0.0, 1.0]` for the final non-zero stage.
    pub fn with_final_lr_floor(mut self, final_lr_floor: f64) -> Self {
        self.final_lr_floor = final_lr_floor;
        self
    }

    /// Enables or disables smooth cosine annealing of Stage-0 exaggeration down to `1.0`.
    pub fn with_continuous_exag_cosine(mut self, continuous_exag_cosine: bool) -> Self {
        self.continuous_exag_cosine = continuous_exag_cosine;
        self
    }

    /// Enables or disables linear decay of 1-hop tether weights to `0.0` in the final stage.
    pub fn with_stage3_decay_tether_to_zero(mut self, stage3_decay_tether_to_zero: bool) -> Self {
        self.stage3_decay_tether_to_zero = stage3_decay_tether_to_zero;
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

    /// Sets the optional coarse-stage 2-hop cap per vertex.
    pub fn with_coarse_max_2hop_per_node(
        mut self,
        coarse_max_2hop_per_node: Option<usize>,
    ) -> Self {
        self.coarse_max_2hop_per_node = coarse_max_2hop_per_node;
        self
    }

    /// Sets the stratified cyclic 2-hop edge sharding policy.
    pub fn with_twohop_shard_policy(mut self, twohop_shard_policy: TwoHopShardPolicy) -> Self {
        self.twohop_shard_policy = twohop_shard_policy;
        self
    }

    /// Sets the optimization acceleration policy.
    pub fn with_accel_policy(mut self, accel_policy: FieldAccelPolicy) -> Self {
        self.accel_policy = accel_policy;
        self
    }

    /// Sets the optional late-stage scale-normalized $(b, \gamma)$ polish configuration.
    pub fn with_scale_normalized_polish(
        mut self,
        polish_config: Option<ScaleNormalizedPolishConfig>,
    ) -> Self {
        self.polish_config = polish_config;
        self
    }

    /// Sets the deterministic RNG seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

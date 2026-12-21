use egraph_core::{CoreError, CoreResult};
use egraph_neighborhood::{Hop2Budget, PerplexityConfig, SymmetrizationMode};
use egraph_spatial_fft::{EntropyKernel, FieldRepulsionKernel};

use super::continuation::validate_continuation_config;
use super::edge_shard::TwoHopShardPolicy;
use super::scale_polish::ScaleNormalizedPolishConfig;
use super::secant_precond::FieldAccelPolicy;
pub use super::stage::{
    TsNetStage, VirialScaleJumpPolicy, tsnet_linear_lr, tsnet_stability_capped_stage_lr,
    tsnet_stability_capped_stage_lr_with_exaggeration,
};

/// Space-independent hyperparameters for [`TsNetSolver`](super::TsNetSolver), defaulting to
/// the Pure 1+2-Hop adaptive preset with explicit learning rate and entropy kernel.
///
/// Every optimization parameter is strictly explicit: [`TsNetSolver`](super::TsNetSolver) never
/// auto-scales learning rates, never clamps stage learning rates behind the caller's back, and
/// never overrides [`entropy_kernel`](Self::entropy_kernel) based on backend choice. Repulsion
/// approximation settings (`theta`, FFT grid policies, kernel FFT caching) live on concrete
/// backend types (`Exact`, `BarnesHut`, `FitFft`, `LinearFft`).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct TsNetConfig {
    /// Multiplier $c$ for node-wise 2-hop adaptive perplexity (`0.9`).
    pub perplexity_c: f64,
    /// Lower clamp for node-wise 2-hop adaptive perplexity (`5.0`).
    pub min_perplexity: f64,
    /// Upper clamp for node-wise 2-hop adaptive perplexity (`1200.0`).
    pub max_perplexity: f64,
    /// Exponent applied to normalized neighbor distances `(d / max_d)^power` (`2.0`).
    pub power: f64,
    /// Maximum binary-search iterations for conditional entropy matching (`50`).
    pub sigma_iters: usize,
    /// Convergence tolerance for perplexity binary search (`1e-5`).
    pub sigma_tolerance: f64,
    /// Symmetrization strategy for high-dimensional probabilities (`StandardTsne`).
    pub symmetrization: SymmetrizationMode,
    /// Ordered optimization stages (defaults to the 3 canonical Pure 1+2-Hop stages).
    pub stages: Vec<TsNetStage>,
    /// Explicit base gradient descent learning rate (`> 0.0`, `default: 200.0`).
    ///
    /// Used verbatim for any stage whose `stage.learning_rate` is `None`. Applications wanting
    /// $O(N)$ scaling and stability caps may call [`with_node_scaled_lrs`](Self::with_node_scaled_lrs),
    /// [`tsnet_linear_lr`], or node-count-aware presets such as [`rn_tsnet`](Self::rn_tsnet).
    pub learning_rate: f64,
    /// Enables per-vertex Jacobi preconditioning of the learning rate
    /// `lr_i = stage_lr / max(1.0, N * P_{i.})` (`true` by default).
    pub jacobi_precondition: bool,
    /// Momentum factor in `[0.0, 1.0)` (`0.8`).
    pub momentum: f64,
    /// Entropy softening constant $\varepsilon_r > 0$ (`0.05`).
    pub epsilon_r: f64,
    /// Radial repulsion kernel family (`FieldRepulsionKernel::Cauchy` by default).
    pub repulsion_kernel: FieldRepulsionKernel,
    /// Explicit C2 entropy repulsion kernel (`EntropyKernel::InverseDistanceLinear` in
    /// [`TsNetConfig::pure_2hop`](Self::pure_2hop); `EntropyKernel::InverseSquaredSoftened` in
    /// [`TsNetConfig::rn_tsnet`](Self::rn_tsnet) and [`TsNetConfig::rn_tsnet_fast`](Self::rn_tsnet_fast)).
    pub entropy_kernel: EntropyKernel,
    /// Cosine learning-rate decay floor factor in `(0.0, 1.0]` applied during the final non-zero
    /// stage (`1.0` disables annealing, default).
    pub final_lr_floor: f64,
    /// Smoothly cosine-anneals Stage-0 exaggeration from `stage.exaggeration` down to `1.0`
    /// across Stage 0 (`false` by default).
    pub continuous_exag_cosine: bool,
    /// Linearly decays `coercive_1hop` and `spring_1hop` down to `0.0` across the final non-zero
    /// stage (`false` by default).
    pub stage3_decay_tether_to_zero: bool,
    /// Iteration interval between dynamic least-squares metric-anchor scale $\alpha^*$ updates
    /// (`default: 10`, must be `>= 1`).
    pub alpha_update_interval: usize,
    /// Minimum denominator floor when summing stage loss weights $\lambda_{\text{KL}} + \lambda_c + \lambda_r$
    /// (`default: 1e-12`, must be finite and `> 0.0`).
    pub min_lambda_sum: f64,
    /// Number of linear Stage-1 learning-rate warmup iterations (`0` disables warmup).
    pub lr_warmup_steps: usize,
    /// Optional per-vertex step displacement norm ceiling `||v_i||_2 <= cap` (`None` disables).
    pub max_step_norm: Option<f64>,
    /// Enables Jacobs (1988) per-coordinate adaptive learning-rate gains (`false` by default;
    /// `true` in `l_tsnet()`).
    pub adaptive_gains: bool,
    /// Optional coarse-stage 2-hop cap per vertex for coarse-to-fine row-normalized schedules
    /// (`None` disables coarse-stage partitioning).
    pub coarse_max_2hop_per_node: Option<usize>,
    /// Optional stratified cyclic 2-hop edge sharding policy (`AllEdges` by default).
    pub twohop_shard_policy: TwoHopShardPolicy,
    /// Opt-in preconditioned acceleration policy (`LegacyJacobs` by default).
    pub accel_policy: FieldAccelPolicy,
    /// Opt-in late-stage scale-normalized $(b, \gamma)$ variational polish (`None` by default).
    pub polish_config: Option<ScaleNormalizedPolishConfig>,
    /// Deterministic explicit RNG seed (`42`).
    pub seed: u64,
}

impl Default for TsNetConfig {
    fn default() -> Self {
        Self::pure_2hop()
    }
}

impl TsNetConfig {
    /// Creates a new [`TsNetConfig`] initialized with [`pure_2hop`](Self::pure_2hop) defaults.
    pub fn new() -> Self {
        Self::pure_2hop()
    }

    /// Returns the 3 canonical optimization stages used by Pure 1+2-Hop Fit-tsNET.
    pub fn canonical_stages() -> Vec<TsNetStage> {
        vec![
            TsNetStage::new()
                .with_iterations(250)
                .with_exaggeration(4.0)
                .with_lambda_kl(1.0)
                .with_lambda_c(0.1),
            TsNetStage::new()
                .with_iterations(250)
                .with_exaggeration(1.0)
                .with_lambda_kl(1.0)
                .with_lambda_c(0.01),
            TsNetStage::new()
                .with_iterations(500)
                .with_exaggeration(1.0)
                .with_lambda_kl(1.0)
                .with_lambda_c(0.0),
        ]
    }

    /// Populates `self.learning_rate` with `tsnet_linear_lr(num_nodes, divisor, 10.0)` and sets
    /// each stage's explicit `stage.learning_rate` using [`tsnet_stability_capped_stage_lr`].
    ///
    /// Callers can subsequently inspect or overwrite any individual stage's learning rate before
    /// constructing a solver.
    pub fn with_node_scaled_lrs(mut self, num_nodes: usize, divisor: f64) -> Self {
        let base_lr = tsnet_linear_lr(num_nodes, divisor, 10.0);
        self.learning_rate = base_lr;
        let default_mom = self.momentum;
        let min_ls = self.min_lambda_sum;
        for stage in &mut self.stages {
            stage.learning_rate = Some(tsnet_stability_capped_stage_lr(
                stage,
                num_nodes,
                base_lr,
                default_mom,
                min_ls,
            ));
        }
        self
    }

    /// Returns the Pure 1+2-Hop node-wise adaptive Fit-tsNET preset configuration with explicit
    /// `learning_rate = 200.0`.
    pub fn pure_2hop() -> Self {
        Self {
            perplexity_c: 0.9,
            min_perplexity: 5.0,
            max_perplexity: 1200.0,
            power: 2.0,
            sigma_iters: 50,
            sigma_tolerance: 1e-5,
            symmetrization: SymmetrizationMode::StandardTsne,
            stages: Self::canonical_stages(),
            learning_rate: 200.0,
            jacobi_precondition: true,
            momentum: 0.8,
            epsilon_r: 0.05,
            repulsion_kernel: FieldRepulsionKernel::Cauchy,
            entropy_kernel: EntropyKernel::InverseDistanceLinear,
            final_lr_floor: 1.0,
            continuous_exag_cosine: false,
            stage3_decay_tether_to_zero: false,
            alpha_update_interval: 10,
            min_lambda_sum: 1e-12,
            lr_warmup_steps: 0,
            max_step_norm: None,
            adaptive_gains: false,
            coarse_max_2hop_per_node: None,
            twohop_shard_policy: TwoHopShardPolicy::AllEdges,
            accel_policy: FieldAccelPolicy::LegacyJacobs,
            polish_config: None,
            seed: 42,
        }
    }

    /// Returns the Pure 1+2-Hop preset with explicit $O(N)$ node-scaled stability-capped stage
    /// learning rates (`divisor = 3.0`) pre-populated for `num_nodes`.
    pub fn pure_2hop_for_nodes(num_nodes: usize) -> Self {
        Self::pure_2hop().with_node_scaled_lrs(num_nodes, 3.0)
    }

    /// Returns the canonical Row-Normalized 1+2-Hop `RN-tsNET` preset configuration for
    /// `num_nodes` vertices, with explicit stage learning rates (`divisor = 3.0`), Stage-1 warmup
    /// (`25` steps), and step-norm safety cap (`2.0`).
    pub fn rn_tsnet(num_nodes: usize) -> Self {
        Self::pure_2hop()
            .with_entropy_kernel(EntropyKernel::InverseSquaredSoftened)
            .with_lr_warmup_steps(25)
            .with_max_step_norm(Some(2.0))
            .with_node_scaled_lrs(num_nodes, 3.0)
    }

    /// Returns the fast coarse-to-fine Row-Normalized 1+2-Hop `RN-tsNET` preset configuration for
    /// `num_nodes` vertices (500 iterations across 3 stages `(125, 125, 250)`, explicit stage LRs
    /// with `divisor = 2.0`, `final_lr_floor = 0.02`, and `coarse_max_2hop_per_node = Some(64)` on
    /// Stages 0..1).
    pub fn rn_tsnet_fast(num_nodes: usize) -> Self {
        Self::pure_2hop()
            .with_stages(vec![
                TsNetStage::new()
                    .with_iterations(125)
                    .with_exaggeration(4.0)
                    .with_lambda_kl(1.0)
                    .with_lambda_c(0.1)
                    .with_lambda_r(0.0)
                    .with_coarse_2hop(true),
                TsNetStage::new()
                    .with_iterations(125)
                    .with_exaggeration(1.0)
                    .with_lambda_kl(1.0)
                    .with_lambda_c(0.01)
                    .with_lambda_r(0.0)
                    .with_coarse_2hop(true),
                TsNetStage::new()
                    .with_iterations(250)
                    .with_exaggeration(1.0)
                    .with_lambda_kl(1.0)
                    .with_lambda_c(0.0)
                    .with_lambda_r(0.6)
                    .with_coarse_2hop(false),
            ])
            .with_jacobi_precondition(true)
            .with_entropy_kernel(EntropyKernel::InverseSquaredSoftened)
            .with_lr_warmup_steps(25)
            .with_max_step_norm(Some(2.0))
            .with_final_lr_floor(0.02)
            .with_coarse_max_2hop_per_node(Some(64))
            .with_node_scaled_lrs(num_nodes, 2.0)
    }

    /// Returns the balanced `RN-tsNET` preset (`c12_cap_a075_b060_s075`) for `num_nodes` vertices:
    /// 4 stages `(250, 250, 425, 75)` with `w2 = 0.50`, `Hop2Budget::Capped { alpha: 0.75 }` on
    /// Stages 0..2 tightening to `Hop2Budget::Capped { alpha: 0.60 }` in Stage 3 (`75` steps) to
    /// preserve 1-hop neighborhoods (`NP1` / `dRNG`) while retaining strong 2-hop structure (`NP2`).
    pub fn rn_tsnet_balanced(num_nodes: usize) -> Self {
        Self::pure_2hop()
            .with_stages(vec![
                TsNetStage::new()
                    .with_iterations(250)
                    .with_exaggeration(4.0)
                    .with_lambda_kl(1.0)
                    .with_lambda_c(0.1)
                    .with_w2(Some(0.50))
                    .with_hop2_budget(Some(Hop2Budget::Capped { alpha: 0.75 })),
                TsNetStage::new()
                    .with_iterations(250)
                    .with_exaggeration(1.0)
                    .with_lambda_kl(1.0)
                    .with_lambda_c(0.01)
                    .with_w2(Some(0.50))
                    .with_hop2_budget(Some(Hop2Budget::Capped { alpha: 0.75 })),
                TsNetStage::new()
                    .with_iterations(425)
                    .with_exaggeration(1.0)
                    .with_lambda_kl(1.0)
                    .with_lambda_c(0.0)
                    .with_w2(Some(0.50))
                    .with_hop2_budget(Some(Hop2Budget::Capped { alpha: 0.75 })),
                TsNetStage::new()
                    .with_iterations(75)
                    .with_exaggeration(1.0)
                    .with_lambda_kl(1.0)
                    .with_lambda_c(0.0)
                    .with_w2(Some(0.50))
                    .with_hop2_budget(Some(Hop2Budget::Capped { alpha: 0.60 })),
            ])
            .with_lr_warmup_steps(25)
            .with_max_step_norm(Some(2.0))
            .with_node_scaled_lrs(num_nodes, 3.0)
    }

    /// Returns the `dRNG`-oriented `RN-tsNET` preset (`c1_cap_a050`) for `num_nodes` vertices:
    /// 3 canonical stages `(250, 250, 500)` with `w2 = 0.50` and `Hop2Budget::Capped { alpha: 0.50 }`.
    pub fn rn_tsnet_drng(num_nodes: usize) -> Self {
        Self::pure_2hop()
            .with_stages(vec![
                TsNetStage::new()
                    .with_iterations(250)
                    .with_exaggeration(4.0)
                    .with_lambda_kl(1.0)
                    .with_lambda_c(0.1)
                    .with_w2(Some(0.50))
                    .with_hop2_budget(Some(Hop2Budget::Capped { alpha: 0.50 })),
                TsNetStage::new()
                    .with_iterations(250)
                    .with_exaggeration(1.0)
                    .with_lambda_kl(1.0)
                    .with_lambda_c(0.01)
                    .with_w2(Some(0.50))
                    .with_hop2_budget(Some(Hop2Budget::Capped { alpha: 0.50 })),
                TsNetStage::new()
                    .with_iterations(500)
                    .with_exaggeration(1.0)
                    .with_lambda_kl(1.0)
                    .with_lambda_c(0.0)
                    .with_w2(Some(0.50))
                    .with_hop2_budget(Some(Hop2Budget::Capped { alpha: 0.50 })),
            ])
            .with_lr_warmup_steps(25)
            .with_max_step_norm(Some(2.0))
            .with_node_scaled_lrs(num_nodes, 3.0)
    }

    /// Returns the canonical 1-hop row-normalized `graph t-SNE` ($w_2 = 0$) preset configuration
    /// for `num_nodes` vertices.
    pub fn graph_tsne(num_nodes: usize) -> Self {
        Self::rn_tsnet(num_nodes)
    }

    /// Returns the `L-tsNET` V1 preset configuration (two 250-iteration stages: Stage 1 with
    /// `exaggeration = 12.0, momentum = 0.5`, Stage 2 with `lambda_r = 0.6, momentum = 0.8`,
    /// explicit learning rate `200.0`, Jacobs adaptive gains enabled, `max_step_norm = Some(5.0)`,
    /// and Jacobi preconditioning disabled).
    pub fn l_tsnet() -> Self {
        Self::pure_2hop()
            .with_stages(vec![
                TsNetStage::new()
                    .with_iterations(250)
                    .with_exaggeration(12.0)
                    .with_lambda_kl(1.0)
                    .with_lambda_c(0.1)
                    .with_lambda_r(0.0)
                    .with_momentum(Some(0.5)),
                TsNetStage::new()
                    .with_iterations(250)
                    .with_exaggeration(1.0)
                    .with_lambda_kl(1.0)
                    .with_lambda_c(0.01)
                    .with_lambda_r(0.6)
                    .with_momentum(Some(0.8)),
            ])
            .with_learning_rate(200.0)
            .with_entropy_kernel(EntropyKernel::InverseSquaredSoftened)
            .with_jacobi_precondition(false)
            .with_adaptive_gains(true)
            .with_lr_warmup_steps(0)
            .with_max_step_norm(Some(5.0))
            .with_symmetrization(SymmetrizationMode::StandardTsne)
            .with_seed(42)
    }

    /// Zero-gravity rational screened Cauchy + coercive 1-hop + persistent metric skeleton preset
    /// for `num_nodes` vertices.
    pub fn conformal_screened_preset(
        num_nodes: usize,
        screen_frac: f64,
        coercive_1hop: f64,
        lambda_metric: f64,
    ) -> Self {
        Self::pure_2hop()
            .with_stages(vec![
                TsNetStage::new()
                    .with_iterations(150)
                    .with_exaggeration(2.5)
                    .with_lambda_kl(1.0)
                    .with_lambda_c(0.0)
                    .with_lambda_metric(lambda_metric * 1.5)
                    .with_coercive_1hop(coercive_1hop),
                TsNetStage::new()
                    .with_iterations(250)
                    .with_exaggeration(1.0)
                    .with_lambda_kl(1.0)
                    .with_lambda_c(0.0)
                    .with_lambda_metric(lambda_metric)
                    .with_coercive_1hop(coercive_1hop),
                TsNetStage::new()
                    .with_iterations(250)
                    .with_exaggeration(1.0)
                    .with_lambda_kl(1.0)
                    .with_lambda_c(0.0)
                    .with_lambda_metric(lambda_metric * 0.75)
                    .with_coercive_1hop(coercive_1hop * 0.5),
            ])
            .with_repulsion_kernel(FieldRepulsionKernel::ScreenedCauchy {
                screen_frac,
                min_screen: 2.0,
            })
            .with_entropy_kernel(EntropyKernel::InverseSquaredSoftened)
            .with_final_lr_floor(0.25)
            .with_node_scaled_lrs(num_nodes, 3.0)
    }

    /// Zero-gravity generalized Box-Cox $\gamma$-Cauchy + coercive 1-hop + persistent metric
    /// skeleton preset for `num_nodes` vertices.
    pub fn conformal_gamma_preset(
        num_nodes: usize,
        gamma: f64,
        coercive_1hop: f64,
        lambda_metric: f64,
    ) -> Self {
        Self::conformal_screened_preset(num_nodes, 0.35, coercive_1hop, lambda_metric)
            .with_repulsion_kernel(FieldRepulsionKernel::GeneralizedCauchy { gamma })
    }

    /// Returns the exact learning rate executed for `stage` (`stage.learning_rate.unwrap_or(self.learning_rate)`).
    #[inline]
    pub fn stage_lr(&self, stage: &TsNetStage) -> f64 {
        stage.learning_rate.unwrap_or(self.learning_rate)
    }

    /// Validates all hyperparameters and stage definitions.
    pub fn validate(&self) -> CoreResult<()> {
        if !self.perplexity_c.is_finite() || self.perplexity_c <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "perplexity_c must be finite and > 0.0, got {}",
                self.perplexity_c
            )));
        }
        if !self.min_perplexity.is_finite() || self.min_perplexity <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "min_perplexity must be finite and > 0.0, got {}",
                self.min_perplexity
            )));
        }
        if !self.max_perplexity.is_finite() || self.max_perplexity < self.min_perplexity {
            return Err(CoreError::invalid_input(format!(
                "max_perplexity ({}) must be finite and >= min_perplexity ({})",
                self.max_perplexity, self.min_perplexity
            )));
        }
        if !self.power.is_finite() || self.power <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "power must be finite and > 0.0, got {}",
                self.power
            )));
        }
        if self.sigma_iters == 0 {
            return Err(CoreError::invalid_input("sigma_iters must be >= 1"));
        }
        if !self.sigma_tolerance.is_finite() || self.sigma_tolerance <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "sigma_tolerance must be finite and > 0.0, got {}",
                self.sigma_tolerance
            )));
        }
        for stage in &self.stages {
            stage.validate()?;
        }
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "learning_rate must be finite and > 0.0, got {}",
                self.learning_rate
            )));
        }
        if !self.momentum.is_finite() || self.momentum < 0.0 || self.momentum >= 1.0 {
            return Err(CoreError::invalid_input(format!(
                "momentum must be finite and in [0.0, 1.0), got {}",
                self.momentum
            )));
        }
        if !self.epsilon_r.is_finite() || self.epsilon_r <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "epsilon_r must be finite and > 0.0, got {}",
                self.epsilon_r
            )));
        }
        self.repulsion_kernel.validate()?;
        if !self.final_lr_floor.is_finite()
            || self.final_lr_floor <= 0.0
            || self.final_lr_floor > 1.0
        {
            return Err(CoreError::invalid_input(format!(
                "final_lr_floor must be finite and in (0.0, 1.0], got {}",
                self.final_lr_floor
            )));
        }
        if self.alpha_update_interval == 0 {
            return Err(CoreError::invalid_input(
                "alpha_update_interval must be >= 1",
            ));
        }
        if !self.min_lambda_sum.is_finite() {
            return Err(CoreError::non_finite("TsNetConfig::min_lambda_sum"));
        }
        if self.min_lambda_sum <= 0.0 {
            return Err(CoreError::invalid_input(
                "min_lambda_sum must be finite and > 0.0",
            ));
        }
        if let Some(cap) = self.max_step_norm
            && (!cap.is_finite() || cap <= 0.0)
        {
            return Err(CoreError::invalid_input(format!(
                "max_step_norm must be finite and > 0.0, got {cap}"
            )));
        }
        validate_continuation_config(self.final_lr_floor, self.lr_warmup_steps, &self.stages)?;
        self.twohop_shard_policy.validate()?;
        self.accel_policy.validate()?;
        if let Some(ref polish) = self.polish_config {
            polish.validate()?;
        }
        Ok(())
    }

    /// Builds a [`PerplexityConfig`] reflecting this solver config's perplexity solver settings.
    pub fn perplexity_config(&self) -> PerplexityConfig {
        PerplexityConfig::new()
            .with_power(self.power)
            .with_sigma_iters(self.sigma_iters)
            .with_sigma_tolerance(self.sigma_tolerance)
            .with_symmetrization(self.symmetrization)
    }
}

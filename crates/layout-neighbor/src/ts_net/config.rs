use egraph_core::{CoreError, CoreResult};
use egraph_neighborhood::{PerplexityConfig, SymmetrizationMode};
use egraph_spatial_fft::{EntropyKernel, FieldRepulsionKernel};

pub use super::stage::TsNetStage;
pub(super) use super::stage::compute_stage_lr;

/// Space-independent hyperparameters for [`TsNetSolver`](super::TsNetSolver), defaulting to
/// the Pure 1+2-Hop adaptive preset.
///
/// Repulsion approximation settings (`theta`, FFT grid parameters, auto thresholds) live on
/// concrete backend types (`Exact`, `BarnesHut`, `FitFft`, `LinearFft`, `Auto2d`, `Auto3d`).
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
    /// Optional explicit base gradient descent learning rate (`None` uses `max(10.0, N / learning_rate_divisor)`).
    pub learning_rate: Option<f64>,
    /// Divisor applied to $N$ in automatic learning-rate scaling (`3.0`).
    pub learning_rate_divisor: f64,
    /// Enables per-vertex Jacobi preconditioning of the learning rate
    /// `lr_i = stage_lr / max(1.0, N * P_{i.})` (`true` by default).
    pub jacobi_precondition: bool,
    /// Momentum factor in `[0.0, 1.0)` (`0.8`).
    pub momentum: f64,
    /// Entropy softening constant $\varepsilon_r > 0$ (`0.05`).
    pub epsilon_r: f64,
    /// Radial repulsion kernel family (`FieldRepulsionKernel::Cauchy` by default).
    pub repulsion_kernel: FieldRepulsionKernel,
    /// Cosine learning-rate decay floor factor in `(0.0, 1.0]` applied during the final non-zero
    /// stage (`1.0` disables annealing, default).
    pub final_lr_floor: f64,
    /// Iteration interval between dynamic least-squares metric-anchor scale $\alpha^*$ updates
    /// (`default: 10`, clamped to `>= 1`).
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
    /// Optional C2 entropy repulsion kernel override (`None` selects the backend default).
    pub entropy_kernel: Option<EntropyKernel>,
    /// Relative tolerance on FFT grid geometry `(hx, hy, softening_sq)` for reusing cached kernel
    /// forward FFTs across steps (`0.005` by default; `0.0` disables caching).
    pub kernel_cache_tolerance: f64,
    /// Optional coarse-stage 2-hop cap per vertex for coarse-to-fine row-normalized schedules
    /// (`None` disables coarse-stage partitioning).
    pub coarse_max_2hop_per_node: Option<usize>,
    /// Deterministic explicit RNG seed (`42`).
    pub seed: u64,
}

impl Default for TsNetConfig {
    fn default() -> Self {
        Self::pure_2hop()
    }
}

impl TsNetConfig {
    /// Creates a new [`TsNetConfig`] initialized with the [`pure_2hop`](Self::pure_2hop) defaults.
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

    /// Returns the Pure 1+2-Hop node-wise adaptive Fit-tsNET preset configuration.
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
            learning_rate: None,
            learning_rate_divisor: 3.0,
            jacobi_precondition: true,
            momentum: 0.8,
            epsilon_r: 0.05,
            repulsion_kernel: FieldRepulsionKernel::Cauchy,
            final_lr_floor: 1.0,
            alpha_update_interval: 10,
            min_lambda_sum: 1e-12,
            lr_warmup_steps: 0,
            max_step_norm: None,
            adaptive_gains: false,
            entropy_kernel: None,
            kernel_cache_tolerance: 0.005,
            coarse_max_2hop_per_node: None,
            seed: 42,
        }
    }

    /// Returns the canonical Row-Normalized 1+2-Hop `RN-tsNET` preset configuration with
    /// Stage-1 learning-rate warmup (`25` steps) and step-norm safety cap (`2.0`).
    pub fn rn_tsnet() -> Self {
        Self::pure_2hop()
            .with_lr_warmup_steps(25)
            .with_max_step_norm(Some(2.0))
    }

    /// Returns the fast coarse-to-fine Row-Normalized 1+2-Hop `RN-tsNET` preset configuration
    /// (500 iterations across 3 stages `(125, 125, 250)`, `lr = N / 2`, `final_lr_floor = 0.02`,
    /// and `coarse_max_2hop_per_node = Some(64)` active on Stages 0..1).
    pub fn rn_tsnet_fast() -> Self {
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
            .with_learning_rate(None)
            .with_learning_rate_divisor(2.0)
            .with_jacobi_precondition(true)
            .with_lr_warmup_steps(25)
            .with_max_step_norm(Some(2.0))
            .with_final_lr_floor(0.02)
            .with_coarse_max_2hop_per_node(Some(64))
    }

    /// Returns the canonical 1-hop row-normalized `graph t-SNE` ($w_2 = 0$) preset configuration
    /// with Stage-1 learning-rate warmup (`25` steps) and step-norm safety cap (`2.0`).
    pub fn graph_tsne() -> Self {
        Self::rn_tsnet()
    }

    /// Returns the `L-tsNET` V1 preset configuration (two 250-iteration stages: Stage 1 with
    /// `exaggeration = 12.0, momentum = 0.5`, Stage 2 with `lambda_r = 0.6, momentum = 0.8`,
    /// base learning rate `200.0`, Jacobs adaptive gains enabled, `max_step_norm = Some(5.0)`,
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
            .with_learning_rate(Some(200.0))
            .with_jacobi_precondition(false)
            .with_adaptive_gains(true)
            .with_lr_warmup_steps(0)
            .with_max_step_norm(Some(5.0))
            .with_symmetrization(SymmetrizationMode::StandardTsne)
            .with_seed(42)
    }

    /// Zero-gravity rational screened Cauchy + coercive 1-hop + persistent metric skeleton preset.
    pub fn conformal_screened_preset(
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
            .with_final_lr_floor(0.25)
    }

    /// Zero-gravity generalized Box-Cox $\gamma$-Cauchy + coercive 1-hop + persistent metric
    /// skeleton preset.
    pub fn conformal_gamma_preset(gamma: f64, coercive_1hop: f64, lambda_metric: f64) -> Self {
        Self::conformal_screened_preset(0.35, coercive_1hop, lambda_metric)
            .with_repulsion_kernel(FieldRepulsionKernel::GeneralizedCauchy { gamma })
    }

    /// Resolves the effective base learning rate for a graph with `num_nodes` vertices:
    /// explicit `Some(lr)` or automatic $O(N)$ scaling `10.0_f64.max((num_nodes as f64) / self.learning_rate_divisor)`.
    #[inline]
    pub fn resolve_learning_rate(&self, num_nodes: usize) -> f64 {
        self.learning_rate
            .unwrap_or_else(|| 10.0_f64.max((num_nodes as f64) / self.learning_rate_divisor))
    }

    /// Computes the stability-capped learning rate for `stage` on a graph with `num_nodes`
    /// vertices using this configuration's resolved base learning rate and `momentum`.
    #[inline]
    pub fn compute_stage_lr(&self, stage: &TsNetStage, num_nodes: usize) -> f64 {
        let base_lr = self.resolve_learning_rate(num_nodes);
        compute_stage_lr(
            stage,
            num_nodes,
            base_lr,
            self.momentum,
            self.min_lambda_sum,
        )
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
        if let Some(lr) = self.learning_rate
            && (!lr.is_finite() || lr <= 0.0)
        {
            return Err(CoreError::invalid_input(format!(
                "learning_rate must be finite and > 0.0, got {lr}"
            )));
        }
        if !self.learning_rate_divisor.is_finite() || self.learning_rate_divisor <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "learning_rate_divisor must be finite and > 0.0, got {}",
                self.learning_rate_divisor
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
        if !self.kernel_cache_tolerance.is_finite() || self.kernel_cache_tolerance < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "kernel_cache_tolerance must be finite and >= 0.0, got {}",
                self.kernel_cache_tolerance
            )));
        }
        Ok(())
    }

    pub(super) fn perplexity_config(&self) -> PerplexityConfig {
        PerplexityConfig::new()
            .with_power(self.power)
            .with_sigma_iters(self.sigma_iters)
            .with_sigma_tolerance(self.sigma_tolerance)
            .with_symmetrization(self.symmetrization)
    }
}

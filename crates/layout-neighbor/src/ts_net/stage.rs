use egraph_core::{CoreError, CoreResult};

/// Hyperparameters governing a single optimization stage of [`TsNetSolver`](super::TsNetSolver).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct TsNetStage {
    /// Number of gradient descent iterations in this stage (`default: 250`).
    pub iterations: usize,
    /// Early exaggeration multiplier applied to high-dimensional probabilities $P_{ij}$ (`default: 1.0`).
    pub exaggeration: f64,
    /// Weight of the KL divergence gradient term (`default: 1.0`).
    pub lambda_kl: f64,
    /// Weight of the quadratic origin-compression gradient term (`default: 0.0`).
    pub lambda_c: f64,
    /// Weight of the repulsive entropy gradient term (`default: 0.0`).
    pub lambda_r: f64,
    /// Weight of the persistent scale-aligned metric skeleton anchor term (`default: 0.0`).
    pub lambda_metric: f64,
    /// Pseudo-Huber coercive 1-hop attraction weight (`0.0` disables, `default: 0.0`).
    pub coercive_1hop: f64,
    /// Harmonic / slack-tether linear 1-hop spring weight (`0.0` disables, `default: 0.0`).
    pub spring_1hop: f64,
    /// Optional slack-tether deadzone radius $r_0 \ge 0$ for `spring_1hop` (`default: 0.0`).
    pub spring_deadzone: f64,
    /// Optional per-stage momentum override in `[0.0, 1.0)` (`None` inherits `TsNetConfig::momentum`).
    pub momentum: Option<f64>,
    /// Whether this stage uses the coarse 2-hop subset when `coarse_max_2hop_per_node` is set
    /// (`default: false`).
    pub use_coarse_2hop: bool,
}

impl Default for TsNetStage {
    fn default() -> Self {
        Self {
            iterations: 250,
            exaggeration: 1.0,
            lambda_kl: 1.0,
            lambda_c: 0.0,
            lambda_r: 0.0,
            lambda_metric: 0.0,
            coercive_1hop: 0.0,
            spring_1hop: 0.0,
            spring_deadzone: 0.0,
            momentum: None,
            use_coarse_2hop: false,
        }
    }
}

impl TsNetStage {
    /// Creates a new [`TsNetStage`] initialized with default values.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the number of gradient descent iterations in this stage.
    pub fn with_iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    /// Sets the early exaggeration multiplier applied to high-dimensional probabilities $P_{ij}$.
    pub fn with_exaggeration(mut self, exaggeration: f64) -> Self {
        self.exaggeration = exaggeration;
        self
    }

    /// Sets the weight `lambda_kl` of the KL divergence gradient term.
    pub fn with_lambda_kl(mut self, lambda_kl: f64) -> Self {
        self.lambda_kl = lambda_kl;
        self
    }

    /// Sets the weight `lambda_c` of the origin-compression gradient term.
    pub fn with_lambda_c(mut self, lambda_c: f64) -> Self {
        self.lambda_c = lambda_c;
        self
    }

    /// Sets the weight `lambda_r` of the repulsive entropy gradient term.
    pub fn with_lambda_r(mut self, lambda_r: f64) -> Self {
        self.lambda_r = lambda_r;
        self
    }

    /// Sets the weight `lambda_metric` of the persistent scale-aligned metric skeleton term.
    pub fn with_lambda_metric(mut self, lambda_metric: f64) -> Self {
        self.lambda_metric = lambda_metric;
        self
    }

    /// Sets the Pseudo-Huber coercive 1-hop attraction weight `coercive_1hop`.
    pub fn with_coercive_1hop(mut self, coercive_1hop: f64) -> Self {
        self.coercive_1hop = coercive_1hop;
        self
    }

    /// Sets the harmonic / slack-tether linear 1-hop spring weight `spring_1hop`.
    pub fn with_spring_1hop(mut self, spring_1hop: f64) -> Self {
        self.spring_1hop = spring_1hop;
        self
    }

    /// Sets the slack-tether deadzone radius $r_0 \ge 0$ for `spring_1hop`.
    pub fn with_spring_deadzone(mut self, spring_deadzone: f64) -> Self {
        self.spring_deadzone = spring_deadzone;
        self
    }

    /// Sets an optional per-stage momentum override in `[0.0, 1.0)`.
    pub fn with_momentum(mut self, momentum: Option<f64>) -> Self {
        self.momentum = momentum;
        self
    }

    /// Returns the optional per-stage momentum override.
    #[inline]
    pub fn momentum(&self) -> Option<f64> {
        self.momentum
    }

    /// Sets whether this stage uses the coarse 2-hop subset when `coarse_max_2hop_per_node` is configured.
    pub fn with_coarse_2hop(mut self, use_coarse: bool) -> Self {
        self.use_coarse_2hop = use_coarse;
        self
    }

    /// Returns whether this stage uses the coarse 2-hop subset.
    #[inline]
    pub fn use_coarse_2hop(&self) -> bool {
        self.use_coarse_2hop
    }

    /// Validates stage weights, exaggeration multiplier, and optional momentum override.
    pub fn validate(&self) -> CoreResult<()> {
        if !self.exaggeration.is_finite() || self.exaggeration < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "stage exaggeration must be finite and >= 0.0, got {}",
                self.exaggeration
            )));
        }
        for (name, val) in [
            ("lambda_kl", self.lambda_kl),
            ("lambda_c", self.lambda_c),
            ("lambda_r", self.lambda_r),
            ("lambda_metric", self.lambda_metric),
            ("coercive_1hop", self.coercive_1hop),
            ("spring_1hop", self.spring_1hop),
            ("spring_deadzone", self.spring_deadzone),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(CoreError::invalid_input(format!(
                    "stage {name} must be finite and >= 0.0, got {val}"
                )));
            }
        }
        if let Some(m) = self.momentum
            && (!m.is_finite() || m < 0.0 || m >= 1.0)
        {
            return Err(CoreError::invalid_input(format!(
                "stage momentum must be finite and in [0.0, 1.0), got {m}"
            )));
        }
        Ok(())
    }
}

#[inline]
pub(super) fn compute_stage_lr(
    stage: &TsNetStage,
    n: usize,
    learning_rate: f64,
    momentum: f64,
    min_lambda_sum: f64,
) -> f64 {
    let eff_mom = stage.momentum.unwrap_or(momentum);
    let n_f64 = n as f64;
    let lambda_sum = (stage.lambda_kl + stage.lambda_c + stage.lambda_r).max(min_lambda_sum);
    let mut stage_lr = if stage.lambda_c > 0.0 {
        let max_stable_lr = (1.0 + eff_mom) * 0.85 * lambda_sum * n_f64 / stage.lambda_c;
        learning_rate.min(max_stable_lr)
    } else {
        learning_rate
    };
    if stage.lambda_c == 0.0 || n < 100 || stage.lambda_r > 0.0 {
        stage_lr = stage_lr.min(2.0 * n_f64);
    }
    stage_lr
}

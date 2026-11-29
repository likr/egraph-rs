use egraph_core::{CoreError, CoreResult};

pub(super) const MIN_LAMBDA_SUM: f64 = 1e-12;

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

    /// Validates stage weights and exaggeration multiplier.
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
        Ok(())
    }
}

#[inline]
pub(super) fn compute_stage_lr(
    stage: &TsNetStage,
    n: usize,
    learning_rate: f64,
    momentum: f64,
) -> f64 {
    let n_f64 = n as f64;
    let lambda_sum = (stage.lambda_kl + stage.lambda_c + stage.lambda_r).max(MIN_LAMBDA_SUM);
    let mut stage_lr = if stage.lambda_c > 0.0 {
        let max_stable_lr = (1.0 + momentum) * 0.85 * lambda_sum * n_f64 / stage.lambda_c;
        learning_rate.min(max_stable_lr)
    } else {
        learning_rate
    };
    if stage.lambda_r > 0.0 {
        let tsnet_lr_cap = 50.0_f64.min(2.0 * n_f64);
        stage_lr = stage_lr.min(tsnet_lr_cap);
    } else if stage.lambda_c == 0.0 || n < 100 {
        stage_lr = stage_lr.min(2.0 * n_f64);
    }
    stage_lr
}

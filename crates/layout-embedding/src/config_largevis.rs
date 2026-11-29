use egraph_core::{CoreError, CoreResult};

/// Configuration for single-threaded deterministic `LargeVis` graph layout
/// (`Tang et al., 2016`).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct LargeVisConfig {
    /// Total optimization epochs (`default: 200`).
    pub iterations: usize,
    /// Number of negative samples drawn per positive edge draw (`default: 5`).
    pub negative_samples: usize,
    /// Negative repulsion weight $\gamma \ge 0$ (`default: 7.0`).
    pub gamma: f64,
    /// Initial learning rate (`default: 1.0`).
    pub initial_lr: f64,
    /// Minimum learning rate floor (`default: 1e-4`).
    pub min_lr: f64,
    /// Negative-sampling degree exponent $d_j^{\alpha}$ (`default: 0.75`).
    pub degree_exponent: f64,
    /// Explicit deterministic RNG seed (`default: 42`).
    pub seed: u64,
}

impl Default for LargeVisConfig {
    fn default() -> Self {
        Self {
            iterations: 200,
            negative_samples: 5,
            gamma: 7.0,
            initial_lr: 1.0,
            min_lr: 1e-4,
            degree_exponent: 0.75,
            seed: 42,
        }
    }
}

impl LargeVisConfig {
    /// Creates a new [`LargeVisConfig`] initialized with default values.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the total optimization epochs `iterations`.
    #[inline]
    pub fn with_iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    /// Sets the number of negative samples per positive edge draw `negative_samples`.
    #[inline]
    pub fn with_negative_samples(mut self, negative_samples: usize) -> Self {
        self.negative_samples = negative_samples;
        self
    }

    /// Sets the negative repulsion weight `gamma`.
    #[inline]
    pub fn with_gamma(mut self, gamma: f64) -> Self {
        self.gamma = gamma;
        self
    }

    /// Sets the initial learning rate `initial_lr`.
    #[inline]
    pub fn with_initial_lr(mut self, initial_lr: f64) -> Self {
        self.initial_lr = initial_lr;
        self
    }

    /// Sets the minimum learning rate floor `min_lr`.
    #[inline]
    pub fn with_min_lr(mut self, min_lr: f64) -> Self {
        self.min_lr = min_lr;
        self
    }

    /// Sets the negative-sampling degree exponent `degree_exponent`.
    #[inline]
    pub fn with_degree_exponent(mut self, degree_exponent: f64) -> Self {
        self.degree_exponent = degree_exponent;
        self
    }

    /// Sets the deterministic RNG seed `seed`.
    #[inline]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Validates all `LargeVisConfig` hyperparameters.
    pub fn validate(&self) -> CoreResult<()> {
        if !self.gamma.is_finite() {
            return Err(CoreError::non_finite("LargeVisConfig::gamma"));
        }
        if self.gamma < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "LargeVisConfig::gamma must be >= 0, got {}",
                self.gamma
            )));
        }
        if !self.initial_lr.is_finite() {
            return Err(CoreError::non_finite("LargeVisConfig::initial_lr"));
        }
        if self.initial_lr <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "LargeVisConfig::initial_lr must be > 0, got {}",
                self.initial_lr
            )));
        }
        if !self.min_lr.is_finite() {
            return Err(CoreError::non_finite("LargeVisConfig::min_lr"));
        }
        if self.min_lr < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "LargeVisConfig::min_lr must be >= 0, got {}",
                self.min_lr
            )));
        }
        if self.min_lr > self.initial_lr {
            return Err(CoreError::invalid_input(format!(
                "LargeVisConfig::min_lr ({}) must be <= initial_lr ({})",
                self.min_lr, self.initial_lr
            )));
        }
        if !self.degree_exponent.is_finite() {
            return Err(CoreError::non_finite("LargeVisConfig::degree_exponent"));
        }
        if self.degree_exponent < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "LargeVisConfig::degree_exponent must be >= 0, got {}",
                self.degree_exponent
            )));
        }
        Ok(())
    }
}

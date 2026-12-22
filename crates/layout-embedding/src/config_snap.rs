use egraph_core::{CoreError, CoreResult};

/// Configuration for compact-memory edge-incident negative sampling `SNAP-tFDP`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct SnapTFdpConfig {
    /// Total optimization iterations (`default: 200`).
    pub iterations: usize,
    /// Uniform random negative samples drawn per undirected edge per iteration (`default: 3`).
    pub negatives_per_edge: usize,
    /// Initial learning rate (`default: 1.0`).
    pub learning_rate: f64,
    /// Bounded $t$-FDP edge attraction scale (`default: 1.0`).
    pub alpha: f64,
    /// Student-$t$ repulsion multiplier (`default: 1.0`).
    pub repulsion_scale: f64,
    /// Initial repulsion annealing weight $\rho(0)$ (`default: 1.0`).
    pub rho_start: f64,
    /// Final repulsion annealing weight $\rho(1)$ (`default: 0.35`).
    pub rho_end: f64,
    /// Exponent $p > 0$ for $\rho(t) = \rho_{\mathrm{start}} + (\rho_{\mathrm{end}} - \rho_{\mathrm{start}}) t^p$ (`default: 1.0`).
    pub rho_power: f64,
    /// Degree-attenuation exponent $\beta \ge 0$ scaling edge attraction by $(d_u d_v)^{-\beta}$ (`default: 0.0`).
    pub degree_beta: f64,
    /// Whether edge attraction uses bounded $8/(1+d^2)$ (`true`) or legacy unbounded $1 + 8/(1+d^2)$ (`false`) (`default: true`).
    pub bounded_attraction: bool,
    /// Explicit deterministic RNG seed (`default: 42`).
    pub seed: u64,
    /// Maximum attractive step coefficient per edge (`default: 0.49`).
    pub max_attr_step: f64,
    /// Maximum repulsive step coefficient per negative sample (`default: 0.5`).
    pub max_rep_step: f64,
}

impl Default for SnapTFdpConfig {
    fn default() -> Self {
        Self {
            iterations: 200,
            negatives_per_edge: 3,
            learning_rate: 1.0,
            alpha: 1.0,
            repulsion_scale: 1.0,
            rho_start: 1.0,
            rho_end: 0.35,
            rho_power: 1.0,
            degree_beta: 0.0,
            bounded_attraction: true,
            seed: 42,
            max_attr_step: 0.49,
            max_rep_step: 0.5,
        }
    }
}

impl SnapTFdpConfig {
    /// Creates a new [`SnapTFdpConfig`] initialized with default values.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the total optimization iterations `iterations`.
    #[inline]
    pub fn with_iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    /// Sets the uniform random negative sample budget per edge `negatives_per_edge`.
    #[inline]
    pub fn with_negatives_per_edge(mut self, negatives_per_edge: usize) -> Self {
        self.negatives_per_edge = negatives_per_edge;
        self
    }

    /// Sets the initial learning rate `learning_rate`.
    #[inline]
    pub fn with_learning_rate(mut self, learning_rate: f64) -> Self {
        self.learning_rate = learning_rate;
        self
    }

    /// Sets the bounded $t$-FDP edge attraction scale `alpha`.
    #[inline]
    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    /// Sets the Student-$t$ repulsion multiplier `repulsion_scale`.
    #[inline]
    pub fn with_repulsion_scale(mut self, repulsion_scale: f64) -> Self {
        self.repulsion_scale = repulsion_scale;
        self
    }

    /// Sets the initial repulsion annealing weight `rho_start`.
    #[inline]
    pub fn with_rho_start(mut self, rho_start: f64) -> Self {
        self.rho_start = rho_start;
        self
    }

    /// Sets the final repulsion annealing weight `rho_end`.
    #[inline]
    pub fn with_rho_end(mut self, rho_end: f64) -> Self {
        self.rho_end = rho_end;
        self
    }

    /// Sets the annealing exponent `rho_power`.
    #[inline]
    pub fn with_rho_power(mut self, rho_power: f64) -> Self {
        self.rho_power = rho_power;
        self
    }

    /// Sets the degree-attenuation exponent `degree_beta`.
    #[inline]
    pub fn with_degree_beta(mut self, degree_beta: f64) -> Self {
        self.degree_beta = degree_beta;
        self
    }

    /// Sets whether bounded edge attraction (`8 / (1 + d^2)`) is used (`bounded_attraction`).
    #[inline]
    pub fn with_bounded_attraction(mut self, bounded_attraction: bool) -> Self {
        self.bounded_attraction = bounded_attraction;
        self
    }

    /// Sets the deterministic RNG seed `seed`.
    #[inline]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Sets the maximum attractive step coefficient `max_attr_step > 0.0`.
    #[inline]
    pub fn with_max_attr_step(mut self, max_attr_step: f64) -> Self {
        self.max_attr_step = max_attr_step;
        self
    }

    /// Sets the maximum repulsive step coefficient `max_rep_step > 0.0`.
    #[inline]
    pub fn with_max_rep_step(mut self, max_rep_step: f64) -> Self {
        self.max_rep_step = max_rep_step;
        self
    }

    /// Validates all `SNAP-tFDP` hyperparameters.
    pub fn validate(&self) -> CoreResult<()> {
        if !self.learning_rate.is_finite() {
            return Err(CoreError::non_finite("SnapTFdpConfig::learning_rate"));
        }
        if self.learning_rate <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "SnapTFdpConfig::learning_rate must be > 0, got {}",
                self.learning_rate
            )));
        }
        for (ctx, val) in [
            ("SnapTFdpConfig::alpha", self.alpha),
            ("SnapTFdpConfig::repulsion_scale", self.repulsion_scale),
            ("SnapTFdpConfig::rho_start", self.rho_start),
            ("SnapTFdpConfig::rho_end", self.rho_end),
        ] {
            if !val.is_finite() {
                return Err(CoreError::non_finite(ctx));
            }
            if val < 0.0 {
                return Err(CoreError::invalid_input(format!(
                    "{ctx} must be >= 0, got {val}"
                )));
            }
        }
        if !self.rho_power.is_finite() {
            return Err(CoreError::non_finite("SnapTFdpConfig::rho_power"));
        }
        if self.rho_power <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "SnapTFdpConfig::rho_power must be > 0, got {}",
                self.rho_power
            )));
        }
        if !self.degree_beta.is_finite() {
            return Err(CoreError::non_finite("SnapTFdpConfig::degree_beta"));
        }
        if self.degree_beta < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "SnapTFdpConfig::degree_beta must be >= 0, got {}",
                self.degree_beta
            )));
        }
        for (ctx, val) in [
            ("SnapTFdpConfig::max_attr_step", self.max_attr_step),
            ("SnapTFdpConfig::max_rep_step", self.max_rep_step),
        ] {
            if !val.is_finite() {
                return Err(CoreError::non_finite(ctx));
            }
            if val <= 0.0 {
                return Err(CoreError::invalid_input(format!(
                    "{ctx} must be > 0.0, got {val}"
                )));
            }
        }
        Ok(())
    }
}

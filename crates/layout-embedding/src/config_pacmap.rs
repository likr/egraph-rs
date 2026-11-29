use egraph_core::{CoreError, CoreResult};

/// Configuration for 3-tier `PaCMAP-Graph` layout optimization.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct PacmapGraphConfig {
    /// Target number of Near (`NB`) 1+2-hop neighbors per vertex (`default: 10`).
    pub n_neighbors: usize,
    /// Ratio of Mid-Near (`MN`) pairs relative to `n_neighbors` (`default: 0.5`).
    pub mn_ratio: f64,
    /// Ratio of Further (`FP`) repulsive pairs relative to `n_neighbors` (`default: 2.0`).
    pub fp_ratio: f64,
    /// Phase iteration counts `[phase1, phase2, phase3]` (`default: [100, 100, 250]`).
    ///
    /// - Phase 1: global unfolding, $w_{\mathrm{MN}}: 1000 \to 3$.
    /// - Phase 2: scaffold locking, $w = (3, 3, 1)$.
    /// - Phase 3: local refinement, $w = (1, 0, 1)$.
    pub phase_iterations: [usize; 3],
    /// Adam optimizer learning rate (`default: 1.0`).
    pub learning_rate: f64,
    /// Explicit deterministic RNG seed (`default: 42`).
    pub seed: u64,
    /// Retain all 1-hop edges even on vertices with degree > `n_neighbors` (`default: false`).
    pub keep_all_1hop: bool,
    /// Optional per-node cap on selected 1-hop neighbors (`None` = uncapped when `keep_all_1hop`,
    /// `Some(k)` = at most `k` 1-hop neighbors per vertex). Must be `>= 1` when `Some` (`default: None`).
    pub max_1hop_per_node: Option<usize>,
    /// Degree-attenuation exponent $\beta \ge 0$ scaling `NB` attraction by $(d_u d_v)^{-\beta}$
    /// (`default: 0.0`, disabled).
    pub degree_weight_beta: f64,
    /// Number of internal BFS landmarks when external landmarks are omitted (`default: 16`, must be `>= 1`).
    pub num_landmarks: usize,
    /// Adam first-moment decay factor $\beta_1 \in [0.0, 1.0)$ (`default: 0.9`).
    pub adam_beta1: f64,
    /// Adam second-moment decay factor $\beta_2 \in [0.0, 1.0)$ (`default: 0.999`).
    pub adam_beta2: f64,
    /// Adam numerical stability constant $\varepsilon > 0.0$ (`default: 1e-7`).
    pub adam_eps: f64,
}

impl Default for PacmapGraphConfig {
    fn default() -> Self {
        Self {
            n_neighbors: 10,
            mn_ratio: 0.5,
            fp_ratio: 2.0,
            phase_iterations: [100, 100, 250],
            learning_rate: 1.0,
            seed: 42,
            keep_all_1hop: false,
            max_1hop_per_node: None,
            degree_weight_beta: 0.0,
            num_landmarks: 16,
            adam_beta1: 0.9,
            adam_beta2: 0.999,
            adam_eps: 1e-7,
        }
    }
}

impl PacmapGraphConfig {
    /// Creates a new [`PacmapGraphConfig`] initialized with default values.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the target number of Near (`NB`) neighbors per vertex `n_neighbors`.
    #[inline]
    pub fn with_n_neighbors(mut self, n_neighbors: usize) -> Self {
        self.n_neighbors = n_neighbors;
        self
    }

    /// Sets the ratio of Mid-Near (`MN`) pairs `mn_ratio`.
    #[inline]
    pub fn with_mn_ratio(mut self, mn_ratio: f64) -> Self {
        self.mn_ratio = mn_ratio;
        self
    }

    /// Sets the ratio of Further (`FP`) repulsive pairs `fp_ratio`.
    #[inline]
    pub fn with_fp_ratio(mut self, fp_ratio: f64) -> Self {
        self.fp_ratio = fp_ratio;
        self
    }

    /// Sets the 3-phase iteration counts `[phase1, phase2, phase3]`.
    #[inline]
    pub fn with_phase_iterations(mut self, phase_iterations: [usize; 3]) -> Self {
        self.phase_iterations = phase_iterations;
        self
    }

    /// Sets the Adam learning rate `learning_rate`.
    #[inline]
    pub fn with_learning_rate(mut self, learning_rate: f64) -> Self {
        self.learning_rate = learning_rate;
        self
    }

    /// Sets the deterministic RNG seed `seed`.
    #[inline]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Sets whether all 1-hop edges are retained (`keep_all_1hop`).
    #[inline]
    pub fn with_keep_all_1hop(mut self, keep_all_1hop: bool) -> Self {
        self.keep_all_1hop = keep_all_1hop;
        self
    }

    /// Sets the optional per-node cap on selected 1-hop neighbors `max_1hop_per_node`.
    #[inline]
    pub fn with_max_1hop_per_node(mut self, max_1hop_per_node: Option<usize>) -> Self {
        self.max_1hop_per_node = max_1hop_per_node;
        self
    }

    /// Sets the degree-attenuation exponent `degree_weight_beta`.
    #[inline]
    pub fn with_degree_weight_beta(mut self, degree_weight_beta: f64) -> Self {
        self.degree_weight_beta = degree_weight_beta;
        self
    }

    /// Sets the number of internal BFS landmarks `num_landmarks`.
    #[inline]
    pub fn with_num_landmarks(mut self, num_landmarks: usize) -> Self {
        self.num_landmarks = num_landmarks;
        self
    }

    /// Sets the Adam first-moment decay factor `adam_beta1` in `[0.0, 1.0)`.
    #[inline]
    pub fn with_adam_beta1(mut self, adam_beta1: f64) -> Self {
        self.adam_beta1 = adam_beta1;
        self
    }

    /// Sets the Adam second-moment decay factor `adam_beta2` in `[0.0, 1.0)`.
    #[inline]
    pub fn with_adam_beta2(mut self, adam_beta2: f64) -> Self {
        self.adam_beta2 = adam_beta2;
        self
    }

    /// Sets the Adam numerical stability constant `adam_eps > 0.0`.
    #[inline]
    pub fn with_adam_eps(mut self, adam_eps: f64) -> Self {
        self.adam_eps = adam_eps;
        self
    }

    /// Returns the total scheduled iterations across all three phases.
    #[inline]
    pub fn total_iterations(&self) -> usize {
        self.phase_iterations[0] + self.phase_iterations[1] + self.phase_iterations[2]
    }

    /// Validates all `PaCMAP-Graph` hyperparameters.
    pub fn validate(&self) -> CoreResult<()> {
        if self.n_neighbors == 0 {
            return Err(CoreError::invalid_input(
                "PacmapGraphConfig::n_neighbors must be >= 1",
            ));
        }
        if self.num_landmarks == 0 {
            return Err(CoreError::invalid_input(
                "PacmapGraphConfig::num_landmarks must be >= 1",
            ));
        }
        if self.max_1hop_per_node == Some(0) {
            return Err(CoreError::invalid_input(
                "PacmapGraphConfig::max_1hop_per_node must be >= 1",
            ));
        }
        if !self.degree_weight_beta.is_finite() {
            return Err(CoreError::non_finite(
                "PacmapGraphConfig::degree_weight_beta",
            ));
        }
        if self.degree_weight_beta < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "PacmapGraphConfig::degree_weight_beta must be >= 0, got {}",
                self.degree_weight_beta
            )));
        }
        for (ctx, val) in [
            ("PacmapGraphConfig::mn_ratio", self.mn_ratio),
            ("PacmapGraphConfig::fp_ratio", self.fp_ratio),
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
        if !self.learning_rate.is_finite() {
            return Err(CoreError::non_finite("PacmapGraphConfig::learning_rate"));
        }
        if self.learning_rate <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "PacmapGraphConfig::learning_rate must be > 0, got {}",
                self.learning_rate
            )));
        }
        for (ctx, val) in [
            ("PacmapGraphConfig::adam_beta1", self.adam_beta1),
            ("PacmapGraphConfig::adam_beta2", self.adam_beta2),
        ] {
            if !val.is_finite() {
                return Err(CoreError::non_finite(ctx));
            }
            if !(0.0..1.0).contains(&val) {
                return Err(CoreError::invalid_input(format!(
                    "{ctx} must be in [0.0, 1.0), got {val}"
                )));
            }
        }
        if !self.adam_eps.is_finite() {
            return Err(CoreError::non_finite("PacmapGraphConfig::adam_eps"));
        }
        if self.adam_eps <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "PacmapGraphConfig::adam_eps must be > 0.0, got {}",
                self.adam_eps
            )));
        }
        let _ = self.phase_iterations[0]
            .checked_add(self.phase_iterations[1])
            .and_then(|s| s.checked_add(self.phase_iterations[2]))
            .ok_or_else(|| {
                CoreError::invalid_input("PacmapGraphConfig total iterations overflow")
            })?;
        Ok(())
    }
}

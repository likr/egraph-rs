use egraph_core::{CoreError, CoreResult};

/// Contrastive loss objective family for [`super::GraphCneSolver`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum GraphCneObjective {
    /// InfoNCE contrastive objective with Cauchy kernel (`Böhm et al., 2025`, `default`).
    #[default]
    InfoNce,
    /// Negative-sampled t-SNE objective on the attraction-repulsion spectrum (`Böhm et al., 2022`).
    NegTSne,
}

/// Configuration for `Graph-CNE` contrastive neighbor embedding (`Böhm et al., 2025`).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct GraphCneConfig {
    /// Contrastive loss objective (`default: GraphCneObjective::InfoNce`).
    pub objective: GraphCneObjective,
    /// Number of uniform negative samples drawn per positive edge draw (`default: 5`).
    pub negative_samples: usize,
    /// Total optimization epochs (`default: 400`).
    pub iterations: usize,
    /// Initial learning rate (`default: 1.0`).
    pub initial_lr: f64,
    /// Minimum learning rate floor (`default: 1e-4`).
    pub min_lr: f64,
    /// Repulsion scaling weight $\rho \ge 0$ (`default: 1.0`).
    pub repulsion_weight: f64,
    /// Apply row-normalized symmetrization $P = (D^{-1}A + A^T D^{-1})/(2N)$ (`default: true`).
    pub row_normalize: bool,
    /// Explicit deterministic RNG seed (`default: 42`).
    pub seed: u64,
}

impl Default for GraphCneConfig {
    fn default() -> Self {
        Self {
            objective: GraphCneObjective::InfoNce,
            negative_samples: 5,
            iterations: 400,
            initial_lr: 1.0,
            min_lr: 1e-4,
            repulsion_weight: 1.0,
            row_normalize: true,
            seed: 42,
        }
    }
}

impl GraphCneConfig {
    /// Creates a new [`GraphCneConfig`] initialized with default values (`InfoNce`, `repulsion_weight = 1.0`).
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a [`GraphCneConfig`] preset for [`GraphCneObjective::NegTSne`] with
    /// `repulsion_weight = 2.0`, strictly exceeding the symmetric $K_N$ collapse threshold
    /// $(1 - N^{-m})^{-1}$ for $N \ge 2, m \ge 2$.
    #[inline]
    pub fn neg_tsne() -> Self {
        Self::default()
            .with_objective(GraphCneObjective::NegTSne)
            .with_repulsion_weight(2.0)
    }

    /// Returns the minimum repulsion weight $\rho_{\mathrm{crit}} = (1 - N^{-m})^{-1}$ required
    /// for non-collapsing symmetric [`GraphCneObjective::NegTSne`] equilibrium on a clique $K_N$
    /// with `negative_samples = m` (`N >= 2, m >= 1`).
    #[inline]
    pub fn min_neg_tsne_repulsion_weight(num_nodes: usize, negative_samples: usize) -> f64 {
        if num_nodes <= 1 || negative_samples == 0 {
            return f64::INFINITY;
        }
        let n_pow = (num_nodes as f64).powi(-(negative_samples.min(i32::MAX as usize) as i32));
        1.0 / (1.0 - n_pow)
    }

    /// Sets the contrastive loss `objective`.
    #[inline]
    pub fn with_objective(mut self, objective: GraphCneObjective) -> Self {
        self.objective = objective;
        self
    }

    /// Sets the number of uniform negative samples per positive edge draw `negative_samples`.
    #[inline]
    pub fn with_negative_samples(mut self, negative_samples: usize) -> Self {
        self.negative_samples = negative_samples;
        self
    }

    /// Sets the total optimization epochs `iterations`.
    #[inline]
    pub fn with_iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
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

    /// Sets the repulsion scaling weight `repulsion_weight`.
    #[inline]
    pub fn with_repulsion_weight(mut self, repulsion_weight: f64) -> Self {
        self.repulsion_weight = repulsion_weight;
        self
    }

    /// Sets whether row-normalized symmetrization is applied (`row_normalize`).
    #[inline]
    pub fn with_row_normalize(mut self, row_normalize: bool) -> Self {
        self.row_normalize = row_normalize;
        self
    }

    /// Sets the deterministic RNG seed `seed`.
    #[inline]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Validates all `GraphCneConfig` hyperparameters.
    pub fn validate(&self) -> CoreResult<()> {
        if !self.initial_lr.is_finite() {
            return Err(CoreError::non_finite("GraphCneConfig::initial_lr"));
        }
        if self.initial_lr <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "GraphCneConfig::initial_lr must be > 0, got {}",
                self.initial_lr
            )));
        }
        if !self.min_lr.is_finite() {
            return Err(CoreError::non_finite("GraphCneConfig::min_lr"));
        }
        if self.min_lr < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "GraphCneConfig::min_lr must be >= 0, got {}",
                self.min_lr
            )));
        }
        if self.min_lr > self.initial_lr {
            return Err(CoreError::invalid_input(format!(
                "GraphCneConfig::min_lr ({}) must be <= initial_lr ({})",
                self.min_lr, self.initial_lr
            )));
        }
        if !self.repulsion_weight.is_finite() {
            return Err(CoreError::non_finite("GraphCneConfig::repulsion_weight"));
        }
        if self.repulsion_weight < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "GraphCneConfig::repulsion_weight must be >= 0, got {}",
                self.repulsion_weight
            )));
        }
        Ok(())
    }
}

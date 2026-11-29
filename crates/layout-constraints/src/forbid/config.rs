use egraph_core::{CoreError, CoreResult};

/// Algorithm variant for [`super::ForbidOverlapRemoval`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ForbidVariant {
    /// Original FORBID: scales current adjusted layout `X'` across binary-search passes.
    Forbid,
    /// `FORBID'`: resets each binary-search pass by scaling the initial layout `X`.
    ForbidPrime,
    /// Sparse FORBID: combines `StaticKdTree` `sparse_k`-NN pairs with all active overlaps $\mathcal{O}(X')$.
    #[default]
    SparseForbid,
}

/// Hyperparameters for [`super::ForbidOverlapRemoval`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct ForbidConfig {
    /// FORBID variant (`default: ForbidVariant::SparseForbid`).
    pub variant: ForbidVariant,
    /// Maximum number of binary-search scaling iterations (`default: 20`).
    pub max_scale_iters: usize,
    /// Maximum SGD2 iterations per scaling pass (`default: 30`).
    pub sgd_iterations: usize,
    /// Number of nearest neighbors per node in [`ForbidVariant::SparseForbid`] (`default: 30`).
    pub sparse_k: usize,
    /// Exponent multiplier $k$ in overlap pair weights $\delta_{ij}^{k \alpha}$ ($\alpha = -2$, `default: 1.0`).
    pub overlap_weight_k: f64,
    /// Binary-search stopping width `up_scale - low_scale <= scale_step` (`default: 0.1`).
    pub scale_step: f64,
    /// Extra minimum clearance added between rectangle borders (`default: 0.0`).
    pub padding: f64,
    /// Explicit deterministic seed for coincident perturbation and SGD shuffling (`default: 42`).
    pub seed: u64,
    /// Minimum edge distance floor when computing original-layout spring weights (`default: 1e-9`).
    pub min_edge_dist: f64,
    /// Minimum target distance floor for active overlapping pairs (`default: 1e-6`).
    pub min_target_dist: f64,
    /// Minimum step-size factor $\varepsilon$ in the SGD2 exponential schedule (`default: 0.01`).
    pub sgd2_eps: f64,
}

impl Default for ForbidConfig {
    fn default() -> Self {
        Self {
            variant: ForbidVariant::SparseForbid,
            max_scale_iters: 20,
            sgd_iterations: 30,
            sparse_k: 30,
            overlap_weight_k: 1.0,
            scale_step: 0.1,
            padding: 0.0,
            seed: 42,
            min_edge_dist: 1e-9,
            min_target_dist: 1e-6,
            sgd2_eps: 0.01,
        }
    }
}

impl ForbidConfig {
    /// Creates a new [`ForbidConfig`] initialized with default values.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the FORBID variant.
    pub fn with_variant(mut self, variant: ForbidVariant) -> Self {
        self.variant = variant;
        self
    }

    /// Sets the maximum number of binary-search scaling iterations.
    pub fn with_max_scale_iters(mut self, max_scale_iters: usize) -> Self {
        self.max_scale_iters = max_scale_iters;
        self
    }

    /// Sets the maximum SGD2 iterations per scaling pass.
    pub fn with_sgd_iterations(mut self, sgd_iterations: usize) -> Self {
        self.sgd_iterations = sgd_iterations;
        self
    }

    /// Sets the number of nearest neighbors per node in [`ForbidVariant::SparseForbid`].
    pub fn with_sparse_k(mut self, sparse_k: usize) -> Self {
        self.sparse_k = sparse_k;
        self
    }

    /// Sets the exponent multiplier $k$ in overlap pair weights.
    pub fn with_overlap_weight_k(mut self, overlap_weight_k: f64) -> Self {
        self.overlap_weight_k = overlap_weight_k;
        self
    }

    /// Sets the binary-search stopping width `scale_step`.
    pub fn with_scale_step(mut self, scale_step: f64) -> Self {
        self.scale_step = scale_step;
        self
    }

    /// Sets the extra minimum clearance added between rectangle borders.
    pub fn with_padding(mut self, padding: f64) -> Self {
        self.padding = padding;
        self
    }

    /// Sets the explicit deterministic seed for coincident perturbation and SGD shuffling.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Sets the minimum edge distance floor `min_edge_dist`.
    pub fn with_min_edge_dist(mut self, min_edge_dist: f64) -> Self {
        self.min_edge_dist = min_edge_dist;
        self
    }

    /// Sets the minimum target distance floor `min_target_dist`.
    pub fn with_min_target_dist(mut self, min_target_dist: f64) -> Self {
        self.min_target_dist = min_target_dist;
        self
    }

    /// Sets the minimum step-size factor `sgd2_eps`.
    pub fn with_sgd2_eps(mut self, sgd2_eps: f64) -> Self {
        self.sgd2_eps = sgd2_eps;
        self
    }

    /// Validates all FORBID configuration parameters.
    pub fn validate(&self) -> CoreResult<()> {
        if !self.overlap_weight_k.is_finite() {
            return Err(CoreError::non_finite("ForbidConfig::overlap_weight_k"));
        }
        if !self.scale_step.is_finite() {
            return Err(CoreError::non_finite("ForbidConfig::scale_step"));
        }
        if self.scale_step <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "ForbidConfig::scale_step must be > 0.0, got {}",
                self.scale_step
            )));
        }
        if !self.padding.is_finite() {
            return Err(CoreError::non_finite("ForbidConfig::padding"));
        }
        if self.padding < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "ForbidConfig::padding must be >= 0.0, got {}",
                self.padding
            )));
        }
        if !self.min_edge_dist.is_finite() {
            return Err(CoreError::non_finite("ForbidConfig::min_edge_dist"));
        }
        if self.min_edge_dist <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "ForbidConfig::min_edge_dist must be > 0.0, got {}",
                self.min_edge_dist
            )));
        }
        if !self.min_target_dist.is_finite() {
            return Err(CoreError::non_finite("ForbidConfig::min_target_dist"));
        }
        if self.min_target_dist <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "ForbidConfig::min_target_dist must be > 0.0, got {}",
                self.min_target_dist
            )));
        }
        if !self.sgd2_eps.is_finite() {
            return Err(CoreError::non_finite("ForbidConfig::sgd2_eps"));
        }
        if self.sgd2_eps <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "ForbidConfig::sgd2_eps must be > 0.0, got {}",
                self.sgd2_eps
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct SgdPairItem {
    pub(super) u: u32,
    pub(super) v: u32,
    pub(super) d: f64,
    pub(super) w: f64,
    pub(super) is_overlap: bool,
}

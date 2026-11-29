use egraph_core::{CoreError, CoreResult};

/// Hyperparameters for [`super::GTreeOverlapRemoval`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct GTreeConfig {
    /// Maximum number of outer GTree iterations (`default: 20`).
    pub max_iterations: usize,
    /// Extra minimum clearance added between rectangle borders (`default: 0.0`).
    pub padding: f64,
    /// Optional compact per-step expansion cap $t_{\max} > 1.0$ (`default: None`).
    pub compact_t_max: Option<f64>,
    /// Explicit deterministic seed used for coincident-point jitter (`default: 42`).
    pub seed: u64,
    /// Minimum pairwise distance threshold for coincident-point jitter (`default: 1e-9`).
    pub min_edge_dist: f64,
    /// Maximum Stage-2 sweep-MST cleanup rounds after reaching `max_iterations` (`default: 32`).
    pub max_stage2_final_iters: usize,
}

impl Default for GTreeConfig {
    fn default() -> Self {
        Self {
            max_iterations: 20,
            padding: 0.0,
            compact_t_max: None,
            seed: 42,
            min_edge_dist: 1e-9,
            max_stage2_final_iters: 32,
        }
    }
}

impl GTreeConfig {
    /// Creates a new [`GTreeConfig`] initialized with default values.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the maximum number of outer GTree iterations.
    pub fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Sets the extra minimum clearance added between rectangle borders.
    pub fn with_padding(mut self, padding: f64) -> Self {
        self.padding = padding;
        self
    }

    /// Sets the optional compact per-step expansion cap $t_{\max} > 1.0$.
    pub fn with_compact_t_max(mut self, compact_t_max: Option<f64>) -> Self {
        self.compact_t_max = compact_t_max;
        self
    }

    /// Sets the explicit deterministic seed used for coincident-point jitter.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Sets the minimum pairwise distance threshold for coincident-point jitter.
    pub fn with_min_edge_dist(mut self, min_edge_dist: f64) -> Self {
        self.min_edge_dist = min_edge_dist;
        self
    }

    /// Sets the maximum Stage-2 sweep-MST cleanup rounds after reaching `max_iterations`.
    pub fn with_max_stage2_final_iters(mut self, max_stage2_final_iters: usize) -> Self {
        self.max_stage2_final_iters = max_stage2_final_iters;
        self
    }

    /// Validates all GTree configuration parameters.
    pub fn validate(&self) -> CoreResult<()> {
        if !self.padding.is_finite() {
            return Err(CoreError::non_finite("GTreeConfig::padding"));
        }
        if self.padding < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "GTreeConfig::padding must be >= 0.0, got {}",
                self.padding
            )));
        }
        if let Some(t_max) = self.compact_t_max {
            if !t_max.is_finite() {
                return Err(CoreError::non_finite("GTreeConfig::compact_t_max"));
            }
            if t_max <= 1.0 {
                return Err(CoreError::invalid_input(format!(
                    "GTreeConfig::compact_t_max must be > 1.0, got {t_max}"
                )));
            }
        }
        if !self.min_edge_dist.is_finite() {
            return Err(CoreError::non_finite("GTreeConfig::min_edge_dist"));
        }
        if self.min_edge_dist < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "GTreeConfig::min_edge_dist must be >= 0.0, got {}",
                self.min_edge_dist
            )));
        }
        Ok(())
    }
}

use egraph_core::{CoreError, CoreResult};

/// Hyperparameters for [`super::PrismOverlapRemoval`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct PrismConfig {
    /// Maximum number of PRISM proximity-stress rounds (`default: 50`).
    pub max_iterations: usize,
    /// Maximum per-round edge expansion factor $s_{\max} > 1.0$ (`default: 1.5`).
    pub max_scale_factor: f64,
    /// Maximum inner PCG iterations per linear solve (`default: 80`).
    pub cg_max_iters: usize,
    /// Relative residual tolerance for inner PCG (`default: 1e-3`).
    pub cg_tolerance: f64,
    /// Extra minimum clearance added between rectangle borders (`default: 0.0`).
    pub padding: f64,
    /// Explicit deterministic seed used for coincident-point jitter (`default: 42`).
    pub seed: u64,
    /// Minimum pairwise distance threshold below which nodes are jittered or unit-separated (`default: 1e-9`).
    pub min_edge_dist: f64,
    /// Minimum target distance floor when computing PRISM spring weights $1 / d_{\mathrm{eff}}^2$ (`default: 1e-6`).
    pub min_weight_dist: f64,
    /// Number of inner majorization iterations per PRISM round (`default: 1`).
    pub inner_majorization_iters: usize,
    /// Multiplicative weight boost applied to actively overlapping node pairs (`default: 16.0`).
    pub overlap_weight_boost: f64,
    /// Symmetric SSOR relaxation parameter $\omega \in (0.0, 2.0)$ (`default: 1.2`).
    pub ssor_omega: f64,
    /// Minimum target distance ratio relative to node extent for overlapping pairs (`default: 1e-4`).
    pub overlap_micro_dist_ratio: f64,
    /// Consecutive rounds without overlap reduction before deterministic QPSC fallback (`default: 8`).
    pub stall_no_improve_streak: usize,
}

impl Default for PrismConfig {
    fn default() -> Self {
        Self {
            max_iterations: 50,
            max_scale_factor: 1.5,
            cg_max_iters: 80,
            cg_tolerance: 1e-3,
            padding: 0.0,
            seed: 42,
            min_edge_dist: 1e-9,
            min_weight_dist: 1e-6,
            inner_majorization_iters: 1,
            overlap_weight_boost: 16.0,
            ssor_omega: 1.2,
            overlap_micro_dist_ratio: 1e-4,
            stall_no_improve_streak: 8,
        }
    }
}

impl PrismConfig {
    /// Creates a new [`PrismConfig`] initialized with default values.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the maximum number of PRISM proximity-stress rounds.
    pub fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Sets the maximum per-round edge expansion factor $s_{\max} > 1.0$.
    pub fn with_max_scale_factor(mut self, max_scale_factor: f64) -> Self {
        self.max_scale_factor = max_scale_factor;
        self
    }

    /// Sets the maximum inner PCG iterations per linear solve.
    pub fn with_cg_max_iters(mut self, cg_max_iters: usize) -> Self {
        self.cg_max_iters = cg_max_iters;
        self
    }

    /// Sets the relative residual tolerance for inner PCG.
    pub fn with_cg_tolerance(mut self, cg_tolerance: f64) -> Self {
        self.cg_tolerance = cg_tolerance;
        self
    }

    /// Sets the extra minimum clearance added between rectangle borders.
    pub fn with_padding(mut self, padding: f64) -> Self {
        self.padding = padding;
        self
    }

    /// Sets the explicit deterministic seed used for coincident-point jitter.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Sets the minimum pairwise edge distance threshold `min_edge_dist`.
    pub fn with_min_edge_dist(mut self, min_edge_dist: f64) -> Self {
        self.min_edge_dist = min_edge_dist;
        self
    }

    /// Sets the minimum spring-weight distance floor `min_weight_dist`.
    pub fn with_min_weight_dist(mut self, min_weight_dist: f64) -> Self {
        self.min_weight_dist = min_weight_dist;
        self
    }

    /// Sets the number of inner majorization iterations per round.
    pub fn with_inner_majorization_iters(mut self, inner_majorization_iters: usize) -> Self {
        self.inner_majorization_iters = inner_majorization_iters;
        self
    }

    /// Sets the multiplicative weight boost for overlapping pairs.
    pub fn with_overlap_weight_boost(mut self, overlap_weight_boost: f64) -> Self {
        self.overlap_weight_boost = overlap_weight_boost;
        self
    }

    /// Sets the Symmetric SSOR relaxation parameter `ssor_omega` in `(0.0, 2.0)`.
    pub fn with_ssor_omega(mut self, ssor_omega: f64) -> Self {
        self.ssor_omega = ssor_omega;
        self
    }

    /// Sets the minimum target distance ratio for overlapping pairs.
    pub fn with_overlap_micro_dist_ratio(mut self, overlap_micro_dist_ratio: f64) -> Self {
        self.overlap_micro_dist_ratio = overlap_micro_dist_ratio;
        self
    }

    /// Sets the stall streak threshold before deterministic QPSC fallback.
    pub fn with_stall_no_improve_streak(mut self, stall_no_improve_streak: usize) -> Self {
        self.stall_no_improve_streak = stall_no_improve_streak;
        self
    }

    /// Validates all PRISM configuration parameters.
    pub fn validate(&self) -> CoreResult<()> {
        if !self.max_scale_factor.is_finite() {
            return Err(CoreError::non_finite("PrismConfig::max_scale_factor"));
        }
        if self.max_scale_factor <= 1.0 {
            return Err(CoreError::invalid_input(format!(
                "max_scale_factor must be > 1.0, got {}",
                self.max_scale_factor
            )));
        }
        if self.cg_max_iters == 0 {
            return Err(CoreError::invalid_input("cg_max_iters must be >= 1"));
        }
        if !self.cg_tolerance.is_finite() {
            return Err(CoreError::non_finite("PrismConfig::cg_tolerance"));
        }
        if self.cg_tolerance < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "cg_tolerance must be >= 0.0, got {}",
                self.cg_tolerance
            )));
        }
        if !self.padding.is_finite() {
            return Err(CoreError::non_finite("PrismConfig::padding"));
        }
        if self.padding < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "padding must be >= 0.0, got {}",
                self.padding
            )));
        }
        if !self.min_edge_dist.is_finite() {
            return Err(CoreError::non_finite("PrismConfig::min_edge_dist"));
        }
        if self.min_edge_dist <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "min_edge_dist must be > 0.0, got {}",
                self.min_edge_dist
            )));
        }
        if !self.min_weight_dist.is_finite() {
            return Err(CoreError::non_finite("PrismConfig::min_weight_dist"));
        }
        if self.min_weight_dist <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "min_weight_dist must be > 0.0, got {}",
                self.min_weight_dist
            )));
        }
        if self.inner_majorization_iters == 0 {
            return Err(CoreError::invalid_input(
                "inner_majorization_iters must be >= 1",
            ));
        }
        if !self.overlap_weight_boost.is_finite() {
            return Err(CoreError::non_finite("PrismConfig::overlap_weight_boost"));
        }
        if self.overlap_weight_boost <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "overlap_weight_boost must be > 0.0, got {}",
                self.overlap_weight_boost
            )));
        }
        if !self.ssor_omega.is_finite() {
            return Err(CoreError::non_finite("PrismConfig::ssor_omega"));
        }
        if self.ssor_omega <= 0.0 || self.ssor_omega >= 2.0 {
            return Err(CoreError::invalid_input(format!(
                "ssor_omega must be in (0.0, 2.0), got {}",
                self.ssor_omega
            )));
        }
        if !self.overlap_micro_dist_ratio.is_finite() {
            return Err(CoreError::non_finite(
                "PrismConfig::overlap_micro_dist_ratio",
            ));
        }
        if self.overlap_micro_dist_ratio < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "overlap_micro_dist_ratio must be >= 0.0, got {}",
                self.overlap_micro_dist_ratio
            )));
        }
        if self.stall_no_improve_streak == 0 {
            return Err(CoreError::invalid_input(
                "stall_no_improve_streak must be >= 1",
            ));
        }
        Ok(())
    }
}

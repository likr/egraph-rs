use egraph_core::{CoreError, CoreResult};

/// Hyperparameters for [`GripSolver`](super::GripSolver).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct GripConfig {
    /// Minimum refinement rounds at the finest level $i = 0$ (`default: 5`).
    pub rounds_min: usize,
    /// Maximum refinement rounds at the coarsest level (`default: 30`).
    pub rounds_max: usize,
    /// Maximum size of each vertex's local neighborhood $|N_i(v)|$ (`default: 20`).
    pub local_neighborhood_size: usize,
    /// Repulsion scaling factor $s$ used in the finest-level ($i = 0$) FR force (`default: 0.05`).
    pub repulsion_scale: f64,
    /// Target unit edge length (`default: 1.0`).
    pub edge_length: f64,
    /// Local temperature adjustment step $r$ in `updateLocalTemp` (`default: 0.15`).
    pub temp_r: f64,
    /// Retained for SemVer compatibility; unused under multiplicative cooling (`T59.1`) (`default: 3.0`).
    pub temp_s: f64,
    /// Explicit deterministic RNG seed (`default: 42`).
    pub seed: u64,
    /// Minimum squared separation factor relative to `edge_length^2` in FR repulsion (`default: 1e-12`).
    pub min_separation_sq_factor: f64,
    /// Coincident squared distance threshold factor relative to `edge_length^2` (`default: 1e-18`).
    pub coincident_sq_factor: f64,
    /// Fractional treemap box padding per side in `[0.0, 0.5)` for disconnected components (`default: 0.08`).
    pub treemap_padding: f64,
}

impl Default for GripConfig {
    fn default() -> Self {
        Self {
            rounds_min: 5,
            rounds_max: 30,
            local_neighborhood_size: 20,
            repulsion_scale: 0.05,
            edge_length: 1.0,
            temp_r: 0.15,
            temp_s: 3.0,
            seed: 42,
            min_separation_sq_factor: 1e-12,
            coincident_sq_factor: 1e-18,
            treemap_padding: 0.08,
        }
    }
}

impl GripConfig {
    /// Creates a new [`GripConfig`] initialized to [`Self::default`].
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the minimum refinement rounds `rounds_min` at the finest level.
    #[inline]
    pub fn with_rounds_min(mut self, rounds_min: usize) -> Self {
        self.rounds_min = rounds_min;
        self
    }

    /// Sets the maximum refinement rounds `rounds_max` at the coarsest level.
    #[inline]
    pub fn with_rounds_max(mut self, rounds_max: usize) -> Self {
        self.rounds_max = rounds_max;
        self
    }

    /// Sets the local neighborhood size `local_neighborhood_size`.
    #[inline]
    pub fn with_local_neighborhood_size(mut self, local_neighborhood_size: usize) -> Self {
        self.local_neighborhood_size = local_neighborhood_size;
        self
    }

    /// Sets the finest-level repulsion scaling factor `repulsion_scale`.
    #[inline]
    pub fn with_repulsion_scale(mut self, repulsion_scale: f64) -> Self {
        self.repulsion_scale = repulsion_scale;
        self
    }

    /// Sets the target unit edge length `edge_length`.
    #[inline]
    pub fn with_edge_length(mut self, edge_length: f64) -> Self {
        self.edge_length = edge_length;
        self
    }

    /// Sets the local temperature adjustment step `temp_r`.
    #[inline]
    pub fn with_temp_r(mut self, temp_r: f64) -> Self {
        self.temp_r = temp_r;
        self
    }

    /// Sets `temp_s` (retained for SemVer compatibility; unused under multiplicative cooling `T59.1`).
    #[inline]
    pub fn with_temp_s(mut self, temp_s: f64) -> Self {
        self.temp_s = temp_s;
        self
    }

    /// Sets the explicit deterministic PRNG seed `seed`.
    #[inline]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Sets the minimum squared separation factor `min_separation_sq_factor > 0.0`.
    #[inline]
    pub fn with_min_separation_sq_factor(mut self, min_separation_sq_factor: f64) -> Self {
        self.min_separation_sq_factor = min_separation_sq_factor;
        self
    }

    /// Sets the coincident squared distance threshold factor `coincident_sq_factor >= 0.0`.
    #[inline]
    pub fn with_coincident_sq_factor(mut self, coincident_sq_factor: f64) -> Self {
        self.coincident_sq_factor = coincident_sq_factor;
        self
    }

    /// Sets the treemap component box padding `treemap_padding` in `[0.0, 0.5)`.
    #[inline]
    pub fn with_treemap_padding(mut self, treemap_padding: f64) -> Self {
        self.treemap_padding = treemap_padding;
        self
    }

    /// Validates all GRIP hyperparameters.
    pub fn validate(&self) -> CoreResult<()> {
        if self.rounds_min > self.rounds_max {
            return Err(CoreError::invalid_input(format!(
                "rounds_min ({}) must be <= rounds_max ({})",
                self.rounds_min, self.rounds_max
            )));
        }
        if self.local_neighborhood_size == 0 {
            return Err(CoreError::invalid_input(
                "local_neighborhood_size must be >= 1",
            ));
        }
        if !self.repulsion_scale.is_finite() {
            return Err(CoreError::non_finite("GripConfig::repulsion_scale"));
        }
        if self.repulsion_scale < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "repulsion_scale must be >= 0.0, got {}",
                self.repulsion_scale
            )));
        }
        if !self.edge_length.is_finite() {
            return Err(CoreError::non_finite("GripConfig::edge_length"));
        }
        if self.edge_length <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "edge_length must be > 0.0, got {}",
                self.edge_length
            )));
        }
        if !self.temp_r.is_finite() {
            return Err(CoreError::non_finite("GripConfig::temp_r"));
        }
        if self.temp_r < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "temp_r must be >= 0.0, got {}",
                self.temp_r
            )));
        }
        if !self.temp_s.is_finite() {
            return Err(CoreError::non_finite("GripConfig::temp_s"));
        }
        if self.temp_s < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "temp_s must be >= 0.0, got {}",
                self.temp_s
            )));
        }
        if !self.min_separation_sq_factor.is_finite() {
            return Err(CoreError::non_finite(
                "GripConfig::min_separation_sq_factor",
            ));
        }
        if self.min_separation_sq_factor <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "min_separation_sq_factor must be > 0.0, got {}",
                self.min_separation_sq_factor
            )));
        }
        if !self.coincident_sq_factor.is_finite() {
            return Err(CoreError::non_finite("GripConfig::coincident_sq_factor"));
        }
        if self.coincident_sq_factor < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "coincident_sq_factor must be >= 0.0, got {}",
                self.coincident_sq_factor
            )));
        }
        if !self.treemap_padding.is_finite() {
            return Err(CoreError::non_finite("GripConfig::treemap_padding"));
        }
        if !(0.0..0.5).contains(&self.treemap_padding) {
            return Err(CoreError::invalid_input(format!(
                "treemap_padding must be in [0.0, 0.5), got {}",
                self.treemap_padding
            )));
        }
        Ok(())
    }
}

use egraph_core::{CoreError, CoreResult};

/// Explicit spatial index strategy used by [`super::TwinDeclutterer`] to query nearest
/// external cluster clearance distances.
///
/// Selecting a strategy fixes the clearance query index with zero silent runtime fallback.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ClearanceIndexKind {
    /// Exact 2D KD-tree over cluster centroids (guaranteed $O(C \log C)$ even on collinear points).
    #[default]
    KdTree,
    /// Exact sorted-X linear sweep over cluster centroids without KD-tree fallback.
    SortedX,
}

/// Hyperparameters for [`super::TwinDeclutterer`] and [`super::declutter_twins_2d`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct TwinDeclutterConfig {
    /// Relative spatial-hash merge tolerance as a fraction of layout bounding-box diagonal (`default: 1e-6`).
    pub eps_rel: f64,
    /// Fraction of nearest external cluster clearance `d_clear` used as spiral radius budget (`default: 0.35`).
    pub r_frac: f64,
    /// Hard upper cap on cluster spiral radius relative to bounding-box diagonal (`default: 3e-3`).
    pub r_cap_rel: f64,
    /// Minimum pairwise separation target relative to diagonal (`default: 5e-7`, strictly preserving `f32` precision).
    pub min_pair_rel: f64,
    /// Maximum decluttering passes (`default: 4`).
    pub iterations: usize,
    /// Degenerate bounding-box diagonal threshold below which all nodes are treated as coincident (`default: 1e-12`).
    pub degenerate_diag_eps: f64,
    /// Explicit clearance query index strategy (`default: ClearanceIndexKind::KdTree`).
    pub clearance_index: ClearanceIndexKind,
}

impl Default for TwinDeclutterConfig {
    fn default() -> Self {
        Self {
            eps_rel: 1e-6,
            r_frac: 0.35,
            r_cap_rel: 3e-3,
            min_pair_rel: 5e-7,
            iterations: 4,
            degenerate_diag_eps: 1e-12,
            clearance_index: ClearanceIndexKind::KdTree,
        }
    }
}

impl TwinDeclutterConfig {
    /// Creates a new [`TwinDeclutterConfig`] initialized with default values.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the relative spatial-hash merge tolerance `eps_rel`.
    #[inline]
    pub fn eps_rel(&self) -> f64 {
        self.eps_rel
    }

    /// Returns the fraction `r_frac` of nearest external cluster clearance used as spiral radius budget.
    #[inline]
    pub fn r_frac(&self) -> f64 {
        self.r_frac
    }

    /// Returns the hard upper cap `r_cap_rel` on cluster spiral radius relative to diagonal.
    #[inline]
    pub fn r_cap_rel(&self) -> f64 {
        self.r_cap_rel
    }

    /// Returns the minimum pairwise separation target `min_pair_rel` relative to diagonal.
    #[inline]
    pub fn min_pair_rel(&self) -> f64 {
        self.min_pair_rel
    }

    /// Returns the maximum number of decluttering passes.
    #[inline]
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// Returns the degenerate bounding-box diagonal threshold `degenerate_diag_eps`.
    #[inline]
    pub fn degenerate_diag_eps(&self) -> f64 {
        self.degenerate_diag_eps
    }

    /// Returns the explicit clearance query index strategy `clearance_index`.
    #[inline]
    pub fn clearance_index(&self) -> ClearanceIndexKind {
        self.clearance_index
    }

    /// Sets the relative spatial-hash merge tolerance `eps_rel`.
    pub fn with_eps_rel(mut self, eps_rel: f64) -> Self {
        self.eps_rel = eps_rel;
        self
    }

    /// Sets the fraction `r_frac` of nearest external cluster clearance used as spiral radius budget.
    pub fn with_r_frac(mut self, r_frac: f64) -> Self {
        self.r_frac = r_frac;
        self
    }

    /// Sets the hard upper cap `r_cap_rel` on cluster spiral radius relative to diagonal.
    pub fn with_r_cap_rel(mut self, r_cap_rel: f64) -> Self {
        self.r_cap_rel = r_cap_rel;
        self
    }

    /// Sets the minimum pairwise separation target `min_pair_rel` relative to diagonal.
    pub fn with_min_pair_rel(mut self, min_pair_rel: f64) -> Self {
        self.min_pair_rel = min_pair_rel;
        self
    }

    /// Sets the maximum number of decluttering passes.
    pub fn with_iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    /// Sets the degenerate bounding-box diagonal threshold `degenerate_diag_eps`.
    pub fn with_degenerate_diag_eps(mut self, degenerate_diag_eps: f64) -> Self {
        self.degenerate_diag_eps = degenerate_diag_eps;
        self
    }

    /// Sets the explicit clearance query index strategy `clearance_index`.
    pub fn with_clearance_index(mut self, clearance_index: ClearanceIndexKind) -> Self {
        self.clearance_index = clearance_index;
        self
    }

    /// Validates and sets `eps_rel`, rolling back on error.
    pub fn set_eps_rel(&mut self, eps_rel: f64) -> CoreResult<&mut Self> {
        let prev = self.eps_rel;
        self.eps_rel = eps_rel;
        if let Err(err) = self.validate() {
            self.eps_rel = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `r_frac`, rolling back on error.
    pub fn set_r_frac(&mut self, r_frac: f64) -> CoreResult<&mut Self> {
        let prev = self.r_frac;
        self.r_frac = r_frac;
        if let Err(err) = self.validate() {
            self.r_frac = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `r_cap_rel`, rolling back on error.
    pub fn set_r_cap_rel(&mut self, r_cap_rel: f64) -> CoreResult<&mut Self> {
        let prev = self.r_cap_rel;
        self.r_cap_rel = r_cap_rel;
        if let Err(err) = self.validate() {
            self.r_cap_rel = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `min_pair_rel`, rolling back on error.
    pub fn set_min_pair_rel(&mut self, min_pair_rel: f64) -> CoreResult<&mut Self> {
        let prev = self.min_pair_rel;
        self.min_pair_rel = min_pair_rel;
        if let Err(err) = self.validate() {
            self.min_pair_rel = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `iterations`, rolling back on error.
    pub fn set_iterations(&mut self, iterations: usize) -> CoreResult<&mut Self> {
        let prev = self.iterations;
        self.iterations = iterations;
        if let Err(err) = self.validate() {
            self.iterations = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `degenerate_diag_eps`, rolling back on error.
    pub fn set_degenerate_diag_eps(&mut self, degenerate_diag_eps: f64) -> CoreResult<&mut Self> {
        let prev = self.degenerate_diag_eps;
        self.degenerate_diag_eps = degenerate_diag_eps;
        if let Err(err) = self.validate() {
            self.degenerate_diag_eps = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `clearance_index`, rolling back on error.
    pub fn set_clearance_index(
        &mut self,
        clearance_index: ClearanceIndexKind,
    ) -> CoreResult<&mut Self> {
        let prev = self.clearance_index;
        self.clearance_index = clearance_index;
        if let Err(err) = self.validate() {
            self.clearance_index = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates all twin decluttering configuration parameters.
    pub fn validate(&self) -> CoreResult<()> {
        let checks = [
            (self.eps_rel, "TwinDeclutterConfig::eps_rel"),
            (self.r_frac, "TwinDeclutterConfig::r_frac"),
            (self.r_cap_rel, "TwinDeclutterConfig::r_cap_rel"),
            (self.min_pair_rel, "TwinDeclutterConfig::min_pair_rel"),
            (
                self.degenerate_diag_eps,
                "TwinDeclutterConfig::degenerate_diag_eps",
            ),
        ];
        for (val, name) in checks {
            if !val.is_finite() {
                return Err(CoreError::non_finite(name));
            }
            if val < 0.0 {
                return Err(CoreError::invalid_input(format!(
                    "{name} must be >= 0.0, got {val}"
                )));
            }
        }
        Ok(())
    }
}

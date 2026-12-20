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

/// Explicit clearance-margin radius policy used by [`super::TwinDeclutterer`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum ClearanceMarginPolicy {
    /// Legacy radius rule: `min(r_cap_rel * diag, max(r_frac * d_clear, r_need))`.
    #[default]
    UniformFraction,
    /// Globally $k$-NN-preserving sharp radius bound:
    /// `rho_A^* = (1.0 - safety_eps) * min(d_1(A) / 3.0, d_cl(A) / 4.0, r_cap_rel * diag)`.
    /// Uses a second KD-tree over multi-node cluster centroids (`|A| >= 2`) and NEVER silently
    /// overrides `rho_A^*` with `r_need`; conflicts are exposed via
    /// [`super::TwinDeclutterer::last_min_pair_conflict_count`].
    AdaptiveKnnPreserving {
        /// Safety margin strictly in `(0.0, 0.5)` (typical value `1e-3`).
        safety_eps: f64,
    },
    /// Asymmetric full-cluster $k$-NN-preserving polytope solved via monotone coordinate ascent
    /// (`kappa_A * rho_A + beta_B * rho_B <= (1 - safety_eps) * d_AB` for all multi-node pairs).
    /// Seeded from the heterogeneous symmetric safe floor so `kNN_intrusion == 0` is guaranteed
    /// without silently overriding radii with `r_need`; conflicts are reported via
    /// [`super::TwinDeclutterer::last_min_pair_conflict_count`].
    AsymmetricPolytope {
        /// Safety margin strictly in `(0.0, 0.5)` (typical value `1e-3`).
        safety_eps: f64,
        /// When `true`, uses exact rotation-invariant `(beta, kappa)` constants for the active
        /// [`ClusterPlacementPolicy`] (`Ring`, finite `Vogel`, or hybrid); when `false`, uses
        /// general unit-disk constants `(beta = 1.0, kappa = 3.0)`.
        geometry_tight: bool,
    },
}

/// Default cluster-size threshold at or below which
/// [`ClusterPlacementPolicy::HybridRingVogelExternalAngle`] selects the uniform ring layout.
pub const DEFAULT_HYBRID_RING_MAX_SIZE: usize = 13;

/// Explicit member placement and angular ordering policy within each twin cluster.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ClusterPlacementPolicy {
    /// Legacy rule: sort members by pre-declutter offset from centroid and place at raw
    /// `k * GOLDEN_ANGLE` Vogel spiral positions (requires no graph).
    #[default]
    VogelVertexOrder,
    /// Sort members by external-neighbor centroid angle `theta_m` (vertex-ID order for exact
    /// twins), match to angle-sorted Vogel slots, and apply exact `O(k)` optimal rigid rotation
    /// `phi_0^* = -atan2(B, A)` (requires `apply_with_graph`).
    VogelExternalAngleSorted,
    /// Sort members by external-neighbor centroid angle `theta_m` (vertex-ID order for exact
    /// twins), place on a uniform `k`-gon ring, and apply exact `O(k)` optimal rigid rotation
    /// `phi_0^* = -atan2(B, A)` (requires `apply_with_graph`).
    RingExternalAngleSorted,
    /// Place members directly at their external-neighbor centroid angles `theta_m` on radius
    /// `rho` iff `2 * rho * sin(min_gap / 2) >= min_pair_rel * diag`, failing fast with
    /// `CoreError::NumericalBreakdown` otherwise (requires `apply_with_graph`).
    RingDirectExternalAngle,
    /// Uses [`Self::RingExternalAngleSorted`] for clusters with `|A| <= ring_max_size` and
    /// [`Self::VogelExternalAngleSorted`] for larger clusters (recommended
    /// `ring_max_size = DEFAULT_HYBRID_RING_MAX_SIZE = 13`; requires `apply_with_graph`).
    HybridRingVogelExternalAngle {
        /// Maximum cluster size (`>= 2`) placed on the uniform ring before switching to Vogel.
        ring_max_size: usize,
    },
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
    /// Explicit clearance-margin radius policy (`default: ClearanceMarginPolicy::UniformFraction`).
    pub margin_policy: ClearanceMarginPolicy,
    /// Explicit cluster member placement policy (`default: ClusterPlacementPolicy::VogelVertexOrder`).
    pub placement_policy: ClusterPlacementPolicy,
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
            margin_policy: ClearanceMarginPolicy::UniformFraction,
            placement_policy: ClusterPlacementPolicy::VogelVertexOrder,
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

    /// Returns the explicit clearance-margin policy `margin_policy`.
    #[inline]
    pub fn margin_policy(&self) -> ClearanceMarginPolicy {
        self.margin_policy
    }

    /// Returns the explicit cluster member placement policy `placement_policy`.
    #[inline]
    pub fn placement_policy(&self) -> ClusterPlacementPolicy {
        self.placement_policy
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

    /// Sets the explicit clearance-margin policy `margin_policy`.
    pub fn with_margin_policy(mut self, margin_policy: ClearanceMarginPolicy) -> Self {
        self.margin_policy = margin_policy;
        self
    }

    /// Sets the explicit cluster member placement policy `placement_policy`.
    pub fn with_placement_policy(mut self, placement_policy: ClusterPlacementPolicy) -> Self {
        self.placement_policy = placement_policy;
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

    /// Validates and sets `margin_policy`, rolling back on error.
    pub fn set_margin_policy(
        &mut self,
        margin_policy: ClearanceMarginPolicy,
    ) -> CoreResult<&mut Self> {
        let prev = self.margin_policy;
        self.margin_policy = margin_policy;
        if let Err(err) = self.validate() {
            self.margin_policy = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `placement_policy`, rolling back on error.
    pub fn set_placement_policy(
        &mut self,
        placement_policy: ClusterPlacementPolicy,
    ) -> CoreResult<&mut Self> {
        let prev = self.placement_policy;
        self.placement_policy = placement_policy;
        if let Err(err) = self.validate() {
            self.placement_policy = prev;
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
        match self.margin_policy {
            ClearanceMarginPolicy::UniformFraction => {}
            ClearanceMarginPolicy::AdaptiveKnnPreserving { safety_eps } => {
                if !safety_eps.is_finite() {
                    return Err(CoreError::non_finite(
                        "ClearanceMarginPolicy::AdaptiveKnnPreserving::safety_eps",
                    ));
                }
                if !(safety_eps > 0.0 && safety_eps < 0.5) {
                    return Err(CoreError::invalid_input(format!(
                        "ClearanceMarginPolicy::AdaptiveKnnPreserving safety_eps must be in (0.0, 0.5), got {safety_eps}"
                    )));
                }
            }
            ClearanceMarginPolicy::AsymmetricPolytope { safety_eps, .. } => {
                if !safety_eps.is_finite() {
                    return Err(CoreError::non_finite(
                        "ClearanceMarginPolicy::AsymmetricPolytope::safety_eps",
                    ));
                }
                if !(safety_eps > 0.0 && safety_eps < 0.5) {
                    return Err(CoreError::invalid_input(format!(
                        "ClearanceMarginPolicy::AsymmetricPolytope safety_eps must be in (0.0, 0.5), got {safety_eps}"
                    )));
                }
            }
        }
        if let ClusterPlacementPolicy::HybridRingVogelExternalAngle { ring_max_size } =
            self.placement_policy
            && ring_max_size < 2
        {
            return Err(CoreError::invalid_input(format!(
                "ClusterPlacementPolicy::HybridRingVogelExternalAngle ring_max_size must be >= 2, got {ring_max_size}"
            )));
        }
        Ok(())
    }
}

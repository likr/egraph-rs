use egraph_core::{CoreError, CoreResult};

/// Spectral projection policy for [`PivotMds`](super::PivotMds).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PivotMdsSpectralPolicy {
    /// Legacy Brandes-Pich projection: $(n / h)^{1/4} C V \mathrm{diag}(\lambda^{-1/4})$.
    #[default]
    LegacyBrandesPich,
    /// Brandes-Pich weights restricted to non-ghost modes satisfying
    /// $q_k = v_k^T B_{PP} v_k > 0$.
    GhostFreeBrandesPich,
    /// Classical de Silva-Tenenbaum Landmark MDS ($W = U_+ \mathrm{diag}(\mu_+^{-1/2})$)
    /// applied to the double-centered matrix $X = C W$.
    LandmarkMds,
    /// Schur-complement positive-definite Euclidean whitening (`Schur-EU_D`).
    ///
    /// Greedily selects eigenvectors $V_r$ of $C^T C$ whose Schur complement on $B_{PP}$
    /// exceeds `eps_rel * (v_k^T |B_{PP}| v_k)`, forms $A_r = V_r^T |B_{PP}| V_r$,
    /// $S_r = V_r^T B_{PP} V_r$, and dimensionless purity $P_r = A_r^{-1/2} S_r A_r^{-1/2}$,
    /// and projects with $W = V_r A_r^{-1/2} P_r^{+1/2}$.
    SchurEuclideanWhitened {
        /// Relative Schur-complement threshold (`0.0 < eps_rel < 1.0`, recommended `1e-6`).
        eps_rel: f64,
    },
}

impl PivotMdsSpectralPolicy {
    /// Recommended default relative Schur threshold (`1e-6`) for [`Self::SchurEuclideanWhitened`].
    pub const DEFAULT_SCHUR_EPS_REL: f64 = 1e-6;

    /// Returns [`Self::SchurEuclideanWhitened`] with [`Self::DEFAULT_SCHUR_EPS_REL`].
    #[inline]
    pub const fn schur_euclidean_whitened() -> Self {
        Self::SchurEuclideanWhitened {
            eps_rel: Self::DEFAULT_SCHUR_EPS_REL,
        }
    }

    /// Returns `true` if this policy requires the $h \times h$ pivot-pivot Gram matrix $B_{PP}$.
    #[inline]
    pub const fn requires_b_pp(&self) -> bool {
        !matches!(self, Self::LegacyBrandesPich)
    }

    /// Validates policy parameters, failing fast on non-finite or out-of-range values.
    pub fn validate(&self) -> CoreResult<()> {
        if let Self::SchurEuclideanWhitened { eps_rel } = *self {
            if !eps_rel.is_finite() {
                return Err(CoreError::non_finite(
                    "PivotMdsSpectralPolicy::SchurEuclideanWhitened::eps_rel",
                ));
            }
            if !(eps_rel > 0.0 && eps_rel < 1.0) {
                return Err(CoreError::invalid_input(
                    "PivotMdsSpectralPolicy::SchurEuclideanWhitened::eps_rel must satisfy 0.0 < eps_rel < 1.0",
                ));
            }
        }
        Ok(())
    }
}

/// Formula policy for the 2D explained variance ratio (`evr2`) reported in
/// [`PivotMdsReport`](super::PivotMdsReport).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Evr2FormulaPolicy {
    /// Legacy squared-eigenvalue ratio matching `PivotMdsReport::embeddability_2d`:
    /// $(\max(\lambda_1, 0) + \max(\lambda_2, 0)) / \sum_j \max(\lambda_j, 0)$.
    #[default]
    LegacySquared,
    /// Ghost-free square-root ratio over active modes with $q_k = v_k^T B_{PP} v_k > 0$:
    /// $(\sqrt{\lambda_{k_1}} + \sqrt{\lambda_{k_2}}) / \sum_{q_k > 0} \sqrt{\lambda_k}$.
    GhostFreeSqrt,
}

impl Evr2FormulaPolicy {
    /// Returns `true` if this policy requires the $h \times h$ pivot-pivot Gram matrix $B_{PP}$.
    #[inline]
    pub const fn requires_b_pp(&self) -> bool {
        matches!(self, Self::GhostFreeSqrt)
    }
}

/// Configuration for [`PivotMds`](super::PivotMds).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct PivotMdsConfig {
    /// Optional explicit target dimensionality (`None` infers `2` for `Layout2d`, `3` for `Layout3d`, and `2` for `LayoutNd`).
    pub dims: Option<usize>,
    /// Maximum number of Core-First MaxMin shortest-path pivots (`default: 50`).
    pub num_pivots: usize,
    /// Minimum degree prioritized during Core-First MaxMin pivot selection (`default: 2`).
    pub min_degree: usize,
    /// Deterministic PRNG seed controlling pivot selection and degenerate fallback (`default: 42`).
    pub seed: u64,
    /// Optional target global standard deviation enforced via [`normalize_euclidean_layout`](super::normalize_euclidean_layout) (`default: Some(1.0)`).
    pub target_std: Option<f64>,
    /// Vertex tile size used for L1-tiled streaming of pivot-major distance matrices (`>= 1`, default `256`).
    pub tile_nodes: usize,
    /// Spectral projection policy (`default: PivotMdsSpectralPolicy::LegacyBrandesPich`).
    pub spectral_policy: PivotMdsSpectralPolicy,
    /// 2D explained variance ratio formula policy (`default: Evr2FormulaPolicy::LegacySquared`).
    pub evr2_policy: Evr2FormulaPolicy,
}

impl Default for PivotMdsConfig {
    fn default() -> Self {
        Self {
            dims: None,
            num_pivots: 50,
            min_degree: 2,
            seed: 42,
            target_std: Some(1.0),
            tile_nodes: 256,
            spectral_policy: PivotMdsSpectralPolicy::default(),
            evr2_policy: Evr2FormulaPolicy::default(),
        }
    }
}

impl PivotMdsConfig {
    /// Creates a new [`PivotMdsConfig`] initialized to [`Self::default`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the optional explicit target dimensionality `dims`.
    #[inline]
    pub fn dims(&self) -> Option<usize> {
        self.dims
    }

    /// Returns the maximum number of pivots `num_pivots`.
    #[inline]
    pub fn num_pivots(&self) -> usize {
        self.num_pivots
    }

    /// Returns the minimum degree threshold `min_degree` for pivot selection.
    #[inline]
    pub fn min_degree(&self) -> usize {
        self.min_degree
    }

    /// Returns the deterministic PRNG seed `seed`.
    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Returns the optional target standard deviation `target_std`.
    #[inline]
    pub fn target_std(&self) -> Option<f64> {
        self.target_std
    }

    /// Returns the vertex tile size `tile_nodes` (`>= 1`).
    #[inline]
    pub fn tile_nodes(&self) -> usize {
        self.tile_nodes
    }

    /// Returns the configured [`PivotMdsSpectralPolicy`].
    #[inline]
    pub fn spectral_policy(&self) -> PivotMdsSpectralPolicy {
        self.spectral_policy
    }

    /// Returns the configured [`Evr2FormulaPolicy`].
    #[inline]
    pub fn evr2_policy(&self) -> Evr2FormulaPolicy {
        self.evr2_policy
    }

    /// Sets the optional target dimensionality `dims`.
    pub fn with_dims(mut self, dims: Option<usize>) -> Self {
        self.dims = dims;
        self
    }

    /// Sets the maximum number of pivots `num_pivots`.
    pub fn with_num_pivots(mut self, num_pivots: usize) -> Self {
        self.num_pivots = num_pivots;
        self
    }

    /// Sets the minimum degree threshold `min_degree` for pivot selection.
    pub fn with_min_degree(mut self, min_degree: usize) -> Self {
        self.min_degree = min_degree;
        self
    }

    /// Sets the deterministic PRNG seed `seed`.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Sets the optional target standard deviation `target_std`.
    pub fn with_target_std(mut self, target_std: Option<f64>) -> Self {
        self.target_std = target_std;
        self
    }

    /// Sets the vertex tile size `tile_nodes` (`>= 1`).
    pub fn with_tile_nodes(mut self, tile_nodes: usize) -> Self {
        self.tile_nodes = tile_nodes;
        self
    }

    /// Sets the [`PivotMdsSpectralPolicy`].
    pub fn with_spectral_policy(mut self, spectral_policy: PivotMdsSpectralPolicy) -> Self {
        self.spectral_policy = spectral_policy;
        self
    }

    /// Sets the [`Evr2FormulaPolicy`].
    pub fn with_evr2_policy(mut self, evr2_policy: Evr2FormulaPolicy) -> Self {
        self.evr2_policy = evr2_policy;
        self
    }

    /// Validates and sets `dims`, rolling back on error.
    pub fn set_dims(&mut self, dims: Option<usize>) -> CoreResult<&mut Self> {
        let prev = self.dims;
        self.dims = dims;
        if let Err(err) = self.validate() {
            self.dims = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `num_pivots`, rolling back on error.
    pub fn set_num_pivots(&mut self, num_pivots: usize) -> CoreResult<&mut Self> {
        let prev = self.num_pivots;
        self.num_pivots = num_pivots;
        if let Err(err) = self.validate() {
            self.num_pivots = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates configuration and sets `min_degree`, rolling back on error.
    pub fn set_min_degree(&mut self, min_degree: usize) -> CoreResult<&mut Self> {
        let prev = self.min_degree;
        self.min_degree = min_degree;
        if let Err(err) = self.validate() {
            self.min_degree = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates configuration and sets `seed`, rolling back on error.
    pub fn set_seed(&mut self, seed: u64) -> CoreResult<&mut Self> {
        let prev = self.seed;
        self.seed = seed;
        if let Err(err) = self.validate() {
            self.seed = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `target_std`, rolling back on error.
    pub fn set_target_std(&mut self, target_std: Option<f64>) -> CoreResult<&mut Self> {
        let prev = self.target_std;
        self.target_std = target_std;
        if let Err(err) = self.validate() {
            self.target_std = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `tile_nodes`, rolling back on error.
    pub fn set_tile_nodes(&mut self, tile_nodes: usize) -> CoreResult<&mut Self> {
        let prev = self.tile_nodes;
        self.tile_nodes = tile_nodes;
        if let Err(err) = self.validate() {
            self.tile_nodes = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `spectral_policy`, rolling back on error.
    pub fn set_spectral_policy(
        &mut self,
        spectral_policy: PivotMdsSpectralPolicy,
    ) -> CoreResult<&mut Self> {
        let prev = self.spectral_policy;
        self.spectral_policy = spectral_policy;
        if let Err(err) = self.validate() {
            self.spectral_policy = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `evr2_policy`, rolling back on error.
    pub fn set_evr2_policy(&mut self, evr2_policy: Evr2FormulaPolicy) -> CoreResult<&mut Self> {
        let prev = self.evr2_policy;
        self.evr2_policy = evr2_policy;
        if let Err(err) = self.validate() {
            self.evr2_policy = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates all PivotMDS configuration parameters.
    pub fn validate(&self) -> CoreResult<()> {
        if let Some(d) = self.dims
            && d == 0
        {
            return Err(CoreError::invalid_input("dims must be >= 1"));
        }
        if self.num_pivots == 0 {
            return Err(CoreError::invalid_input("num_pivots must be >= 1"));
        }
        if let Some(t_std) = self.target_std {
            if !t_std.is_finite() {
                return Err(CoreError::non_finite("PivotMdsConfig::target_std"));
            }
            if t_std <= 0.0 {
                return Err(CoreError::invalid_input(
                    "target_std must be strictly positive",
                ));
            }
        }
        if self.tile_nodes == 0 {
            return Err(CoreError::invalid_input("tile_nodes must be >= 1"));
        }
        self.spectral_policy.validate()?;
        Ok(())
    }
}

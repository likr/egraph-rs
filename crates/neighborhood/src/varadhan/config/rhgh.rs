//! Configuration, application-side topology parameter estimate, and diagnostic summary types
//! for pivoted `RHGH` landmark tables.

use egraph_core::{CoreError, CoreResult};

/// Pure application-side estimate of pivoted `RHGH` $(\gamma, p)$ parameters derived from
/// graph degree dispersion, leaf fraction, and 2-hop expansion ratio.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct RhghTopologyEstimate {
    /// Coefficient of variation of node degrees.
    pub deg_cv: f64,
    /// Fraction of degree-1 leaf vertices.
    pub leaf_fraction: f64,
    /// Mean unweighted simple degree.
    pub mean_degree: f64,
    /// 2-hop expansion ratio $\mathrm{median}(k_2) / \max(\mathrm{mean\_degree}, 1)$.
    pub exp2: f64,
    /// Small-world / hub complexity score $s_{\mathrm{sw}} \in [0, 1]$.
    pub s_sw: f64,
    /// Recommended resolvent regularization $\gamma = 0.5 \cdot 64^{s_{\mathrm{sw}}}$.
    pub gamma: f64,
    /// Recommended power exponent $p = 0.90 - 0.30 s_{\mathrm{sw}}$.
    pub p_exp: f64,
}

/// Configuration for [`compute_pivoted_rhgh_landmarks`](super::super::compute_pivoted_rhgh_landmarks).
///
/// Both `gamma` and `p_exp` are explicit; no topology-adaptive auto-selection occurs during
/// landmark computation. Callers that want topology-guided recommendations may invoke
/// [`estimate_rhgh_topology_params`](super::super::estimate_rhgh_topology_params) and construct
/// a config via [`RhghLandmarkConfig::from_topology_estimate`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct RhghLandmarkConfig {
    /// Explicit resolvent regularization $\gamma > 0$ (`default: 2.0`).
    pub gamma: f64,
    /// Explicit power exponent $p > 0$ (`default: 0.75`).
    pub p_exp: f64,
    /// Number of Core-First MaxMin shortest-path landmarks (`default: 64`).
    pub n_landmarks: usize,
    /// Minimum degree threshold for Core-First MaxMin landmark selection (`default: 2`).
    pub min_degree: usize,
    /// Number of Spielman-Srivastava JL probes for diagonal estimation (`default: 64`).
    pub num_probes: usize,
    /// Relative residual tolerance for `AmgPcgSolver` (`default: 1e-12`).
    pub rel_tol: f64,
    /// Maximum AMG-PCG iterations per RHS column (`default: 500`).
    pub max_iterations: usize,
    /// Whether to divide distances by the median 1-hop ALT landmark distance (`default: true`).
    pub normalize_1hop: bool,
    /// Deterministic explicit PRNG seed (`default: 42`).
    pub seed: u64,
}

impl Default for RhghLandmarkConfig {
    fn default() -> Self {
        Self {
            gamma: 2.0,
            p_exp: 0.75,
            n_landmarks: 64,
            min_degree: 2,
            num_probes: 64,
            rel_tol: 1e-12,
            max_iterations: 500,
            normalize_1hop: true,
            seed: 42,
        }
    }
}

impl RhghLandmarkConfig {
    /// Creates a new [`RhghLandmarkConfig`] initialized with explicit default values.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an [`RhghLandmarkConfig`] populated from an explicit application-side
    /// [`RhghTopologyEstimate`].
    pub fn from_topology_estimate(est: &RhghTopologyEstimate) -> Self {
        Self {
            gamma: est.gamma,
            p_exp: est.p_exp,
            ..Self::default()
        }
    }

    /// Returns the resolvent regularization `gamma`.
    #[inline]
    pub fn gamma(&self) -> f64 {
        self.gamma
    }

    /// Returns the power exponent `p_exp`.
    #[inline]
    pub fn p_exp(&self) -> f64 {
        self.p_exp
    }

    /// Returns the number of Core-First MaxMin shortest-path landmarks `n_landmarks`.
    #[inline]
    pub fn n_landmarks(&self) -> usize {
        self.n_landmarks
    }

    /// Returns the minimum degree threshold for landmark selection `min_degree`.
    #[inline]
    pub fn min_degree(&self) -> usize {
        self.min_degree
    }

    /// Returns the number of Spielman-Srivastava JL probes `num_probes`.
    #[inline]
    pub fn num_probes(&self) -> usize {
        self.num_probes
    }

    /// Returns the relative residual tolerance `rel_tol`.
    #[inline]
    pub fn rel_tol(&self) -> f64 {
        self.rel_tol
    }

    /// Returns the maximum AMG-PCG iterations per RHS column `max_iterations`.
    #[inline]
    pub fn max_iterations(&self) -> usize {
        self.max_iterations
    }

    /// Returns whether distances normalize by median 1-hop ALT distance (`normalize_1hop`).
    #[inline]
    pub fn normalize_1hop(&self) -> bool {
        self.normalize_1hop
    }

    /// Returns the deterministic explicit PRNG `seed`.
    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Sets the resolvent regularization `gamma`.
    pub fn with_gamma(mut self, gamma: f64) -> Self {
        self.gamma = gamma;
        self
    }

    /// Sets the power exponent `p_exp`.
    pub fn with_p_exp(mut self, p_exp: f64) -> Self {
        self.p_exp = p_exp;
        self
    }

    /// Sets the number of Core-First MaxMin shortest-path landmarks `n_landmarks`.
    pub fn with_n_landmarks(mut self, n_landmarks: usize) -> Self {
        self.n_landmarks = n_landmarks;
        self
    }

    /// Sets the minimum degree threshold for landmark selection `min_degree`.
    pub fn with_min_degree(mut self, min_degree: usize) -> Self {
        self.min_degree = min_degree;
        self
    }

    /// Sets the number of Spielman-Srivastava JL probes `num_probes`.
    pub fn with_num_probes(mut self, num_probes: usize) -> Self {
        self.num_probes = num_probes;
        self
    }

    /// Sets the relative residual tolerance for `AmgPcgSolver` (`rel_tol`).
    pub fn with_rel_tol(mut self, rel_tol: f64) -> Self {
        self.rel_tol = rel_tol;
        self
    }

    /// Sets the maximum AMG-PCG iterations per RHS column (`max_iterations`).
    pub fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Sets whether to normalize distances by median 1-hop ALT distance (`normalize_1hop`).
    pub fn with_normalize_1hop(mut self, normalize_1hop: bool) -> Self {
        self.normalize_1hop = normalize_1hop;
        self
    }

    /// Sets the deterministic explicit PRNG seed `seed`.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Validates and sets `gamma`, rolling back on error.
    pub fn set_gamma(&mut self, gamma: f64) -> CoreResult<&mut Self> {
        let prev = self.gamma;
        self.gamma = gamma;
        if let Err(err) = self.validate() {
            self.gamma = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `p_exp`, rolling back on error.
    pub fn set_p_exp(&mut self, p_exp: f64) -> CoreResult<&mut Self> {
        let prev = self.p_exp;
        self.p_exp = p_exp;
        if let Err(err) = self.validate() {
            self.p_exp = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `n_landmarks`, rolling back on error.
    pub fn set_n_landmarks(&mut self, n_landmarks: usize) -> CoreResult<&mut Self> {
        let prev = self.n_landmarks;
        self.n_landmarks = n_landmarks;
        if let Err(err) = self.validate() {
            self.n_landmarks = prev;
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

    /// Validates and sets `num_probes`, rolling back on error.
    pub fn set_num_probes(&mut self, num_probes: usize) -> CoreResult<&mut Self> {
        let prev = self.num_probes;
        self.num_probes = num_probes;
        if let Err(err) = self.validate() {
            self.num_probes = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `rel_tol`, rolling back on error.
    pub fn set_rel_tol(&mut self, rel_tol: f64) -> CoreResult<&mut Self> {
        let prev = self.rel_tol;
        self.rel_tol = rel_tol;
        if let Err(err) = self.validate() {
            self.rel_tol = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `max_iterations`, rolling back on error.
    pub fn set_max_iterations(&mut self, max_iterations: usize) -> CoreResult<&mut Self> {
        let prev = self.max_iterations;
        self.max_iterations = max_iterations;
        if let Err(err) = self.validate() {
            self.max_iterations = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates configuration and sets `normalize_1hop`, rolling back on error.
    pub fn set_normalize_1hop(&mut self, normalize_1hop: bool) -> CoreResult<&mut Self> {
        let prev = self.normalize_1hop;
        self.normalize_1hop = normalize_1hop;
        if let Err(err) = self.validate() {
            self.normalize_1hop = prev;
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

    /// Validates all pivoted `RHGH` landmark configuration fields.
    pub fn validate(&self) -> CoreResult<()> {
        if !self.gamma.is_finite() {
            return Err(CoreError::non_finite("RhghLandmarkConfig::gamma"));
        }
        if self.gamma <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "RhghLandmarkConfig::gamma must be > 0, got {}",
                self.gamma
            )));
        }
        if !self.p_exp.is_finite() {
            return Err(CoreError::non_finite("RhghLandmarkConfig::p_exp"));
        }
        if self.p_exp <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "RhghLandmarkConfig::p_exp must be > 0, got {}",
                self.p_exp
            )));
        }
        if self.n_landmarks == 0 {
            return Err(CoreError::invalid_input(
                "RhghLandmarkConfig::n_landmarks must be >= 1",
            ));
        }
        if self.num_probes == 0 {
            return Err(CoreError::invalid_input(
                "RhghLandmarkConfig::num_probes must be >= 1",
            ));
        }
        if !self.rel_tol.is_finite() {
            return Err(CoreError::non_finite("RhghLandmarkConfig::rel_tol"));
        }
        if self.rel_tol < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "RhghLandmarkConfig::rel_tol must be >= 0, got {}",
                self.rel_tol
            )));
        }
        if self.max_iterations == 0 {
            return Err(CoreError::invalid_input(
                "RhghLandmarkConfig::max_iterations must be >= 1",
            ));
        }
        Ok(())
    }
}

/// Summary diagnostics emitted by [`compute_pivoted_rhgh_landmarks`](super::super::compute_pivoted_rhgh_landmarks).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct RhghLandmarkStats {
    /// Explicit resolvent regularization $\gamma$ used.
    pub gamma: f64,
    /// Explicit power exponent $p$ used.
    pub p_exp: f64,
    /// Actual number of selected landmarks.
    pub n_landmarks: usize,
    /// Number of Spielman-Srivastava JL probes used.
    pub num_probes: usize,
    /// Maximum AMG-PCG iterations across all RHS columns.
    pub max_pcg_iters: usize,
    /// Total AMG-PCG iterations across all RHS columns.
    pub total_pcg_iters: usize,
    /// Whether every AMG-PCG column converged.
    pub all_converged: bool,
    /// Median 1-hop ALT distance normalization factor applied (`1.0` if disabled).
    pub edge_med_scale: f64,
}

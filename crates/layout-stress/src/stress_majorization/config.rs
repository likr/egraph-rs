use egraph_core::{CoreError, CoreResult};

/// Pair sparsification policy for [`StressMajorizationSolver`](super::StressMajorizationSolver).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum StressSparsificationPolicy {
    /// Exact all-pairs stress majorization with zero sparsification (`v6.0.0` default).
    #[default]
    None,
    /// Effective-resistance spectral sparsification ($p_e \propto \ell_e^{(W)} = w_e R_{\mathrm{eff}}^{(W)}(e)$).
    PureResistance {
        /// Spectral approximation parameter $\varepsilon \in (0, 1)$.
        epsilon: f64,
        /// Explicit deterministic PRNG seed for resistance estimation and pair sampling.
        seed: u64,
    },
    /// Crofton--Coarea Dual-Leverage sparsification
    /// ($p_e \propto \ell_e^{(W)} + \ell_e^{(WD)} + \frac{w_e d_e^2}{\sum_f w_f d_f^2}$).
    DualLeverage {
        /// Spectral and quadratic-stress approximation parameter $\varepsilon \in (0, 1)$.
        epsilon: f64,
        /// Explicit deterministic PRNG seed for resistance estimation and pair sampling.
        seed: u64,
    },
}

/// Hyperparameters for [`StressMajorizationSolver`](super::StressMajorizationSolver).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct StressMajorizationConfig {
    /// Relative stress convergence tolerance (`default: 1e-4`).
    pub epsilon: f64,
    /// Maximum outer stress majorization iterations (`default: 100`).
    pub max_iterations: usize,
    /// Inner Jacobi-PCG residual tolerance (`default: 1e-6`).
    pub pcg_tolerance: f64,
    /// Optional explicit inner PCG iteration cap (`None` uses `(2 * n).max(16)`).
    pub pcg_max_iterations: Option<usize>,
    /// Minimum pair separation below which majorizing forces are skipped (`default: 1e-4`).
    ///
    /// Preserving `1e-4` guards against `1 / norm` blowup when nodes nearly coincide. For graphs
    /// with structural twins or closely initialized nodes (`1e-12 <= norm < 1e-4`), lowering this
    /// threshold via [`Self::with_min_norm`] lets majorization push them apart; for exact
    /// coincident pairs (`norm == 0.0`), enable [`Self::with_coincident_escape`].
    pub min_norm: f64,
    /// Backtracking step factors for Riemannian geodesic SMACOF (`default: [0.75, 0.5, 0.25, 0.125, 0.0625, 0.03125]`).
    pub backtrack_alphas: Vec<f64>,
    /// Opt-in deterministic unit escape direction when `norm < min_norm` and `d_target > 0.0` (`default: false`).
    ///
    /// Disabled by default to preserve `v6.0.0` behavior; enable via
    /// [`Self::with_coincident_escape`] to deterministically separate coincident structural twins.
    pub coincident_escape: bool,
    /// Opt-in pair sparsification policy (`default: StressSparsificationPolicy::None`).
    ///
    /// Disabled by default to preserve exact all-pairs `v6.0.0` stress majorization.
    pub sparsification: StressSparsificationPolicy,
}

impl Default for StressMajorizationConfig {
    fn default() -> Self {
        Self {
            epsilon: 1e-4,
            max_iterations: 100,
            pcg_tolerance: 1e-6,
            pcg_max_iterations: None,
            min_norm: 1e-4,
            backtrack_alphas: vec![0.75, 0.5, 0.25, 0.125, 0.0625, 0.03125],
            coincident_escape: false,
            sparsification: StressSparsificationPolicy::None,
        }
    }
}

impl StressMajorizationConfig {
    /// Creates a new [`StressMajorizationConfig`] initialized to [`Self::default`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the relative stress convergence tolerance `epsilon`.
    #[inline]
    pub fn epsilon(&self) -> f64 {
        self.epsilon
    }

    /// Returns the maximum outer stress majorization iterations `max_iterations`.
    #[inline]
    pub fn max_iterations(&self) -> usize {
        self.max_iterations
    }

    /// Returns the inner Jacobi-PCG residual tolerance `pcg_tolerance`.
    #[inline]
    pub fn pcg_tolerance(&self) -> f64 {
        self.pcg_tolerance
    }

    /// Returns the optional explicit inner PCG iteration cap `pcg_max_iterations`.
    #[inline]
    pub fn pcg_max_iterations(&self) -> Option<usize> {
        self.pcg_max_iterations
    }

    /// Returns the minimum pair separation `min_norm`.
    #[inline]
    pub fn min_norm(&self) -> f64 {
        self.min_norm
    }

    /// Returns the backtracking step factors for Riemannian geodesic SMACOF.
    #[inline]
    pub fn backtrack_alphas(&self) -> &[f64] {
        &self.backtrack_alphas
    }

    /// Returns whether deterministic coincident-pair escape is enabled (`default: false`).
    #[inline]
    pub fn coincident_escape(&self) -> bool {
        self.coincident_escape
    }

    /// Returns the pair sparsification policy (`default: StressSparsificationPolicy::None`).
    #[inline]
    pub fn sparsification(&self) -> StressSparsificationPolicy {
        self.sparsification
    }

    /// Sets the relative stress convergence tolerance `epsilon`.
    pub fn with_epsilon(mut self, epsilon: f64) -> Self {
        self.epsilon = epsilon;
        self
    }

    /// Sets the maximum outer stress majorization iterations `max_iterations`.
    pub fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Sets the inner Jacobi-PCG residual tolerance `pcg_tolerance`.
    pub fn with_pcg_tolerance(mut self, pcg_tolerance: f64) -> Self {
        self.pcg_tolerance = pcg_tolerance;
        self
    }

    /// Sets the optional explicit inner PCG iteration cap `pcg_max_iterations`.
    pub fn with_pcg_max_iterations(mut self, pcg_max_iterations: Option<usize>) -> Self {
        self.pcg_max_iterations = pcg_max_iterations;
        self
    }

    /// Sets the minimum pair separation `min_norm` (`default: 1e-4`).
    ///
    /// Lowering `min_norm` (e.g., `1e-10`) allows near-coincident structural twins to separate
    /// when `norm >= min_norm`; combine with [`Self::with_coincident_escape`] if nodes may start
    /// at identical coordinates (`norm == 0.0`).
    pub fn with_min_norm(mut self, min_norm: f64) -> Self {
        self.min_norm = min_norm;
        self
    }

    /// Sets the backtracking step factors for Riemannian geodesic SMACOF.
    pub fn with_backtrack_alphas(mut self, backtrack_alphas: Vec<f64>) -> Self {
        self.backtrack_alphas = backtrack_alphas;
        self
    }

    /// Enables or disables deterministic coincident-pair escape (`default: false`).
    pub fn with_coincident_escape(mut self, enabled: bool) -> Self {
        self.coincident_escape = enabled;
        self
    }

    /// Sets the pair sparsification policy (`default: StressSparsificationPolicy::None`).
    pub fn with_sparsification(mut self, sparsification: StressSparsificationPolicy) -> Self {
        self.sparsification = sparsification;
        self
    }

    /// Validates and sets `epsilon`, rolling back on error.
    pub fn set_epsilon(&mut self, epsilon: f64) -> CoreResult<&mut Self> {
        let prev = self.epsilon;
        self.epsilon = epsilon;
        if let Err(err) = self.validate() {
            self.epsilon = prev;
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

    /// Validates and sets `pcg_tolerance`, rolling back on error.
    pub fn set_pcg_tolerance(&mut self, pcg_tolerance: f64) -> CoreResult<&mut Self> {
        let prev = self.pcg_tolerance;
        self.pcg_tolerance = pcg_tolerance;
        if let Err(err) = self.validate() {
            self.pcg_tolerance = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `pcg_max_iterations`, rolling back on error.
    pub fn set_pcg_max_iterations(
        &mut self,
        pcg_max_iterations: Option<usize>,
    ) -> CoreResult<&mut Self> {
        let prev = self.pcg_max_iterations;
        self.pcg_max_iterations = pcg_max_iterations;
        if let Err(err) = self.validate() {
            self.pcg_max_iterations = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `min_norm`, rolling back on error.
    pub fn set_min_norm(&mut self, min_norm: f64) -> CoreResult<&mut Self> {
        let prev = self.min_norm;
        self.min_norm = min_norm;
        if let Err(err) = self.validate() {
            self.min_norm = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `backtrack_alphas`, rolling back on error.
    pub fn set_backtrack_alphas(&mut self, backtrack_alphas: Vec<f64>) -> CoreResult<&mut Self> {
        let prev = std::mem::replace(&mut self.backtrack_alphas, backtrack_alphas);
        if let Err(err) = self.validate() {
            self.backtrack_alphas = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Sets whether deterministic coincident-pair escape is enabled.
    #[inline]
    pub fn set_coincident_escape(&mut self, enabled: bool) -> &mut Self {
        self.coincident_escape = enabled;
        self
    }

    /// Validates and sets `sparsification`, rolling back on error.
    pub fn set_sparsification(
        &mut self,
        sparsification: StressSparsificationPolicy,
    ) -> CoreResult<&mut Self> {
        let prev = self.sparsification;
        self.sparsification = sparsification;
        if let Err(err) = self.validate() {
            self.sparsification = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates stress majorization parameters.
    pub fn validate(&self) -> CoreResult<()> {
        if !self.epsilon.is_finite() {
            return Err(CoreError::non_finite("StressMajorizationConfig::epsilon"));
        }
        if self.epsilon < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "epsilon must be >= 0.0, got {}",
                self.epsilon
            )));
        }
        if !self.pcg_tolerance.is_finite() {
            return Err(CoreError::non_finite(
                "StressMajorizationConfig::pcg_tolerance",
            ));
        }
        if self.pcg_tolerance < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "pcg_tolerance must be >= 0.0, got {}",
                self.pcg_tolerance
            )));
        }
        if let Some(m) = self.pcg_max_iterations
            && m == 0
        {
            return Err(CoreError::invalid_input(
                "pcg_max_iterations must be >= 1 when specified",
            ));
        }
        if !self.min_norm.is_finite() {
            return Err(CoreError::non_finite("StressMajorizationConfig::min_norm"));
        }
        if self.min_norm <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "min_norm must be > 0.0, got {}",
                self.min_norm
            )));
        }
        if self.backtrack_alphas.is_empty() {
            return Err(CoreError::invalid_input(
                "StressMajorizationConfig::backtrack_alphas must be non-empty",
            ));
        }
        for &alpha in &self.backtrack_alphas {
            if !alpha.is_finite() {
                return Err(CoreError::non_finite(
                    "StressMajorizationConfig::backtrack_alphas",
                ));
            }
            if alpha <= 0.0 {
                return Err(CoreError::invalid_input(format!(
                    "StressMajorizationConfig::backtrack_alphas entries must be > 0.0, got {alpha}"
                )));
            }
        }
        match self.sparsification {
            StressSparsificationPolicy::None => {}
            StressSparsificationPolicy::PureResistance { epsilon, .. }
            | StressSparsificationPolicy::DualLeverage { epsilon, .. } => {
                if !epsilon.is_finite() {
                    return Err(CoreError::non_finite(
                        "StressMajorizationConfig::sparsification::epsilon",
                    ));
                }
                if epsilon <= 0.0 || epsilon >= 1.0 {
                    return Err(CoreError::invalid_input(format!(
                        "sparsification epsilon must be in (0.0, 1.0), got {epsilon}"
                    )));
                }
            }
        }
        Ok(())
    }
}

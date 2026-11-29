use egraph_core::{CoreError, CoreResult};

/// Hyperparameters for [`KamadaKawaiSolver`](super::KamadaKawaiSolver).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct KamadaKawaiConfig {
    /// Outer gradient-norm convergence threshold $\varepsilon > 0$ (`default: 1e-2`).
    pub eps: f64,
    /// Maximum Newton-Raphson inner iterations per selected node (`default: 50`).
    pub max_inner_iters: usize,
    /// Optional cap on outer node-selection steps (`None` uses `(10 * n).max(100)`).
    pub max_iterations: Option<usize>,
    /// Minimum tangent Hessian determinant/pivot tolerance before steepest-descent fallback (`default: 1e-12`).
    pub hessian_det_tol: f64,
    /// Minimum pairwise geodesic separation below which springs are skipped (`default: 1e-12`).
    pub min_separation: f64,
    /// Maximum Newton step norm per inner iteration (`default: 1e6`).
    pub max_newton_step: f64,
}

impl Default for KamadaKawaiConfig {
    fn default() -> Self {
        Self {
            eps: 1e-2,
            max_inner_iters: 50,
            max_iterations: None,
            hessian_det_tol: 1e-12,
            min_separation: 1e-12,
            max_newton_step: 1e6,
        }
    }
}

impl KamadaKawaiConfig {
    /// Creates a new [`KamadaKawaiConfig`] initialized to [`Self::default`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the outer gradient-norm convergence threshold `eps`.
    pub fn with_eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }

    /// Sets the maximum Newton-Raphson inner iterations per selected node.
    pub fn with_max_inner_iters(mut self, max_inner_iters: usize) -> Self {
        self.max_inner_iters = max_inner_iters;
        self
    }

    /// Sets the optional cap on outer node-selection steps.
    pub fn with_max_iterations(mut self, max_iterations: Option<usize>) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Sets the minimum tangent Hessian determinant/pivot tolerance `hessian_det_tol`.
    pub fn with_hessian_det_tol(mut self, hessian_det_tol: f64) -> Self {
        self.hessian_det_tol = hessian_det_tol;
        self
    }

    /// Sets the minimum pairwise geodesic separation `min_separation`.
    pub fn with_min_separation(mut self, min_separation: f64) -> Self {
        self.min_separation = min_separation;
        self
    }

    /// Sets the maximum Newton step norm per inner iteration `max_newton_step`.
    pub fn with_max_newton_step(mut self, max_newton_step: f64) -> Self {
        self.max_newton_step = max_newton_step;
        self
    }

    /// Validates Kamada-Kawai hyperparameters.
    pub fn validate(&self) -> CoreResult<()> {
        if !self.eps.is_finite() {
            return Err(CoreError::non_finite("KamadaKawaiConfig::eps"));
        }
        if self.eps <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "eps must be > 0.0, got {}",
                self.eps
            )));
        }
        if self.max_inner_iters == 0 {
            return Err(CoreError::invalid_input("max_inner_iters must be >= 1"));
        }
        if !self.hessian_det_tol.is_finite() {
            return Err(CoreError::non_finite("KamadaKawaiConfig::hessian_det_tol"));
        }
        if self.hessian_det_tol < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "hessian_det_tol must be >= 0.0, got {}",
                self.hessian_det_tol
            )));
        }
        if !self.min_separation.is_finite() {
            return Err(CoreError::non_finite("KamadaKawaiConfig::min_separation"));
        }
        if self.min_separation < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "min_separation must be >= 0.0, got {}",
                self.min_separation
            )));
        }
        if !self.max_newton_step.is_finite() {
            return Err(CoreError::non_finite("KamadaKawaiConfig::max_newton_step"));
        }
        if self.max_newton_step <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "max_newton_step must be > 0.0, got {}",
                self.max_newton_step
            )));
        }
        Ok(())
    }
}

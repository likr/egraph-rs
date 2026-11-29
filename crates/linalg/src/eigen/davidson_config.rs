use egraph_core::{CoreError, CoreResult};

/// Preconditioned block Generalized Davidson eigensolver for the smallest eigenpairs of a
/// symmetric [`LinearOperator<f64>`](crate::operator::LinearOperator).
///
/// Unlike shift-invert [`LanczosEigen`](super::LanczosEigen) which requires accurate inner
/// inverse solves $(A + \sigma I)^{-1} x$, Generalized Davidson evaluates exact Rayleigh-Ritz
/// projections against `A` while accepting any inexact preconditioner (such as a single
/// `AmgPcgSolver` V-cycle or low-accuracy PCG solve) via [`LinearOperator::apply_block`](crate::operator::LinearOperator::apply_block).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct GeneralizedDavidsonEigen {
    /// Relative residual convergence tolerance $\|A u_j - \lambda_j u_j\|_2 / \max(|\lambda_j|, \mathrm{rel\_scale\_floor}) \le \mathrm{tol}$ (`default: 1e-4`).
    pub tol: f64,
    /// Maximum number of outer Davidson expansion/restart cycles (`default: 40`).
    pub max_iters: usize,
    /// Optional maximum search subspace dimension (`None` uses `(4 * k + 16)` up to `64`,
    /// scaling as `2 * k + 16` for larger `k`, with a minimum of `36`).
    pub subspace_dim: Option<usize>,
    /// Optional maximum expansion block width per outer cycle (`None` uses `8`).
    pub block_size: Option<usize>,
    /// Strictly positive denominator floor used in relative residual checks (`default: 1e-6`).
    pub rel_scale_floor: f64,
    /// Deterministic PRNG seed for initial basis generation (`default: 42`).
    pub seed: u64,
}

impl Default for GeneralizedDavidsonEigen {
    fn default() -> Self {
        Self {
            tol: 1e-4,
            max_iters: 40,
            subspace_dim: None,
            block_size: None,
            rel_scale_floor: 1e-6,
            seed: 42,
        }
    }
}

impl GeneralizedDavidsonEigen {
    /// Creates a new [`GeneralizedDavidsonEigen`] configuration.
    pub fn new(tol: f64, max_iters: usize, seed: u64) -> Self {
        Self {
            tol,
            max_iters,
            seed,
            ..Self::default()
        }
    }

    /// Sets the relative residual convergence tolerance `tol`.
    pub fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Sets the maximum number of outer Davidson iterations `max_iters`.
    pub fn with_max_iters(mut self, max_iters: usize) -> Self {
        self.max_iters = max_iters;
        self
    }

    /// Sets the optional maximum search subspace dimension `subspace_dim`.
    pub fn with_subspace_dim(mut self, subspace_dim: Option<usize>) -> Self {
        self.subspace_dim = subspace_dim;
        self
    }

    /// Sets the optional maximum expansion block width `block_size`.
    pub fn with_block_size(mut self, block_size: Option<usize>) -> Self {
        self.block_size = block_size;
        self
    }

    /// Sets the relative residual denominator floor `rel_scale_floor`.
    pub fn with_rel_scale_floor(mut self, rel_scale_floor: f64) -> Self {
        self.rel_scale_floor = rel_scale_floor;
        self
    }

    /// Sets the deterministic PRNG seed `seed`.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Validates configuration parameters without requiring a matrix dimension.
    pub fn validate(&self) -> CoreResult<()> {
        if !self.tol.is_finite() {
            return Err(CoreError::non_finite("GeneralizedDavidsonEigen::tol"));
        }
        if self.tol <= 0.0 {
            return Err(CoreError::invalid_input(
                "GeneralizedDavidsonEigen::tol must be strictly positive",
            ));
        }
        if self.max_iters == 0 {
            return Err(CoreError::invalid_input(
                "GeneralizedDavidsonEigen::max_iters must be >= 1",
            ));
        }
        if let Some(sub) = self.subspace_dim
            && sub == 0
        {
            return Err(CoreError::invalid_input(
                "GeneralizedDavidsonEigen::subspace_dim must be >= 1",
            ));
        }
        if let Some(bs) = self.block_size
            && bs == 0
        {
            return Err(CoreError::invalid_input(
                "GeneralizedDavidsonEigen::block_size must be >= 1",
            ));
        }
        if !self.rel_scale_floor.is_finite() {
            return Err(CoreError::non_finite(
                "GeneralizedDavidsonEigen::rel_scale_floor",
            ));
        }
        if self.rel_scale_floor <= 0.0 {
            return Err(CoreError::invalid_input(
                "GeneralizedDavidsonEigen::rel_scale_floor must be strictly positive",
            ));
        }
        Ok(())
    }
}

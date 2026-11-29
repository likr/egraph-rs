use egraph_core::{CoreError, CoreResult};

/// Pure-Rust SpMV-only block thick-restart Lanczos eigensolver with two-pass MGS
/// reorthogonalization.
///
/// Uses block width $b = 4$ (when `k >= 2` and `n > 64`) so degenerate eigenvalues of
/// multiplicity up to 4 (e.g., 2D grids and periodic tori) are resolved deterministically
/// without relying on floating-point rounding drift.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct LanczosEigen {
    /// Relative convergence tolerance (weighted by spectral gap for tight meshes).
    pub tol: f64,
    /// Maximum number of thick-restart cycles.
    pub max_iters: usize,
    /// Optional explicit Krylov subspace size override.
    pub subspace_dim: Option<usize>,
    /// Deterministic PRNG seed for initial block and invariant-subspace recovery.
    pub seed: u64,
    /// Eigenvalue shift $\sigma$ used when solving $M v = \sigma v - L_{\mathrm{sym}} v$ (`> 0.0`, default `2.5`).
    pub laplacian_shift: f64,
}

impl Default for LanczosEigen {
    fn default() -> Self {
        Self {
            tol: 1e-6,
            max_iters: 500,
            subspace_dim: None,
            seed: 42,
            laplacian_shift: 2.5,
        }
    }
}

impl LanczosEigen {
    /// Creates a new [`LanczosEigen`] solver configuration.
    pub fn new(tol: f64, max_iters: usize, seed: u64) -> Self {
        Self {
            tol,
            max_iters,
            subspace_dim: None,
            seed,
            laplacian_shift: 2.5,
        }
    }

    /// Returns the relative convergence tolerance `tol`.
    #[inline]
    pub fn tol(&self) -> f64 {
        self.tol
    }

    /// Returns the maximum number of thick-restart cycles `max_iters`.
    #[inline]
    pub fn max_iters(&self) -> usize {
        self.max_iters
    }

    /// Returns the optional explicit Krylov subspace size override `subspace_dim`.
    #[inline]
    pub fn subspace_dim(&self) -> Option<usize> {
        self.subspace_dim
    }

    /// Returns the deterministic PRNG `seed`.
    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Returns the shifted Laplacian spectral shift `laplacian_shift` (`> 0.0`).
    #[inline]
    pub fn laplacian_shift(&self) -> f64 {
        self.laplacian_shift
    }

    /// Sets the relative convergence tolerance `tol`.
    pub fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Sets the maximum number of thick-restart cycles `max_iters`.
    pub fn with_max_iters(mut self, max_iters: usize) -> Self {
        self.max_iters = max_iters;
        self
    }

    /// Sets the optional explicit Krylov subspace size override `subspace_dim`.
    pub fn with_subspace_dim(mut self, subspace_dim: Option<usize>) -> Self {
        self.subspace_dim = subspace_dim;
        self
    }

    /// Sets the deterministic PRNG `seed`.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Sets the shifted Laplacian spectral shift `laplacian_shift`.
    pub fn with_laplacian_shift(mut self, laplacian_shift: f64) -> Self {
        self.laplacian_shift = laplacian_shift;
        self
    }

    /// Validates and sets `tol`, rolling back on error.
    pub fn set_tol(&mut self, tol: f64) -> CoreResult<&mut Self> {
        let prev = self.tol;
        self.tol = tol;
        if let Err(err) = self.validate() {
            self.tol = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `max_iters`, rolling back on error.
    pub fn set_max_iters(&mut self, max_iters: usize) -> CoreResult<&mut Self> {
        let prev = self.max_iters;
        self.max_iters = max_iters;
        if let Err(err) = self.validate() {
            self.max_iters = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `subspace_dim`, rolling back on error.
    pub fn set_subspace_dim(&mut self, subspace_dim: Option<usize>) -> CoreResult<&mut Self> {
        let prev = self.subspace_dim;
        self.subspace_dim = subspace_dim;
        if let Err(err) = self.validate() {
            self.subspace_dim = prev;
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

    /// Validates and sets `laplacian_shift`, rolling back on error.
    pub fn set_laplacian_shift(&mut self, laplacian_shift: f64) -> CoreResult<&mut Self> {
        let prev = self.laplacian_shift;
        self.laplacian_shift = laplacian_shift;
        if let Err(err) = self.validate() {
            self.laplacian_shift = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates all Lanczos eigensolver configuration parameters.
    pub fn validate(&self) -> CoreResult<()> {
        if !self.tol.is_finite() {
            return Err(CoreError::non_finite("LanczosEigen::tol"));
        }
        if self.tol <= 0.0 {
            return Err(CoreError::invalid_input("tol must be strictly positive"));
        }
        if self.max_iters == 0 {
            return Err(CoreError::invalid_input("max_iters must be >= 1"));
        }
        if let Some(dim) = self.subspace_dim
            && dim == 0
        {
            return Err(CoreError::invalid_input("subspace_dim must be >= 1"));
        }
        if !self.laplacian_shift.is_finite() {
            return Err(CoreError::non_finite("LanczosEigen::laplacian_shift"));
        }
        if self.laplacian_shift <= 0.0 {
            return Err(CoreError::invalid_input(
                "laplacian_shift must be strictly positive",
            ));
        }
        Ok(())
    }
}

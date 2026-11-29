use egraph_core::{CoreError, CoreResult};

use crate::amg_pcg::AmgPcgConfig;

/// Configuration for [`compute_effective_resistances`](super::compute_effective_resistances).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct EffectiveResistanceConfig {
    /// Number of Spielman-Srivastava Johnson-Lindenstrauss projection columns (`default: 128`).
    pub jl_dim: usize,
    /// Deterministic PRNG seed for JL Rademacher edge probes (`default: 42`).
    pub seed: u64,
    /// If `true`, input graph weights are interpreted as edge lengths $l_e$ ($w_e = 1/l_e$);
    /// if `false`, weights are interpreted directly as conductances $w_e$ ($l_e = 1/w_e$).
    pub weights_are_lengths: bool,
    /// Optional exact solver override: `Some(true)` forces dense $L^\dagger$ (allowed for $N \le \mathrm{max\_exact\_nodes}$),
    /// `Some(false)` forces JL + `AmgPcgSolver`, and `None` uses exact when $N \le \mathrm{exact\_max\_nodes}$.
    pub exact: Option<bool>,
    /// Automatic exact-solver node threshold when `exact` is `None` (`default: 256`).
    pub exact_max_nodes: usize,
    /// Relative eigenvalue threshold for Moore-Penrose pseudoinverse $L^\dagger$ (`default: 1e-12`).
    pub eig_eps: f64,
    /// AMG-PCG configuration used by the JL path (`default: AmgPcgConfig::default()`).
    pub amg_config: AmgPcgConfig,
    /// Hard upper bound on dense exact Jacobi eigendecomposition to avoid OOM (`>= 1`, default `512`).
    pub max_exact_nodes: usize,
    /// Maximum Jacobi rotation sweeps for exact dense pseudoinverse (`>= 1`, default `120`).
    pub exact_jacobi_max_sweeps: usize,
    /// Convergence tolerance for exact dense Jacobi pseudoinverse (`> 0.0`, default `1e-12`).
    pub exact_jacobi_tol: f64,
    /// Minimum positive effective resistance denominator below which link curvature is clamped to `0.0` (`>= 0.0`, default `1e-15`).
    pub link_resistance_eps: f64,
}

impl Default for EffectiveResistanceConfig {
    fn default() -> Self {
        Self {
            jl_dim: 128,
            seed: 42,
            weights_are_lengths: true,
            exact: None,
            exact_max_nodes: 256,
            eig_eps: 1e-12,
            amg_config: AmgPcgConfig::default(),
            max_exact_nodes: 512,
            exact_jacobi_max_sweeps: 120,
            exact_jacobi_tol: 1e-12,
            link_resistance_eps: 1e-15,
        }
    }
}

impl EffectiveResistanceConfig {
    /// Creates a new [`EffectiveResistanceConfig`] initialized with default parameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of Johnson-Lindenstrauss projection columns `jl_dim`.
    #[inline]
    pub fn jl_dim(&self) -> usize {
        self.jl_dim
    }

    /// Returns the deterministic PRNG seed `seed`.
    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Returns whether input graph edge weights are lengths (`true`) or conductances (`false`).
    #[inline]
    pub fn weights_are_lengths(&self) -> bool {
        self.weights_are_lengths
    }

    /// Returns the optional exact solver override `exact`.
    #[inline]
    pub fn exact(&self) -> Option<bool> {
        self.exact
    }

    /// Returns the automatic exact-solver node threshold `exact_max_nodes`.
    #[inline]
    pub fn exact_max_nodes(&self) -> usize {
        self.exact_max_nodes
    }

    /// Returns the relative eigenvalue threshold for $L^\dagger$ `eig_eps`.
    #[inline]
    pub fn eig_eps(&self) -> f64 {
        self.eig_eps
    }

    /// Returns the AMG-PCG solver configuration `amg_config`.
    #[inline]
    pub fn amg_config(&self) -> &AmgPcgConfig {
        &self.amg_config
    }

    /// Returns the hard upper bound on dense exact Jacobi eigendecomposition `max_exact_nodes`.
    #[inline]
    pub fn max_exact_nodes(&self) -> usize {
        self.max_exact_nodes
    }

    /// Returns the maximum Jacobi rotation sweeps for exact dense pseudoinverse.
    #[inline]
    pub fn exact_jacobi_max_sweeps(&self) -> usize {
        self.exact_jacobi_max_sweeps
    }

    /// Returns the convergence tolerance for exact dense Jacobi pseudoinverse.
    #[inline]
    pub fn exact_jacobi_tol(&self) -> f64 {
        self.exact_jacobi_tol
    }

    /// Returns the minimum positive effective resistance denominator threshold.
    #[inline]
    pub fn link_resistance_eps(&self) -> f64 {
        self.link_resistance_eps
    }

    /// Sets the number of Johnson-Lindenstrauss projection columns `jl_dim`.
    pub fn with_jl_dim(mut self, jl_dim: usize) -> Self {
        self.jl_dim = jl_dim;
        self
    }

    /// Sets the deterministic PRNG seed `seed`.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Sets whether input graph edge weights are lengths (`true`) or conductances (`false`).
    pub fn with_weights_are_lengths(mut self, weights_are_lengths: bool) -> Self {
        self.weights_are_lengths = weights_are_lengths;
        self
    }

    /// Sets the optional exact solver override `exact`.
    pub fn with_exact(mut self, exact: Option<bool>) -> Self {
        self.exact = exact;
        self
    }

    /// Sets the automatic exact-solver node threshold `exact_max_nodes`.
    pub fn with_exact_max_nodes(mut self, exact_max_nodes: usize) -> Self {
        self.exact_max_nodes = exact_max_nodes;
        self
    }

    /// Sets the relative eigenvalue threshold for $L^\dagger$ `eig_eps`.
    pub fn with_eig_eps(mut self, eig_eps: f64) -> Self {
        self.eig_eps = eig_eps;
        self
    }

    /// Sets the AMG-PCG solver configuration `amg_config`.
    pub fn with_amg_config(mut self, amg_config: AmgPcgConfig) -> Self {
        self.amg_config = amg_config;
        self
    }

    /// Sets the hard upper bound on dense exact Jacobi eigendecomposition `max_exact_nodes`.
    pub fn with_max_exact_nodes(mut self, max_exact_nodes: usize) -> Self {
        self.max_exact_nodes = max_exact_nodes;
        self
    }

    /// Sets the maximum Jacobi rotation sweeps for exact dense pseudoinverse.
    pub fn with_exact_jacobi_max_sweeps(mut self, exact_jacobi_max_sweeps: usize) -> Self {
        self.exact_jacobi_max_sweeps = exact_jacobi_max_sweeps;
        self
    }

    /// Sets the convergence tolerance for exact dense Jacobi pseudoinverse.
    pub fn with_exact_jacobi_tol(mut self, exact_jacobi_tol: f64) -> Self {
        self.exact_jacobi_tol = exact_jacobi_tol;
        self
    }

    /// Sets the minimum positive effective resistance denominator threshold.
    pub fn with_link_resistance_eps(mut self, link_resistance_eps: f64) -> Self {
        self.link_resistance_eps = link_resistance_eps;
        self
    }

    /// Validates and sets `jl_dim`, rolling back on error.
    pub fn set_jl_dim(&mut self, v: usize) -> CoreResult<&mut Self> {
        let p = self.jl_dim;
        self.jl_dim = v;
        if let Err(e) = self.validate() {
            self.jl_dim = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates configuration and sets `seed`, rolling back on error.
    pub fn set_seed(&mut self, v: u64) -> CoreResult<&mut Self> {
        let p = self.seed;
        self.seed = v;
        if let Err(e) = self.validate() {
            self.seed = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates configuration and sets `weights_are_lengths`, rolling back on error.
    pub fn set_weights_are_lengths(&mut self, v: bool) -> CoreResult<&mut Self> {
        let p = self.weights_are_lengths;
        self.weights_are_lengths = v;
        if let Err(e) = self.validate() {
            self.weights_are_lengths = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates configuration and sets `exact`, rolling back on error.
    pub fn set_exact(&mut self, v: Option<bool>) -> CoreResult<&mut Self> {
        let p = self.exact;
        self.exact = v;
        if let Err(e) = self.validate() {
            self.exact = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates configuration and sets `exact_max_nodes`, rolling back on error.
    pub fn set_exact_max_nodes(&mut self, v: usize) -> CoreResult<&mut Self> {
        let p = self.exact_max_nodes;
        self.exact_max_nodes = v;
        if let Err(e) = self.validate() {
            self.exact_max_nodes = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates and sets `eig_eps`, rolling back on error.
    pub fn set_eig_eps(&mut self, v: f64) -> CoreResult<&mut Self> {
        let p = self.eig_eps;
        self.eig_eps = v;
        if let Err(e) = self.validate() {
            self.eig_eps = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates and sets `amg_config`, rolling back on error.
    pub fn set_amg_config(&mut self, v: AmgPcgConfig) -> CoreResult<&mut Self> {
        let p = self.amg_config.clone();
        self.amg_config = v;
        if let Err(e) = self.validate() {
            self.amg_config = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates and sets `max_exact_nodes`, rolling back on error.
    pub fn set_max_exact_nodes(&mut self, v: usize) -> CoreResult<&mut Self> {
        let p = self.max_exact_nodes;
        self.max_exact_nodes = v;
        if let Err(e) = self.validate() {
            self.max_exact_nodes = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates and sets `exact_jacobi_max_sweeps`, rolling back on error.
    pub fn set_exact_jacobi_max_sweeps(&mut self, v: usize) -> CoreResult<&mut Self> {
        let p = self.exact_jacobi_max_sweeps;
        self.exact_jacobi_max_sweeps = v;
        if let Err(e) = self.validate() {
            self.exact_jacobi_max_sweeps = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates and sets `exact_jacobi_tol`, rolling back on error.
    pub fn set_exact_jacobi_tol(&mut self, v: f64) -> CoreResult<&mut Self> {
        let p = self.exact_jacobi_tol;
        self.exact_jacobi_tol = v;
        if let Err(e) = self.validate() {
            self.exact_jacobi_tol = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates and sets `link_resistance_eps`, rolling back on error.
    pub fn set_link_resistance_eps(&mut self, v: f64) -> CoreResult<&mut Self> {
        let p = self.link_resistance_eps;
        self.link_resistance_eps = v;
        if let Err(e) = self.validate() {
            self.link_resistance_eps = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates all effective-resistance parameters.
    pub fn validate(&self) -> CoreResult<()> {
        if self.jl_dim == 0 {
            return Err(CoreError::invalid_input("jl_dim must be >= 1"));
        }
        if !self.eig_eps.is_finite() || self.eig_eps < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "eig_eps must be finite and >= 0.0, got {}",
                self.eig_eps
            )));
        }
        if self.max_exact_nodes == 0 {
            return Err(CoreError::invalid_input("max_exact_nodes must be >= 1"));
        }
        if self.exact_jacobi_max_sweeps == 0 {
            return Err(CoreError::invalid_input(
                "exact_jacobi_max_sweeps must be >= 1",
            ));
        }
        if !self.exact_jacobi_tol.is_finite() {
            return Err(CoreError::non_finite(
                "EffectiveResistanceConfig::exact_jacobi_tol",
            ));
        }
        if self.exact_jacobi_tol <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "exact_jacobi_tol must be finite and > 0.0, got {}",
                self.exact_jacobi_tol
            )));
        }
        if !self.link_resistance_eps.is_finite() {
            return Err(CoreError::non_finite(
                "EffectiveResistanceConfig::link_resistance_eps",
            ));
        }
        if self.link_resistance_eps < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "link_resistance_eps must be finite and >= 0.0, got {}",
                self.link_resistance_eps
            )));
        }
        self.amg_config.validate()
    }
}

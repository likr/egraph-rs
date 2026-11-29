use egraph_core::{CoreError, CoreResult};

/// Configuration for spectral upper bound estimation (`estimate_lambda_max*`) on [`super::CsrMatrix`]
/// and matrix-free [`crate::LinearOperator`] instances.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct SpectrumEstimateConfig {
    /// Number of deterministic Rademacher power-iteration steps (`>= 1`, default `10`).
    pub power_iters: usize,
    /// Multiplicative safety margin applied to the power-iteration Rayleigh quotient (`>= 1.0`, default `1.02`).
    pub power_safety_factor: f64,
    /// Number of Lanczos tridiagonalization steps (`>= 1`, default `16`).
    pub lanczos_steps: usize,
    /// Multiplicative safety margin applied to the Lanczos Ritz upper bound (`>= 1.0`, default `1.05`).
    pub lanczos_safety_factor: f64,
    /// Deterministic PRNG seed controlling Rademacher probe initialization (default `42`).
    pub seed: u64,
}

impl Default for SpectrumEstimateConfig {
    fn default() -> Self {
        Self {
            power_iters: 10,
            power_safety_factor: 1.02,
            lanczos_steps: 16,
            lanczos_safety_factor: 1.05,
            seed: 42,
        }
    }
}

impl SpectrumEstimateConfig {
    /// Creates a new [`SpectrumEstimateConfig`] initialized to [`Self::default`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of power-iteration steps (`>= 1`).
    #[inline]
    pub fn power_iters(&self) -> usize {
        self.power_iters
    }

    /// Returns the multiplicative safety margin for power iteration (`>= 1.0`).
    #[inline]
    pub fn power_safety_factor(&self) -> f64 {
        self.power_safety_factor
    }

    /// Returns the number of Lanczos steps (`>= 1`).
    #[inline]
    pub fn lanczos_steps(&self) -> usize {
        self.lanczos_steps
    }

    /// Returns the multiplicative safety margin for Lanczos estimation (`>= 1.0`).
    #[inline]
    pub fn lanczos_safety_factor(&self) -> f64 {
        self.lanczos_safety_factor
    }

    /// Returns the deterministic PRNG seed.
    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Sets the number of power-iteration steps (`>= 1`).
    pub fn with_power_iters(mut self, power_iters: usize) -> Self {
        self.power_iters = power_iters;
        self
    }

    /// Sets the multiplicative safety margin for power iteration (`>= 1.0`).
    pub fn with_power_safety_factor(mut self, power_safety_factor: f64) -> Self {
        self.power_safety_factor = power_safety_factor;
        self
    }

    /// Sets the number of Lanczos steps (`>= 1`).
    pub fn with_lanczos_steps(mut self, lanczos_steps: usize) -> Self {
        self.lanczos_steps = lanczos_steps;
        self
    }

    /// Sets the multiplicative safety margin for Lanczos estimation (`>= 1.0`).
    pub fn with_lanczos_safety_factor(mut self, lanczos_safety_factor: f64) -> Self {
        self.lanczos_safety_factor = lanczos_safety_factor;
        self
    }

    /// Sets the deterministic PRNG seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Validates and sets `power_iters` (`>= 1`), rolling back on error.
    pub fn set_power_iters(&mut self, power_iters: usize) -> CoreResult<&mut Self> {
        let prev = self.power_iters;
        self.power_iters = power_iters;
        if let Err(err) = self.validate() {
            self.power_iters = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `power_safety_factor` (finite and `>= 1.0`), rolling back on error.
    pub fn set_power_safety_factor(&mut self, power_safety_factor: f64) -> CoreResult<&mut Self> {
        let prev = self.power_safety_factor;
        self.power_safety_factor = power_safety_factor;
        if let Err(err) = self.validate() {
            self.power_safety_factor = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `lanczos_steps` (`>= 1`), rolling back on error.
    pub fn set_lanczos_steps(&mut self, lanczos_steps: usize) -> CoreResult<&mut Self> {
        let prev = self.lanczos_steps;
        self.lanczos_steps = lanczos_steps;
        if let Err(err) = self.validate() {
            self.lanczos_steps = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `lanczos_safety_factor` (finite and `>= 1.0`), rolling back on error.
    pub fn set_lanczos_safety_factor(
        &mut self,
        lanczos_safety_factor: f64,
    ) -> CoreResult<&mut Self> {
        let prev = self.lanczos_safety_factor;
        self.lanczos_safety_factor = lanczos_safety_factor;
        if let Err(err) = self.validate() {
            self.lanczos_safety_factor = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates configuration and sets the deterministic PRNG seed, rolling back on error.
    pub fn set_seed(&mut self, seed: u64) -> CoreResult<&mut Self> {
        let prev = self.seed;
        self.seed = seed;
        if let Err(err) = self.validate() {
            self.seed = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates all spectral estimation parameters.
    pub fn validate(&self) -> CoreResult<()> {
        if self.power_iters == 0 {
            return Err(CoreError::invalid_input("power_iters must be >= 1"));
        }
        if !self.power_safety_factor.is_finite() {
            return Err(CoreError::non_finite(
                "SpectrumEstimateConfig::power_safety_factor",
            ));
        }
        if self.power_safety_factor < 1.0 {
            return Err(CoreError::invalid_input(format!(
                "power_safety_factor must be >= 1.0, got {}",
                self.power_safety_factor
            )));
        }
        if self.lanczos_steps == 0 {
            return Err(CoreError::invalid_input("lanczos_steps must be >= 1"));
        }
        if !self.lanczos_safety_factor.is_finite() {
            return Err(CoreError::non_finite(
                "SpectrumEstimateConfig::lanczos_safety_factor",
            ));
        }
        if self.lanczos_safety_factor < 1.0 {
            return Err(CoreError::invalid_input(format!(
                "lanczos_safety_factor must be >= 1.0, got {}",
                self.lanczos_safety_factor
            )));
        }
        Ok(())
    }
}

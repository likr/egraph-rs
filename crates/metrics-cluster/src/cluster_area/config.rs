use egraph_core::{CoreError, CoreResult};

/// Configuration parameters for [`super::cluster_area_faithfulness`] and
/// [`super::cluster_area_faithfulness_detail`].
///
/// # Physical Ink Threshold & Stencil Coverage Limit
/// Each in-bounds vertex splats a discrete Gaussian kernel with effective footprint
/// area $\approx \pi (2\sigma)^2$ (truncated at radius $R = \lceil 3.5\sigma \rceil$
/// grid cells). The global physical visibility threshold
/// $\tau = \tau_{\mathrm{frac}} \, \rho_{\mathrm{canv}}$ is intentionally
/// label-independent so that $\sum_k A_k^{\mathrm{vis}} = \sum_c \Phi(c)$ preserves
/// partition of unity and isolated single-point noise does not saturate full
/// $(2R+1)^2$ stencils. Because cluster $k$'s realizable visible area cannot exceed
/// $\sim n_k \pi (2\sigma)^2$ (and strictly $\le n_k (2R+1)^2$), faithful target
/// area proportion matching requires $p_k A_{\mathrm{disk}} \lesssim n_k \pi (2\sigma)^2$
/// and $\rho_k / \rho_{\mathrm{canv}} \gtrsim \tau_{\mathrm{frac}}$, where
/// $\rho_k = n_k / (p_k A_{\mathrm{disk}})$.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct ClusterAreaConfig {
    /// Maximum grid resolution along the unit radius $R_{95}$ (must be `>= 12`; default `128`).
    pub g_max: usize,
    /// Gaussian splatting kernel standard deviation in grid cells (must be finite `> 0.0`; default `0.85`).
    pub sigma_cells: f64,
    /// Over-compression / scatter-tolerance multiplier $\kappa$ (must be finite `> 0.0`; default `10.0`).
    pub kappa: f64,
    /// Physical visibility saturation threshold fraction $\tau_{\mathrm{frac}}$ of
    /// $\rho_{\mathrm{canv}} = N / A_{\mathrm{disk}}$ (must be finite `> 0.0`; default `0.18`).
    /// Preserved globally across all clusters to maintain partition of unity and suppress
    /// isolated-point false positives.
    pub tau_frac: f64,
    /// Radial inclusion boundary in units of $R_{95}$ (must be `> 0.0` and non-NaN; `+inf`
    /// selects dense-grid resolution-protection mode bounded by `max_grid_bins` while preserving
    /// `g_eff >= 12`; default `2.0`).
    pub boundary_r95: f64,
    /// Stevens power-law exponent $\gamma$ for Step 4 target cluster weights
    /// $p_k \propto (p_k^{(w)})^\gamma$ (must be finite `> 0.0`; default `1.0`).
    /// Practical exponents $\gamma \in [0.7, 1.0]$ remain well within the discrete
    /// Gaussian stencil coverage envelope $p_k A_{\mathrm{disk}} \lesssim n_k \pi (2\sigma)^2$.
    pub stevens_gamma: f64,
    /// Maximum grid half-width (`S <= 2 * max_grid_bins + 1`, default `1024`) to keep
    /// memory bounded even when `boundary_r95` is `+inf` or very large.
    pub max_grid_bins: usize,
    /// Minimum cluster dominance ratio $w_k(c) / w_{\mathrm{tot}}(c)$ required for a grid
    /// cell to participate in 8-connected spatial coherence (`C_coh`) without falling
    /// into a foreign-cluster barrier (in `(0.0, 1.0]`, default `0.30`).
    pub coh_dominance_min: f64,
}

impl Default for ClusterAreaConfig {
    fn default() -> Self {
        Self {
            g_max: 128,
            sigma_cells: 0.85,
            kappa: 10.0,
            tau_frac: 0.18,
            boundary_r95: 2.0,
            stevens_gamma: 1.0,
            max_grid_bins: 1024,
            coh_dominance_min: 0.30,
        }
    }
}

impl ClusterAreaConfig {
    /// Creates a new [`ClusterAreaConfig`] initialized to [`Self::default`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the maximum grid resolution `g_max`.
    #[inline]
    pub fn g_max(&self) -> usize {
        self.g_max
    }

    /// Returns the Gaussian splatting kernel standard deviation `sigma_cells`.
    #[inline]
    pub fn sigma_cells(&self) -> f64 {
        self.sigma_cells
    }

    /// Returns the over-compression / scatter-tolerance multiplier `kappa`.
    #[inline]
    pub fn kappa(&self) -> f64 {
        self.kappa
    }

    /// Returns the physical visibility saturation threshold fraction `tau_frac`.
    #[inline]
    pub fn tau_frac(&self) -> f64 {
        self.tau_frac
    }

    /// Returns the radial inclusion boundary `boundary_r95`.
    #[inline]
    pub fn boundary_r95(&self) -> f64 {
        self.boundary_r95
    }

    /// Returns the Stevens power-law exponent `stevens_gamma`.
    #[inline]
    pub fn stevens_gamma(&self) -> f64 {
        self.stevens_gamma
    }

    /// Returns the maximum grid half-width `max_grid_bins`.
    #[inline]
    pub fn max_grid_bins(&self) -> usize {
        self.max_grid_bins
    }

    /// Returns the minimum cluster dominance ratio `coh_dominance_min`.
    #[inline]
    pub fn coh_dominance_min(&self) -> f64 {
        self.coh_dominance_min
    }

    /// Sets the maximum grid resolution along the unit radius $R_{95}$.
    #[inline]
    pub fn with_g_max(mut self, g_max: usize) -> Self {
        self.g_max = g_max;
        self
    }

    /// Sets the Gaussian splatting kernel standard deviation in grid cells.
    #[inline]
    pub fn with_sigma_cells(mut self, sigma_cells: f64) -> Self {
        self.sigma_cells = sigma_cells;
        self
    }

    /// Sets the over-compression / scatter-tolerance multiplier $\kappa$.
    #[inline]
    pub fn with_kappa(mut self, kappa: f64) -> Self {
        self.kappa = kappa;
        self
    }

    /// Sets the physical visibility saturation threshold fraction $\tau_{\mathrm{frac}}$.
    #[inline]
    pub fn with_tau_frac(mut self, tau_frac: f64) -> Self {
        self.tau_frac = tau_frac;
        self
    }

    /// Sets the radial inclusion boundary in units of $R_{95}$.
    #[inline]
    pub fn with_boundary_r95(mut self, boundary_r95: f64) -> Self {
        self.boundary_r95 = boundary_r95;
        self
    }

    /// Sets the Stevens power-law exponent $\gamma$ for target cluster weights.
    #[inline]
    pub fn with_stevens_gamma(mut self, stevens_gamma: f64) -> Self {
        self.stevens_gamma = stevens_gamma;
        self
    }

    /// Sets the maximum grid half-width `max_grid_bins`.
    #[inline]
    pub fn with_max_grid_bins(mut self, max_grid_bins: usize) -> Self {
        self.max_grid_bins = max_grid_bins;
        self
    }

    /// Sets the minimum cluster dominance ratio `coh_dominance_min`.
    #[inline]
    pub fn with_coh_dominance_min(mut self, coh_dominance_min: f64) -> Self {
        self.coh_dominance_min = coh_dominance_min;
        self
    }

    /// Validates and sets `g_max`, rolling back on error.
    pub fn set_g_max(&mut self, g_max: usize) -> CoreResult<&mut Self> {
        let prev = self.g_max;
        self.g_max = g_max;
        if let Err(err) = self.validate() {
            self.g_max = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `sigma_cells`, rolling back on error.
    pub fn set_sigma_cells(&mut self, sigma_cells: f64) -> CoreResult<&mut Self> {
        let prev = self.sigma_cells;
        self.sigma_cells = sigma_cells;
        if let Err(err) = self.validate() {
            self.sigma_cells = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `kappa`, rolling back on error.
    pub fn set_kappa(&mut self, kappa: f64) -> CoreResult<&mut Self> {
        let prev = self.kappa;
        self.kappa = kappa;
        if let Err(err) = self.validate() {
            self.kappa = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `tau_frac`, rolling back on error.
    pub fn set_tau_frac(&mut self, tau_frac: f64) -> CoreResult<&mut Self> {
        let prev = self.tau_frac;
        self.tau_frac = tau_frac;
        if let Err(err) = self.validate() {
            self.tau_frac = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `boundary_r95`, rolling back on error.
    pub fn set_boundary_r95(&mut self, boundary_r95: f64) -> CoreResult<&mut Self> {
        let prev = self.boundary_r95;
        self.boundary_r95 = boundary_r95;
        if let Err(err) = self.validate() {
            self.boundary_r95 = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `stevens_gamma`, rolling back on error.
    pub fn set_stevens_gamma(&mut self, stevens_gamma: f64) -> CoreResult<&mut Self> {
        let prev = self.stevens_gamma;
        self.stevens_gamma = stevens_gamma;
        if let Err(err) = self.validate() {
            self.stevens_gamma = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `max_grid_bins`, rolling back on error.
    pub fn set_max_grid_bins(&mut self, max_grid_bins: usize) -> CoreResult<&mut Self> {
        let prev = self.max_grid_bins;
        self.max_grid_bins = max_grid_bins;
        if let Err(err) = self.validate() {
            self.max_grid_bins = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `coh_dominance_min`, rolling back on error.
    pub fn set_coh_dominance_min(&mut self, coh_dominance_min: f64) -> CoreResult<&mut Self> {
        let prev = self.coh_dominance_min;
        self.coh_dominance_min = coh_dominance_min;
        if let Err(err) = self.validate() {
            self.coh_dominance_min = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates all configuration parameters.
    pub fn validate(&self) -> CoreResult<()> {
        if self.g_max < 12 {
            return Err(CoreError::invalid_input(
                "ClusterAreaConfig::g_max must be >= 12",
            ));
        }
        if self.max_grid_bins < 2 {
            return Err(CoreError::invalid_input(
                "ClusterAreaConfig::max_grid_bins must be >= 2",
            ));
        }
        let max_s = self
            .max_grid_bins
            .checked_mul(2)
            .and_then(|v| v.checked_add(1));
        if max_s.and_then(|s| s.checked_mul(s)).is_none() {
            return Err(CoreError::invalid_input(
                "ClusterAreaConfig::max_grid_bins grid size overflow",
            ));
        }
        if !self.sigma_cells.is_finite() {
            return Err(CoreError::non_finite("ClusterAreaConfig::sigma_cells"));
        }
        if self.sigma_cells <= 0.0 {
            return Err(CoreError::invalid_input(
                "ClusterAreaConfig::sigma_cells must be strictly positive",
            ));
        }
        let r_stencil_f = (3.5 * self.sigma_cells).ceil();
        if !r_stencil_f.is_finite() || r_stencil_f > (self.max_grid_bins - 2) as f64 {
            return Err(CoreError::invalid_input(
                "ClusterAreaConfig::sigma_cells stencil radius exceeds maximum grid bound",
            ));
        }
        if !self.kappa.is_finite() {
            return Err(CoreError::non_finite("ClusterAreaConfig::kappa"));
        }
        if self.kappa <= 0.0 {
            return Err(CoreError::invalid_input(
                "ClusterAreaConfig::kappa must be strictly positive",
            ));
        }
        if !self.tau_frac.is_finite() {
            return Err(CoreError::non_finite("ClusterAreaConfig::tau_frac"));
        }
        if self.tau_frac <= 0.0 {
            return Err(CoreError::invalid_input(
                "ClusterAreaConfig::tau_frac must be strictly positive",
            ));
        }
        if self.boundary_r95.is_nan() {
            return Err(CoreError::non_finite("ClusterAreaConfig::boundary_r95"));
        }
        if self.boundary_r95 <= 0.0 {
            return Err(CoreError::invalid_input(
                "ClusterAreaConfig::boundary_r95 must be strictly positive",
            ));
        }
        if !self.stevens_gamma.is_finite() {
            return Err(CoreError::non_finite("ClusterAreaConfig::stevens_gamma"));
        }
        if self.stevens_gamma <= 0.0 {
            return Err(CoreError::invalid_input(
                "ClusterAreaConfig::stevens_gamma must be strictly positive",
            ));
        }
        if !self.coh_dominance_min.is_finite() {
            return Err(CoreError::non_finite(
                "ClusterAreaConfig::coh_dominance_min",
            ));
        }
        if self.coh_dominance_min <= 0.0 || self.coh_dominance_min > 1.0 {
            return Err(CoreError::invalid_input(
                "ClusterAreaConfig::coh_dominance_min must be in (0.0, 1.0]",
            ));
        }
        Ok(())
    }
}

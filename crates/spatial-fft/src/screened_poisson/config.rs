use egraph_core::{CoreError, CoreResult, Scalar};

/// Frequency-domain Green's operator used in [`super::ScreenedPoissonField2d`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum DensityFieldKernel {
    /// Long-range screened Poisson operator $\hat{G}(k) = (\|k\|^2 + \kappa_0^2)^{-1}$.
    #[default]
    ScreenedPoisson,
    /// Local single-Gaussian $L^2$ excess baseline $\hat{G}(k) = 1$.
    SingleGaussian,
}

/// Configuration for [`super::ScreenedPoissonField2d`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct ScreenedPoissonConfig {
    /// Density kernel operator (`default: DensityFieldKernel::ScreenedPoisson`).
    pub kernel: DensityFieldKernel,
    /// Active interior grid resolution $G \times G$ (`default: 512`, power of two `>= 16`).
    pub grid_size: usize,
    /// Zero-padding multiplier (`1` or `2`, `default: 2`).
    pub padding_factor: usize,
    /// Relative border margin around the particle bounding box (`default: 0.1`).
    pub margin_ratio: f64,
    /// Default Gaussian smoothing width $\sigma_0$ as a fraction of domain span (`default: 0.015`).
    pub sigma_ratio: f64,
    /// Optional explicit physical Gaussian smoothing width $\sigma_0 > 0$.
    pub sigma: Option<f64>,
    /// Default screening length $\kappa_0^{-1}$ as a fraction of domain span (`default: 0.20`).
    pub screening_length_ratio: f64,
    /// Optional explicit screening wavenumber $\kappa_0 > 0$.
    pub kappa: Option<f64>,
    /// Default upper density cap multiplier relative to uniform domain density (`default: 4.0`).
    pub rho_max_factor: f64,
    /// Optional explicit density upper bound $\rho_{\max} \ge 0$.
    pub rho_max: Option<f64>,
    /// Whether to apply the exact variational support mask $\mathbf{1}_{\{\rho_V > \rho_{\max}\}}$
    /// before the final $K_{\sigma_0}$ adjoint convolution (`default: true`).
    pub exact_adjoint: bool,
}

impl Default for ScreenedPoissonConfig {
    fn default() -> Self {
        Self {
            kernel: DensityFieldKernel::ScreenedPoisson,
            grid_size: 512,
            padding_factor: 2,
            margin_ratio: 0.1,
            sigma_ratio: 0.015,
            sigma: None,
            screening_length_ratio: 0.20,
            kappa: None,
            rho_max_factor: 4.0,
            rho_max: None,
            exact_adjoint: true,
        }
    }
}

impl ScreenedPoissonConfig {
    /// Sets the frequency-domain Green's operator kernel.
    pub fn with_kernel(mut self, kernel: DensityFieldKernel) -> Self {
        self.kernel = kernel;
        self
    }

    /// Sets the active interior grid resolution $G \times G$.
    pub fn with_grid_size(mut self, grid_size: usize) -> Self {
        self.grid_size = grid_size;
        self
    }

    /// Sets the zero-padding multiplier (`1` or `2`).
    pub fn with_padding_factor(mut self, padding_factor: usize) -> Self {
        self.padding_factor = padding_factor;
        self
    }

    /// Sets the relative border margin around the particle bounding box.
    pub fn with_margin_ratio(mut self, margin_ratio: f64) -> Self {
        self.margin_ratio = margin_ratio;
        self
    }

    /// Sets the default Gaussian smoothing width $\sigma_0$ as a fraction of domain span.
    pub fn with_sigma_ratio(mut self, sigma_ratio: f64) -> Self {
        self.sigma_ratio = sigma_ratio;
        self
    }

    /// Sets an optional explicit physical Gaussian smoothing width $\sigma_0 > 0$.
    pub fn with_sigma(mut self, sigma: Option<f64>) -> Self {
        self.sigma = sigma;
        self
    }

    /// Sets the default screening length $\kappa_0^{-1}$ as a fraction of domain span.
    pub fn with_screening_length_ratio(mut self, screening_length_ratio: f64) -> Self {
        self.screening_length_ratio = screening_length_ratio;
        self
    }

    /// Sets an optional explicit screening wavenumber $\kappa_0 > 0$.
    pub fn with_kappa(mut self, kappa: Option<f64>) -> Self {
        self.kappa = kappa;
        self
    }

    /// Sets the default upper density cap multiplier relative to uniform domain density.
    pub fn with_rho_max_factor(mut self, rho_max_factor: f64) -> Self {
        self.rho_max_factor = rho_max_factor;
        self
    }

    /// Sets an optional explicit density upper bound $\rho_{\max} \ge 0$.
    pub fn with_rho_max(mut self, rho_max: Option<f64>) -> Self {
        self.rho_max = rho_max;
        self
    }

    /// Sets whether to apply the exact variational support mask before the adjoint convolution.
    pub fn with_exact_adjoint(mut self, exact_adjoint: bool) -> Self {
        self.exact_adjoint = exact_adjoint;
        self
    }

    /// Validates all field hyperparameters.
    pub fn validate(&self) -> CoreResult<()> {
        if self.grid_size < 16 || !self.grid_size.is_power_of_two() {
            return Err(CoreError::invalid_input(format!(
                "grid_size must be a power of two >= 16, got {}",
                self.grid_size
            )));
        }
        if self.padding_factor != 1 && self.padding_factor != 2 {
            return Err(CoreError::invalid_input(format!(
                "padding_factor must be 1 or 2, got {}",
                self.padding_factor
            )));
        }
        if !self.margin_ratio.is_finite() || self.margin_ratio < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "margin_ratio must be finite and >= 0.0, got {}",
                self.margin_ratio
            )));
        }
        if !self.sigma_ratio.is_finite() || self.sigma_ratio <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "sigma_ratio must be finite and > 0.0, got {}",
                self.sigma_ratio
            )));
        }
        if let Some(s) = self.sigma
            && (!s.is_finite() || s <= 0.0)
        {
            return Err(CoreError::invalid_input(format!(
                "sigma must be finite and > 0.0, got {s}"
            )));
        }
        if !self.screening_length_ratio.is_finite() || self.screening_length_ratio <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "screening_length_ratio must be finite and > 0.0, got {}",
                self.screening_length_ratio
            )));
        }
        if let Some(k) = self.kappa
            && (!k.is_finite() || k <= 0.0)
        {
            return Err(CoreError::invalid_input(format!(
                "kappa must be finite and > 0.0, got {k}"
            )));
        }
        if !self.rho_max_factor.is_finite() || self.rho_max_factor < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "rho_max_factor must be finite and >= 0.0, got {}",
                self.rho_max_factor
            )));
        }
        if let Some(r) = self.rho_max
            && (!r.is_finite() || r < 0.0)
        {
            return Err(CoreError::invalid_input(format!(
                "rho_max must be finite and >= 0.0, got {r}"
            )));
        }
        Ok(())
    }
}

/// Diagnostic telemetry produced by [`super::ScreenedPoissonField2d::evaluate`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ScreenedPoissonStats {
    /// Discrete Parseval variational energy $\mathcal{L}_{\mathrm{dens}}(X) \ge 0$.
    pub energy: f64,
    /// Peak smoothed density $\max_p \rho_V(p)$ on the grid.
    pub max_density: f64,
    /// Fraction of active interior grid cells where $\rho_V > \rho_{\max}$.
    pub excess_fraction: f64,
    /// Integrated excess density mass $\int \delta\rho(p)\,dp \in [0, 1]$.
    pub excess_mass: f64,
    /// Effective Gaussian smoothing width $\sigma_0$ used.
    pub sigma_used: f64,
    /// Effective screening wavenumber $\kappa_0$ used.
    pub kappa_used: f64,
    /// Effective upper density threshold $\rho_{\max}$ used.
    pub rho_max_used: f64,
    /// Active grid dimension $G$.
    pub grid_dim: usize,
    /// Padded FFT dimension $G_{\mathrm{pad}} = G \cdot \mathrm{padding\_factor}$.
    pub pad_dim: usize,
    /// Number of 2D R2C/C2R FFT calls executed in this evaluation (`0`, `2`, `4`, or `6`).
    pub fft_2d_calls: u64,
    /// `true` when zero cells exceeded $\rho_{\max}$ and the solve exited after smoothing.
    pub early_exit_no_excess: bool,
}

impl ScreenedPoissonStats {
    /// Returns the C3 $O(\kappa^{-2})$ upper bound $\frac{1}{8\pi N \kappa_0^2 \sigma_0^4}$ on the
    /// $H^{(1)}$ Hessian spectral norm for $1/N$-normalized empirical density.
    #[inline]
    pub fn hessian_h1_norm_upper_bound(&self, num_nodes: usize) -> f64 {
        if num_nodes == 0 || self.kappa_used <= 0.0 || self.sigma_used <= 0.0 {
            return 0.0;
        }
        let k2 = self.kappa_used * self.kappa_used;
        let s4 = self.sigma_used.powi(4);
        1.0 / (8.0 * std::f64::consts::PI * (num_nodes as f64) * k2 * s4)
    }
}

/// Reusable output buffers filled by [`super::ScreenedPoissonField2d::evaluate`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct ScreenedPoissonOutput<S: Scalar = f64> {
    /// Descent force $x$-components $F_{i,x}^{\mathrm{dens}} = -\partial\mathcal{L}/\partial x_i$.
    pub force_x: Vec<S>,
    /// Descent force $y$-components $F_{i,y}^{\mathrm{dens}} = -\partial\mathcal{L}/\partial y_i$.
    pub force_y: Vec<S>,
    /// Variational energy $\mathcal{L}_{\mathrm{dens}}(X)$.
    pub energy: f64,
    /// Evaluation telemetry.
    pub stats: ScreenedPoissonStats,
    /// Row-major smoothed empirical density $\rho_V$ on the interior $G \times G$ grid
    /// (`row * G + col`, where row tracks $y$ and col tracks $x$).
    pub density_grid: Vec<S>,
    /// Interior grid dimension $G$ for [`Self::density_grid`] (`0` when unpopulated).
    pub density_grid_dim: usize,
}

impl<S: Scalar> Default for ScreenedPoissonOutput<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: Scalar> ScreenedPoissonOutput<S> {
    /// Allocates an empty reusable output buffer.
    pub fn new() -> Self {
        Self {
            force_x: Vec::new(),
            force_y: Vec::new(),
            energy: 0.0,
            stats: ScreenedPoissonStats::default(),
            density_grid: Vec::new(),
            density_grid_dim: 0,
        }
    }

    /// Returns the row-major $G \times G$ smoothed empirical density $\rho_V$ if populated.
    #[inline]
    pub fn density_grid(&self) -> Option<&[S]> {
        if self.density_grid_dim > 0
            && self.density_grid.len() == self.density_grid_dim * self.density_grid_dim
        {
            Some(&self.density_grid)
        } else {
            None
        }
    }

    /// Returns the interior grid dimension $G$ of [`Self::density_grid`] (`0` when unpopulated).
    #[inline]
    pub fn density_grid_dim(&self) -> usize {
        if self.density_grid().is_some() {
            self.density_grid_dim
        } else {
            0
        }
    }

    pub(super) fn resize_and_zero(&mut self, n: usize) {
        self.force_x.resize(n, S::ZERO);
        self.force_x.fill(S::ZERO);
        self.force_y.resize(n, S::ZERO);
        self.force_y.fill(S::ZERO);
        self.energy = 0.0;
        self.stats = ScreenedPoissonStats::default();
        self.density_grid.clear();
        self.density_grid_dim = 0;
    }
}

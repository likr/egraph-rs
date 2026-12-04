mod exact_bh;
mod wrappers;

use egraph_core::{CoreError, CoreResult};
use egraph_spatial_fft::{IbFftConfig, InterpolationOrder};

pub use exact_bh::{BarnesHut, Exact};
pub use wrappers::{
    Auto2d, Auto3d, IbUmapBackend2d, TFdpBackend2d, TFdpBackend3d, TsNetBackend2d, TsNetBackend3d,
};

/// Fused 2D FFT interpolation backend (`FitField2d`) for [`TsNetSolver`](crate::TsNetSolver)
/// (`Layout2d` only).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct FitFft {
    /// Interpolation-based 2D FFT grid configuration (`Cubic` $p=3$ by default).
    pub ibfft: IbFftConfig,
    /// Relative tolerance on FFT grid geometry `(hx, hy, softening_sq)` for reusing cached kernel
    /// forward FFTs across steps (`0.005` by default; `0.0` disables caching).
    pub kernel_cache_tolerance: f64,
}

impl Default for FitFft {
    fn default() -> Self {
        Self {
            ibfft: IbFftConfig::default().with_order(InterpolationOrder::Cubic),
            kernel_cache_tolerance: 0.005,
        }
    }
}

impl FitFft {
    /// Creates a new [`FitFft`] backend with default `Cubic` ($p=3$) FFT settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the interpolation-based 2D FFT grid configuration.
    pub fn with_ibfft(mut self, ibfft: IbFftConfig) -> Self {
        self.ibfft = ibfft;
        self
    }

    /// Sets the polynomial interpolation order per grid axis.
    pub fn with_order(mut self, order: InterpolationOrder) -> Self {
        self.ibfft.order = order;
        self
    }

    /// Sets the nominal interval count used to determine base grid resolution.
    pub fn with_intervals(mut self, intervals: usize) -> Self {
        self.ibfft.intervals = intervals;
        self
    }

    /// Sets the minimum interior grid resolution per axis.
    pub fn with_min_grid_dim(mut self, min_grid_dim: usize) -> Self {
        self.ibfft.min_grid_dim = min_grid_dim;
        self
    }

    /// Sets the maximum interior grid resolution per axis.
    pub fn with_max_grid_dim(mut self, max_grid_dim: usize) -> Self {
        self.ibfft.max_grid_dim = max_grid_dim;
        self
    }

    /// Sets the relative tolerance on `(hx, hy, softening_sq)` for kernel forward-FFT caching
    /// (`0.0` disables kernel FFT caching).
    pub fn with_kernel_cache_tolerance(mut self, tol: f64) -> Self {
        self.kernel_cache_tolerance = tol;
        self
    }

    /// Returns the configured [`IbFftConfig`].
    #[inline]
    pub fn ibfft(&self) -> &IbFftConfig {
        &self.ibfft
    }

    /// Returns the configured FFT interpolation order (`ibfft.order`).
    #[inline]
    pub fn interpolation_order(&self) -> InterpolationOrder {
        self.ibfft.order
    }

    /// Returns the configured FFT nominal interval count (`ibfft.intervals`).
    #[inline]
    pub fn intervals(&self) -> usize {
        self.ibfft.intervals
    }

    /// Returns the configured minimum FFT grid dimension (`ibfft.min_grid_dim`).
    #[inline]
    pub fn min_grid_dim(&self) -> usize {
        self.ibfft.min_grid_dim
    }

    /// Returns the configured maximum FFT grid dimension (`ibfft.max_grid_dim`).
    #[inline]
    pub fn max_grid_dim(&self) -> usize {
        self.ibfft.max_grid_dim
    }

    /// Returns the configured relative tolerance for kernel forward-FFT caching.
    #[inline]
    pub fn kernel_cache_tolerance(&self) -> f64 {
        self.kernel_cache_tolerance
    }

    /// Validates the FFT grid configuration and kernel cache tolerance.
    pub fn validate(&self) -> CoreResult<()> {
        self.ibfft.validate()?;
        if !self.kernel_cache_tolerance.is_finite() || self.kernel_cache_tolerance < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "FitFft kernel_cache_tolerance must be finite and >= 0.0, got {}",
                self.kernel_cache_tolerance
            )));
        }
        Ok(())
    }
}

/// Linear-time $O(N)$ fused 2D FFT repulsion backend (`L-tsNET`, Meidiana, Hong, & Ma, 2025)
/// for [`TsNetSolver`](crate::TsNetSolver), evaluating both KL and entropy repulsion on the
/// FFT grid with [`InterpolationOrder::Bilinear`] ($p=1$, `Layout2d` only).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct LinearFft {
    /// Interpolation-based 2D FFT grid configuration (`Bilinear` $p=1$ enforced).
    pub ibfft: IbFftConfig,
    /// Relative tolerance on FFT grid geometry `(hx, hy, softening_sq)` for reusing cached kernel
    /// forward FFTs across steps (`0.005` by default; `0.0` disables caching).
    pub kernel_cache_tolerance: f64,
}

impl Default for LinearFft {
    fn default() -> Self {
        Self {
            ibfft: IbFftConfig::default().with_order(InterpolationOrder::Bilinear),
            kernel_cache_tolerance: 0.005,
        }
    }
}

impl LinearFft {
    /// Creates a new [`LinearFft`] backend with default `Bilinear` ($p=1$) FFT settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the interpolation-based 2D FFT grid configuration (enforcing `Bilinear` $p=1$).
    pub fn with_ibfft(mut self, mut ibfft: IbFftConfig) -> Self {
        ibfft.order = InterpolationOrder::Bilinear;
        self.ibfft = ibfft;
        self
    }

    /// Sets the nominal interval count used to determine base grid resolution.
    pub fn with_intervals(mut self, intervals: usize) -> Self {
        self.ibfft.intervals = intervals;
        self
    }

    /// Sets the minimum interior grid resolution per axis.
    pub fn with_min_grid_dim(mut self, min_grid_dim: usize) -> Self {
        self.ibfft.min_grid_dim = min_grid_dim;
        self
    }

    /// Sets the maximum interior grid resolution per axis.
    pub fn with_max_grid_dim(mut self, max_grid_dim: usize) -> Self {
        self.ibfft.max_grid_dim = max_grid_dim;
        self
    }

    /// Sets the relative tolerance on `(hx, hy, softening_sq)` for kernel forward-FFT caching
    /// (`0.0` disables kernel FFT caching).
    pub fn with_kernel_cache_tolerance(mut self, tol: f64) -> Self {
        self.kernel_cache_tolerance = tol;
        self
    }

    /// Returns the configured [`IbFftConfig`].
    #[inline]
    pub fn ibfft(&self) -> &IbFftConfig {
        &self.ibfft
    }

    /// Returns an [`IbFftConfig`] with [`InterpolationOrder::Bilinear`] enforced.
    #[inline]
    pub(crate) fn effective_ibfft(&self) -> IbFftConfig {
        let mut cfg = self.ibfft.clone();
        cfg.order = InterpolationOrder::Bilinear;
        cfg
    }

    /// Returns the configured FFT nominal interval count (`ibfft.intervals`).
    #[inline]
    pub fn intervals(&self) -> usize {
        self.ibfft.intervals
    }

    /// Returns the configured minimum FFT grid dimension (`ibfft.min_grid_dim`).
    #[inline]
    pub fn min_grid_dim(&self) -> usize {
        self.ibfft.min_grid_dim
    }

    /// Returns the configured maximum FFT grid dimension (`ibfft.max_grid_dim`).
    #[inline]
    pub fn max_grid_dim(&self) -> usize {
        self.ibfft.max_grid_dim
    }

    /// Returns the configured relative tolerance for kernel forward-FFT caching.
    #[inline]
    pub fn kernel_cache_tolerance(&self) -> f64 {
        self.kernel_cache_tolerance
    }

    /// Validates the FFT grid configuration and kernel cache tolerance.
    pub fn validate(&self) -> CoreResult<()> {
        self.ibfft.validate()?;
        if !self.kernel_cache_tolerance.is_finite() || self.kernel_cache_tolerance < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "LinearFft kernel_cache_tolerance must be finite and >= 0.0, got {}",
                self.kernel_cache_tolerance
            )));
        }
        Ok(())
    }
}

/// Interpolation-based 2D FFT repulsion backend (`IbFft2d`) for [`TFdpSolver`](crate::TFdpSolver)
/// and [`IbUmapSolver`](crate::IbUmapSolver) (`Layout2d` only).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Default)]
pub struct IbFft {
    /// Interpolation-based 2D FFT grid configuration (`Bilinear` $p=1$ by default).
    pub ibfft: IbFftConfig,
}

impl IbFft {
    /// Creates a new [`IbFft`] backend with default FFT grid settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the interpolation-based 2D FFT grid configuration.
    pub fn with_ibfft(mut self, ibfft: IbFftConfig) -> Self {
        self.ibfft = ibfft;
        self
    }

    /// Sets the polynomial interpolation order per grid axis.
    pub fn with_order(mut self, order: InterpolationOrder) -> Self {
        self.ibfft.order = order;
        self
    }

    /// Sets the nominal interval count used to determine base grid resolution.
    pub fn with_intervals(mut self, intervals: usize) -> Self {
        self.ibfft.intervals = intervals;
        self
    }

    /// Sets the minimum interior grid resolution per axis.
    pub fn with_min_grid_dim(mut self, min_grid_dim: usize) -> Self {
        self.ibfft.min_grid_dim = min_grid_dim;
        self
    }

    /// Sets the maximum interior grid resolution per axis.
    pub fn with_max_grid_dim(mut self, max_grid_dim: usize) -> Self {
        self.ibfft.max_grid_dim = max_grid_dim;
        self
    }

    /// Returns the configured [`IbFftConfig`].
    #[inline]
    pub fn ibfft(&self) -> &IbFftConfig {
        &self.ibfft
    }

    /// Returns the configured FFT interpolation order (`ibfft.order`).
    #[inline]
    pub fn interpolation_order(&self) -> InterpolationOrder {
        self.ibfft.order
    }

    /// Returns the configured FFT nominal interval count (`ibfft.intervals`).
    #[inline]
    pub fn intervals(&self) -> usize {
        self.ibfft.intervals
    }

    /// Returns the configured minimum FFT grid dimension (`ibfft.min_grid_dim`).
    #[inline]
    pub fn min_grid_dim(&self) -> usize {
        self.ibfft.min_grid_dim
    }

    /// Returns the configured maximum FFT grid dimension (`ibfft.max_grid_dim`).
    #[inline]
    pub fn max_grid_dim(&self) -> usize {
        self.ibfft.max_grid_dim
    }

    /// Validates the FFT grid configuration.
    pub fn validate(&self) -> CoreResult<()> {
        self.ibfft.validate()
    }
}

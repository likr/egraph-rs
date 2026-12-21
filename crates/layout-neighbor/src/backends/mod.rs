mod exact_bh;
mod refresh;
mod wrappers;

use egraph_core::{CoreError, CoreResult};
use egraph_spatial_fft::{
    GridOriginPhasePolicy, IbFftConfig, IbFftGridPolicy, InterpolationOrder,
    KernelCompensationPolicy, KernelSofteningPolicy,
};

pub use exact_bh::{BarnesHut, Exact};
pub use refresh::RepulsionRefreshPolicy;
pub use wrappers::{IbUmapBackend2d, TFdpBackend2d, TFdpBackend3d, TsNetBackend2d, TsNetBackend3d};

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
    /// Explicit bilinear influence-function compensation policy (`None` by default).
    pub kernel_compensation: KernelCompensationPolicy,
    /// Full-field repulsion refresh policy (`EveryStep` by default).
    pub repulsion_refresh_policy: RepulsionRefreshPolicy,
}

impl Default for FitFft {
    fn default() -> Self {
        Self {
            ibfft: IbFftConfig::default()
                .with_order(InterpolationOrder::Cubic)
                .with_grid_origin_phase_policy(GridOriginPhasePolicy::KroneckerR2),
            kernel_cache_tolerance: 0.005,
            kernel_compensation: KernelCompensationPolicy::None,
            repulsion_refresh_policy: RepulsionRefreshPolicy::EveryStep,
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

    /// Sets the explicit interior grid resolution policy.
    pub fn with_grid_policy(mut self, grid_policy: IbFftGridPolicy) -> Self {
        self.ibfft.grid_policy = grid_policy;
        self
    }

    /// Configures a fixed interior grid resolution `(nx, ny)`.
    pub fn with_fixed_grid(mut self, nx: usize, ny: usize) -> Self {
        self.ibfft.grid_policy = IbFftGridPolicy::Fixed { nx, ny };
        self
    }

    /// Configures an explicit span-scaled grid resolution policy.
    pub fn with_span_scaled_grid(
        mut self,
        intervals: usize,
        min_grid_dim: usize,
        max_grid_dim: usize,
    ) -> Self {
        self.ibfft.grid_policy = IbFftGridPolicy::SpanScaled {
            intervals,
            min_grid_dim,
            max_grid_dim,
        };
        self
    }

    /// Sets the explicit kernel softening policy.
    pub fn with_softening_policy(mut self, softening_policy: KernelSofteningPolicy) -> Self {
        self.ibfft.softening_policy = softening_policy;
        self
    }

    /// Sets a fixed squared kernel softening constant `softening_sq >= 0.0`.
    pub fn with_fixed_softening(mut self, softening_sq: f64) -> Self {
        self.ibfft.softening_policy = KernelSofteningPolicy::Fixed(softening_sq);
        self
    }

    /// Sets the deterministic sub-cell grid origin phase policy.
    pub fn with_grid_origin_phase_policy(mut self, policy: GridOriginPhasePolicy) -> Self {
        self.ibfft.grid_origin_phase_policy = policy;
        self
    }

    /// Sets the relative tolerance on `(hx, hy, softening_sq)` for kernel forward-FFT caching
    /// (`0.0` disables kernel FFT caching).
    pub fn with_kernel_cache_tolerance(mut self, tol: f64) -> Self {
        self.kernel_cache_tolerance = tol;
        self
    }

    /// Sets the explicit bilinear influence-function compensation policy.
    pub fn with_kernel_compensation(mut self, policy: KernelCompensationPolicy) -> Self {
        self.kernel_compensation = policy;
        self
    }

    /// Sets the full-field repulsion refresh policy.
    pub fn with_repulsion_refresh_policy(mut self, policy: RepulsionRefreshPolicy) -> Self {
        self.repulsion_refresh_policy = policy;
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

    /// Returns the configured FFT grid resolution policy (`ibfft.grid_policy`).
    #[inline]
    pub fn grid_policy(&self) -> IbFftGridPolicy {
        self.ibfft.grid_policy
    }

    /// Returns the configured FFT kernel softening policy (`ibfft.softening_policy`).
    #[inline]
    pub fn softening_policy(&self) -> KernelSofteningPolicy {
        self.ibfft.softening_policy
    }

    /// Returns the configured sub-cell grid origin phase policy.
    #[inline]
    pub fn grid_origin_phase_policy(&self) -> GridOriginPhasePolicy {
        self.ibfft.grid_origin_phase_policy
    }

    /// Returns the configured relative tolerance for kernel forward-FFT caching.
    #[inline]
    pub fn kernel_cache_tolerance(&self) -> f64 {
        self.kernel_cache_tolerance
    }

    /// Returns the configured bilinear influence-function compensation policy.
    #[inline]
    pub fn kernel_compensation(&self) -> KernelCompensationPolicy {
        self.kernel_compensation
    }

    /// Returns the configured full-field repulsion refresh policy.
    #[inline]
    pub fn repulsion_refresh_policy(&self) -> RepulsionRefreshPolicy {
        self.repulsion_refresh_policy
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
        self.kernel_compensation.validate()?;
        if !matches!(self.kernel_compensation, KernelCompensationPolicy::None)
            && self.ibfft.order != InterpolationOrder::Bilinear
        {
            return Err(CoreError::invalid_input(format!(
                "FitFft kernel_compensation requires InterpolationOrder::Bilinear, got {:?}",
                self.ibfft.order
            )));
        }
        self.repulsion_refresh_policy.validate()?;
        Ok(())
    }
}

/// Linear-time $O(N)$ fused 2D FFT repulsion backend (`L-tsNET`, Meidiana, Hong, & Ma, 2025)
/// for [`TsNetSolver`](crate::TsNetSolver), evaluating both KL and entropy repulsion on the
/// FFT grid with [`InterpolationOrder::Bilinear`] ($p=1$, `Layout2d` only).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct LinearFft {
    /// Interpolation-based 2D FFT grid configuration (`Bilinear` $p=1$ required).
    pub ibfft: IbFftConfig,
    /// Relative tolerance on FFT grid geometry `(hx, hy, softening_sq)` for reusing cached kernel
    /// forward FFTs across steps (`0.005` by default; `0.0` disables caching).
    pub kernel_cache_tolerance: f64,
    /// Explicit bilinear influence-function compensation policy (`None` by default).
    pub kernel_compensation: KernelCompensationPolicy,
    /// Full-field repulsion refresh policy (`EveryStep` by default).
    pub repulsion_refresh_policy: RepulsionRefreshPolicy,
}

impl Default for LinearFft {
    fn default() -> Self {
        Self {
            ibfft: IbFftConfig::default()
                .with_order(InterpolationOrder::Bilinear)
                .with_grid_origin_phase_policy(GridOriginPhasePolicy::KroneckerR2),
            kernel_cache_tolerance: 0.005,
            kernel_compensation: KernelCompensationPolicy::None,
            repulsion_refresh_policy: RepulsionRefreshPolicy::EveryStep,
        }
    }
}

impl LinearFft {
    /// Creates a new [`LinearFft`] backend with default `Bilinear` ($p=1$) FFT settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the interpolation-based 2D FFT grid configuration.
    ///
    /// Fails fast during [`validate`](Self::validate) if `ibfft.order != InterpolationOrder::Bilinear`.
    pub fn with_ibfft(mut self, ibfft: IbFftConfig) -> Self {
        self.ibfft = ibfft;
        self
    }

    /// Sets the explicit interior grid resolution policy.
    pub fn with_grid_policy(mut self, grid_policy: IbFftGridPolicy) -> Self {
        self.ibfft.grid_policy = grid_policy;
        self
    }

    /// Configures a fixed interior grid resolution `(nx, ny)`.
    pub fn with_fixed_grid(mut self, nx: usize, ny: usize) -> Self {
        self.ibfft.grid_policy = IbFftGridPolicy::Fixed { nx, ny };
        self
    }

    /// Configures an explicit span-scaled grid resolution policy.
    pub fn with_span_scaled_grid(
        mut self,
        intervals: usize,
        min_grid_dim: usize,
        max_grid_dim: usize,
    ) -> Self {
        self.ibfft.grid_policy = IbFftGridPolicy::SpanScaled {
            intervals,
            min_grid_dim,
            max_grid_dim,
        };
        self
    }

    /// Sets the explicit kernel softening policy.
    pub fn with_softening_policy(mut self, softening_policy: KernelSofteningPolicy) -> Self {
        self.ibfft.softening_policy = softening_policy;
        self
    }

    /// Sets a fixed squared kernel softening constant `softening_sq >= 0.0`.
    pub fn with_fixed_softening(mut self, softening_sq: f64) -> Self {
        self.ibfft.softening_policy = KernelSofteningPolicy::Fixed(softening_sq);
        self
    }

    /// Sets the deterministic sub-cell grid origin phase policy.
    pub fn with_grid_origin_phase_policy(mut self, policy: GridOriginPhasePolicy) -> Self {
        self.ibfft.grid_origin_phase_policy = policy;
        self
    }

    /// Sets the relative tolerance on `(hx, hy, softening_sq)` for kernel forward-FFT caching
    /// (`0.0` disables kernel FFT caching).
    pub fn with_kernel_cache_tolerance(mut self, tol: f64) -> Self {
        self.kernel_cache_tolerance = tol;
        self
    }

    /// Sets the explicit bilinear influence-function compensation policy.
    pub fn with_kernel_compensation(mut self, policy: KernelCompensationPolicy) -> Self {
        self.kernel_compensation = policy;
        self
    }

    /// Sets the full-field repulsion refresh policy.
    pub fn with_repulsion_refresh_policy(mut self, policy: RepulsionRefreshPolicy) -> Self {
        self.repulsion_refresh_policy = policy;
        self
    }

    /// Returns the configured [`IbFftConfig`].
    #[inline]
    pub fn ibfft(&self) -> &IbFftConfig {
        &self.ibfft
    }

    /// Returns the configured FFT grid resolution policy (`ibfft.grid_policy`).
    #[inline]
    pub fn grid_policy(&self) -> IbFftGridPolicy {
        self.ibfft.grid_policy
    }

    /// Returns the configured FFT kernel softening policy (`ibfft.softening_policy`).
    #[inline]
    pub fn softening_policy(&self) -> KernelSofteningPolicy {
        self.ibfft.softening_policy
    }

    /// Returns the configured sub-cell grid origin phase policy.
    #[inline]
    pub fn grid_origin_phase_policy(&self) -> GridOriginPhasePolicy {
        self.ibfft.grid_origin_phase_policy
    }

    /// Returns the configured relative tolerance for kernel forward-FFT caching.
    #[inline]
    pub fn kernel_cache_tolerance(&self) -> f64 {
        self.kernel_cache_tolerance
    }

    /// Returns the configured bilinear influence-function compensation policy.
    #[inline]
    pub fn kernel_compensation(&self) -> KernelCompensationPolicy {
        self.kernel_compensation
    }

    /// Returns the configured full-field repulsion refresh policy.
    #[inline]
    pub fn repulsion_refresh_policy(&self) -> RepulsionRefreshPolicy {
        self.repulsion_refresh_policy
    }

    /// Validates the FFT grid configuration (strictly requiring `Bilinear` order) and kernel cache
    /// tolerance.
    pub fn validate(&self) -> CoreResult<()> {
        if self.ibfft.order != InterpolationOrder::Bilinear {
            return Err(CoreError::invalid_input(format!(
                "LinearFft requires InterpolationOrder::Bilinear, got {:?}",
                self.ibfft.order
            )));
        }
        self.ibfft.validate()?;
        if !self.kernel_cache_tolerance.is_finite() || self.kernel_cache_tolerance < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "LinearFft kernel_cache_tolerance must be finite and >= 0.0, got {}",
                self.kernel_cache_tolerance
            )));
        }
        self.kernel_compensation.validate()?;
        self.repulsion_refresh_policy.validate()?;
        Ok(())
    }
}

/// Interpolation-based 2D FFT repulsion backend (`IbFft2d`) for [`TFdpSolver`](crate::TFdpSolver)
/// and [`IbUmapSolver`](crate::IbUmapSolver) (`Layout2d` only).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct IbFft {
    /// Interpolation-based 2D FFT grid configuration (`Bilinear` $p=1$ and `KroneckerR2` phase by default).
    pub ibfft: IbFftConfig,
}

impl Default for IbFft {
    fn default() -> Self {
        Self {
            ibfft: IbFftConfig::default()
                .with_grid_origin_phase_policy(GridOriginPhasePolicy::KroneckerR2),
        }
    }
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

    /// Sets the explicit interior grid resolution policy.
    pub fn with_grid_policy(mut self, grid_policy: IbFftGridPolicy) -> Self {
        self.ibfft.grid_policy = grid_policy;
        self
    }

    /// Configures a fixed interior grid resolution `(nx, ny)`.
    pub fn with_fixed_grid(mut self, nx: usize, ny: usize) -> Self {
        self.ibfft.grid_policy = IbFftGridPolicy::Fixed { nx, ny };
        self
    }

    /// Configures an explicit span-scaled grid resolution policy.
    pub fn with_span_scaled_grid(
        mut self,
        intervals: usize,
        min_grid_dim: usize,
        max_grid_dim: usize,
    ) -> Self {
        self.ibfft.grid_policy = IbFftGridPolicy::SpanScaled {
            intervals,
            min_grid_dim,
            max_grid_dim,
        };
        self
    }

    /// Sets the explicit kernel softening policy.
    pub fn with_softening_policy(mut self, softening_policy: KernelSofteningPolicy) -> Self {
        self.ibfft.softening_policy = softening_policy;
        self
    }

    /// Sets a fixed squared kernel softening constant `softening_sq >= 0.0`.
    pub fn with_fixed_softening(mut self, softening_sq: f64) -> Self {
        self.ibfft.softening_policy = KernelSofteningPolicy::Fixed(softening_sq);
        self
    }

    /// Sets the deterministic sub-cell grid origin phase policy.
    pub fn with_grid_origin_phase_policy(mut self, policy: GridOriginPhasePolicy) -> Self {
        self.ibfft.grid_origin_phase_policy = policy;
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

    /// Returns the configured FFT grid resolution policy (`ibfft.grid_policy`).
    #[inline]
    pub fn grid_policy(&self) -> IbFftGridPolicy {
        self.ibfft.grid_policy
    }

    /// Returns the configured FFT kernel softening policy (`ibfft.softening_policy`).
    #[inline]
    pub fn softening_policy(&self) -> KernelSofteningPolicy {
        self.ibfft.softening_policy
    }

    /// Returns the configured sub-cell grid origin phase policy.
    #[inline]
    pub fn grid_origin_phase_policy(&self) -> GridOriginPhasePolicy {
        self.ibfft.grid_origin_phase_policy
    }

    /// Validates the FFT grid configuration.
    pub fn validate(&self) -> CoreResult<()> {
        self.ibfft.validate()
    }
}

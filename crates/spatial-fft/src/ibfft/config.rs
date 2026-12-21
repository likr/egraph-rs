use egraph_core::{CoreError, CoreResult};

use crate::smooth_fft::is_smooth_235;

/// Polynomial interpolation order per grid axis in [`super::IbFft2d`].
#[non_exhaustive]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default)]
pub enum InterpolationOrder {
    /// $p = 1$ bilinear interpolation (`2x2` stencil, non-negative weights, default).
    #[default]
    Bilinear,
    /// $p = 3$ cubic Lagrange / Catmull-Rom interpolation (`4x4` stencil).
    Cubic,
}

impl InterpolationOrder {
    /// Parses numeric polynomial order (`1` -> [`Bilinear`](Self::Bilinear), `3` -> [`Cubic`](Self::Cubic)).
    pub fn from_order(order: usize) -> CoreResult<Self> {
        match order {
            1 => Ok(Self::Bilinear),
            3 => Ok(Self::Cubic),
            _ => Err(CoreError::invalid_input(format!(
                "unsupported interpolation order {order}; expected 1 (bilinear) or 3 (cubic)"
            ))),
        }
    }

    /// Returns the numeric polynomial order (`1` or `3`).
    #[inline]
    pub const fn order(self) -> usize {
        match self {
            Self::Bilinear => 1,
            Self::Cubic => 3,
        }
    }

    /// Returns the stencil width per axis (`2` for bilinear, `4` for cubic).
    #[inline]
    pub const fn stencil_len(self) -> usize {
        match self {
            Self::Bilinear => 2,
            Self::Cubic => 4,
        }
    }
}

/// Explicit interior grid resolution policy for [`super::IbFft2d`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IbFftGridPolicy {
    /// Fixed interior grid dimensions `(nx, ny)` chosen explicitly by the caller.
    ///
    /// Both `nx` and `ny` must be `>= 8` (`>= 32` for [`InterpolationOrder::Cubic`]) and
    /// 2-3-5 smooth (powers of two are required when using radix-2 [`crate::Fft2dWorkspace`]).
    Fixed {
        /// Fixed interior grid width along the X axis.
        nx: usize,
        /// Fixed interior grid height along the Y axis.
        ny: usize,
    },
    /// Explicit span-scaled grid resolution bounded within `[min_grid_dim, max_grid_dim]`.
    SpanScaled {
        /// Nominal interval count used to determine base grid resolution.
        intervals: usize,
        /// Minimum interior grid resolution per axis (power of two `>= 8`, or `>= 32` for `Cubic`).
        min_grid_dim: usize,
        /// Maximum interior grid resolution per axis (power of two `>= min_grid_dim`).
        max_grid_dim: usize,
    },
}

impl Default for IbFftGridPolicy {
    fn default() -> Self {
        Self::SpanScaled {
            intervals: 25,
            min_grid_dim: 64,
            max_grid_dim: 512,
        }
    }
}

/// Plastic-constant reciprocal $1 / g$ ($g^3 = g + 1$) for the 2D $R_2$ Kronecker sequence.
const R2_ALPHA_1: f64 = 0.754_877_666_246_692_7;
/// Squared plastic-constant reciprocal $1 / g^2$ ($g^3 = g + 1$) for the 2D $R_2$ Kronecker sequence.
const R2_ALPHA_2: f64 = 0.569_840_290_998_053_2;

/// Deterministic sub-cell origin phase policy for [`super::IbFft2d`] grids.
///
/// Shifting the grid origin by a fractional cell offset `(phase_x * hx, phase_y * hy)` preserves
/// `(hx, hy, nx, ny)` and kernel FFT cache reuse while cancelling non-zero Cartesian aliasing
/// harmonics across iterative solver evaluations.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum GridOriginPhasePolicy {
    /// Zero phase offset on every evaluation (referentially transparent stateless default).
    #[default]
    Fixed,
    /// Deterministic 2D plastic-constant Kronecker ($R_2$) low-discrepancy sub-cell shift.
    ///
    /// Returns `(0.0, 0.0)` at `step == 0` and offsets in `[-0.5, 0.5)` for `step >= 1`.
    KroneckerR2,
}

impl GridOriginPhasePolicy {
    /// Returns the fractional cell shift `(phase_x, phase_y)` in `[-0.5, 0.5)` for `step`.
    #[inline]
    pub fn phase_offset(self, step: u64) -> (f64, f64) {
        match self {
            Self::Fixed => (0.0, 0.0),
            Self::KroneckerR2 if step == 0 => (0.0, 0.0),
            Self::KroneckerR2 => {
                let k = step as f64;
                (
                    (k * R2_ALPHA_1).fract() - 0.5,
                    (k * R2_ALPHA_2).fract() - 0.5,
                )
            }
        }
    }
}

/// Explicit kernel softening policy for [`super::IbFft2d`] and [`crate::FitField2d`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum KernelSofteningPolicy {
    /// Exact fixed squared softening constant `softening_sq >= 0.0` with zero runtime modification.
    Fixed(f64),
    /// Explicit opt-in grid-spacing softening: `s = scale * max(h_max - 1.0, 0.0)`,
    /// `softening_sq = s * s`.
    GridSpacingFloor {
        /// Non-negative scale factor applied to excess grid spacing `max(h_max - 1.0, 0.0)`.
        scale: f64,
    },
}

impl Default for KernelSofteningPolicy {
    fn default() -> Self {
        Self::Fixed(0.0)
    }
}

/// Configuration for [`super::IbFft2d`] grid sizing, softening, and polynomial order.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct IbFftConfig {
    /// Interpolation order (`Bilinear` $p=1$ by default; never silently downgraded).
    pub order: InterpolationOrder,
    /// Explicit interior grid resolution policy.
    pub grid_policy: IbFftGridPolicy,
    /// Explicit kernel softening policy (`Fixed(0.0)` by default).
    pub softening_policy: KernelSofteningPolicy,
    /// Deterministic sub-cell grid origin phase policy (`Fixed` by default for stateless evaluators).
    pub grid_origin_phase_policy: GridOriginPhasePolicy,
}

impl Default for IbFftConfig {
    fn default() -> Self {
        Self {
            order: InterpolationOrder::Bilinear,
            grid_policy: IbFftGridPolicy::default(),
            softening_policy: KernelSofteningPolicy::default(),
            grid_origin_phase_policy: GridOriginPhasePolicy::default(),
        }
    }
}

impl IbFftConfig {
    /// Creates a new [`IbFftConfig`] with default settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the polynomial interpolation order per grid axis.
    pub fn with_order(mut self, order: InterpolationOrder) -> Self {
        self.order = order;
        self
    }

    /// Sets the explicit grid resolution policy.
    pub fn with_grid_policy(mut self, grid_policy: IbFftGridPolicy) -> Self {
        self.grid_policy = grid_policy;
        self
    }

    /// Sets a fixed interior grid resolution `(nx, ny)` with zero runtime span scaling.
    pub fn with_fixed_grid(mut self, nx: usize, ny: usize) -> Self {
        self.grid_policy = IbFftGridPolicy::Fixed { nx, ny };
        self
    }

    /// Sets an explicit span-scaled grid resolution bounded within `[min_grid_dim, max_grid_dim]`.
    pub fn with_span_scaled_grid(
        mut self,
        intervals: usize,
        min_grid_dim: usize,
        max_grid_dim: usize,
    ) -> Self {
        self.grid_policy = IbFftGridPolicy::SpanScaled {
            intervals,
            min_grid_dim,
            max_grid_dim,
        };
        self
    }

    /// Sets the explicit kernel softening policy.
    pub fn with_softening_policy(mut self, softening_policy: KernelSofteningPolicy) -> Self {
        self.softening_policy = softening_policy;
        self
    }

    /// Sets a fixed squared kernel softening constant (`>= 0.0`).
    pub fn with_fixed_softening(mut self, softening_sq: f64) -> Self {
        self.softening_policy = KernelSofteningPolicy::Fixed(softening_sq);
        self
    }

    /// Sets the deterministic sub-cell grid origin phase policy.
    pub fn with_grid_origin_phase_policy(mut self, policy: GridOriginPhasePolicy) -> Self {
        self.grid_origin_phase_policy = policy;
        self
    }

    /// Returns the configured interpolation order.
    #[inline]
    pub fn order(&self) -> InterpolationOrder {
        self.order
    }

    /// Returns the configured grid resolution policy.
    #[inline]
    pub fn grid_policy(&self) -> IbFftGridPolicy {
        self.grid_policy
    }

    /// Returns the configured kernel softening policy.
    #[inline]
    pub fn softening_policy(&self) -> KernelSofteningPolicy {
        self.softening_policy
    }

    /// Returns the configured sub-cell grid origin phase policy.
    #[inline]
    pub fn grid_origin_phase_policy(&self) -> GridOriginPhasePolicy {
        self.grid_origin_phase_policy
    }

    /// Returns the maximum configured grid dimension along either axis.
    #[inline]
    pub fn max_grid_dim(&self) -> usize {
        match self.grid_policy {
            IbFftGridPolicy::Fixed { nx, ny } => nx.max(ny),
            IbFftGridPolicy::SpanScaled { max_grid_dim, .. } => max_grid_dim,
        }
    }

    /// Validates grid, softening, and interpolation-order configuration parameters fail-fast.
    pub fn validate(&self) -> CoreResult<()> {
        let min_allowed = match self.order {
            InterpolationOrder::Bilinear => 8,
            // Ensure cubic 4-point stencils stay strictly inside interior grid indices [1..dim-3].
            InterpolationOrder::Cubic => 32,
        };
        match self.grid_policy {
            IbFftGridPolicy::Fixed { nx, ny } => {
                if nx < min_allowed || !is_smooth_235(nx) {
                    return Err(CoreError::invalid_input(format!(
                        "fixed grid nx must be a 2-3-5 smooth integer >= {min_allowed} for {:?}, got {nx}",
                        self.order
                    )));
                }
                if ny < min_allowed || !is_smooth_235(ny) {
                    return Err(CoreError::invalid_input(format!(
                        "fixed grid ny must be a 2-3-5 smooth integer >= {min_allowed} for {:?}, got {ny}",
                        self.order
                    )));
                }
            }
            IbFftGridPolicy::SpanScaled {
                intervals,
                min_grid_dim,
                max_grid_dim,
            } => {
                if intervals == 0 {
                    return Err(CoreError::invalid_input("intervals must be >= 1"));
                }
                if min_grid_dim < min_allowed || !min_grid_dim.is_power_of_two() {
                    return Err(CoreError::invalid_input(format!(
                        "min_grid_dim must be a power of two >= {min_allowed} for {:?}, got {min_grid_dim}",
                        self.order
                    )));
                }
                if max_grid_dim < min_grid_dim || !max_grid_dim.is_power_of_two() {
                    return Err(CoreError::invalid_input(format!(
                        "max_grid_dim must be a power of two >= min_grid_dim ({min_grid_dim}), got {max_grid_dim}"
                    )));
                }
            }
        }
        match self.softening_policy {
            KernelSofteningPolicy::Fixed(s) => {
                if !s.is_finite() {
                    return Err(CoreError::non_finite("IbFftConfig::softening_policy"));
                }
                if s < 0.0 {
                    return Err(CoreError::invalid_input(format!(
                        "fixed softening_sq must be >= 0.0, got {s}"
                    )));
                }
            }
            KernelSofteningPolicy::GridSpacingFloor { scale } => {
                if !scale.is_finite() {
                    return Err(CoreError::non_finite("IbFftConfig::softening_policy"));
                }
                if scale < 0.0 {
                    return Err(CoreError::invalid_input(format!(
                        "grid spacing softening scale must be >= 0.0, got {scale}"
                    )));
                }
            }
        }
        Ok(())
    }
}

use egraph_core::{CoreError, CoreResult};

use crate::smooth_fft::{is_smooth_235, next_smooth_235};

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
    /// Both `nx` and `ny` must be `>= 16` (`>= 32` for [`InterpolationOrder::Cubic`]) and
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
        /// Minimum interior grid resolution per axis (power of two `>= 16`, or `>= 32` for `Cubic`).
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
}

impl Default for IbFftConfig {
    fn default() -> Self {
        Self {
            order: InterpolationOrder::Bilinear,
            grid_policy: IbFftGridPolicy::default(),
            softening_policy: KernelSofteningPolicy::default(),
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
            InterpolationOrder::Bilinear => 16,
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

/// Computed grid geometry for the current coordinate batch.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct IbFftGridSpec {
    pub center_x: f64,
    pub center_y: f64,
    pub bbox_min_x: f64,
    pub bbox_min_y: f64,
    pub hx: f64,
    pub hy: f64,
    pub nx: usize,
    pub ny: usize,
    pub pad_nx: usize,
    pub pad_ny: usize,
    /// Exact caller-configured interpolation order (never silently downgraded).
    pub order: InterpolationOrder,
    pub softening_sq: f64,
}

impl IbFftGridSpec {
    pub(crate) fn from_bounds(
        min_x: f64,
        max_x: f64,
        min_y: f64,
        max_y: f64,
        config: &IbFftConfig,
    ) -> CoreResult<Self> {
        Self::from_bounds_with_mode(min_x, max_x, min_y, max_y, config, false)
    }

    pub(crate) fn from_bounds_smooth(
        min_x: f64,
        max_x: f64,
        min_y: f64,
        max_y: f64,
        config: &IbFftConfig,
    ) -> CoreResult<Self> {
        Self::from_bounds_with_mode(min_x, max_x, min_y, max_y, config, true)
    }

    fn from_bounds_with_mode(
        min_x: f64,
        max_x: f64,
        min_y: f64,
        max_y: f64,
        config: &IbFftConfig,
        smooth: bool,
    ) -> CoreResult<Self> {
        let center_x = 0.5 * (min_x + max_x);
        let center_y = 0.5 * (min_y + max_y);

        let span_x = (max_x - min_x).max(1e-4);
        let span_y = (max_y - min_y).max(1e-4);
        let margin_x = span_x * 0.1;
        let margin_y = span_y * 0.1;

        let bbox_min_x = (min_x - center_x) - margin_x;
        let bbox_max_x = (max_x - center_x) + margin_x;
        let bbox_min_y = (min_y - center_y) - margin_y;
        let bbox_max_y = (max_y - center_y) + margin_y;

        let total_span_x = bbox_max_x - bbox_min_x;
        let total_span_y = bbox_max_y - bbox_min_y;

        let (nx, ny) = match config.grid_policy {
            IbFftGridPolicy::Fixed { nx, ny } => {
                if !smooth && (!nx.is_power_of_two() || !ny.is_power_of_two()) {
                    return Err(CoreError::invalid_input(format!(
                        "radix-2 IbFft2d requires power-of-two fixed grid dimensions, got ({nx}, {ny})"
                    )));
                }
                (nx, ny)
            }
            IbFftGridPolicy::SpanScaled {
                intervals,
                min_grid_dim,
                max_grid_dim,
            } => {
                let order_mul = match config.order {
                    InterpolationOrder::Bilinear => 1,
                    InterpolationOrder::Cubic => 3,
                };
                let target_grid = intervals.saturating_mul(order_mul).max(min_grid_dim);
                let base_dim = if smooth {
                    next_smooth_235(target_grid).min(max_grid_dim)
                } else {
                    target_grid.next_power_of_two().min(max_grid_dim)
                };
                (
                    span_scaled_dim(total_span_x, base_dim, max_grid_dim, smooth),
                    span_scaled_dim(total_span_y, base_dim, max_grid_dim, smooth),
                )
            }
        };

        let hx = total_span_x / (nx as f64);
        let hy = total_span_y / (ny as f64);
        let h_max = hx.max(hy);

        let softening_sq = match config.softening_policy {
            KernelSofteningPolicy::Fixed(s) => s,
            KernelSofteningPolicy::GridSpacingFloor { scale } => {
                let s = scale * (h_max - 1.0).max(0.0);
                s * s
            }
        };

        Ok(Self {
            center_x,
            center_y,
            bbox_min_x,
            bbox_min_y,
            hx,
            hy,
            nx,
            ny,
            pad_nx: nx * 2,
            pad_ny: ny * 2,
            order: config.order,
            softening_sq,
        })
    }
}

#[inline]
fn span_scaled_dim(total_span: f64, base_dim: usize, max_dim: usize, smooth: bool) -> usize {
    if total_span.is_finite() && total_span > (base_dim as f64) {
        let needed = (total_span.ceil() as usize).min(max_dim);
        let rounded = if smooth {
            next_smooth_235(needed)
        } else {
            needed.next_power_of_two()
        };
        rounded.min(max_dim).max(base_dim)
    } else {
        base_dim
    }
}

#[inline]
pub(crate) fn cubic_weights(t: f64) -> [f64; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3,
    ]
}

#[inline]
pub(crate) fn cell_origin_axis(u_real: f64, dim: usize, order: InterpolationOrder) -> usize {
    match order {
        InterpolationOrder::Bilinear => {
            (u_real.floor() as isize).clamp(0, (dim as isize) - 2) as usize
        }
        InterpolationOrder::Cubic => {
            (u_real.floor() as isize).clamp(1, (dim as isize) - 3) as usize
        }
    }
}

#[inline]
pub(crate) fn stencil_axis(
    u_real: f64,
    dim: usize,
    order: InterpolationOrder,
) -> (usize, [f64; 4]) {
    let u0 = cell_origin_axis(u_real, dim, order);
    let t = (u_real - u0 as f64).clamp(0.0, 1.0);
    let w = match order {
        InterpolationOrder::Bilinear => [1.0 - t, t, 0.0, 0.0],
        InterpolationOrder::Cubic => cubic_weights(t),
    };
    (u0, w)
}

#[inline]
pub(crate) fn bilinear_axis(u_real: f64, dim: usize) -> (usize, f64) {
    let u0 = cell_origin_axis(u_real, dim, InterpolationOrder::Bilinear);
    let t = (u_real - u0 as f64).clamp(0.0, 1.0);
    (u0, 1.0 - t)
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct CompactBinnedParticleF64 {
    pub(crate) qx: f64,
    pub(crate) qy: f64,
    pub(crate) wu0: f64,
    pub(crate) wv0: f64,
    pub(crate) orig_idx: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct CompactBinnedParticleF32 {
    pub(crate) qx: f32,
    pub(crate) qy: f32,
    pub(crate) wu0: f32,
    pub(crate) wv0: f32,
    pub(crate) orig_idx: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct CompactCubicParticleF32 {
    pub(crate) qx: f32,
    pub(crate) qy: f32,
    pub(crate) tu: f32,
    pub(crate) tv: f32,
    pub(crate) orig_idx: u32,
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct BinnedParticle {
    pub(crate) orig_idx: u32,
    pub(crate) qx: f64,
    pub(crate) qy: f64,
    pub(crate) wu: [f64; 4],
    pub(crate) wv: [f64; 4],
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct DualCell {
    pub(crate) u0: usize,
    pub(crate) v0: usize,
    pub(crate) start: usize,
    pub(crate) end: usize,
}

#[inline]
pub(crate) fn cell_grid_indices(
    u0: usize,
    v0: usize,
    order: InterpolationOrder,
) -> ([usize; 4], [usize; 4], usize) {
    match order {
        InterpolationOrder::Bilinear => ([u0, u0 + 1, 0, 0], [v0, v0 + 1, 0, 0], 2),
        InterpolationOrder::Cubic => (
            [u0 - 1, u0, u0 + 1, u0 + 2],
            [v0 - 1, v0, v0 + 1, v0 + 2],
            4,
        ),
    }
}

#[derive(Clone, Copy)]
pub(super) struct BilinearCoeffsF32 {
    pub(super) c11: f32,
    pub(super) du1: f32,
    pub(super) dv1: f32,
    pub(super) duv: f32,
}

impl BilinearCoeffsF32 {
    #[inline(always)]
    pub(super) fn new(c00: f32, c01: f32, c10: f32, c11: f32) -> Self {
        let du0 = c00 - c01;
        let du1 = c10 - c11;
        Self {
            c11,
            du1,
            dv1: c01 - c11,
            duv: du0 - du1,
        }
    }

    #[inline(always)]
    pub(super) fn from_real_grid(
        grid_r2c: &[crate::Complex32],
        u0: usize,
        v0: usize,
        stride: usize,
    ) -> Self {
        let read_real = |u: usize, v: usize| -> f32 {
            let slot = grid_r2c[v * stride + (u >> 1)];
            if (u & 1) == 0 { slot.re } else { slot.im }
        };
        Self::new(
            read_real(u0, v0),
            read_real(u0 + 1, v0),
            read_real(u0, v0 + 1),
            read_real(u0 + 1, v0 + 1),
        )
    }

    #[inline(always)]
    pub(super) fn from_complex_grid(
        grid: &[crate::Complex32],
        u0: usize,
        v0: usize,
        pad_nx: usize,
    ) -> (Self, Self) {
        let r0 = v0 * pad_nx + u0;
        let r1 = r0 + pad_nx;
        let (c00, c01, c10, c11) = (grid[r0], grid[r0 + 1], grid[r1], grid[r1 + 1]);
        (
            Self::new(c00.re, c01.re, c10.re, c11.re),
            Self::new(c00.im, c01.im, c10.im, c11.im),
        )
    }

    #[inline(always)]
    pub(super) fn eval(self, wu0: f32, wv0: f32) -> f64 {
        f64::from(
            self.duv
                .mul_add(wu0, self.dv1)
                .mul_add(wv0, self.du1.mul_add(wu0, self.c11)),
        )
    }
}

#[inline(always)]
pub(super) fn eval_self_z_bilinear_hoisted_f32(
    wu0: f32,
    wv0: f32,
    k_self: BilinearCoeffsF32,
) -> f64 {
    k_self.eval(
        2.0_f32 * wu0 * (1.0_f32 - wu0),
        2.0_f32 * wv0 * (1.0_f32 - wv0),
    )
}

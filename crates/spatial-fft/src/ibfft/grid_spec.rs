use egraph_core::{CoreError, CoreResult};

use crate::smooth_fft::next_smooth_235;

use super::config::{IbFftConfig, IbFftGridPolicy, InterpolationOrder, KernelSofteningPolicy};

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
    /// Computes power-of-two padded grid geometry from coordinate bounds and `config`.
    pub fn from_bounds(
        min_x: f64,
        max_x: f64,
        min_y: f64,
        max_y: f64,
        config: &IbFftConfig,
    ) -> CoreResult<Self> {
        Self::from_bounds_with_phase(min_x, max_x, min_y, max_y, config, false, 0.0, 0.0)
    }

    /// Computes `{2, 3, 5}`-smooth padded grid geometry from coordinate bounds and `config`.
    pub fn from_bounds_smooth(
        min_x: f64,
        max_x: f64,
        min_y: f64,
        max_y: f64,
        config: &IbFftConfig,
    ) -> CoreResult<Self> {
        Self::from_bounds_with_phase(min_x, max_x, min_y, max_y, config, true, 0.0, 0.0)
    }

    /// Computes padded grid geometry shifted by fractional cell offsets `(phase_x, phase_y)`.
    ///
    /// Keeps `(hx, hy, nx, ny, pad_nx, pad_ny, softening_sq)` invariant so cached kernel forward
    /// FFTs remain reusable across sub-cell origin shifts.
    #[allow(clippy::too_many_arguments)]
    pub fn from_bounds_with_phase(
        min_x: f64,
        max_x: f64,
        min_y: f64,
        max_y: f64,
        config: &IbFftConfig,
        smooth: bool,
        phase_x: f64,
        phase_y: f64,
    ) -> CoreResult<Self> {
        if !phase_x.is_finite() || !phase_y.is_finite() {
            return Err(CoreError::non_finite(
                "IbFftGridSpec::from_bounds_with_phase",
            ));
        }
        let center_x = 0.5 * (min_x + max_x);
        let center_y = 0.5 * (min_y + max_y);

        let span_x = (max_x - min_x).max(1e-4);
        let span_y = (max_y - min_y).max(1e-4);
        let margin_x = span_x * 0.1;
        let margin_y = span_y * 0.1;

        let base_bbox_min_x = (min_x - center_x) - margin_x;
        let bbox_max_x = (max_x - center_x) + margin_x;
        let base_bbox_min_y = (min_y - center_y) - margin_y;
        let bbox_max_y = (max_y - center_y) + margin_y;

        let total_span_x = bbox_max_x - base_bbox_min_x;
        let total_span_y = bbox_max_y - base_bbox_min_y;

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
        let bbox_min_x = base_bbox_min_x - phase_x * hx;
        let bbox_min_y = base_bbox_min_y - phase_y * hy;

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

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct CompactCubicParticleF64 {
    pub(crate) qx: f64,
    pub(crate) qy: f64,
    pub(crate) tu: f64,
    pub(crate) tv: f64,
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

#[derive(Clone, Copy)]
pub(super) struct BilinearCoeffsF64 {
    pub(super) c11: f64,
    pub(super) du1: f64,
    pub(super) dv1: f64,
    pub(super) duv: f64,
}

impl BilinearCoeffsF64 {
    #[inline(always)]
    pub(super) fn new(c00: f64, c01: f64, c10: f64, c11: f64) -> Self {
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
        grid_r2c: &[crate::Complex64],
        u0: usize,
        v0: usize,
        stride: usize,
    ) -> Self {
        let r0 = v0 * stride + (u0 >> 1);
        let r1 = r0 + stride;
        if (u0 & 1) == 0 {
            let s0 = grid_r2c[r0];
            let s1 = grid_r2c[r1];
            Self::new(s0.re, s0.im, s1.re, s1.im)
        } else {
            let s0a = grid_r2c[r0];
            let s0b = grid_r2c[r0 + 1];
            let s1a = grid_r2c[r1];
            let s1b = grid_r2c[r1 + 1];
            Self::new(s0a.im, s0b.re, s1a.im, s1b.re)
        }
    }

    #[inline(always)]
    pub(super) fn from_complex_grid(
        grid: &[crate::Complex64],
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
    pub(super) fn eval(self, wu0: f64, wv0: f64) -> f64 {
        self.duv
            .mul_add(wu0, self.dv1)
            .mul_add(wv0, self.du1.mul_add(wu0, self.c11))
    }
}

#[inline(always)]
pub(super) fn eval_self_z_bilinear_hoisted_f64(
    wu0: f64,
    wv0: f64,
    k_self: BilinearCoeffsF64,
) -> f64 {
    k_self.eval(2.0 * wu0 * (1.0 - wu0), 2.0 * wv0 * (1.0 - wv0))
}

use std::f64::consts::TAU;
use std::ops::{Add, Mul, Sub};

use egraph_core::{CoreError, CoreResult};

use crate::{Complex32, Complex64};

use super::is_smooth_235;

/// Complex arithmetic adapter shared by `f64` (`Complex64`) and `f32` (`Complex32`)
/// Stockham mixed-radix `{2, 3, 4, 5}` FFT kernels.
pub(super) trait SmoothComplex:
    'static + Copy + Default + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self>
{
    const ZERO: Self;
    fn conj(self) -> Self;
    /// Multiplies by `-i`: `(im, -re)`.
    fn rot_fwd(self) -> Self;
    /// Multiplies by `+i`: `(-im, re)`.
    fn rot_inv(self) -> Self;
    fn scale_f64(self, factor: f64) -> Self;
    fn scale_inv_n(self, n: usize) -> Self;
    fn from_cos_sin(cos: f64, sin: f64) -> Self;
}

impl SmoothComplex for Complex64 {
    const ZERO: Self = Self::ZERO;

    #[inline]
    fn conj(self) -> Self {
        Self::conj(self)
    }

    #[inline]
    fn rot_fwd(self) -> Self {
        Self::new(self.im, -self.re)
    }

    #[inline]
    fn rot_inv(self) -> Self {
        Self::new(-self.im, self.re)
    }

    #[inline]
    fn scale_f64(self, factor: f64) -> Self {
        self.scale(factor)
    }

    #[inline]
    fn scale_inv_n(self, n: usize) -> Self {
        self.scale(1.0 / (n as f64))
    }

    #[inline]
    fn from_cos_sin(cos: f64, sin: f64) -> Self {
        Self::new(cos, sin)
    }
}

impl SmoothComplex for Complex32 {
    const ZERO: Self = Self::ZERO;

    #[inline]
    fn conj(self) -> Self {
        Self::conj(self)
    }

    #[inline]
    fn rot_fwd(self) -> Self {
        Self::new(self.im, -self.re)
    }

    #[inline]
    fn rot_inv(self) -> Self {
        Self::new(-self.im, self.re)
    }

    #[inline]
    fn scale_f64(self, factor: f64) -> Self {
        self.scale(factor as f32)
    }

    #[inline]
    fn scale_inv_n(self, n: usize) -> Self {
        self.scale(1.0 / (n as f32))
    }

    #[inline]
    fn from_cos_sin(cos: f64, sin: f64) -> Self {
        Self::new(cos as f32, sin as f32)
    }
}

#[derive(Debug, Clone)]
pub(super) struct StagePlan<C> {
    pub(super) q: usize,
    pub(super) r: usize,
    pub(super) p: usize,
    /// For `q > 1`, stores `(r - 1)` twiddles per `k_q in 0..q` at `k_q * (r - 1) + (m - 1)`.
    pub(super) twiddles: Vec<C>,
}

#[derive(Debug, Clone, Default)]
pub(super) struct SmoothPlan1d<C> {
    pub(super) len: usize,
    pub(super) stages: Vec<StagePlan<C>>,
}

impl<C: SmoothComplex> SmoothPlan1d<C> {
    pub(super) fn configure(&mut self, len: usize) {
        if self.len == len {
            return;
        }
        self.len = len;
        self.stages.clear();
        if len <= 1 {
            return;
        }

        let mut radices = Vec::with_capacity(32);
        let mut rem = len;
        while rem.is_multiple_of(4) {
            radices.push(4);
            rem /= 4;
        }
        if rem.is_multiple_of(2) {
            radices.push(2);
            rem /= 2;
        }
        while rem.is_multiple_of(5) {
            radices.push(5);
            rem /= 5;
        }
        while rem.is_multiple_of(3) {
            radices.push(3);
            rem /= 3;
        }
        debug_assert_eq!(rem, 1, "smooth length {len} must factor into {{2,3,4,5}}");

        let mut q = 1usize;
        let mut p_rem = len;
        for r in radices {
            let p = p_rem / r;
            let mut twiddles = Vec::new();
            if q > 1 {
                let rq = r * q;
                let step = -TAU / (rq as f64);
                twiddles.reserve((r - 1) * q);
                for kq in 0..q {
                    for m in 1..r {
                        let angle = ((m * kq) as f64) * step;
                        let (s, c) = angle.sin_cos();
                        twiddles.push(C::from_cos_sin(c, s));
                    }
                }
            }
            self.stages.push(StagePlan { q, r, p, twiddles });
            q *= r;
            p_rem = p;
        }
    }
}

pub(super) fn validate_smooth_2d_dims<C>(
    data: &[C],
    width: usize,
    height: usize,
    op: &'static str,
) -> CoreResult<()> {
    if !is_smooth_235(width) {
        return Err(CoreError::invalid_input(format!(
            "2D smooth FFT width must be a positive {{2,3,5}}-smooth integer, got {width}"
        )));
    }
    if !is_smooth_235(height) {
        return Err(CoreError::invalid_input(format!(
            "2D smooth FFT height must be a positive {{2,3,5}}-smooth integer, got {height}"
        )));
    }
    let expected = width
        .checked_mul(height)
        .ok_or_else(|| CoreError::invalid_input("2D FFT dimensions overflow usize"))?;
    if data.len() != expected {
        return Err(CoreError::dimension_mismatch(expected, data.len(), op));
    }
    Ok(())
}

pub(super) fn ensure_smooth_plan<C: SmoothComplex>(
    plans: &mut [SmoothPlan1d<C>; 2],
    next_plan_slot: &mut usize,
    len: usize,
) -> usize {
    if plans[0].len == len {
        return 0;
    }
    if plans[1].len == len {
        return 1;
    }
    let slot = *next_plan_slot;
    *next_plan_slot = 1 - slot;
    plans[slot].configure(len);
    slot
}

pub(super) fn ensure_smooth_plan_pair<C: SmoothComplex>(
    plans: &mut [SmoothPlan1d<C>; 2],
    next_plan_slot: &mut usize,
    width: usize,
    height: usize,
) -> (usize, usize) {
    if width == height {
        let slot = ensure_smooth_plan(plans, next_plan_slot, width);
        return (slot, slot);
    }
    if plans[0].len == width {
        if plans[1].len != height {
            plans[1].configure(height);
        }
        *next_plan_slot = 0;
        return (0, 1);
    }
    if plans[1].len == width {
        if plans[0].len != height {
            plans[0].configure(height);
        }
        *next_plan_slot = 1;
        return (1, 0);
    }
    if plans[0].len == height {
        plans[1].configure(width);
        *next_plan_slot = 0;
        return (1, 0);
    }
    if plans[1].len == height {
        plans[0].configure(width);
        *next_plan_slot = 1;
        return (0, 1);
    }
    plans[0].configure(width);
    plans[1].configure(height);
    *next_plan_slot = 0;
    (0, 1)
}

use std::f64::consts::TAU;
use std::ops::{Add, Mul, Sub};

use egraph_core::{CoreError, CoreResult};

use super::Complex64;
use crate::Complex32;

const TILE_W: usize = 8;

/// Sealed complex arithmetic adapter shared by `f64` (`Complex64`) and `f32` (`Complex32`)
/// Radix-4/2 Cooley-Tukey FFT kernels.
pub(super) trait FftComplex:
    Copy + Default + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self>
{
    const ZERO: Self;
    fn conj(self) -> Self;
    fn rot_fwd(self) -> Self;
    fn rot_inv(self) -> Self;
    fn scale_inv_n(self, n: usize) -> Self;
    fn from_cos_sin(cos: f64, sin: f64) -> Self;
}

impl FftComplex for Complex64 {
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
    fn scale_inv_n(self, n: usize) -> Self {
        self.scale(1.0 / (n as f64))
    }

    #[inline]
    fn from_cos_sin(cos: f64, sin: f64) -> Self {
        Self::new(cos, sin)
    }
}

impl FftComplex for Complex32 {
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
    fn scale_inv_n(self, n: usize) -> Self {
        self.scale(1.0 / (n as f32))
    }

    #[inline]
    fn from_cos_sin(cos: f64, sin: f64) -> Self {
        Self::new(cos as f32, sin as f32)
    }
}

#[derive(Debug, Clone, Default)]
pub(super) struct Plan1d<C> {
    pub(super) len: usize,
    /// Precomputed bit-reversal swap pairs `(i, j)` with `i < j`.
    pub(super) swaps: Vec<(u32, u32)>,
    /// Precomputed forward unit roots `exp(-i * 2*pi * k / len)` for `k in 0..(3 * len / 4)`.
    pub(super) twiddles_fwd: Vec<C>,
}

impl<C: FftComplex> Plan1d<C> {
    pub(super) fn configure(&mut self, len: usize) {
        if self.len == len {
            return;
        }
        self.len = len;
        self.swaps.clear();
        self.twiddles_fwd.clear();
        if len <= 1 {
            return;
        }

        let log2_n = len.trailing_zeros();
        let shift = usize::BITS - log2_n;
        for i in 0..len {
            let j = i.reverse_bits() >> shift;
            if i < j {
                self.swaps.push((i as u32, j as u32));
            }
        }

        if len >= 8 {
            let tw_len = (3 * len) / 4;
            self.twiddles_fwd.reserve(tw_len);
            let step = -TAU / (len as f64);
            for k in 0..tw_len {
                let (s, c) = ((k as f64) * step).sin_cos();
                self.twiddles_fwd.push(C::from_cos_sin(c, s));
            }
        }
    }
}

/// Dispatches an in-place 1D Radix-4/2 Cooley-Tukey FFT using precomputed bit-reversal swap
/// pairs and forward unit-root twiddles.
#[inline]
pub(super) fn fft_1d_dispatched<C: FftComplex>(
    data: &mut [C],
    swaps: &[(u32, u32)],
    twiddles_fwd: &[C],
    inverse: bool,
) {
    if inverse {
        fft_1d_core::<C, true>(data, swaps, twiddles_fwd);
    } else {
        fft_1d_core::<C, false>(data, swaps, twiddles_fwd);
    }
}

fn fft_1d_core<C: FftComplex, const INVERSE: bool>(
    data: &mut [C],
    swaps: &[(u32, u32)],
    twiddles_fwd: &[C],
) {
    let n = data.len();
    if n <= 1 {
        return;
    }

    for &(i, j) in swaps {
        data.swap(i as usize, j as usize);
    }

    // Specialized zero-multiplication base stage: len=4 when log2(n) is even, len=2 when odd.
    let mut quarter = if n.trailing_zeros().is_multiple_of(2) {
        let mut base = 0usize;
        while base < n {
            let a0 = data[base];
            let a1 = data[base + 1];
            let a2 = data[base + 2];
            let a3 = data[base + 3];
            let s0 = a0 + a1;
            let d0 = a0 - a1;
            let s1 = a2 + a3;
            let d1 = a2 - a3;
            let d1_rot = if INVERSE { d1.rot_inv() } else { d1.rot_fwd() };
            data[base] = s0 + s1;
            data[base + 1] = d0 + d1_rot;
            data[base + 2] = s0 - s1;
            data[base + 3] = d0 - d1_rot;
            base += 4;
        }
        4usize
    } else {
        let mut base = 0usize;
        while base < n {
            let a0 = data[base];
            let a1 = data[base + 1];
            data[base] = a0 + a1;
            data[base + 1] = a0 - a1;
            base += 2;
        }
        2usize
    };

    // Remaining Radix-4 DIT stages: after Radix-2 bit-reversal, sub-block offsets
    // (0, q, 2q, 3q) hold residues (0, 2, 1, 3) so w2 multiplies +q and w1 multiplies +2q.
    while 4 * quarter <= n {
        let len = 4 * quarter;
        let step = n / len;
        let q = quarter;
        let q2 = 2 * q;
        let q3 = 3 * q;
        let mut base = 0usize;
        while base < n {
            for k in 0..q {
                let tw_idx = k * step;
                let t1 = twiddles_fwd[tw_idx];
                let t2 = twiddles_fwd[2 * tw_idx];
                let t3 = twiddles_fwd[3 * tw_idx];
                let (w1, w2, w3) = if INVERSE {
                    (t1.conj(), t2.conj(), t3.conj())
                } else {
                    (t1, t2, t3)
                };
                let i0 = base + k;
                let i1 = i0 + q;
                let i2 = i0 + q2;
                let i3 = i0 + q3;
                let b0 = data[i0];
                let b1 = data[i1] * w2;
                let b2 = data[i2] * w1;
                let b3 = data[i3] * w3;
                let s0 = b0 + b1;
                let d0 = b0 - b1;
                let s1 = b2 + b3;
                let d1 = b2 - b3;
                let d1_rot = if INVERSE { d1.rot_inv() } else { d1.rot_fwd() };
                data[i0] = s0 + s1;
                data[i1] = d0 + d1_rot;
                data[i2] = s0 - s1;
                data[i3] = d0 - d1_rot;
            }
            base += len;
        }
        quarter = len;
    }

    if INVERSE {
        for val in data.iter_mut() {
            *val = val.scale_inv_n(n);
        }
    }
}

/// Transforms columns `col_start..col_end` in `TILE_W` column blocks via contiguous `col_buf`.
///
/// Only rows `0..active_read_rows` are gathered from `data` (remaining rows up to `height` are
/// zero-filled), and only rows `0..active_write_rows` are scattered back to `data`.
#[allow(clippy::too_many_arguments)]
pub(super) fn transform_columns<C: FftComplex>(
    data: &mut [C],
    width: usize,
    height: usize,
    col_start: usize,
    col_end: usize,
    active_read_rows: usize,
    active_write_rows: usize,
    col_buf: &mut Vec<C>,
    swaps: &[(u32, u32)],
    twiddles_fwd: &[C],
    inverse: bool,
) {
    let needed = TILE_W * height;
    if col_buf.len() < needed {
        col_buf.resize(needed, C::ZERO);
    }

    let mut col = col_start;
    while col < col_end {
        let tile = (col_end - col).min(TILE_W);
        for row in 0..active_read_rows {
            let src_row = row * width + col;
            for t in 0..tile {
                col_buf[t * height + row] = data[src_row + t];
            }
        }
        if active_read_rows < height {
            for t in 0..tile {
                col_buf[t * height + active_read_rows..(t + 1) * height].fill(C::ZERO);
            }
        }
        for t in 0..tile {
            let col_slice = &mut col_buf[t * height..(t + 1) * height];
            fft_1d_dispatched(col_slice, swaps, twiddles_fwd, inverse);
        }
        for row in 0..active_write_rows {
            let dst_row = row * width + col;
            for t in 0..tile {
                data[dst_row + t] = col_buf[t * height + row];
            }
        }
        col += tile;
    }
}

pub(super) fn validate_2d_dims<C>(
    data: &[C],
    width: usize,
    height: usize,
    op: &'static str,
) -> CoreResult<()> {
    if width == 0 || !width.is_power_of_two() {
        return Err(CoreError::invalid_input(format!(
            "2D FFT width must be a non-zero power of two, got {width}"
        )));
    }
    if height == 0 || !height.is_power_of_two() {
        return Err(CoreError::invalid_input(format!(
            "2D FFT height must be a non-zero power of two, got {height}"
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

pub(super) fn ensure_plan<C: FftComplex>(
    plans: &mut [Plan1d<C>; 2],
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

pub(super) fn ensure_plan_pair<C: FftComplex>(
    plans: &mut [Plan1d<C>; 2],
    next_plan_slot: &mut usize,
    width: usize,
    height: usize,
) -> (usize, usize) {
    if width == height {
        let slot = ensure_plan(plans, next_plan_slot, width);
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

#[allow(clippy::too_many_arguments)]
pub(super) fn fft_2d_pruned_inner<C: FftComplex>(
    plans: &mut [Plan1d<C>; 2],
    next_plan_slot: &mut usize,
    col_buf: &mut Vec<C>,
    data: &mut [C],
    width: usize,
    height: usize,
    active_cols: usize,
    active_read_rows: usize,
    active_write_rows: usize,
    inverse: bool,
) {
    let (row_slot, col_slot) = ensure_plan_pair(plans, next_plan_slot, width, height);

    if width > 1 {
        let row_plan = &plans[row_slot];
        for row in 0..active_read_rows {
            let start = row * width;
            fft_1d_dispatched(
                &mut data[start..start + width],
                &row_plan.swaps,
                &row_plan.twiddles_fwd,
                inverse,
            );
        }
    }

    if height > 1 {
        let col_plan = &plans[col_slot];
        transform_columns(
            data,
            width,
            height,
            0,
            active_cols,
            active_read_rows,
            active_write_rows,
            col_buf,
            &col_plan.swaps,
            &col_plan.twiddles_fwd,
            inverse,
        );
    }
}

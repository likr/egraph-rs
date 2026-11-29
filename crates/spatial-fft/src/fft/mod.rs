//! Reusable in-place Radix-4/2 Cooley-Tukey 1D/2D FFT workspace in `f64` with call telemetry.

use std::f64::consts::TAU;
use std::ops::{Add, AddAssign, Mul, MulAssign, Sub, SubAssign};

use egraph_core::{CoreError, CoreResult};

mod kernels;
#[cfg(test)]
mod tests;

use kernels::{fft_1d_dispatched, transform_columns};

/// Double-precision complex scalar for 1D and 2D Fast Fourier Transforms.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Complex64 {
    pub re: f64,
    pub im: f64,
}

impl Complex64 {
    /// Additive identity `(0.0, 0.0)`.
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };

    /// Constructs a complex scalar `re + i * im`.
    #[inline]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// Multiplies both components by a real factor.
    #[inline]
    pub fn scale(self, factor: f64) -> Self {
        Self {
            re: self.re * factor,
            im: self.im * factor,
        }
    }

    /// Returns the complex conjugate `re - i * im`.
    #[inline]
    pub fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    /// Returns `re^2 + im^2`.
    #[inline]
    pub fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
}

impl Add for Complex64 {
    type Output = Self;

    #[inline]
    fn add(self, other: Self) -> Self {
        Self {
            re: self.re + other.re,
            im: self.im + other.im,
        }
    }
}

impl AddAssign for Complex64 {
    #[inline]
    fn add_assign(&mut self, other: Self) {
        self.re += other.re;
        self.im += other.im;
    }
}

impl Sub for Complex64 {
    type Output = Self;

    #[inline]
    fn sub(self, other: Self) -> Self {
        Self {
            re: self.re - other.re,
            im: self.im - other.im,
        }
    }
}

impl SubAssign for Complex64 {
    #[inline]
    fn sub_assign(&mut self, other: Self) {
        self.re -= other.re;
        self.im -= other.im;
    }
}

impl Mul for Complex64 {
    type Output = Self;

    #[inline]
    fn mul(self, other: Self) -> Self {
        Self {
            re: self.re * other.re - self.im * other.im,
            im: self.re * other.im + self.im * other.re,
        }
    }
}

impl MulAssign for Complex64 {
    #[inline]
    fn mul_assign(&mut self, other: Self) {
        *self = *self * other;
    }
}

#[derive(Debug, Clone, Default)]
struct Plan1d {
    len: usize,
    /// Precomputed bit-reversal swap pairs `(i, j)` with `i < j`.
    swaps: Vec<(u32, u32)>,
    /// Precomputed forward unit roots `exp(-i * 2*pi * k / len)` for `k in 0..(3 * len / 4)`.
    twiddles_fwd: Vec<Complex64>,
}

impl Plan1d {
    fn configure(&mut self, len: usize) {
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
                self.twiddles_fwd.push(Complex64::new(c, s));
            }
        }
    }
}

/// Reusable workspace for zero-allocation repeated 1D and 2D Radix-4/2 FFTs in `f64`.
///
/// Caches 1D twiddle tables and bit-reversal swaps for up to two power-of-two axes
/// (`width` and `height`) and a tiled column scratch buffer, so repeated iterations at fixed
/// grid dimensions perform zero heap allocations and zero trigonometric calls inside butterflies.
#[derive(Debug, Clone, Default)]
pub struct Fft2dWorkspace {
    col_buf: Vec<Complex64>,
    plans: [Plan1d; 2],
    next_plan_slot: usize,
    fft_2d_calls: u64,
}

impl Fft2dWorkspace {
    /// Creates an empty FFT workspace with zero telemetry count.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the total number of [`Fft2dWorkspace::fft_2d`] calls executed since creation or
    /// the last [`Fft2dWorkspace::reset_fft_2d_call_count`].
    #[inline]
    pub fn fft_2d_call_count(&self) -> u64 {
        self.fft_2d_calls
    }

    /// Resets the `fft_2d` call counter to `0`.
    #[inline]
    pub fn reset_fft_2d_call_count(&mut self) {
        self.fft_2d_calls = 0;
    }

    /// Computes an in-place 1D Radix-4/2 FFT (or inverse FFT when `inverse == true`).
    ///
    /// Returns [`CoreError::InvalidInput`] if `data.len()` is zero or not a power of two.
    pub fn fft_1d(&mut self, data: &mut [Complex64], inverse: bool) -> CoreResult<()> {
        let n = data.len();
        if n == 0 || !n.is_power_of_two() {
            return Err(CoreError::invalid_input(format!(
                "FFT length must be a non-zero power of two, got {n}"
            )));
        }
        let slot = self.ensure_plan(n);
        let plan = &self.plans[slot];
        fft_1d_dispatched(data, &plan.swaps, &plan.twiddles_fwd, inverse);
        Ok(())
    }

    /// Computes an in-place 2D Radix-4/2 FFT over a row-major `width x height` complex grid.
    ///
    /// Increments [`Fft2dWorkspace::fft_2d_call_count`] by `1` on valid inputs.
    pub fn fft_2d(
        &mut self,
        data: &mut [Complex64],
        width: usize,
        height: usize,
        inverse: bool,
    ) -> CoreResult<()> {
        self.validate_2d_dims(data, width, height, "Fft2dWorkspace::fft_2d")?;
        self.fft_2d_calls += 1;
        self.fft_2d_pruned_inner(data, width, height, width, height, height, inverse);
        Ok(())
    }

    /// Forward 2D FFT when rows `active_rows..height` are identically zero on input.
    ///
    /// Produces bit-identical output on the full `width x height` grid while skipping zero row
    /// transforms and zero column loads; increments [`Fft2dWorkspace::fft_2d_call_count`] by `1`.
    pub(crate) fn fft_2d_pruned_forward(
        &mut self,
        data: &mut [Complex64],
        width: usize,
        height: usize,
        active_rows: usize,
    ) -> CoreResult<()> {
        self.validate_2d_dims(data, width, height, "Fft2dWorkspace::fft_2d_pruned_forward")?;
        if active_rows == 0 || active_rows > height {
            return Err(CoreError::invalid_input(format!(
                "active_rows must be in 1..={height}, got {active_rows}"
            )));
        }
        self.fft_2d_calls += 1;
        self.fft_2d_pruned_inner(data, width, height, width, active_rows, height, false);
        Ok(())
    }

    /// Inverse 2D FFT when only `[0..active_cols) x [0..active_rows)` outputs are consumed.
    ///
    /// Produces bit-identical output on `[0..active_cols) x [0..active_rows)` while skipping
    /// unused column transforms and row scatters; increments [`Fft2dWorkspace::fft_2d_call_count`]
    /// by `1`.
    pub(crate) fn fft_2d_pruned_inverse(
        &mut self,
        data: &mut [Complex64],
        width: usize,
        height: usize,
        active_cols: usize,
        active_rows: usize,
    ) -> CoreResult<()> {
        self.validate_2d_dims(data, width, height, "Fft2dWorkspace::fft_2d_pruned_inverse")?;
        if active_cols == 0 || active_cols > width {
            return Err(CoreError::invalid_input(format!(
                "active_cols must be in 1..={width}, got {active_cols}"
            )));
        }
        if active_rows == 0 || active_rows > height {
            return Err(CoreError::invalid_input(format!(
                "active_rows must be in 1..={height}, got {active_rows}"
            )));
        }
        self.fft_2d_calls += 1;
        self.fft_2d_pruned_inner(data, width, height, active_cols, height, active_rows, true);
        Ok(())
    }

    fn validate_2d_dims(
        &self,
        data: &[Complex64],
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

    #[allow(clippy::too_many_arguments)]
    fn fft_2d_pruned_inner(
        &mut self,
        data: &mut [Complex64],
        width: usize,
        height: usize,
        active_cols: usize,
        active_read_rows: usize,
        active_write_rows: usize,
        inverse: bool,
    ) {
        let (row_slot, col_slot) = self.ensure_plan_pair(width, height);

        if width > 1 {
            let row_plan = &self.plans[row_slot];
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
            let col_plan = &self.plans[col_slot];
            transform_columns(
                data,
                width,
                height,
                0,
                active_cols,
                active_read_rows,
                active_write_rows,
                &mut self.col_buf,
                &col_plan.swaps,
                &col_plan.twiddles_fwd,
                inverse,
            );
        }
    }

    /// Performs in-place 2D frequency-domain convolution `IFFT(FFT(signal) * kernel_fft)`.
    pub fn convolve_2d_in_place(
        &mut self,
        signal: &mut [Complex64],
        kernel_fft: &[Complex64],
        width: usize,
        height: usize,
    ) -> CoreResult<()> {
        let expected = width
            .checked_mul(height)
            .ok_or_else(|| CoreError::invalid_input("2D convolution dimensions overflow usize"))?;
        if kernel_fft.len() != expected {
            return Err(CoreError::dimension_mismatch(
                expected,
                kernel_fft.len(),
                "Fft2dWorkspace::convolve_2d_in_place",
            ));
        }
        self.fft_2d(signal, width, height, false)?;
        for (s, &k) in signal.iter_mut().zip(kernel_fft.iter()) {
            *s *= k;
        }
        self.fft_2d(signal, width, height, true)
    }

    fn ensure_plan_pair(&mut self, width: usize, height: usize) -> (usize, usize) {
        if width == height {
            let slot = self.ensure_plan(width);
            return (slot, slot);
        }
        if self.plans[0].len == width {
            if self.plans[1].len != height {
                self.plans[1].configure(height);
            }
            self.next_plan_slot = 0;
            return (0, 1);
        }
        if self.plans[1].len == width {
            if self.plans[0].len != height {
                self.plans[0].configure(height);
            }
            self.next_plan_slot = 1;
            return (1, 0);
        }
        if self.plans[0].len == height {
            self.plans[1].configure(width);
            self.next_plan_slot = 0;
            return (1, 0);
        }
        if self.plans[1].len == height {
            self.plans[0].configure(width);
            self.next_plan_slot = 1;
            return (0, 1);
        }
        self.plans[0].configure(width);
        self.plans[1].configure(height);
        self.next_plan_slot = 0;
        (0, 1)
    }

    fn ensure_plan(&mut self, len: usize) -> usize {
        if self.plans[0].len == len {
            return 0;
        }
        if self.plans[1].len == len {
            return 1;
        }
        let slot = self.next_plan_slot;
        self.next_plan_slot = 1 - slot;
        self.plans[slot].configure(len);
        slot
    }
}

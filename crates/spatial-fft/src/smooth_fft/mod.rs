//! Reusable Stockham mixed-radix `{2, 3, 4, 5}` 1D/2D FFT workspaces in `f64` and `f32`.
//!
//! Supports arbitrary `{2, 3, 5}`-smooth dimensions $N = 2^a 3^b 5^c$ (`next_smooth_235`) for
//! smaller intermediate padded grids compared to strict power-of-two FFTs while keeping the
//! power-of-two [`crate::Fft2dWorkspace`] intact.

use egraph_core::{CoreError, CoreResult};

use crate::{Complex32, Complex64};

mod kernels;
mod kernels_batch8;
mod kernels_batch8_scalar;
mod plan;
mod quarter;
mod r2c_f32;
mod r2c_f64;
#[cfg(test)]
mod tests;

use kernels::smooth_fft_1d_dispatched;
use kernels_batch8::{Batch8Bufs, smooth_fft_2d_pruned_batch8};
use plan::{SmoothPlan1d, ensure_smooth_plan, ensure_smooth_plan_pair, validate_smooth_2d_dims};
use quarter::{fft_2d_d2_even_quarter_complex_batch8, validate_quarter_dims};
pub use r2c_f32::SmoothR2cFft2dWorkspaceF32;
pub(crate) use r2c_f64::SmoothR2cFft2dWorkspace;

/// Returns `true` iff `n >= 1` factors exclusively into primes `2`, `3`, and `5`.
#[inline]
pub const fn is_smooth_235(mut n: usize) -> bool {
    if n == 0 {
        return false;
    }
    while n.is_multiple_of(2) {
        n /= 2;
    }
    while n.is_multiple_of(3) {
        n /= 3;
    }
    while n.is_multiple_of(5) {
        n /= 5;
    }
    n == 1
}

/// Returns the smallest `{2, 3, 5}`-smooth integer `>= n` (`1` when `n <= 1`).
pub fn next_smooth_235(n: usize) -> usize {
    if n <= 1 {
        return 1;
    }
    let mut best = usize::MAX;
    let mut p5 = 1usize;
    loop {
        let mut p35 = p5;
        loop {
            let need2 = n.div_ceil(p35);
            if let Some(pow2) = need2.checked_next_power_of_two()
                && let Some(cand) = p35.checked_mul(pow2)
                && cand < best
            {
                best = cand;
            }
            if p35 >= n {
                break;
            }
            let Some(next3) = p35.checked_mul(3) else {
                break;
            };
            p35 = next3;
        }
        if p5 >= n {
            break;
        }
        let Some(next5) = p5.checked_mul(5) else {
            break;
        };
        p5 = next5;
    }
    best
}

/// Reusable workspace for zero-allocation repeated `{2, 3, 5}`-smooth 1D and 2D FFTs in `f64`.
#[derive(Debug, Clone, Default)]
pub struct SmoothFft2dWorkspace {
    scratch: Vec<Complex64>,
    col_buf: Vec<Complex64>,
    batch8: Batch8Bufs<f64>,
    plans: [SmoothPlan1d<Complex64>; 2],
    next_plan_slot: usize,
    fft_2d_calls: u64,
}

impl SmoothFft2dWorkspace {
    /// Creates an empty `{2, 3, 5}`-smooth FFT workspace with zero telemetry count.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the total number of 2D FFT calls executed since creation or the last reset.
    #[inline]
    pub fn fft_2d_call_count(&self) -> u64 {
        self.fft_2d_calls
    }

    /// Resets the `fft_2d` call counter to `0`.
    #[inline]
    pub fn reset_fft_2d_call_count(&mut self) {
        self.fft_2d_calls = 0;
    }

    /// Computes an in-place 1D Stockham `{2, 3, 4, 5}` FFT (or inverse when `inverse == true`).
    pub fn fft_1d(&mut self, data: &mut [Complex64], inverse: bool) -> CoreResult<()> {
        let n = data.len();
        if !is_smooth_235(n) {
            return Err(CoreError::invalid_input(format!(
                "smooth FFT length must be a positive {{2,3,5}}-smooth integer, got {n}"
            )));
        }
        let slot = ensure_smooth_plan(&mut self.plans, &mut self.next_plan_slot, n);
        if self.scratch.len() < n {
            self.scratch.resize(n, Complex64::ZERO);
        }
        smooth_fft_1d_dispatched(data, &mut self.scratch, &self.plans[slot], inverse);
        Ok(())
    }

    /// Computes an in-place 2D `{2, 3, 5}`-smooth FFT over a row-major `width x height` grid.
    pub fn fft_2d(
        &mut self,
        data: &mut [Complex64],
        width: usize,
        height: usize,
        inverse: bool,
    ) -> CoreResult<()> {
        validate_smooth_2d_dims(data, width, height, "SmoothFft2dWorkspace::fft_2d")?;
        self.fft_2d_calls += 1;
        smooth_fft_2d_pruned_batch8(
            &mut self.plans,
            &mut self.next_plan_slot,
            &mut self.scratch,
            &mut self.col_buf,
            &mut self.batch8,
            data,
            width,
            height,
            width,
            height,
            height,
            inverse,
        );
        Ok(())
    }

    /// Forward 2D FFT when rows `active_rows..height` are identically zero on input.
    pub(crate) fn fft_2d_pruned_forward(
        &mut self,
        data: &mut [Complex64],
        width: usize,
        height: usize,
        active_rows: usize,
    ) -> CoreResult<()> {
        validate_smooth_2d_dims(
            data,
            width,
            height,
            "SmoothFft2dWorkspace::fft_2d_pruned_forward",
        )?;
        if active_rows == 0 || active_rows > height {
            return Err(CoreError::invalid_input(format!(
                "active_rows must be in 1..={height}, got {active_rows}"
            )));
        }
        self.fft_2d_calls += 1;
        smooth_fft_2d_pruned_batch8(
            &mut self.plans,
            &mut self.next_plan_slot,
            &mut self.scratch,
            &mut self.col_buf,
            &mut self.batch8,
            data,
            width,
            height,
            width,
            active_rows,
            height,
            false,
        );
        Ok(())
    }

    /// Inverse 2D FFT when only `[0..active_cols) x [0..active_rows)` outputs are consumed.
    pub(crate) fn fft_2d_pruned_inverse(
        &mut self,
        data: &mut [Complex64],
        width: usize,
        height: usize,
        active_cols: usize,
        active_rows: usize,
    ) -> CoreResult<()> {
        validate_smooth_2d_dims(
            data,
            width,
            height,
            "SmoothFft2dWorkspace::fft_2d_pruned_inverse",
        )?;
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
        smooth_fft_2d_pruned_batch8(
            &mut self.plans,
            &mut self.next_plan_slot,
            &mut self.scratch,
            &mut self.col_buf,
            &mut self.batch8,
            data,
            width,
            height,
            active_cols,
            height,
            active_rows,
            true,
        );
        Ok(())
    }

    /// Forward 2D DFT of a D2-even complex kernel stored on `[0..=pad_ny/2] x [0..=pad_nx/2]`.
    pub(crate) fn fft_2d_d2_even_quarter(
        &mut self,
        quarter: &mut [Complex64],
        pad_nx: usize,
        pad_ny: usize,
    ) -> CoreResult<()> {
        validate_quarter_dims(
            quarter.len(),
            pad_nx,
            pad_ny,
            "SmoothFft2dWorkspace::fft_2d_d2_even_quarter",
        )?;
        self.fft_2d_calls += 1;
        let (row_slot, col_slot) =
            ensure_smooth_plan_pair(&mut self.plans, &mut self.next_plan_slot, pad_nx, pad_ny);
        let row_plan = &self.plans[row_slot];
        let col_plan = &self.plans[col_slot];
        fft_2d_d2_even_quarter_complex_batch8(
            quarter,
            pad_nx,
            pad_ny,
            &mut self.batch8,
            &mut self.col_buf,
            &mut self.scratch,
            row_plan,
            col_plan,
        );
        Ok(())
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
                "SmoothFft2dWorkspace::convolve_2d_in_place",
            ));
        }
        self.fft_2d(signal, width, height, false)?;
        for (s, &k) in signal.iter_mut().zip(kernel_fft.iter()) {
            *s *= k;
        }
        self.fft_2d(signal, width, height, true)
    }
}

/// Reusable workspace for zero-allocation repeated `{2, 3, 5}`-smooth 1D and 2D FFTs in `f32`.
#[derive(Debug, Clone, Default)]
pub struct SmoothFft2dWorkspaceF32 {
    scratch: Vec<Complex32>,
    col_buf: Vec<Complex32>,
    batch8: Batch8Bufs<f32>,
    plans: [SmoothPlan1d<Complex32>; 2],
    next_plan_slot: usize,
    fft_2d_calls: u64,
}

impl SmoothFft2dWorkspaceF32 {
    /// Creates an empty `{2, 3, 5}`-smooth `f32` FFT workspace with zero telemetry count.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the total number of 2D FFT calls executed since creation or the last reset.
    #[inline]
    pub fn fft_2d_call_count(&self) -> u64 {
        self.fft_2d_calls
    }

    /// Resets the `fft_2d` call counter to `0`.
    #[inline]
    pub fn reset_fft_2d_call_count(&mut self) {
        self.fft_2d_calls = 0;
    }

    /// Computes an in-place 1D Stockham `{2, 3, 4, 5}` FFT (or inverse when `inverse == true`).
    pub fn fft_1d(&mut self, data: &mut [Complex32], inverse: bool) -> CoreResult<()> {
        let n = data.len();
        if !is_smooth_235(n) {
            return Err(CoreError::invalid_input(format!(
                "smooth FFT length must be a positive {{2,3,5}}-smooth integer, got {n}"
            )));
        }
        let slot = ensure_smooth_plan(&mut self.plans, &mut self.next_plan_slot, n);
        if self.scratch.len() < n {
            self.scratch.resize(n, Complex32::ZERO);
        }
        smooth_fft_1d_dispatched(data, &mut self.scratch, &self.plans[slot], inverse);
        Ok(())
    }

    /// Computes an in-place 2D `{2, 3, 5}`-smooth FFT over a row-major `width x height` grid.
    pub fn fft_2d(
        &mut self,
        data: &mut [Complex32],
        width: usize,
        height: usize,
        inverse: bool,
    ) -> CoreResult<()> {
        validate_smooth_2d_dims(data, width, height, "SmoothFft2dWorkspaceF32::fft_2d")?;
        self.fft_2d_calls += 1;
        smooth_fft_2d_pruned_batch8(
            &mut self.plans,
            &mut self.next_plan_slot,
            &mut self.scratch,
            &mut self.col_buf,
            &mut self.batch8,
            data,
            width,
            height,
            width,
            height,
            height,
            inverse,
        );
        Ok(())
    }

    /// Forward 2D FFT when rows `active_rows..height` are identically zero on input.
    pub(crate) fn fft_2d_pruned_forward(
        &mut self,
        data: &mut [Complex32],
        width: usize,
        height: usize,
        active_rows: usize,
    ) -> CoreResult<()> {
        validate_smooth_2d_dims(
            data,
            width,
            height,
            "SmoothFft2dWorkspaceF32::fft_2d_pruned_forward",
        )?;
        if active_rows == 0 || active_rows > height {
            return Err(CoreError::invalid_input(format!(
                "active_rows must be in 1..={height}, got {active_rows}"
            )));
        }
        self.fft_2d_calls += 1;
        smooth_fft_2d_pruned_batch8(
            &mut self.plans,
            &mut self.next_plan_slot,
            &mut self.scratch,
            &mut self.col_buf,
            &mut self.batch8,
            data,
            width,
            height,
            width,
            active_rows,
            height,
            false,
        );
        Ok(())
    }

    /// Inverse 2D FFT when only `[0..active_cols) x [0..active_rows)` outputs are consumed.
    pub(crate) fn fft_2d_pruned_inverse(
        &mut self,
        data: &mut [Complex32],
        width: usize,
        height: usize,
        active_cols: usize,
        active_rows: usize,
    ) -> CoreResult<()> {
        validate_smooth_2d_dims(
            data,
            width,
            height,
            "SmoothFft2dWorkspaceF32::fft_2d_pruned_inverse",
        )?;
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
        smooth_fft_2d_pruned_batch8(
            &mut self.plans,
            &mut self.next_plan_slot,
            &mut self.scratch,
            &mut self.col_buf,
            &mut self.batch8,
            data,
            width,
            height,
            active_cols,
            height,
            active_rows,
            true,
        );
        Ok(())
    }

    /// Forward 2D DFT of a D2-even complex kernel stored on `[0..=pad_ny/2] x [0..=pad_nx/2]`.
    pub(crate) fn fft_2d_d2_even_quarter(
        &mut self,
        quarter: &mut [Complex32],
        pad_nx: usize,
        pad_ny: usize,
    ) -> CoreResult<()> {
        validate_quarter_dims(
            quarter.len(),
            pad_nx,
            pad_ny,
            "SmoothFft2dWorkspaceF32::fft_2d_d2_even_quarter",
        )?;
        self.fft_2d_calls += 1;
        let (row_slot, col_slot) =
            ensure_smooth_plan_pair(&mut self.plans, &mut self.next_plan_slot, pad_nx, pad_ny);
        let row_plan = &self.plans[row_slot];
        let col_plan = &self.plans[col_slot];
        fft_2d_d2_even_quarter_complex_batch8(
            quarter,
            pad_nx,
            pad_ny,
            &mut self.batch8,
            &mut self.col_buf,
            &mut self.scratch,
            row_plan,
            col_plan,
        );
        Ok(())
    }

    /// Performs in-place 2D frequency-domain convolution `IFFT(FFT(signal) * kernel_fft)`.
    pub fn convolve_2d_in_place(
        &mut self,
        signal: &mut [Complex32],
        kernel_fft: &[Complex32],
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
                "SmoothFft2dWorkspaceF32::convolve_2d_in_place",
            ));
        }
        self.fft_2d(signal, width, height, false)?;
        for (s, &k) in signal.iter_mut().zip(kernel_fft.iter()) {
            *s *= k;
        }
        self.fft_2d(signal, width, height, true)
    }
}

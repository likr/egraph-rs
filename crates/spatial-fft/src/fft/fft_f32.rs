//! Reusable in-place Radix-4/2 Cooley-Tukey 1D/2D FFT workspace in `f32` with call telemetry.

use egraph_core::{CoreError, CoreResult};

use crate::Complex32;

use super::kernels::{Plan1d, fft_2d_pruned_inner, validate_2d_dims};
#[cfg(test)]
use super::kernels::{ensure_plan, fft_1d_dispatched};

/// Reusable workspace for zero-allocation repeated 1D and 2D Radix-4/2 FFTs in `f32`.
///
/// Mirrors [`super::Fft2dWorkspace`] over `Complex32` buffers (halving FFT memory footprint and
/// arithmetic width) while sharing the exact Radix-4/2, plan caching, and pruned zero-padded
/// open-boundary grid transforms.
#[derive(Debug, Clone, Default)]
pub struct Fft2dWorkspaceF32 {
    col_buf: Vec<Complex32>,
    plans: [Plan1d<Complex32>; 2],
    next_plan_slot: usize,
    fft_2d_calls: u64,
}

impl Fft2dWorkspaceF32 {
    /// Creates an empty `f32` FFT workspace with zero telemetry count.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the total number of [`Self::fft_2d`] (including pruned) calls executed since
    /// creation or the last [`Self::reset_fft_2d_call_count`].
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
    #[cfg(test)]
    pub fn fft_1d(&mut self, data: &mut [Complex32], inverse: bool) -> CoreResult<()> {
        let n = data.len();
        if n == 0 || !n.is_power_of_two() {
            return Err(CoreError::invalid_input(format!(
                "FFT length must be a non-zero power of two, got {n}"
            )));
        }
        let slot = ensure_plan(&mut self.plans, &mut self.next_plan_slot, n);
        let plan = &self.plans[slot];
        fft_1d_dispatched(data, &plan.swaps, &plan.twiddles_fwd, inverse);
        Ok(())
    }

    /// Computes an in-place 2D Radix-4/2 FFT over a row-major `width x height` complex grid.
    ///
    /// Increments [`Self::fft_2d_call_count`] by `1` on valid inputs.
    pub fn fft_2d(
        &mut self,
        data: &mut [Complex32],
        width: usize,
        height: usize,
        inverse: bool,
    ) -> CoreResult<()> {
        validate_2d_dims(data, width, height, "Fft2dWorkspaceF32::fft_2d")?;
        self.fft_2d_calls += 1;
        fft_2d_pruned_inner(
            &mut self.plans,
            &mut self.next_plan_slot,
            &mut self.col_buf,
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
    ///
    /// Produces bit-identical output on the full `width x height` grid while skipping zero row
    /// transforms and zero column loads; increments [`Self::fft_2d_call_count`] by `1`.
    pub(crate) fn fft_2d_pruned_forward(
        &mut self,
        data: &mut [Complex32],
        width: usize,
        height: usize,
        active_rows: usize,
    ) -> CoreResult<()> {
        validate_2d_dims(
            data,
            width,
            height,
            "Fft2dWorkspaceF32::fft_2d_pruned_forward",
        )?;
        if active_rows == 0 || active_rows > height {
            return Err(CoreError::invalid_input(format!(
                "active_rows must be in 1..={height}, got {active_rows}"
            )));
        }
        self.fft_2d_calls += 1;
        fft_2d_pruned_inner(
            &mut self.plans,
            &mut self.next_plan_slot,
            &mut self.col_buf,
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
    ///
    /// Produces bit-identical output on `[0..active_cols) x [0..active_rows)` while skipping
    /// unused column transforms and row scatters; increments [`Self::fft_2d_call_count`] by `1`.
    pub(crate) fn fft_2d_pruned_inverse(
        &mut self,
        data: &mut [Complex32],
        width: usize,
        height: usize,
        active_cols: usize,
        active_rows: usize,
    ) -> CoreResult<()> {
        validate_2d_dims(
            data,
            width,
            height,
            "Fft2dWorkspaceF32::fft_2d_pruned_inverse",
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
        fft_2d_pruned_inner(
            &mut self.plans,
            &mut self.next_plan_slot,
            &mut self.col_buf,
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

    /// Performs in-place 2D frequency-domain convolution `IFFT(FFT(signal) * kernel_fft)`.
    #[cfg(test)]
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
                "Fft2dWorkspaceF32::convolve_2d_in_place",
            ));
        }
        self.fft_2d(signal, width, height, false)?;
        for (s, &k) in signal.iter_mut().zip(kernel_fft.iter()) {
            *s *= k;
        }
        self.fft_2d(signal, width, height, true)
    }
}

#[cfg(test)]
impl Fft2dWorkspaceF32 {
    pub(super) fn col_buf_capacity(&self) -> usize {
        self.col_buf.capacity()
    }

    pub(super) fn plan_capacities(&self, slot: usize) -> (usize, usize) {
        (
            self.plans[slot].twiddles_fwd.capacity(),
            self.plans[slot].swaps.capacity(),
        )
    }
}

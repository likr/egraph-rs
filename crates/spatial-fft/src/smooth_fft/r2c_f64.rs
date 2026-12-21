//! Reusable in-place `{2,3,5}`-smooth `f64` 2D Real-to-Complex (`R2C`) and Complex-to-Real
//! (`C2R`) FFT workspace.

use std::f64::consts::TAU;

use egraph_core::{CoreError, CoreResult};

use crate::Complex64;

use super::is_smooth_235;
use super::kernels_batch8::{Batch8Bufs, transform_columns_batch8, transform_rows_batch8};
use super::plan::SmoothPlan1d;
use super::quarter::{fft_2d_d2_even_quarter_real_batch8, validate_quarter_dims};

#[derive(Debug, Clone, Default)]
struct SmoothR2cRowPlanF64 {
    /// Full even real row width `N = 2 * M` (`{2,3,5}`-smooth, `>= 4`).
    width: usize,
    /// `M`-point complex FFT plan.
    half_plan: SmoothPlan1d<Complex64>,
    /// Unpack twiddles `exp(-i * 2*pi * k / N)` for `k in 0..=M/2`.
    unpack_twiddles_fwd: Vec<Complex64>,
}

impl SmoothR2cRowPlanF64 {
    fn configure(&mut self, width: usize) {
        if self.width == width {
            return;
        }
        self.width = width;
        let m = width / 2;
        self.half_plan.configure(m);

        let half_m = m / 2;
        self.unpack_twiddles_fwd.clear();
        self.unpack_twiddles_fwd.reserve(half_m + 1);
        let step_n = -TAU / (width as f64);
        for k in 0..=half_m {
            let (s, c) = ((k as f64) * step_n).sin_cos();
            self.unpack_twiddles_fwd.push(Complex64::new(c, s));
        }
    }
}

/// Reusable workspace for in-place `{2,3,5}`-smooth `f64` 2D Real-to-Complex (`R2C`) and
/// Complex-to-Real (`C2R`) FFTs.
#[derive(Debug, Clone, Default)]
pub(crate) struct SmoothR2cFft2dWorkspace {
    row_plan: SmoothR2cRowPlanF64,
    col_plan: SmoothPlan1d<Complex64>,
    full_row_plan: SmoothPlan1d<Complex64>,
    scratch_1d: Vec<Complex64>,
    col_buf: Vec<Complex64>,
    batch8: Batch8Bufs<f64>,
    fft_2d_calls: u64,
}

impl SmoothR2cFft2dWorkspace {
    /// Returns the total number of `r2c_2d`, `c2r_2d`, and quarter-kernel calls executed.
    #[inline]
    pub(crate) fn fft_2d_call_count(&self) -> u64 {
        self.fft_2d_calls
    }

    /// Resets the 2D FFT call counter to `0`.
    #[inline]
    pub(crate) fn reset_fft_2d_call_count(&mut self) {
        self.fft_2d_calls = 0;
    }

    /// Forward 2D `R2C` FFT when rows `active_rows..height` are identically zero on input.
    pub(crate) fn r2c_2d_pruned_forward(
        &mut self,
        buf: &mut [Complex64],
        width: usize,
        height: usize,
        active_rows: usize,
    ) -> CoreResult<()> {
        if active_rows == 0 || active_rows > height {
            return Err(CoreError::invalid_input(format!(
                "active_rows must be in 1..={height}, got {active_rows}"
            )));
        }
        self.r2c_2d_pruned_forward_inner(
            buf,
            width,
            height,
            active_rows,
            "SmoothR2cFft2dWorkspace::r2c_2d_pruned_forward",
        )
    }

    /// Computes an in-place unnormalized forward 2D `R2C` FFT over `buf`.
    #[cfg(test)]
    pub(crate) fn r2c_2d(
        &mut self,
        buf: &mut [Complex64],
        width: usize,
        height: usize,
    ) -> CoreResult<()> {
        self.r2c_2d_pruned_forward_inner(
            buf,
            width,
            height,
            height,
            "SmoothR2cFft2dWorkspace::r2c_2d",
        )
    }

    fn r2c_2d_pruned_forward_inner(
        &mut self,
        buf: &mut [Complex64],
        width: usize,
        height: usize,
        active_rows: usize,
        context: &'static str,
    ) -> CoreResult<()> {
        let stride = validate_smooth_r2c_dims_f64(buf.len(), width, height, context)?;
        self.fft_2d_calls += 1;
        self.row_plan.configure(width);
        self.col_plan.configure(height);

        let m = width / 2;
        let max_1d = m.max(height);
        if self.scratch_1d.len() < max_1d {
            self.scratch_1d.resize(max_1d, Complex64::ZERO);
        }

        let half_tw = &self.row_plan.half_plan;
        let unpack_tw = &self.row_plan.unpack_twiddles_fwd;
        let pair_count = (m.saturating_sub(1)) / 2;

        // 1. Transform active real rows of length 2*M via M-point complex FFT + Hermitian unpack.
        transform_rows_batch8(
            buf,
            stride,
            m,
            active_rows,
            &mut self.batch8,
            &mut self.scratch_1d,
            half_tw,
            false,
        );
        for row_idx in 0..active_rows {
            let row_start = row_idx * stride;
            let row = &mut buf[row_start..row_start + stride];

            let z0 = row[0];
            row[0] = Complex64::new(z0.re + z0.im, 0.0);
            row[m] = Complex64::new(z0.re - z0.im, 0.0);

            for k in 1..=pair_count {
                let kp = m - k;
                let a = row[k];
                let b = row[kp].conj();
                let even = (a + b).scale(0.5);
                let diff = a - b;
                let odd = Complex64::new(0.5 * diff.im, -0.5 * diff.re);
                let t = unpack_tw[k] * odd;
                row[k] = even + t;
                row[kp] = (even - t).conj();
            }

            if m.is_multiple_of(2) {
                let mid = m / 2;
                row[mid] = row[mid].conj();
            }
        }

        // 2. Transform all k_x in 0..=M columns (reading only 0..active_rows).
        if height > 1 {
            transform_columns_batch8(
                buf,
                stride,
                height,
                stride,
                active_rows,
                height,
                &mut self.batch8,
                &mut self.col_buf,
                &mut self.scratch_1d,
                &self.col_plan,
                false,
            );
        }

        Ok(())
    }

    /// Computes an in-place normalized (`1 / (width * height)`) inverse 2D `C2R` FFT over `buf`.
    #[cfg(test)]
    pub(crate) fn c2r_2d(
        &mut self,
        buf: &mut [Complex64],
        width: usize,
        height: usize,
    ) -> CoreResult<()> {
        self.c2r_2d_pruned_inverse_inner(
            buf,
            width,
            height,
            height,
            "SmoothR2cFft2dWorkspace::c2r_2d",
        )
    }

    /// Inverse 2D `C2R` FFT when only rows `0..active_rows` are consumed on output.
    pub(crate) fn c2r_2d_pruned_inverse(
        &mut self,
        buf: &mut [Complex64],
        width: usize,
        height: usize,
        active_rows: usize,
    ) -> CoreResult<()> {
        if active_rows == 0 || active_rows > height {
            return Err(CoreError::invalid_input(format!(
                "active_rows must be in 1..={height}, got {active_rows}"
            )));
        }
        self.c2r_2d_pruned_inverse_inner(
            buf,
            width,
            height,
            active_rows,
            "SmoothR2cFft2dWorkspace::c2r_2d_pruned_inverse",
        )
    }

    fn c2r_2d_pruned_inverse_inner(
        &mut self,
        buf: &mut [Complex64],
        width: usize,
        height: usize,
        active_rows: usize,
        context: &'static str,
    ) -> CoreResult<()> {
        let stride = validate_smooth_r2c_dims_f64(buf.len(), width, height, context)?;
        self.fft_2d_calls += 1;
        self.row_plan.configure(width);
        self.col_plan.configure(height);

        let m = width / 2;
        let max_1d = m.max(height);
        if self.scratch_1d.len() < max_1d {
            self.scratch_1d.resize(max_1d, Complex64::ZERO);
        }

        if height > 1 {
            transform_columns_batch8(
                buf,
                stride,
                height,
                stride,
                height,
                active_rows,
                &mut self.batch8,
                &mut self.col_buf,
                &mut self.scratch_1d,
                &self.col_plan,
                true,
            );
        }

        let half_tw = &self.row_plan.half_plan;
        let unpack_tw = &self.row_plan.unpack_twiddles_fwd;
        let pair_count = (m.saturating_sub(1)) / 2;

        for row_idx in 0..active_rows {
            let row_start = row_idx * stride;
            let row = &mut buf[row_start..row_start + stride];

            let x0 = row[0].re;
            let xm = row[m].re;
            row[0] = Complex64::new(0.5 * (x0 + xm), 0.5 * (x0 - xm));
            row[m] = Complex64::ZERO;

            for k in 1..=pair_count {
                let kp = m - k;
                let a = row[k];
                let b = row[kp].conj();
                let even = (a + b).scale(0.5);
                let odd = (unpack_tw[k].conj() * (a - b)).scale(0.5);
                let i_odd = Complex64::new(-odd.im, odd.re);
                row[k] = even + i_odd;
                row[kp] = (even - i_odd).conj();
            }

            if m.is_multiple_of(2) {
                let mid = m / 2;
                row[mid] = row[mid].conj();
            }
        }
        transform_rows_batch8(
            buf,
            stride,
            m,
            active_rows,
            &mut self.batch8,
            &mut self.scratch_1d,
            half_tw,
            true,
        );

        Ok(())
    }

    /// Computes the forward 2D DFT of a real D2-even kernel stored on `[0..=pad_ny/2] x [0..=pad_nx/2]`.
    pub(crate) fn fft_2d_d2_even_quarter_real(
        &mut self,
        quarter: &mut [f64],
        pad_nx: usize,
        pad_ny: usize,
    ) -> CoreResult<()> {
        validate_quarter_dims(
            quarter.len(),
            pad_nx,
            pad_ny,
            "SmoothR2cFft2dWorkspace::fft_2d_d2_even_quarter_real",
        )?;
        self.fft_2d_calls += 1;
        self.full_row_plan.configure(pad_nx);
        self.col_plan.configure(pad_ny);
        fft_2d_d2_even_quarter_real_batch8(
            quarter,
            pad_nx,
            pad_ny,
            &mut self.batch8,
            &mut self.col_buf,
            &mut self.scratch_1d,
            &self.full_row_plan,
            &self.col_plan,
        );
        Ok(())
    }
}

fn validate_smooth_r2c_dims_f64(
    buf_len: usize,
    width: usize,
    height: usize,
    context: &'static str,
) -> CoreResult<usize> {
    if width < 4 || !width.is_multiple_of(2) || !is_smooth_235(width) {
        return Err(CoreError::invalid_input(format!(
            "2D smooth R2C FFT width must be an even {{2,3,5}}-smooth integer >= 4, got {width}"
        )));
    }
    if height < 2 || !is_smooth_235(height) {
        return Err(CoreError::invalid_input(format!(
            "2D smooth R2C FFT height must be a {{2,3,5}}-smooth integer >= 2, got {height}"
        )));
    }
    let stride = width / 2 + 1;
    let expected = height
        .checked_mul(stride)
        .ok_or_else(|| CoreError::invalid_input("2D smooth R2C FFT dimensions overflow usize"))?;
    if buf_len != expected {
        return Err(CoreError::dimension_mismatch(expected, buf_len, context));
    }
    Ok(stride)
}

//! Portable core engine and evaluator traits for 2D FFTs and grid-accelerated fields.

use egraph_core::{CoreResult, EuclideanLayout, Scalar};

use crate::{
    Complex32, Complex64, EntropyKernel, Fft2dWorkspace, Fft2dWorkspaceF32, FieldRepulsionKernel,
    FitField2d, FitFieldConfig, FitFieldOutput, IbFftGridSpec, R2cFft2dWorkspaceF32,
    ScreenedPoissonConfig, ScreenedPoissonField2d, ScreenedPoissonOutput, SmoothFft2dWorkspace,
    SmoothFft2dWorkspaceF32, SmoothR2cFft2dWorkspaceF32,
};

/// Abstract 1D/2D complex FFT workspace supporting in-place transforms and circular convolution.
pub trait Fft2dEngine<C> {
    /// Computes an in-place 1D FFT (or inverse FFT when `inverse == true`).
    fn fft_1d(&mut self, data: &mut [C], inverse: bool) -> CoreResult<()>;

    /// Computes an in-place 2D FFT over a row-major `width x height` complex grid.
    fn fft_2d(
        &mut self,
        data: &mut [C],
        width: usize,
        height: usize,
        inverse: bool,
    ) -> CoreResult<()>;

    /// Performs in-place 2D frequency-domain convolution `IFFT(FFT(signal) * kernel_fft)`.
    fn convolve_2d_in_place(
        &mut self,
        signal: &mut [C],
        kernel_fft: &[C],
        width: usize,
        height: usize,
    ) -> CoreResult<()>;

    /// Returns the cumulative number of 2D FFT calls executed since creation or reset.
    fn fft_2d_call_count(&self) -> u64;

    /// Resets the 2D FFT call counter to zero.
    fn reset_fft_2d_call_count(&mut self);
}

impl Fft2dEngine<Complex64> for Fft2dWorkspace {
    fn fft_1d(&mut self, data: &mut [Complex64], inverse: bool) -> CoreResult<()> {
        Self::fft_1d(self, data, inverse)
    }

    fn fft_2d(
        &mut self,
        data: &mut [Complex64],
        width: usize,
        height: usize,
        inverse: bool,
    ) -> CoreResult<()> {
        Self::fft_2d(self, data, width, height, inverse)
    }

    fn convolve_2d_in_place(
        &mut self,
        signal: &mut [Complex64],
        kernel_fft: &[Complex64],
        width: usize,
        height: usize,
    ) -> CoreResult<()> {
        Self::convolve_2d_in_place(self, signal, kernel_fft, width, height)
    }

    fn fft_2d_call_count(&self) -> u64 {
        Self::fft_2d_call_count(self)
    }

    fn reset_fft_2d_call_count(&mut self) {
        Self::reset_fft_2d_call_count(self);
    }
}

impl Fft2dEngine<Complex64> for SmoothFft2dWorkspace {
    fn fft_1d(&mut self, data: &mut [Complex64], inverse: bool) -> CoreResult<()> {
        Self::fft_1d(self, data, inverse)
    }

    fn fft_2d(
        &mut self,
        data: &mut [Complex64],
        width: usize,
        height: usize,
        inverse: bool,
    ) -> CoreResult<()> {
        Self::fft_2d(self, data, width, height, inverse)
    }

    fn convolve_2d_in_place(
        &mut self,
        signal: &mut [Complex64],
        kernel_fft: &[Complex64],
        width: usize,
        height: usize,
    ) -> CoreResult<()> {
        Self::convolve_2d_in_place(self, signal, kernel_fft, width, height)
    }

    fn fft_2d_call_count(&self) -> u64 {
        Self::fft_2d_call_count(self)
    }

    fn reset_fft_2d_call_count(&mut self) {
        Self::reset_fft_2d_call_count(self);
    }
}

impl Fft2dEngine<Complex32> for Fft2dWorkspaceF32 {
    fn fft_1d(&mut self, data: &mut [Complex32], inverse: bool) -> CoreResult<()> {
        Self::fft_1d(self, data, inverse)
    }

    fn fft_2d(
        &mut self,
        data: &mut [Complex32],
        width: usize,
        height: usize,
        inverse: bool,
    ) -> CoreResult<()> {
        Self::fft_2d(self, data, width, height, inverse)
    }

    fn convolve_2d_in_place(
        &mut self,
        signal: &mut [Complex32],
        kernel_fft: &[Complex32],
        width: usize,
        height: usize,
    ) -> CoreResult<()> {
        Self::convolve_2d_in_place(self, signal, kernel_fft, width, height)
    }

    fn fft_2d_call_count(&self) -> u64 {
        Self::fft_2d_call_count(self)
    }

    fn reset_fft_2d_call_count(&mut self) {
        Self::reset_fft_2d_call_count(self);
    }
}

impl Fft2dEngine<Complex32> for SmoothFft2dWorkspaceF32 {
    fn fft_1d(&mut self, data: &mut [Complex32], inverse: bool) -> CoreResult<()> {
        Self::fft_1d(self, data, inverse)
    }

    fn fft_2d(
        &mut self,
        data: &mut [Complex32],
        width: usize,
        height: usize,
        inverse: bool,
    ) -> CoreResult<()> {
        Self::fft_2d(self, data, width, height, inverse)
    }

    fn convolve_2d_in_place(
        &mut self,
        signal: &mut [Complex32],
        kernel_fft: &[Complex32],
        width: usize,
        height: usize,
    ) -> CoreResult<()> {
        Self::convolve_2d_in_place(self, signal, kernel_fft, width, height)
    }

    fn fft_2d_call_count(&self) -> u64 {
        Self::fft_2d_call_count(self)
    }

    fn reset_fft_2d_call_count(&mut self) {
        Self::reset_fft_2d_call_count(self);
    }
}

/// Abstract in-place `f32` 2D Real-to-Complex (`R2C`) and Complex-to-Real (`C2R`) FFT workspace.
pub trait R2cFft2dEngine {
    /// Computes an in-place forward 2D `R2C` FFT over packed `buf`.
    fn r2c_2d(&mut self, buf: &mut [Complex32], width: usize, height: usize) -> CoreResult<()>;

    /// Computes an in-place normalized inverse 2D `C2R` FFT over packed `buf`.
    fn c2r_2d(&mut self, buf: &mut [Complex32], width: usize, height: usize) -> CoreResult<()>;

    /// Returns approximate heap bytes retained by cached plans and scratch buffers.
    fn workspace_memory_bytes(&self) -> usize;

    /// Returns the cumulative number of 2D R2C/C2R FFT calls executed since creation or reset.
    fn fft_2d_call_count(&self) -> u64;

    /// Resets the 2D FFT call counter to zero.
    fn reset_fft_2d_call_count(&mut self);
}

impl R2cFft2dEngine for R2cFft2dWorkspaceF32 {
    fn r2c_2d(&mut self, buf: &mut [Complex32], width: usize, height: usize) -> CoreResult<()> {
        Self::r2c_2d(self, buf, width, height)
    }

    fn c2r_2d(&mut self, buf: &mut [Complex32], width: usize, height: usize) -> CoreResult<()> {
        Self::c2r_2d(self, buf, width, height)
    }

    fn workspace_memory_bytes(&self) -> usize {
        Self::workspace_memory_bytes(self)
    }

    fn fft_2d_call_count(&self) -> u64 {
        Self::fft_2d_call_count(self)
    }

    fn reset_fft_2d_call_count(&mut self) {
        Self::reset_fft_2d_call_count(self);
    }
}

impl R2cFft2dEngine for SmoothR2cFft2dWorkspaceF32 {
    fn r2c_2d(&mut self, buf: &mut [Complex32], width: usize, height: usize) -> CoreResult<()> {
        Self::r2c_2d(self, buf, width, height)
    }

    fn c2r_2d(&mut self, buf: &mut [Complex32], width: usize, height: usize) -> CoreResult<()> {
        Self::c2r_2d(self, buf, width, height)
    }

    fn workspace_memory_bytes(&self) -> usize {
        Self::workspace_memory_bytes(self)
    }

    fn fft_2d_call_count(&self) -> u64 {
        Self::fft_2d_call_count(self)
    }

    fn reset_fft_2d_call_count(&mut self) {
        Self::reset_fft_2d_call_count(self);
    }
}

/// Abstract fused C1 (KL) + C2 (entropy) 2D FFT field evaluator.
pub trait FitFieldEvaluator<S: Scalar> {
    /// Returns the active [`FitFieldConfig`].
    fn config(&self) -> &FitFieldConfig;

    /// Validates and replaces the active [`FitFieldConfig`] in place.
    fn set_config(&mut self, config: FitFieldConfig) -> CoreResult<()>;

    /// Updates `epsilon_r` without reallocating workspaces.
    fn set_epsilon_r(&mut self, epsilon_r: f64) -> CoreResult<()>;

    /// Updates the radial KL repulsion kernel without reallocating workspaces.
    fn set_repulsion_kernel(&mut self, kernel: FieldRepulsionKernel) -> CoreResult<()>;

    /// Updates whether C2 entropy repulsion is evaluated.
    fn set_compute_entropy(&mut self, compute_entropy: bool);

    /// Updates the C2 entropy kernel family.
    fn set_entropy_kernel(&mut self, entropy_kernel: EntropyKernel);

    /// Atomically updates per-stage parameters in place while preserving kernel FFT caches.
    fn update_stage_config(
        &mut self,
        epsilon_r: f64,
        compute_entropy: bool,
        entropy_kernel: EntropyKernel,
    ) -> CoreResult<()>;

    /// Evaluates C1 and (when enabled) C2 repulsion on coordinate slices `xs` and `ys`.
    fn evaluate_xy(&mut self, xs: &[S], ys: &[S], out: &mut FitFieldOutput<S>) -> CoreResult<()>;

    /// Evaluates C1 and (when enabled) C2 repulsion on a 2D [`EuclideanLayout`].
    fn evaluate_euclidean<L: EuclideanLayout<Scalar = S> + ?Sized>(
        &mut self,
        layout: &L,
        out: &mut FitFieldOutput<S>,
    ) -> CoreResult<()>;

    /// Returns the adaptive grid geometry from the most recent evaluation.
    fn grid_spec(&self) -> Option<&IbFftGridSpec>;

    /// Returns cumulative 2D FFT calls executed by this evaluator.
    fn fft_2d_call_count(&self) -> u64;
}

impl<S: Scalar> FitFieldEvaluator<S> for FitField2d<S> {
    fn config(&self) -> &FitFieldConfig {
        Self::config(self)
    }

    fn set_config(&mut self, config: FitFieldConfig) -> CoreResult<()> {
        Self::set_config(self, config)
    }

    fn set_epsilon_r(&mut self, epsilon_r: f64) -> CoreResult<()> {
        Self::set_epsilon_r(self, epsilon_r)
    }

    fn set_repulsion_kernel(&mut self, kernel: FieldRepulsionKernel) -> CoreResult<()> {
        Self::set_repulsion_kernel(self, kernel)
    }

    fn set_compute_entropy(&mut self, compute_entropy: bool) {
        Self::set_compute_entropy(self, compute_entropy);
    }

    fn set_entropy_kernel(&mut self, entropy_kernel: EntropyKernel) {
        Self::set_entropy_kernel(self, entropy_kernel);
    }

    fn update_stage_config(
        &mut self,
        epsilon_r: f64,
        compute_entropy: bool,
        entropy_kernel: EntropyKernel,
    ) -> CoreResult<()> {
        Self::update_stage_config(self, epsilon_r, compute_entropy, entropy_kernel)
    }

    fn evaluate_xy(&mut self, xs: &[S], ys: &[S], out: &mut FitFieldOutput<S>) -> CoreResult<()> {
        Self::evaluate_xy(self, xs, ys, out)
    }

    fn evaluate_euclidean<L: EuclideanLayout<Scalar = S> + ?Sized>(
        &mut self,
        layout: &L,
        out: &mut FitFieldOutput<S>,
    ) -> CoreResult<()> {
        Self::evaluate_euclidean(self, layout, out)
    }

    fn grid_spec(&self) -> Option<&IbFftGridSpec> {
        Self::grid_spec(self)
    }

    fn fft_2d_call_count(&self) -> u64 {
        Self::fft_2d_call_count(self)
    }
}

/// Abstract unilateral Screened Poisson 2D density-field evaluator.
pub trait ScreenedPoissonEvaluator<S: Scalar> {
    /// Returns the active [`ScreenedPoissonConfig`].
    fn config(&self) -> &ScreenedPoissonConfig;

    /// Updates the field configuration, resizing internal grids when dimensions change.
    fn set_config(&mut self, config: ScreenedPoissonConfig) -> CoreResult<()>;

    /// Evaluates unilateral Screened Poisson energy and forces on coordinate slices.
    fn evaluate_xy(
        &mut self,
        xs: &[S],
        ys: &[S],
        out: &mut ScreenedPoissonOutput<S>,
    ) -> CoreResult<()>;

    /// Evaluates unilateral Screened Poisson energy and forces on a 2D [`EuclideanLayout`].
    fn evaluate_euclidean<L: EuclideanLayout<Scalar = S> + ?Sized>(
        &mut self,
        layout: &L,
        out: &mut ScreenedPoissonOutput<S>,
    ) -> CoreResult<()>;

    /// Evaluates unilateral Screened Poisson energy and forces inside fixed `bounds = [min_x, min_y, max_x, max_y]`.
    fn evaluate_xy_in_bounds(
        &mut self,
        xs: &[S],
        ys: &[S],
        bounds: [f64; 4],
        out: &mut ScreenedPoissonOutput<S>,
    ) -> CoreResult<()>;

    /// Evaluates unilateral Screened Poisson energy and forces on a 2D [`EuclideanLayout`] inside fixed `bounds`.
    fn evaluate_euclidean_in_bounds<L: EuclideanLayout<Scalar = S> + ?Sized>(
        &mut self,
        layout: &L,
        bounds: [f64; 4],
        out: &mut ScreenedPoissonOutput<S>,
    ) -> CoreResult<()>;

    /// Returns the row-major `G x G` smoothed empirical density from the most recent evaluation.
    fn density_grid(&self) -> Option<&[S]>;

    /// Returns the interior grid dimension `G` of [`Self::density_grid`].
    fn density_grid_dim(&self) -> usize;

    /// Returns total heap bytes retained by internal grids and FFT workspaces.
    fn workspace_memory_bytes(&self) -> usize;
}

impl<S: Scalar> ScreenedPoissonEvaluator<S> for ScreenedPoissonField2d<S> {
    fn config(&self) -> &ScreenedPoissonConfig {
        Self::config(self)
    }

    fn set_config(&mut self, config: ScreenedPoissonConfig) -> CoreResult<()> {
        Self::set_config(self, config)
    }

    fn evaluate_xy(
        &mut self,
        xs: &[S],
        ys: &[S],
        out: &mut ScreenedPoissonOutput<S>,
    ) -> CoreResult<()> {
        Self::evaluate_xy(self, xs, ys, out)
    }

    fn evaluate_euclidean<L: EuclideanLayout<Scalar = S> + ?Sized>(
        &mut self,
        layout: &L,
        out: &mut ScreenedPoissonOutput<S>,
    ) -> CoreResult<()> {
        Self::evaluate_euclidean(self, layout, out)
    }

    fn evaluate_xy_in_bounds(
        &mut self,
        xs: &[S],
        ys: &[S],
        bounds: [f64; 4],
        out: &mut ScreenedPoissonOutput<S>,
    ) -> CoreResult<()> {
        Self::evaluate_xy_in_bounds(self, xs, ys, bounds, out)
    }

    fn evaluate_euclidean_in_bounds<L: EuclideanLayout<Scalar = S> + ?Sized>(
        &mut self,
        layout: &L,
        bounds: [f64; 4],
        out: &mut ScreenedPoissonOutput<S>,
    ) -> CoreResult<()> {
        Self::evaluate_euclidean_in_bounds(self, layout, bounds, out)
    }

    fn density_grid(&self) -> Option<&[S]> {
        Self::density_grid(self)
    }

    fn density_grid_dim(&self) -> usize {
        Self::density_grid_dim(self)
    }

    fn workspace_memory_bytes(&self) -> usize {
        Self::workspace_memory_bytes(self)
    }
}

//! Fused 2D field evaluation for tsNET C1 (Student-$t$ KL repulsion) and C2 (entropy repulsion).
//!
//! By evaluating C1 and C2 on a single shared [`IbFft2d`] particle grid, [`FitField2d`] halves
//! particle-grid forward 2D FFTs from `4` down to `2` and reduces total `fft_2d` calls per
//! iteration from `10` (unfused) to `8` (or `5` when entropy is disabled).

use std::any::TypeId;

use egraph_core::{CoreError, CoreResult, EuclideanLayout, EuclideanStorageRef, Layout2d, Scalar};

use crate::fft::Fft2dWorkspace;
use crate::ibfft::{IbFft2d, IbFftGridSpec};

mod kernels;
mod r2c_f32;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_f32;
mod types;

use r2c_f32::F32FieldState;
pub use types::{FieldRepulsionKernel, FitFieldConfig, FitFieldOutput, FitFieldStats};

/// Fused C1 (Student-$t$ KL) + C2 (entropy) 2D FFT field evaluator.
#[derive(Debug, Clone)]
pub struct FitField2d<S: Scalar = f64> {
    config: FitFieldConfig,
    ws: Fft2dWorkspace,
    f32_state: F32FieldState,
    ibfft: IbFft2d<S>,
    // Per-particle intermediate potentials in `f64`, indexed sequentially by binned position.
    phi_1_k2: Vec<f64>,
    h1: Vec<f64>,
    scratch_x: Vec<S>,
    scratch_y: Vec<S>,
    last_stats: FitFieldStats,
}

impl<S: Scalar> Default for FitField2d<S> {
    fn default() -> Self {
        Self::new(FitFieldConfig::default()).expect("default FitFieldConfig is valid")
    }
}

impl<S: Scalar> FitField2d<S> {
    /// Constructs a new [`FitField2d`] workspace.
    pub fn new(config: FitFieldConfig) -> CoreResult<Self> {
        config.validate()?;
        let ibfft = IbFft2d::new(config.ibfft.clone())?;
        Ok(Self {
            config,
            ws: Fft2dWorkspace::new(),
            f32_state: F32FieldState::default(),
            ibfft,
            phi_1_k2: Vec::new(),
            h1: Vec::new(),
            scratch_x: Vec::new(),
            scratch_y: Vec::new(),
            last_stats: FitFieldStats::default(),
        })
    }

    /// Returns the active [`FitFieldConfig`].
    #[inline]
    pub fn config(&self) -> &FitFieldConfig {
        &self.config
    }

    /// Returns the adaptive FFT grid geometry computed by the most recent evaluation.
    #[inline]
    pub fn grid_spec(&self) -> Option<&IbFftGridSpec> {
        self.ibfft.grid_spec()
    }

    /// Updates `epsilon_r` without reallocating workspaces.
    pub fn set_epsilon_r(&mut self, epsilon_r: f64) -> CoreResult<()> {
        if !epsilon_r.is_finite() || epsilon_r <= 0.0 {
            return Err(CoreError::invalid_input(
                "epsilon_r must be finite and strictly positive",
            ));
        }
        self.config.epsilon_r = epsilon_r;
        Ok(())
    }

    /// Updates the radial KL repulsion kernel without reallocating workspaces.
    pub fn set_repulsion_kernel(&mut self, kernel: FieldRepulsionKernel) -> CoreResult<()> {
        kernel.validate()?;
        self.config.repulsion_kernel = kernel;
        Ok(())
    }

    /// Returns telemetry from the most recent [`FitField2d::evaluate`] call.
    #[inline]
    pub fn last_stats(&self) -> &FitFieldStats {
        &self.last_stats
    }

    /// Returns cumulative 2D FFT calls executed by the owned FFT workspace.
    #[inline]
    pub fn fft_2d_call_count(&self) -> u64 {
        if TypeId::of::<S>() == TypeId::of::<f32>() {
            self.f32_state.ws.fft_2d_call_count()
        } else {
            self.ws.fft_2d_call_count()
        }
    }

    /// Resets the owned FFT workspace call counter.
    #[inline]
    pub fn reset_fft_2d_call_count(&mut self) {
        if TypeId::of::<S>() == TypeId::of::<f32>() {
            self.f32_state.ws.reset_fft_2d_call_count();
        } else {
            self.ws.reset_fft_2d_call_count();
        }
    }

    /// Evaluates fused C1 KL repulsion and (when enabled) C2 entropy repulsion on `layout`.
    pub fn evaluate(
        &mut self,
        layout: &Layout2d<S>,
        out: &mut FitFieldOutput<S>,
    ) -> CoreResult<()> {
        self.evaluate_xy(layout.x(), layout.y(), out)
    }

    /// [`EuclideanLayout`] variant of [`FitField2d::evaluate`].
    ///
    /// Uses zero-copy SoA slices for [`Layout2d`] and accepts 2D `LayoutNd`; fails fast with
    /// [`CoreError::DimensionMismatch`] when `layout.dims() != 2`.
    pub fn evaluate_euclidean<L: EuclideanLayout<Scalar = S> + ?Sized>(
        &mut self,
        layout: &L,
        out: &mut FitFieldOutput<S>,
    ) -> CoreResult<()> {
        match layout.as_euclidean_storage() {
            EuclideanStorageRef::Soa2d { x, y } => self.evaluate_xy(x, y, out),
            EuclideanStorageRef::FlatNd {
                coords,
                num_nodes,
                dims: 2,
            } => {
                let mut sx = std::mem::take(&mut self.scratch_x);
                let mut sy = std::mem::take(&mut self.scratch_y);
                let res = crate::deinterleave_flat_2d(
                    coords,
                    num_nodes,
                    &mut sx,
                    &mut sy,
                    "FitField2d::evaluate_euclidean",
                )
                .and_then(|()| self.evaluate_xy(&sx, &sy, out));
                self.scratch_x = sx;
                self.scratch_y = sy;
                res
            }
            EuclideanStorageRef::Soa3d { .. } => Err(CoreError::dimension_mismatch(
                2,
                3,
                "FitField2d::evaluate_euclidean",
            )),
            EuclideanStorageRef::FlatNd { dims, .. } => Err(CoreError::dimension_mismatch(
                2,
                dims,
                "FitField2d::evaluate_euclidean",
            )),
        }
    }

    /// Slice-based variant of [`FitField2d::evaluate`].
    pub fn evaluate_xy(
        &mut self,
        xs: &[S],
        ys: &[S],
        out: &mut FitFieldOutput<S>,
    ) -> CoreResult<()> {
        if xs.len() != ys.len() {
            return Err(CoreError::dimension_mismatch(
                xs.len(),
                ys.len(),
                "FitField2d::evaluate_xy",
            ));
        }
        let n = xs.len();
        out.resize_and_zero(n, self.config.compute_entropy);
        self.last_stats = FitFieldStats::default();

        if TypeId::of::<S>() == TypeId::of::<f32>() {
            return self.evaluate_xy_f32(xs, ys, out);
        }

        let count_before = self.ws.fft_2d_call_count();
        let particle_fwds = self.ibfft.prepare_xy(&mut self.ws, xs, ys)?;
        if n < 2 {
            // Validate finiteness already occurred in `prepare_xy`.
            return Ok(());
        }

        let spec = self
            .ibfft
            .grid_spec()
            .cloned()
            .expect("spec must exist when n >= 2");
        self.resize_potentials(n);

        // --- C1: Student-t KL repulsion (1 kernel FFT + 2 inverse FFTs) ---
        self.build_kl_kernel_fft(&spec)?;
        let total_z = self.convolve_c1(&spec)?;
        self.gather_and_assemble_kl(n, &spec, total_z, out);

        let mut kernel_fwds = 1u64;
        let mut inv_ffts = 2u64;

        // --- C2: Entropy repulsion reusing the exact same particle forward FFTs ---
        if self.config.compute_entropy {
            self.build_entropy_kernel_fft(&spec)?;
            self.convolve_c2(&spec)?;
            self.gather_and_assemble_entropy(&spec, out);
            kernel_fwds += 1;
            inv_ffts += 2;
        }

        let total_calls = self.ws.fft_2d_call_count() - count_before;
        let stats = FitFieldStats {
            particle_forward_ffts: particle_fwds,
            kernel_forward_ffts: kernel_fwds,
            inverse_ffts: inv_ffts,
            total_fft_2d_calls: total_calls,
        };
        out.stats = stats.clone();
        self.last_stats = stats;
        Ok(())
    }

    fn resize_potentials(&mut self, n: usize) {
        self.phi_1_k2.resize(n, 0.0);
        if self.config.compute_entropy {
            self.h1.resize(n, 0.0);
        }
    }
}

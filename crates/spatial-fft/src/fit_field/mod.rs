//! Fused 2D field evaluation for tsNET C1 (Student-$t$ KL repulsion) and C2 (entropy repulsion).
//!
//! By evaluating C1 and C2 on a single shared [`IbFft2d`] particle grid over `{2, 3, 5}`-smooth
//! padded grids and caching kernel forward FFTs within `kernel_cache_tolerance`, [`FitField2d`]
//! executes at most `8` (or `5` KL-only) `fft_2d` calls uncached and `6` (or `4`) when cached.

use std::any::TypeId;

use egraph_core::{CoreError, CoreResult, EuclideanLayout, EuclideanStorageRef, Layout2d, Scalar};

#[cfg(test)]
use crate::fft::Complex64;
use crate::ibfft::{IbFft2d, IbFftGridSpec};
use crate::smooth_fft::SmoothFft2dWorkspace;

mod compensation;
mod compensation_he;
#[cfg(test)]
mod kernels;
mod r2c_f32;
mod r2c_f32_kernels;
mod r2c_f64;
mod r2c_f64_kernels;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_cache_and_entropy;
#[cfg(test)]
mod tests_compensation;
#[cfg(test)]
mod tests_compensation_he;
#[cfg(test)]
mod tests_f32;
#[cfg(test)]
mod tests_f64_r2c;
#[cfg(test)]
mod tests_grid_and_virial;
mod types;

pub use compensation::{
    KernelCompensationPolicy, min_softening_sq_for_curvature_compensation,
    validate_curvature_compensation_for_virial,
};
use r2c_f32::F32FieldState;
use r2c_f64::F64FieldState;
#[cfg(test)]
use types::{EntropyCacheKey, KlCacheKey};
pub use types::{
    EntropyKernel, FieldRepulsionKernel, FitFieldConfig, FitFieldOutput, FitFieldStats,
};

/// Fused C1 (Student-$t$ KL) + C2 (entropy) 2D FFT field evaluator.
#[derive(Debug, Clone)]
pub struct FitField2d<S: Scalar = f64> {
    config: FitFieldConfig,
    ws: SmoothFft2dWorkspace,
    f32_state: F32FieldState,
    f64_state: F64FieldState,
    ibfft: IbFft2d<S>,
    #[cfg(test)]
    kl_kernel_cache: Vec<Complex64>,
    #[cfg(test)]
    kl_cache_key: Option<KlCacheKey>,
    kl_g1_nonneg: [[f64; 4]; 4],
    kl_g2_nonneg: [[f64; 4]; 4],
    #[cfg(test)]
    entropy_kernel_cache: Vec<Complex64>,
    #[cfg(test)]
    entropy_cache_key: Option<EntropyCacheKey>,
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
            ws: SmoothFft2dWorkspace::new(),
            f32_state: F32FieldState::default(),
            f64_state: F64FieldState::default(),
            ibfft,
            #[cfg(test)]
            kl_kernel_cache: Vec::new(),
            #[cfg(test)]
            kl_cache_key: None,
            kl_g1_nonneg: [[0.0; 4]; 4],
            kl_g2_nonneg: [[0.0; 4]; 4],
            #[cfg(test)]
            entropy_kernel_cache: Vec::new(),
            #[cfg(test)]
            entropy_cache_key: None,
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

    /// Updates `epsilon_r` without reallocating workspaces or invalidating the KL kernel cache.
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
        self.config
            .kernel_compensation
            .validate_compatibility(self.config.ibfft.order, kernel)?;
        if self.config.repulsion_kernel != kernel {
            #[cfg(test)]
            {
                self.kl_cache_key = None;
            }
            self.f64_state.kl_cache_key = None;
            self.f32_state.kl_cache_key = None;
        }
        self.config.repulsion_kernel = kernel;
        Ok(())
    }

    /// Updates the bilinear kernel compensation policy without reallocating workspaces.
    pub fn set_kernel_compensation(&mut self, policy: KernelCompensationPolicy) -> CoreResult<()> {
        policy.validate_compatibility(self.config.ibfft.order, self.config.repulsion_kernel)?;
        if self.config.kernel_compensation != policy {
            #[cfg(test)]
            {
                self.kl_cache_key = None;
            }
            self.f64_state.kl_cache_key = None;
            self.f32_state.kl_cache_key = None;
        }
        self.config.kernel_compensation = policy;
        Ok(())
    }

    /// Updates whether C2 entropy repulsion is evaluated without reallocating workspaces or
    /// invalidating cached kernel FFTs.
    pub fn set_compute_entropy(&mut self, compute_entropy: bool) {
        self.config.compute_entropy = compute_entropy;
    }

    /// Updates the C2 entropy kernel family without reallocating workspaces or invalidating the
    /// KL kernel cache.
    pub fn set_entropy_kernel(&mut self, entropy_kernel: EntropyKernel) {
        self.config.entropy_kernel = entropy_kernel;
    }

    /// Updates `kernel_cache_tolerance` (`0.0` disables kernel FFT caching).
    pub fn set_kernel_cache_tolerance(&mut self, tol: f64) -> CoreResult<()> {
        if !tol.is_finite() || tol < 0.0 {
            return Err(CoreError::invalid_input(
                "kernel_cache_tolerance must be finite and >= 0.0",
            ));
        }
        self.config.kernel_cache_tolerance = tol;
        if tol == 0.0 {
            self.invalidate_kernel_caches();
        }
        Ok(())
    }

    /// Atomically updates per-stage parameters (`epsilon_r`, `compute_entropy`, `entropy_kernel`)
    /// in place while preserving cached kernel FFTs across optimization stage transitions.
    pub fn update_stage_config(
        &mut self,
        epsilon_r: f64,
        compute_entropy: bool,
        entropy_kernel: EntropyKernel,
    ) -> CoreResult<()> {
        if !epsilon_r.is_finite() || epsilon_r <= 0.0 {
            return Err(CoreError::invalid_input(
                "epsilon_r must be finite and strictly positive",
            ));
        }
        self.config.epsilon_r = epsilon_r;
        self.config.compute_entropy = compute_entropy;
        self.config.entropy_kernel = entropy_kernel;
        Ok(())
    }

    /// Atomically validates and replaces the active [`FitFieldConfig`] in place while preserving
    /// cached kernel FFTs whenever `ibfft` geometry config is unchanged and caching remains active.
    pub fn set_config(&mut self, config: FitFieldConfig) -> CoreResult<()> {
        config.validate()?;
        if self.config.ibfft != config.ibfft {
            self.ibfft = IbFft2d::new(config.ibfft.clone())?;
            self.ibfft.reset_phase_step();
            self.invalidate_kernel_caches();
        } else if config.kernel_cache_tolerance == 0.0 {
            self.invalidate_kernel_caches();
        } else if self.config.kernel_compensation != config.kernel_compensation
            || self.config.repulsion_kernel != config.repulsion_kernel
        {
            #[cfg(test)]
            {
                self.kl_cache_key = None;
            }
            self.f64_state.kl_cache_key = None;
            self.f32_state.kl_cache_key = None;
        }
        self.config = config;
        Ok(())
    }

    fn invalidate_kernel_caches(&mut self) {
        #[cfg(test)]
        {
            self.kl_cache_key = None;
            self.entropy_cache_key = None;
        }
        self.f64_state.invalidate_kernel_caches();
        self.f32_state.invalidate_kernel_caches();
    }

    /// Returns telemetry from the most recent [`FitField2d::evaluate`] call.
    #[inline]
    pub fn last_stats(&self) -> &FitFieldStats {
        &self.last_stats
    }

    /// Returns cumulative 2D FFT calls executed by the owned FFT workspace.
    #[inline]
    pub fn fft_2d_call_count(&self) -> u64 {
        self.f32_state.fft_2d_call_count()
            + self.f64_state.r2c_ws.fft_2d_call_count()
            + self.ws.fft_2d_call_count()
    }

    /// Resets the owned FFT workspace call counter.
    #[inline]
    pub fn reset_fft_2d_call_count(&mut self) {
        self.f32_state.reset_fft_2d_call_count();
        self.f64_state.r2c_ws.reset_fft_2d_call_count();
        self.ws.reset_fft_2d_call_count();
    }

    /// Resets the sub-cell grid origin phase counter to `0`.
    #[inline]
    pub fn reset_phase_step(&mut self) {
        self.ibfft.reset_phase_step();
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
        self.config
            .kernel_compensation
            .validate_compatibility(self.config.ibfft.order, self.config.repulsion_kernel)?;
        let n = xs.len();
        out.resize_no_zero(n, self.config.compute_entropy);
        self.last_stats = FitFieldStats::default();

        if TypeId::of::<S>() == TypeId::of::<f32>() {
            return self.evaluate_xy_f32(xs, ys, out);
        }

        self.evaluate_xy_f64(xs, ys, out)
    }

    /// Reference unpruned-R2C `Complex64` C2C evaluation path used to verify R2C + quarter-kernel
    /// parity in unit tests.
    #[cfg(test)]
    pub(super) fn evaluate_xy_c2c_reference(
        &mut self,
        xs: &[S],
        ys: &[S],
        out: &mut FitFieldOutput<S>,
    ) -> CoreResult<()> {
        if xs.len() != ys.len() {
            return Err(CoreError::dimension_mismatch(
                xs.len(),
                ys.len(),
                "FitField2d::evaluate_xy_c2c_reference",
            ));
        }
        self.config
            .kernel_compensation
            .validate_compatibility(self.config.ibfft.order, self.config.repulsion_kernel)?;
        let n = xs.len();
        out.resize_no_zero(n, self.config.compute_entropy);
        self.last_stats = FitFieldStats::default();
        out.zero_outputs(self.config.compute_entropy);

        let count_before = self.ws.fft_2d_call_count();
        let particle_fwds = self.ibfft.prepare_xy_smooth(&mut self.ws, xs, ys)?;
        if n < 2 {
            return Ok(());
        }

        let spec = self
            .ibfft
            .grid_spec()
            .cloned()
            .expect("spec must exist when n >= 2");
        self.resize_potentials(n);

        let kl_hit = self.build_kl_kernel_fft(&spec)?;
        let (total_z, total_z2) = self.convolve_c1(&spec)?;
        self.gather_and_assemble_kl(n, &spec, total_z, total_z2, out);

        let mut kernel_fwds = u64::from(!kl_hit);
        let mut cache_hits = u64::from(kl_hit);
        let mut inv_ffts = 2u64;

        if self.config.compute_entropy {
            let ent_hit = self.build_entropy_kernel_fft(&spec)?;
            self.convolve_c2(&spec)?;
            self.gather_and_assemble_entropy(&spec, out);
            kernel_fwds += u64::from(!ent_hit);
            cache_hits += u64::from(ent_hit);
            inv_ffts += 2;
        }

        let total_calls = self.ws.fft_2d_call_count() - count_before;
        let stats = FitFieldStats {
            particle_forward_ffts: particle_fwds,
            kernel_forward_ffts: kernel_fwds,
            inverse_ffts: inv_ffts,
            total_fft_2d_calls: total_calls,
            kernel_cache_hits: cache_hits,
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

//! Interpolation-Based 2D Fast Fourier Transform (`IbFft2d`) with `G_dual` particle binning.
//!
//! Supports $p=1$ bilinear interpolation (default, free of Runge oscillation) and $p=3$ cubic
//! Catmull-Rom / Lagrange interpolation over a bounded adaptive padded grid for non-circular
//! (open-boundary Toeplitz) 2D convolution on [`Fft2dWorkspace`].

use std::marker::PhantomData;

use egraph_core::{CoreError, CoreResult, EuclideanLayout, EuclideanStorageRef, Layout2d, Scalar};

use crate::fft::{Complex64, Fft2dWorkspace};

mod binning;
mod binning_cubic_f32;
mod binning_cubic_f32_entropy;
mod binning_cubic_f32_gather;
mod binning_cubic_f32_helpers;
mod binning_cubic_f64;
mod binning_gather;
mod binning_gather_f32;
mod binning_gather_f32_batch;
mod binning_gather_f64;
mod config;
mod grid_spec;
mod smooth_ops;
#[cfg(test)]
mod tests;

#[cfg(test)]
pub(crate) use binning_gather::eval_self_z_separable;
pub use config::{
    GridOriginPhasePolicy, IbFftConfig, IbFftGridPolicy, InterpolationOrder, KernelSofteningPolicy,
};
pub use grid_spec::IbFftGridSpec;
pub(crate) use grid_spec::{
    BinnedParticle, CompactBinnedParticleF32, CompactBinnedParticleF64, CompactCubicParticleF32,
    CompactCubicParticleF64, DualCell,
};
#[cfg(test)]
pub(crate) use grid_spec::{cell_grid_indices, stencil_axis};

/// Particle bin precision mode selected by `IbFft2d` prepare paths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BinStorageMode {
    StandardF64,
    CompactAllF64,
    CompactBilinearF32,
    CompactAllF32,
}

/// Reusable `G_dual` particle binner and padded non-circular 2D FFT interpolator.
///
/// Groups particles into dual grid cells (`G_dual`) so S2G anterpolation and G2S interpolation
/// accumulate/read each cell's shared stencil in cache registers with zero per-particle stencil
/// allocations.
#[derive(Debug, Clone)]
pub struct IbFft2d<S: Scalar = f64> {
    config: IbFftConfig,
    spec: Option<IbFftGridSpec>,
    num_points: usize,
    /// Padded forward FFT of scalar charge `1`.
    pub(crate) grid_1_fft: Vec<Complex64>,
    /// Padded forward FFT of packed coordinate charges `qx + i * qy`.
    pub(crate) grid_xy_fft: Vec<Complex64>,
    /// Scratch buffer for kernel setup and frequency-domain products.
    pub(crate) kernel_buf: Vec<Complex64>,
    pub(crate) conv_buf: Vec<Complex64>,
    // G_dual CSR binning workspace (cleared in O(active_bins) per step).
    bin_counts: Vec<u32>,
    bin_dense: Vec<u32>,
    active_bits: Vec<u64>,
    pub(crate) active_cells: Vec<DualCell>,
    pub(crate) binned: Vec<BinnedParticle>,
    pub(crate) binned_bilinear_f64: Vec<CompactBinnedParticleF64>,
    pub(crate) binned_bilinear_f32: Vec<CompactBinnedParticleF32>,
    pub(crate) binned_cubic_f64: Vec<CompactCubicParticleF64>,
    pub(crate) binned_cubic_f32: Vec<CompactCubicParticleF32>,
    pub(crate) scratch_bins: Vec<u32>,
    pub(crate) scratch_bilinear_f64: Vec<CompactBinnedParticleF64>,
    pub(crate) scratch_bilinear_f32: Vec<CompactBinnedParticleF32>,
    pub(crate) scratch_cubic_f64: Vec<CompactCubicParticleF64>,
    pub(crate) scratch_cubic_f32: Vec<CompactCubicParticleF32>,
    pub(crate) tile_counts: Vec<u32>,
    pub(crate) tile_offsets: Vec<u32>,
    pub(crate) scratch_cells: Vec<DualCell>,
    scratch_x: Vec<S>,
    scratch_y: Vec<S>,
    phase_step: u64,
    _marker: PhantomData<S>,
}

impl<S: Scalar> Default for IbFft2d<S> {
    fn default() -> Self {
        Self::new(IbFftConfig::default()).expect("default IbFftConfig is valid")
    }
}

impl<S: Scalar> IbFft2d<S> {
    /// Creates a new [`IbFft2d`] workspace with validated configuration.
    pub fn new(config: IbFftConfig) -> CoreResult<Self> {
        config.validate()?;
        Ok(Self {
            config,
            spec: None,
            num_points: 0,
            grid_1_fft: Vec::new(),
            grid_xy_fft: Vec::new(),
            kernel_buf: Vec::new(),
            conv_buf: Vec::new(),
            bin_counts: Vec::new(),
            bin_dense: Vec::new(),
            active_bits: Vec::new(),
            active_cells: Vec::new(),
            binned: Vec::new(),
            binned_bilinear_f64: Vec::new(),
            binned_bilinear_f32: Vec::new(),
            binned_cubic_f64: Vec::new(),
            binned_cubic_f32: Vec::new(),
            scratch_bins: Vec::new(),
            scratch_bilinear_f64: Vec::new(),
            scratch_bilinear_f32: Vec::new(),
            scratch_cubic_f64: Vec::new(),
            scratch_cubic_f32: Vec::new(),
            tile_counts: Vec::new(),
            tile_offsets: Vec::new(),
            scratch_cells: Vec::new(),
            scratch_x: Vec::new(),
            scratch_y: Vec::new(),
            phase_step: 0,
            _marker: PhantomData,
        })
    }

    /// Resets the deterministic sub-cell grid origin phase counter to `0`.
    #[inline]
    pub fn reset_phase_step(&mut self) {
        self.phase_step = 0;
    }

    /// Creates an [`IbFft2d`] workspace with default grid sizing and explicit [`InterpolationOrder`].
    pub fn with_order(order: InterpolationOrder) -> Self {
        Self::new(IbFftConfig::default().with_order(order))
            .expect("default IbFftConfig with valid order is valid")
    }

    /// Returns the configuration of this interpolator.
    #[inline]
    pub fn config(&self) -> &IbFftConfig {
        &self.config
    }

    /// Returns the adaptive grid geometry computed by the most recent [`IbFft2d::prepare`].
    #[inline]
    pub fn grid_spec(&self) -> Option<&IbFftGridSpec> {
        self.spec.as_ref()
    }

    /// Bins particles into `G_dual`, scatters `(1, qx, qy)` onto the zero-padded grid, and
    /// executes the two shared particle forward 2D FFTs (`grid_1_fft` and `grid_xy_fft`).
    ///
    /// Returns the number of forward 2D FFTs executed (`0` when `layout.len() < 2`, `2` otherwise).
    pub fn prepare(&mut self, ws: &mut Fft2dWorkspace, layout: &Layout2d<S>) -> CoreResult<u64> {
        self.prepare_xy(ws, layout.x(), layout.y())
    }

    /// [`EuclideanLayout`] variant of [`IbFft2d::prepare`].
    ///
    /// Uses zero-copy SoA slices for [`Layout2d`] and accepts 2D `LayoutNd`; fails fast with
    /// [`CoreError::DimensionMismatch`] when `layout.dims() != 2`.
    pub fn prepare_euclidean<L: EuclideanLayout<Scalar = S> + ?Sized>(
        &mut self,
        ws: &mut Fft2dWorkspace,
        layout: &L,
    ) -> CoreResult<u64> {
        match layout.as_euclidean_storage() {
            EuclideanStorageRef::Soa2d { x, y } => self.prepare_xy(ws, x, y),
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
                    "IbFft2d::prepare_euclidean",
                )
                .and_then(|()| self.prepare_xy(ws, &sx, &sy));
                self.scratch_x = sx;
                self.scratch_y = sy;
                res
            }
            EuclideanStorageRef::Soa3d { .. } => Err(CoreError::dimension_mismatch(
                2,
                3,
                "IbFft2d::prepare_euclidean",
            )),
            EuclideanStorageRef::FlatNd { dims, .. } => Err(CoreError::dimension_mismatch(
                2,
                dims,
                "IbFft2d::prepare_euclidean",
            )),
        }
    }

    /// Validates coordinates, computes the adaptive [`IbFftGridSpec`], and bins particles into
    /// `G_dual` without allocating `Complex64` FFT grids.
    pub(crate) fn prepare_g_dual_spec_mode(
        &mut self,
        xs: &[S],
        ys: &[S],
        context: &'static str,
        smooth: bool,
    ) -> CoreResult<Option<IbFftGridSpec>> {
        let mode = if std::any::TypeId::of::<S>() == std::any::TypeId::of::<f32>() {
            BinStorageMode::CompactBilinearF32
        } else {
            BinStorageMode::StandardF64
        };
        self.prepare_g_dual_spec_mode_with_mode(xs, ys, context, smooth, mode)
    }

    /// Variant of [`Self::prepare_g_dual_spec_mode`] with an explicit [`BinStorageMode`]
    /// selecting standard `f64` bins or compact `f32` bilinear/cubic bins.
    pub(crate) fn prepare_g_dual_spec_mode_with_mode(
        &mut self,
        xs: &[S],
        ys: &[S],
        context: &'static str,
        smooth: bool,
        mode: BinStorageMode,
    ) -> CoreResult<Option<IbFftGridSpec>> {
        if xs.len() != ys.len() {
            return Err(CoreError::dimension_mismatch(xs.len(), ys.len(), context));
        }
        let n = xs.len();
        if n == 0 {
            self.num_points = 0;
            self.spec = None;
            self.active_cells.clear();
            return Ok(None);
        }

        let (mut min_x, mut max_x, mut min_y, mut max_y) = {
            let x0 = xs[0].to_f64();
            let y0 = ys[0].to_f64();
            if !x0.is_finite() || !y0.is_finite() {
                return Err(CoreError::non_finite(context));
            }
            if n < 2 {
                self.num_points = n;
                self.spec = None;
                self.active_cells.clear();
                return Ok(None);
            }
            match binning_gather::bounds_scalar(&xs[1..n], &ys[1..n], x0, y0) {
                Some(bounds) => bounds,
                None => return Err(CoreError::non_finite(context)),
            }
        };
        let _ = (&mut min_x, &mut max_x, &mut min_y, &mut max_y);
        self.num_points = n;

        let (phase_x, phase_y) = self
            .config
            .grid_origin_phase_policy
            .phase_offset(self.phase_step);
        self.phase_step = self.phase_step.wrapping_add(1);
        let spec = IbFftGridSpec::from_bounds_with_phase(
            min_x,
            max_x,
            min_y,
            max_y,
            &self.config,
            smooth,
            phase_x,
            phase_y,
        )?;
        self.bin_particles_g_dual_with_mode(xs, ys, &spec, mode);
        self.spec = Some(spec.clone());
        Ok(Some(spec))
    }

    /// Slice-based variant of [`IbFft2d::prepare`].
    pub fn prepare_xy(&mut self, ws: &mut Fft2dWorkspace, xs: &[S], ys: &[S]) -> CoreResult<u64> {
        let Some(spec) = self.prepare_g_dual_spec_mode(xs, ys, "IbFft2d::prepare_xy", false)?
        else {
            return Ok(0);
        };

        let pad_len = spec.pad_nx * spec.pad_ny;
        self.grid_1_fft.resize(pad_len, Complex64::ZERO);
        self.grid_1_fft.fill(Complex64::ZERO);
        self.grid_xy_fft.resize(pad_len, Complex64::ZERO);
        self.grid_xy_fft.fill(Complex64::ZERO);
        self.kernel_buf.resize(pad_len, Complex64::ZERO);
        self.conv_buf.resize(pad_len, Complex64::ZERO);

        self.scatter_g_dual(&spec);

        ws.fft_2d_pruned_forward(&mut self.grid_1_fft, spec.pad_nx, spec.pad_ny, spec.ny)?;
        ws.fft_2d_pruned_forward(&mut self.grid_xy_fft, spec.pad_nx, spec.pad_ny, spec.ny)?;
        Ok(2)
    }

    /// Evaluates a single isotropic translation-invariant kernel `K(dist_sq)` over the most
    /// recently prepared particle grid using non-circular padded 2D FFT convolution.
    ///
    /// Computes for each particle `i`:
    /// - `phi_1[i] = sum_j K(||y_i - y_j||^2)` (including self-term at `j == i`; callers can
    ///   subtract `K(0)` if excluding self)
    /// - `force_x[i] = sum_j (y_{i,x} - y_{j,x}) * K(||y_i - y_j||^2)`
    /// - `force_y[i] = sum_j (y_{i,y} - y_{j,y}) * K(||y_i - y_j||^2)`
    pub fn evaluate_isotropic_kernel<F>(
        &mut self,
        ws: &mut Fft2dWorkspace,
        kernel_fn: F,
        out_phi_1: &mut [S],
        out_force_x: &mut [S],
        out_force_y: &mut [S],
    ) -> CoreResult<()>
    where
        F: Fn(f64) -> f64,
    {
        let n = self.num_points;
        if out_phi_1.len() != n {
            return Err(CoreError::dimension_mismatch(
                n,
                out_phi_1.len(),
                "IbFft2d::evaluate_isotropic_kernel::out_phi_1",
            ));
        }
        if out_force_x.len() != n {
            return Err(CoreError::dimension_mismatch(
                n,
                out_force_x.len(),
                "IbFft2d::evaluate_isotropic_kernel::out_force_x",
            ));
        }
        if out_force_y.len() != n {
            return Err(CoreError::dimension_mismatch(
                n,
                out_force_y.len(),
                "IbFft2d::evaluate_isotropic_kernel::out_force_y",
            ));
        }
        if n < 2 {
            out_phi_1.fill(S::ZERO);
            out_force_x.fill(S::ZERO);
            out_force_y.fill(S::ZERO);
            return Ok(());
        }

        let spec = self
            .spec
            .as_ref()
            .expect("spec must exist when num_points >= 2")
            .clone();
        let pad_nx = spec.pad_nx;
        let pad_ny = spec.pad_ny;

        // Build wrap-around symmetric real kernel on padded grid so circular FFT yields linear
        // (non-circular) convolution on the interior [0..nx) x [0..ny) domain.
        for v in 0..pad_ny {
            let dy = if v < spec.ny {
                v as f64 * spec.hy
            } else {
                (v as f64 - pad_ny as f64) * spec.hy
            };
            let dy_sq = dy * dy;
            let row = v * pad_nx;
            for u in 0..pad_nx {
                let dx = if u < spec.nx {
                    u as f64 * spec.hx
                } else {
                    (u as f64 - pad_nx as f64) * spec.hx
                };
                self.kernel_buf[row + u] = Complex64::new(kernel_fn(dx * dx + dy_sq), 0.0);
            }
        }
        ws.fft_2d(&mut self.kernel_buf, pad_nx, pad_ny, false)?;

        // Inverse FFT for scalar charge convolution -> phi_1.
        for (dst, (&g1, &kf)) in self
            .conv_buf
            .iter_mut()
            .zip(self.grid_1_fft.iter().zip(self.kernel_buf.iter()))
        {
            *dst = g1.scale(kf.re);
        }
        let nx = spec.nx;
        let ny = spec.ny;
        ws.fft_2d_pruned_inverse(&mut self.conv_buf, pad_nx, pad_ny, nx, ny)?;
        self.gather_g_dual_re_f64(&spec, &self.conv_buf, |_pos, orig_idx, _qx, _qy, phi| {
            out_phi_1[orig_idx as usize] = S::from_f64(phi);
        });

        // Inverse FFT for packed coordinate convolution -> phi_x + i * phi_y.
        for (dst, (&gxy, &kf)) in self
            .conv_buf
            .iter_mut()
            .zip(self.grid_xy_fft.iter().zip(self.kernel_buf.iter()))
        {
            *dst = gxy.scale(kf.re);
        }
        ws.fft_2d_pruned_inverse(&mut self.conv_buf, pad_nx, pad_ny, nx, ny)?;
        self.gather_g_dual_re_im_f64(
            &spec,
            &self.conv_buf,
            |_pos, orig_idx, qx, qy, phi_x, phi_y| {
                let idx = orig_idx as usize;
                let phi_1 = out_phi_1[idx].to_f64();
                out_force_x[idx] = S::from_f64(qx * phi_1 - phi_x);
                out_force_y[idx] = S::from_f64(qy * phi_1 - phi_y);
            },
        );

        Ok(())
    }
}

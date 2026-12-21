//! Smooth `{2, 3, 5}` `f64` `R2C` + paired-real `Complex64` 2D FFT field evaluation path for
//! `FitField2d<f64>` using `D2`-even quarter-kernel spectra and cache-blocked `G_dual` scatter/gather.

use egraph_core::{CoreResult, Scalar};

use crate::Complex64;
use crate::ibfft::{BinStorageMode, IbFftGridSpec, InterpolationOrder};
use crate::smooth_fft::SmoothR2cFft2dWorkspace;

use super::FitField2d;
use super::r2c_f64_kernels::{
    convolve_c1_conj_quarter_f64, mul_complex_slice_f64, scale_im_quarter_row_f64,
    scale_real_quarter_row_f64, scale_real_slice_f64,
};
use super::types::{EntropyCacheKey, FitFieldOutput, FitFieldStats, KlCacheKey};

/// Lazy `f64` R2C + quarter-kernel cache state used when `FitField2d<S>` is instantiated with
/// `S = f64`.
#[derive(Debug, Clone, Default)]
pub(super) struct F64FieldState {
    pub(super) r2c_ws: SmoothR2cFft2dWorkspace,
    grid_1_r2c: Vec<Complex64>,
    grid_xy_fft: Vec<Complex64>,
    pub(super) kl_quarter_buf: Vec<Complex64>,
    pub(super) entropy_quarter_buf: Vec<f64>,
    conv_buf: Vec<Complex64>,
    pub(super) kl_quarter_cache: Vec<Complex64>,
    pub(super) kl_cache_key: Option<KlCacheKey>,
    pub(super) entropy_quarter_cache: Vec<f64>,
    pub(super) entropy_cache_key: Option<EntropyCacheKey>,
}

impl F64FieldState {
    #[inline]
    pub(super) fn invalidate_kernel_caches(&mut self) {
        self.kl_cache_key = None;
        self.entropy_cache_key = None;
    }
}

impl<S: Scalar> FitField2d<S> {
    pub(super) fn evaluate_xy_f64(
        &mut self,
        xs: &[S],
        ys: &[S],
        out: &mut FitFieldOutput<S>,
    ) -> CoreResult<()> {
        let n = xs.len();
        let count_before = self.ws.fft_2d_call_count() + self.f64_state.r2c_ws.fft_2d_call_count();
        let Some(spec) = self.ibfft.prepare_g_dual_spec_mode_with_mode(
            xs,
            ys,
            "FitField2d::evaluate_xy",
            true,
            BinStorageMode::CompactAllF64,
        )?
        else {
            out.zero_outputs(self.config.compute_entropy);
            return Ok(());
        };

        let pad_len = spec.pad_nx * spec.pad_ny;
        let r2c_stride = spec.pad_nx / 2 + 1;
        let r2c_len = spec.pad_ny * r2c_stride;

        self.f64_state.grid_1_r2c.resize(r2c_len, Complex64::ZERO);
        self.f64_state.grid_1_r2c[..spec.ny * r2c_stride].fill(Complex64::ZERO);
        self.f64_state.grid_xy_fft.resize(pad_len, Complex64::ZERO);
        self.f64_state.grid_xy_fft[..spec.ny * spec.pad_nx].fill(Complex64::ZERO);
        self.f64_state.conv_buf.resize(pad_len, Complex64::ZERO);

        self.ibfft.scatter_g_dual_r2c_f64(
            &spec,
            &mut self.f64_state.grid_1_r2c,
            &mut self.f64_state.grid_xy_fft,
        );

        self.f64_state.r2c_ws.r2c_2d_pruned_forward(
            &mut self.f64_state.grid_1_r2c,
            spec.pad_nx,
            spec.pad_ny,
            spec.ny,
        )?;
        self.ws.fft_2d_pruned_forward(
            &mut self.f64_state.grid_xy_fft,
            spec.pad_nx,
            spec.pad_ny,
            spec.ny,
        )?;

        let particle_fwds = 2u64;
        self.resize_potentials(n);

        // --- C1: Student-t KL repulsion (0 or 1 quarter-kernel FFT + 2 inverse FFTs) ---
        let kl_hit = self.build_kl_kernel_fft_f64(&spec)?;
        let (total_z, total_z2) = self.convolve_c1_f64(&spec)?;
        self.gather_and_assemble_kl_f64(&spec, total_z, total_z2, out);

        let mut kernel_fwds = u64::from(!kl_hit);
        let mut cache_hits = u64::from(kl_hit);
        let mut inv_ffts = 2u64;

        // --- C2: Entropy repulsion reusing the exact same particle forward FFTs ---
        if self.config.compute_entropy {
            let ent_hit = self.build_entropy_kernel_fft_f64(&spec)?;
            self.convolve_c2_f64(&spec)?;
            self.gather_and_assemble_entropy_f64(&spec, out);
            kernel_fwds += u64::from(!ent_hit);
            cache_hits += u64::from(ent_hit);
            inv_ffts += 2;
        }

        let total_calls = (self.ws.fft_2d_call_count() + self.f64_state.r2c_ws.fft_2d_call_count())
            - count_before;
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

    fn convolve_c1_f64(&mut self, spec: &IbFftGridSpec) -> CoreResult<(f64, f64)> {
        let pad_nx = spec.pad_nx;
        let pad_ny = spec.pad_ny;
        let nx = spec.nx;
        let ny = spec.ny;
        let half_nx = pad_nx / 2;
        let half_ny = pad_ny / 2;
        let q_stride = half_nx + 1;
        let r2c_stride = half_nx + 1;

        let kf_quarter = if self.f64_state.kl_cache_key.is_some() {
            &self.f64_state.kl_quarter_cache
        } else {
            &self.f64_state.kl_quarter_buf
        };

        // 1) grid_1 (expanded via Hermitian symmetry) * D2-even quarter kernel -> IFFT yields phi_1_z + i * phi_1_k2.
        let g1_r2c = &self.f64_state.grid_1_r2c;
        for ky in 0..pad_ny {
            let ky_conj = if ky == 0 { 0 } else { pad_ny - ky };
            let qy = if ky <= half_ny { ky } else { pad_ny - ky };
            let kf_q = &kf_quarter[qy * q_stride..(qy + 1) * q_stride];
            let r2c_row = &g1_r2c[ky * r2c_stride..(ky + 1) * r2c_stride];
            let r2c_conj = &g1_r2c[ky_conj * r2c_stride..(ky_conj + 1) * r2c_stride];
            let row_off = ky * pad_nx;
            let dst_row = &mut self.f64_state.conv_buf[row_off..row_off + pad_nx];
            mul_complex_slice_f64(&mut dst_row[..=half_nx], &r2c_row[..=half_nx], kf_q);
            convolve_c1_conj_quarter_f64(
                &mut dst_row[half_nx + 1..],
                r2c_conj,
                kf_q,
                pad_nx,
                half_nx + 1,
            );
        }
        self.ws
            .fft_2d_pruned_inverse(&mut self.f64_state.conv_buf, pad_nx, pad_ny, nx, ny)?;

        let (total_z, total_z2) = if matches!(spec.order, InterpolationOrder::Bilinear) {
            self.ibfft.gather_c1_bilinear_f64(
                spec,
                &self.f64_state.conv_buf,
                &self.kl_g1_nonneg,
                &self.kl_g2_nonneg,
                &mut self.phi_1_k2,
            )
        } else {
            self.ibfft.gather_c1_cubic_f64(
                spec,
                &self.f64_state.conv_buf,
                &self.kl_g1_nonneg,
                &self.kl_g2_nonneg,
                &mut self.phi_1_k2,
            )
        };

        // 2) (grid_x + i grid_y) * FFT(K_2) -> IFFT yields phi_x_k2 + i * phi_y_k2.
        for ky in 0..pad_ny {
            let qy = if ky <= half_ny { ky } else { pad_ny - ky };
            let kf_q = &kf_quarter[qy * q_stride..(qy + 1) * q_stride];
            let row_off = ky * pad_nx;
            scale_im_quarter_row_f64(
                &mut self.f64_state.conv_buf[row_off..row_off + pad_nx],
                &self.f64_state.grid_xy_fft[row_off..row_off + pad_nx],
                kf_q,
                pad_nx,
                half_nx,
            );
        }
        self.ws
            .fft_2d_pruned_inverse(&mut self.f64_state.conv_buf, pad_nx, pad_ny, nx, ny)?;

        Ok((total_z, total_z2))
    }

    fn gather_and_assemble_kl_f64(
        &self,
        spec: &IbFftGridSpec,
        total_z: f64,
        total_z2: f64,
        out: &mut FitFieldOutput<S>,
    ) {
        let denom = total_z.max(1e-12);
        out.total_z = S::from_f64(denom);
        out.total_z2 = S::from_f64(total_z2.max(0.0));

        let kernel = self.config.repulsion_kernel;
        let screen_inv_sq = kernel.screen_inv_sq(spec);
        let max_norm = kernel.max_normalized_repulsion_norm(screen_inv_sq);
        let inv_denom = 1.0 / denom;
        if matches!(spec.order, InterpolationOrder::Bilinear) {
            self.ibfft.assemble_kl_bilinear_f64(
                spec,
                &self.f64_state.conv_buf,
                &self.phi_1_k2,
                inv_denom,
                max_norm,
                &mut out.kl_repulsion_x,
                &mut out.kl_repulsion_y,
            );
        } else {
            self.ibfft.assemble_kl_cubic_f64(
                spec,
                &self.f64_state.conv_buf,
                &self.phi_1_k2,
                inv_denom,
                max_norm,
                &mut out.kl_repulsion_x,
                &mut out.kl_repulsion_y,
            );
        }
    }

    fn convolve_c2_f64(&mut self, spec: &IbFftGridSpec) -> CoreResult<()> {
        let pad_nx = spec.pad_nx;
        let pad_ny = spec.pad_ny;
        let nx = spec.nx;
        let ny = spec.ny;
        let half_nx = pad_nx / 2;
        let half_ny = pad_ny / 2;
        let q_stride = half_nx + 1;
        let r2c_stride = half_nx + 1;
        let r2c_len = pad_ny * r2c_stride;

        let ke_quarter = if self.f64_state.entropy_cache_key.is_some() {
            &self.f64_state.entropy_quarter_cache
        } else {
            &self.f64_state.entropy_quarter_buf
        };

        // 1) grid_1_r2c * R2C(K_e) -> C2R yields h_1 in packed spatial layout.
        for ky in 0..pad_ny {
            let qy = if ky <= half_ny { ky } else { pad_ny - ky };
            let ke_q = &ke_quarter[qy * q_stride..(qy + 1) * q_stride];
            let r_off = ky * r2c_stride;
            scale_real_slice_f64(
                &mut self.f64_state.conv_buf[r_off..r_off + r2c_stride],
                &self.f64_state.grid_1_r2c[r_off..r_off + r2c_stride],
                ke_q,
            );
        }
        self.f64_state.r2c_ws.c2r_2d_pruned_inverse(
            &mut self.f64_state.conv_buf[..r2c_len],
            pad_nx,
            pad_ny,
            ny,
        )?;

        if matches!(spec.order, InterpolationOrder::Bilinear) {
            self.ibfft.gather_r2c_real_bilinear_f64(
                spec,
                &self.f64_state.conv_buf[..r2c_len],
                &mut self.h1,
            );
        } else {
            self.ibfft.gather_r2c_real_cubic_f64(
                spec,
                &self.f64_state.conv_buf[..r2c_len],
                &mut self.h1,
            );
        }

        // 2) (grid_x + i grid_y) * FFT(K_e) -> IFFT yields h_2 + i * h_3.
        for ky in 0..pad_ny {
            let qy = if ky <= half_ny { ky } else { pad_ny - ky };
            let ke_q = &ke_quarter[qy * q_stride..(qy + 1) * q_stride];
            let row_off = ky * pad_nx;
            scale_real_quarter_row_f64(
                &mut self.f64_state.conv_buf[row_off..row_off + pad_nx],
                &self.f64_state.grid_xy_fft[row_off..row_off + pad_nx],
                ke_q,
                pad_nx,
                half_nx,
            );
        }
        self.ws
            .fft_2d_pruned_inverse(&mut self.f64_state.conv_buf, pad_nx, pad_ny, nx, ny)
    }

    fn gather_and_assemble_entropy_f64(&self, spec: &IbFftGridSpec, out: &mut FitFieldOutput<S>) {
        if matches!(spec.order, InterpolationOrder::Bilinear) {
            self.ibfft.assemble_entropy_bilinear_f64(
                spec,
                &self.f64_state.conv_buf,
                &self.h1,
                &mut out.entropy_repulsion_x,
                &mut out.entropy_repulsion_y,
            );
        } else {
            self.ibfft.assemble_entropy_cubic_f64(
                spec,
                &self.f64_state.conv_buf,
                &self.h1,
                &mut out.entropy_repulsion_x,
                &mut out.entropy_repulsion_y,
            );
        }
    }
}

//! Smooth `{2, 3, 5}` `f32` `R2C` + paired-real `Complex32` 2D FFT field evaluation path for
//! `FitField2d<f32>`.
//!
//! Evaluates real scalar charge `1`, entropy kernel `K_e`, and scalar potential `h_1` using
//! [`SmoothR2cFft2dWorkspaceF32`] (halving buffer length to `pad_ny * (pad_nx / 2 + 1)`) and
//! paired-real complex fields `(qx + i*qy, K_1 + i*K_2, h_2 + i*h_3)` using
//! [`SmoothFft2dWorkspaceF32`], preserving exact `FitFieldStats` call counts (`8` fused / `5`
//! KL-only uncached, `6` / `4` when kernel FFTs hit cache).

use egraph_core::{CoreResult, Scalar};

use crate::Complex32;
use crate::ibfft::{BinStorageMode, IbFftGridSpec, InterpolationOrder};
use crate::smooth_fft::{SmoothFft2dWorkspaceF32, SmoothR2cFft2dWorkspaceF32};

use super::FitField2d;
use super::r2c_f32_kernels::{
    convolve_c1_conj_quarter_f32, mul_complex_slice_f32, scale_im_quarter_row_f32,
    scale_real_quarter_row_f32, scale_real_slice_f32,
};
use super::types::{EntropyCacheKey, FitFieldOutput, FitFieldStats, KlCacheKey};

/// Lazy `f32` FFT + kernel-cache state used exclusively when `FitField2d<S>` is instantiated with
/// `S = f32`.
#[derive(Debug, Clone, Default)]
pub(super) struct F32FieldState {
    pub(super) ws: SmoothFft2dWorkspaceF32,
    pub(super) r2c_ws: SmoothR2cFft2dWorkspaceF32,
    grid_1_r2c: Vec<Complex32>,
    grid_xy_fft: Vec<Complex32>,
    pub(super) kernel_buf: Vec<Complex32>,
    pub(super) entropy_buf_quarter: Vec<f32>,
    conv_buf: Vec<Complex32>,
    phi_1_k2_f32: Vec<f32>,
    h1_f32: Vec<f32>,
    pub(super) kl_kernel_cache: Vec<Complex32>,
    pub(super) kl_cache_key: Option<KlCacheKey>,
    pub(super) entropy_kernel_cache_quarter: Vec<f32>,
    pub(super) entropy_cache_key: Option<EntropyCacheKey>,
}

impl F32FieldState {
    #[inline]
    pub(super) fn fft_2d_call_count(&self) -> u64 {
        self.ws.fft_2d_call_count() + self.r2c_ws.fft_2d_call_count()
    }

    #[inline]
    pub(super) fn reset_fft_2d_call_count(&mut self) {
        self.ws.reset_fft_2d_call_count();
        self.r2c_ws.reset_fft_2d_call_count();
    }

    #[inline]
    pub(super) fn invalidate_kernel_caches(&mut self) {
        self.kl_cache_key = None;
        self.entropy_cache_key = None;
    }
}

impl<S: Scalar> FitField2d<S> {
    pub(super) fn evaluate_xy_f32(
        &mut self,
        xs: &[S],
        ys: &[S],
        out: &mut FitFieldOutput<S>,
    ) -> CoreResult<()> {
        let n = xs.len();
        let count_before = self.f32_state.fft_2d_call_count();
        let Some(spec) = self.ibfft.prepare_g_dual_spec_mode_with_mode(
            xs,
            ys,
            "FitField2d::evaluate_xy",
            true,
            BinStorageMode::CompactAllF32,
        )?
        else {
            out.zero_outputs(self.config.compute_entropy);
            return Ok(());
        };

        let pad_len = spec.pad_nx * spec.pad_ny;
        let r2c_stride = spec.pad_nx / 2 + 1;
        let r2c_len = spec.pad_ny * r2c_stride;

        self.f32_state.grid_1_r2c.resize(r2c_len, Complex32::ZERO);
        self.f32_state.grid_1_r2c[..spec.ny * r2c_stride].fill(Complex32::ZERO);
        self.f32_state.grid_xy_fft.resize(pad_len, Complex32::ZERO);
        self.f32_state.grid_xy_fft[..spec.ny * spec.pad_nx].fill(Complex32::ZERO);
        self.f32_state.conv_buf.resize(pad_len, Complex32::ZERO);

        self.ibfft.scatter_g_dual_r2c_f32(
            &spec,
            &mut self.f32_state.grid_1_r2c,
            &mut self.f32_state.grid_xy_fft,
        );

        self.f32_state.r2c_ws.r2c_2d_pruned_forward(
            &mut self.f32_state.grid_1_r2c,
            spec.pad_nx,
            spec.pad_ny,
            spec.ny,
        )?;
        self.f32_state.ws.fft_2d_pruned_forward(
            &mut self.f32_state.grid_xy_fft,
            spec.pad_nx,
            spec.pad_ny,
            spec.ny,
        )?;

        let particle_fwds = 2u64;
        if matches!(
            spec.order,
            InterpolationOrder::Bilinear | InterpolationOrder::Cubic
        ) {
            self.f32_state.phi_1_k2_f32.resize(n, 0.0);
            if self.config.compute_entropy {
                self.f32_state.h1_f32.resize(n, 0.0);
            }
        } else {
            self.resize_potentials(n);
        }

        // --- C1: Student-t KL repulsion (0 or 1 kernel FFT + 2 inverse FFTs) ---
        let kl_hit = self.build_kl_kernel_fft_f32(&spec)?;
        let (total_z, total_z2) = self.convolve_c1_f32(&spec)?;
        self.gather_and_assemble_kl_f32(&spec, total_z, total_z2, out);

        let mut kernel_fwds = u64::from(!kl_hit);
        let mut cache_hits = u64::from(kl_hit);
        let mut inv_ffts = 2u64;

        // --- C2: Entropy repulsion reusing the exact same particle forward FFTs ---
        if self.config.compute_entropy {
            let ent_hit = self.build_entropy_kernel_fft_f32(&spec)?;
            self.convolve_c2_f32(&spec)?;
            self.gather_and_assemble_entropy_f32(&spec, out);
            kernel_fwds += u64::from(!ent_hit);
            cache_hits += u64::from(ent_hit);
            inv_ffts += 2;
        }

        let total_calls = self.f32_state.fft_2d_call_count() - count_before;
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

    fn convolve_c1_f32(&mut self, spec: &IbFftGridSpec) -> CoreResult<(f64, f64)> {
        let pad_nx = spec.pad_nx;
        let pad_ny = spec.pad_ny;
        let nx = spec.nx;
        let ny = spec.ny;
        let half_nx = pad_nx / 2;
        let half_ny = pad_ny / 2;
        let q_stride = half_nx + 1;
        let r2c_stride = half_nx + 1;

        let kf_quarter = if self.f32_state.kl_cache_key.is_some() {
            &self.f32_state.kl_kernel_cache
        } else {
            &self.f32_state.kernel_buf
        };

        // 1) grid_1 (expanded via Hermitian symmetry) * D2-even quarter kernel -> IFFT yields phi_1_z + i * phi_1_k2.
        let g1_r2c = &self.f32_state.grid_1_r2c;
        for ky in 0..pad_ny {
            let ky_conj = if ky == 0 { 0 } else { pad_ny - ky };
            let qy = if ky <= half_ny { ky } else { pad_ny - ky };
            let kf_q = &kf_quarter[qy * q_stride..(qy + 1) * q_stride];
            let r2c_row = &g1_r2c[ky * r2c_stride..(ky + 1) * r2c_stride];
            let r2c_conj = &g1_r2c[ky_conj * r2c_stride..(ky_conj + 1) * r2c_stride];
            let row_off = ky * pad_nx;
            let dst_row = &mut self.f32_state.conv_buf[row_off..row_off + pad_nx];
            mul_complex_slice_f32(&mut dst_row[..=half_nx], &r2c_row[..=half_nx], kf_q);
            convolve_c1_conj_quarter_f32(
                &mut dst_row[half_nx + 1..],
                r2c_conj,
                kf_q,
                pad_nx,
                half_nx + 1,
            );
        }
        self.f32_state.ws.fft_2d_pruned_inverse(
            &mut self.f32_state.conv_buf,
            pad_nx,
            pad_ny,
            nx,
            ny,
        )?;

        let (total_z, total_z2) = if matches!(spec.order, InterpolationOrder::Bilinear) {
            self.ibfft.gather_c1_bilinear_f32(
                spec,
                &self.f32_state.conv_buf,
                &self.kl_g1_nonneg,
                &self.kl_g2_nonneg,
                &mut self.f32_state.phi_1_k2_f32,
            )
        } else if matches!(spec.order, InterpolationOrder::Cubic)
            && !self.ibfft.binned_cubic_f32.is_empty()
        {
            self.ibfft.gather_c1_cubic_f32(
                spec,
                &self.f32_state.conv_buf,
                &self.kl_g1_nonneg,
                &self.kl_g2_nonneg,
                &mut self.f32_state.phi_1_k2_f32,
            )
        } else {
            let mut total_z = 0.0_f64;
            let mut total_z2 = 0.0_f64;
            let phi_1_k2 = &mut self.phi_1_k2;
            self.ibfft.gather_g_dual_c1_f32(
                spec,
                &self.f32_state.conv_buf,
                &self.kl_g1_nonneg,
                &self.kl_g2_nonneg,
                |pos, acc_z, acc_k2, self_z, self_z2| {
                    total_z += (acc_z - self_z).max(0.0);
                    total_z2 += (acc_k2 - self_z2).max(0.0);
                    phi_1_k2[pos] = acc_k2;
                },
            );
            (total_z, total_z2)
        };

        // 2) (grid_x + i grid_y) * FFT(K_2) -> IFFT yields phi_x_k2 + i * phi_y_k2.
        for ky in 0..pad_ny {
            let qy = if ky <= half_ny { ky } else { pad_ny - ky };
            let kf_q = &kf_quarter[qy * q_stride..(qy + 1) * q_stride];
            let row_off = ky * pad_nx;
            scale_im_quarter_row_f32(
                &mut self.f32_state.conv_buf[row_off..row_off + pad_nx],
                &self.f32_state.grid_xy_fft[row_off..row_off + pad_nx],
                kf_q,
                pad_nx,
                half_nx,
            );
        }
        self.f32_state.ws.fft_2d_pruned_inverse(
            &mut self.f32_state.conv_buf,
            pad_nx,
            pad_ny,
            nx,
            ny,
        )?;

        Ok((total_z, total_z2))
    }

    fn gather_and_assemble_kl_f32(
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
            self.ibfft.assemble_kl_bilinear_f32(
                spec,
                &self.f32_state.conv_buf,
                &self.f32_state.phi_1_k2_f32,
                inv_denom,
                max_norm,
                &mut out.kl_repulsion_x,
                &mut out.kl_repulsion_y,
            );
            return;
        }
        if matches!(spec.order, InterpolationOrder::Cubic)
            && !self.ibfft.binned_cubic_f32.is_empty()
        {
            self.ibfft.assemble_kl_cubic_f32(
                spec,
                &self.f32_state.conv_buf,
                &self.f32_state.phi_1_k2_f32,
                inv_denom,
                max_norm,
                &mut out.kl_repulsion_x,
                &mut out.kl_repulsion_y,
            );
            return;
        }

        self.ibfft.gather_g_dual_re_im_f32(
            spec,
            &self.f32_state.conv_buf,
            |pos, orig_idx, qx, qy, acc_x, acc_y| {
                let phi_1_k2 = self.phi_1_k2[pos];
                let mut fx = (qx * phi_1_k2 - acc_x) * inv_denom;
                let mut fy = (qy * phi_1_k2 - acc_y) * inv_denom;
                let n2 = fx * fx + fy * fy;
                let norm = if n2.is_finite() {
                    n2.sqrt()
                } else {
                    fx.hypot(fy)
                };
                if norm > max_norm {
                    let scale = max_norm / norm;
                    fx *= scale;
                    fy *= scale;
                }
                let idx = orig_idx as usize;
                out.kl_repulsion_x[idx] = S::from_f64(fx);
                out.kl_repulsion_y[idx] = S::from_f64(fy);
            },
        );
    }

    fn convolve_c2_f32(&mut self, spec: &IbFftGridSpec) -> CoreResult<()> {
        let pad_nx = spec.pad_nx;
        let pad_ny = spec.pad_ny;
        let nx = spec.nx;
        let ny = spec.ny;
        let half_nx = pad_nx / 2;
        let half_ny = pad_ny / 2;
        let q_stride = half_nx + 1;
        let r2c_stride = half_nx + 1;
        let r2c_len = pad_ny * r2c_stride;

        let ke_quarter = if self.f32_state.entropy_cache_key.is_some() {
            &self.f32_state.entropy_kernel_cache_quarter
        } else {
            &self.f32_state.entropy_buf_quarter
        };

        // 1) grid_1_r2c * R2C(K_e) -> C2R yields h_1 in packed spatial layout.
        for ky in 0..pad_ny {
            let qy = if ky <= half_ny { ky } else { pad_ny - ky };
            let ke_q = &ke_quarter[qy * q_stride..(qy + 1) * q_stride];
            let r_off = ky * r2c_stride;
            scale_real_slice_f32(
                &mut self.f32_state.conv_buf[r_off..r_off + r2c_stride],
                &self.f32_state.grid_1_r2c[r_off..r_off + r2c_stride],
                ke_q,
            );
        }
        self.f32_state.r2c_ws.c2r_2d_pruned_inverse(
            &mut self.f32_state.conv_buf[..r2c_len],
            pad_nx,
            pad_ny,
            ny,
        )?;

        if matches!(spec.order, InterpolationOrder::Bilinear) {
            self.ibfft.gather_r2c_real_bilinear_f32(
                spec,
                &self.f32_state.conv_buf[..r2c_len],
                &mut self.f32_state.h1_f32,
            );
        } else if matches!(spec.order, InterpolationOrder::Cubic)
            && !self.ibfft.binned_cubic_f32.is_empty()
        {
            self.ibfft.gather_r2c_real_cubic_f32(
                spec,
                &self.f32_state.conv_buf[..r2c_len],
                &mut self.f32_state.h1_f32,
            );
        } else {
            let h1 = &mut self.h1;
            self.ibfft.gather_g_dual_r2c_real_f32(
                spec,
                &self.f32_state.conv_buf[..r2c_len],
                |pos, acc| {
                    h1[pos] = acc;
                },
            );
        }

        // 2) (grid_x + i grid_y) * FFT(K_e) (even in kx, ky) -> IFFT yields h_2 + i * h_3.
        for ky in 0..pad_ny {
            let qy = if ky <= half_ny { ky } else { pad_ny - ky };
            let ke_q = &ke_quarter[qy * q_stride..(qy + 1) * q_stride];
            let row_off = ky * pad_nx;
            scale_real_quarter_row_f32(
                &mut self.f32_state.conv_buf[row_off..row_off + pad_nx],
                &self.f32_state.grid_xy_fft[row_off..row_off + pad_nx],
                ke_q,
                pad_nx,
                half_nx,
            );
        }
        self.f32_state.ws.fft_2d_pruned_inverse(
            &mut self.f32_state.conv_buf,
            pad_nx,
            pad_ny,
            nx,
            ny,
        )
    }

    fn gather_and_assemble_entropy_f32(&self, spec: &IbFftGridSpec, out: &mut FitFieldOutput<S>) {
        if matches!(spec.order, InterpolationOrder::Bilinear) {
            self.ibfft.assemble_entropy_bilinear_f32(
                spec,
                &self.f32_state.conv_buf,
                &self.f32_state.h1_f32,
                &mut out.entropy_repulsion_x,
                &mut out.entropy_repulsion_y,
            );
            return;
        }
        if matches!(spec.order, InterpolationOrder::Cubic)
            && !self.ibfft.binned_cubic_f32.is_empty()
        {
            self.ibfft.assemble_entropy_cubic_f32(
                spec,
                &self.f32_state.conv_buf,
                &self.f32_state.h1_f32,
                &mut out.entropy_repulsion_x,
                &mut out.entropy_repulsion_y,
            );
            return;
        }
        self.ibfft.gather_g_dual_re_im_f32(
            spec,
            &self.f32_state.conv_buf,
            |pos, orig_idx, qx, qy, acc_2, acc_3| {
                let h1 = self.h1[pos];
                let idx = orig_idx as usize;
                out.entropy_repulsion_x[idx] = S::from_f64(qx * h1 - acc_2);
                out.entropy_repulsion_y[idx] = S::from_f64(qy * h1 - acc_3);
            },
        );
    }
}

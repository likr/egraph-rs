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
use crate::ibfft::IbFftGridSpec;
use crate::smooth_fft::{SmoothFft2dWorkspaceF32, SmoothR2cFft2dWorkspaceF32};

use super::FitField2d;
use super::types::{EntropyCacheKey, EntropyKernel, FitFieldOutput, FitFieldStats, KlCacheKey};

/// Lazy `f32` FFT + kernel-cache state used exclusively when `FitField2d<S>` is instantiated with
/// `S = f32`.
#[derive(Debug, Clone, Default)]
pub(super) struct F32FieldState {
    pub(super) ws: SmoothFft2dWorkspaceF32,
    pub(super) r2c_ws: SmoothR2cFft2dWorkspaceF32,
    grid_1_r2c: Vec<Complex32>,
    grid_xy_fft: Vec<Complex32>,
    kernel_buf: Vec<Complex32>,
    entropy_buf_r2c: Vec<Complex32>,
    conv_buf: Vec<Complex32>,
    kl_kernel_cache: Vec<Complex32>,
    kl_cache_key: Option<KlCacheKey>,
    entropy_kernel_cache_r2c: Vec<Complex32>,
    entropy_cache_key: Option<EntropyCacheKey>,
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
        let Some(spec) =
            self.ibfft
                .prepare_g_dual_spec_mode(xs, ys, "FitField2d::evaluate_xy", true)?
        else {
            return Ok(());
        };

        let pad_len = spec.pad_nx * spec.pad_ny;
        let r2c_stride = spec.pad_nx / 2 + 1;
        let r2c_len = spec.pad_ny * r2c_stride;

        self.f32_state.grid_1_r2c.resize(r2c_len, Complex32::ZERO);
        self.f32_state.grid_1_r2c.fill(Complex32::ZERO);
        self.f32_state.grid_xy_fft.resize(pad_len, Complex32::ZERO);
        self.f32_state.grid_xy_fft.fill(Complex32::ZERO);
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
        self.resize_potentials(n);

        // --- C1: Student-t KL repulsion (0 or 1 kernel FFT + 2 inverse FFTs) ---
        let kl_hit = self.build_kl_kernel_fft_f32(&spec)?;
        let total_z = self.convolve_c1_f32(&spec)?;
        self.gather_and_assemble_kl_f32(&spec, total_z, out);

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

    fn build_kl_kernel_fft_f32(&mut self, spec: &IbFftGridSpec) -> CoreResult<bool> {
        let pad_nx = spec.pad_nx;
        let pad_ny = spec.pad_ny;
        let half_nx = pad_nx / 2;
        let half_ny = pad_ny / 2;
        let kernel = self.config.repulsion_kernel;
        let tol = self.config.kernel_cache_tolerance;
        let key = KlCacheKey::from_spec(spec, kernel);

        if tol > 0.0
            && self
                .f32_state
                .kl_cache_key
                .as_ref()
                .is_some_and(|cached| cached.matches(&key, tol))
        {
            return Ok(true);
        }

        let screen_inv_sq = kernel.screen_inv_sq(spec);
        let pad_len = pad_nx * pad_ny;
        let dst_buf = if tol > 0.0 {
            self.f32_state
                .kl_kernel_cache
                .resize(pad_len, Complex32::ZERO);
            &mut self.f32_state.kl_kernel_cache
        } else {
            self.f32_state.kl_cache_key = None;
            self.f32_state.kernel_buf.resize(pad_len, Complex32::ZERO);
            &mut self.f32_state.kernel_buf
        };

        // Pack even real kernels K_1 + i * K_2 into one Complex32 FFT:
        // because both kernels are circularly even, Re(FFT) = FFT(K_1) and Im(FFT) = FFT(K_2).
        for v in 0..pad_ny {
            let dy = if v <= half_ny {
                v as f64 * spec.hy
            } else {
                (v as f64 - pad_ny as f64) * spec.hy
            };
            let dy_sq = dy * dy;
            let row = v * pad_nx;
            for u in 0..pad_nx {
                let dx = if u <= half_nx {
                    u as f64 * spec.hx
                } else {
                    (u as f64 - pad_nx as f64) * spec.hx
                };
                let (k1, k2) = kernel.eval_k1_k2(dx * dx + dy_sq, spec.softening_sq, screen_inv_sq);
                dst_buf[row + u] = Complex32::new(k1 as f32, k2 as f32);
            }
        }
        self.f32_state.ws.fft_2d(dst_buf, pad_nx, pad_ny, false)?;
        if tol > 0.0 {
            self.f32_state.kl_cache_key = Some(key);
        }
        Ok(false)
    }

    fn convolve_c1_f32(&mut self, spec: &IbFftGridSpec) -> CoreResult<f64> {
        let pad_nx = spec.pad_nx;
        let pad_ny = spec.pad_ny;
        let nx = spec.nx;
        let ny = spec.ny;
        let half_nx = pad_nx / 2;
        let r2c_stride = half_nx + 1;
        let stencil_len = spec.effective_order.stencil_len();

        let kernel = self.config.repulsion_kernel;
        let screen_inv_sq = kernel.screen_inv_sq(spec);
        let mut k1_nonneg = [[0.0_f64; 4]; 4];
        for (du, row) in k1_nonneg[..stencil_len].iter_mut().enumerate() {
            let dx = du as f64 * spec.hx;
            let dx_sq = dx * dx;
            for (dv, cell) in row[..stencil_len].iter_mut().enumerate() {
                let dy = dv as f64 * spec.hy;
                *cell = kernel
                    .eval_k1_k2(dx_sq + dy * dy, spec.softening_sq, screen_inv_sq)
                    .0;
            }
        }

        let kf_buf = if self.f32_state.kl_cache_key.is_some() {
            &self.f32_state.kl_kernel_cache
        } else {
            &self.f32_state.kernel_buf
        };

        // 1) grid_1 (expanded via Hermitian symmetry) * (FFT(K_1) + i FFT(K_2)) -> IFFT yields phi_1_z + i * phi_1_k2.
        let g1_r2c = &self.f32_state.grid_1_r2c;
        for ky in 0..pad_ny {
            let ky_conj = if ky == 0 { 0 } else { pad_ny - ky };
            let r2c_row = &g1_r2c[ky * r2c_stride..(ky + 1) * r2c_stride];
            let r2c_conj = &g1_r2c[ky_conj * r2c_stride..(ky_conj + 1) * r2c_stride];
            let row_off = ky * pad_nx;
            let dst_row = &mut self.f32_state.conv_buf[row_off..row_off + pad_nx];
            let kf_row = &kf_buf[row_off..row_off + pad_nx];
            for kx in 0..=half_nx {
                dst_row[kx] = r2c_row[kx] * kf_row[kx];
            }
            for kx in (half_nx + 1)..pad_nx {
                dst_row[kx] = r2c_conj[pad_nx - kx].conj() * kf_row[kx];
            }
        }
        self.f32_state.ws.fft_2d_pruned_inverse(
            &mut self.f32_state.conv_buf,
            pad_nx,
            pad_ny,
            nx,
            ny,
        )?;

        let mut total_z = 0.0_f64;
        let phi_1_k2 = &mut self.phi_1_k2;
        self.ibfft.gather_g_dual_c1_f32(
            spec,
            &self.f32_state.conv_buf,
            &k1_nonneg,
            |pos, acc_z, acc_k2, self_z| {
                total_z += (acc_z - self_z).max(0.0);
                phi_1_k2[pos] = acc_k2;
            },
        );

        // 2) (grid_x + i grid_y) * FFT(K_2) -> IFFT yields phi_x_k2 + i * phi_y_k2.
        for (dst, (&gxy, &kf)) in self
            .f32_state
            .conv_buf
            .iter_mut()
            .zip(self.f32_state.grid_xy_fft.iter().zip(kf_buf.iter()))
        {
            *dst = gxy.scale(kf.im);
        }
        self.f32_state.ws.fft_2d_pruned_inverse(
            &mut self.f32_state.conv_buf,
            pad_nx,
            pad_ny,
            nx,
            ny,
        )?;

        Ok(total_z)
    }

    fn gather_and_assemble_kl_f32(
        &self,
        spec: &IbFftGridSpec,
        total_z: f64,
        out: &mut FitFieldOutput<S>,
    ) {
        let denom = total_z.max(1e-12);
        out.total_z = S::from_f64(denom);

        let kernel = self.config.repulsion_kernel;
        let screen_inv_sq = kernel.screen_inv_sq(spec);
        let max_norm = kernel.max_normalized_repulsion_norm(screen_inv_sq);
        let inv_denom = 1.0 / denom;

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

    fn build_entropy_kernel_fft_f32(&mut self, spec: &IbFftGridSpec) -> CoreResult<bool> {
        let pad_nx = spec.pad_nx;
        let pad_ny = spec.pad_ny;
        let r2c_stride = pad_nx / 2 + 1;
        let r2c_len = pad_ny * r2c_stride;
        let tol = self.config.kernel_cache_tolerance;
        let entropy_kernel = self.config.entropy_kernel;
        let eps_r = self.config.epsilon_r;
        let key = EntropyCacheKey::from_spec(spec, entropy_kernel, eps_r);

        if tol > 0.0
            && self
                .f32_state
                .entropy_cache_key
                .as_ref()
                .is_some_and(|cached| cached.matches(&key, tol))
        {
            return Ok(true);
        }

        let eps_eff = eps_r + spec.softening_sq;
        let soft_min = spec.softening_sq.max(1e-12);
        let dst_buf = if tol > 0.0 {
            self.f32_state
                .entropy_kernel_cache_r2c
                .resize(r2c_len, Complex32::ZERO);
            &mut self.f32_state.entropy_kernel_cache_r2c
        } else {
            self.f32_state.entropy_cache_key = None;
            self.f32_state
                .entropy_buf_r2c
                .resize(r2c_len, Complex32::ZERO);
            &mut self.f32_state.entropy_buf_r2c
        };
        dst_buf.fill(Complex32::ZERO);

        let half_nx = pad_nx / 2;
        for v in 0..pad_ny {
            let dy = if v < spec.ny {
                v as f64 * spec.hy
            } else {
                (v as f64 - pad_ny as f64) * spec.hy
            };
            let dy_sq = dy * dy;
            let row = v * r2c_stride;
            for pair in 0..half_nx {
                let u0 = pair << 1;
                let dx0 = if u0 < spec.nx {
                    u0 as f64 * spec.hx
                } else {
                    (u0 as f64 - pad_nx as f64) * spec.hx
                };
                let r2_0 = dx0 * dx0 + dy_sq;
                let ke0 = match entropy_kernel {
                    EntropyKernel::InverseSquaredSoftened => 1.0 / (eps_eff + r2_0),
                    EntropyKernel::InverseDistanceLinear => {
                        let r = if r2_0 == 0.0 && spec.softening_sq == 0.0 {
                            (0.5 * spec.hx.min(spec.hy)).max(1e-6)
                        } else {
                            (r2_0 + soft_min).sqrt()
                        };
                        1.0 / (r * (r + eps_r))
                    }
                };

                let u1 = u0 + 1;
                let dx1 = if u1 < spec.nx {
                    u1 as f64 * spec.hx
                } else {
                    (u1 as f64 - pad_nx as f64) * spec.hx
                };
                let r2_1 = dx1 * dx1 + dy_sq;
                let ke1 = match entropy_kernel {
                    EntropyKernel::InverseSquaredSoftened => 1.0 / (eps_eff + r2_1),
                    EntropyKernel::InverseDistanceLinear => {
                        let r = if r2_1 == 0.0 && spec.softening_sq == 0.0 {
                            (0.5 * spec.hx.min(spec.hy)).max(1e-6)
                        } else {
                            (r2_1 + soft_min).sqrt()
                        };
                        1.0 / (r * (r + eps_r))
                    }
                };

                dst_buf[row + pair] = Complex32::new(ke0 as f32, ke1 as f32);
            }
        }
        self.f32_state.r2c_ws.r2c_2d(dst_buf, pad_nx, pad_ny)?;
        if tol > 0.0 {
            self.f32_state.entropy_cache_key = Some(key);
        }
        Ok(false)
    }

    fn convolve_c2_f32(&mut self, spec: &IbFftGridSpec) -> CoreResult<()> {
        let pad_nx = spec.pad_nx;
        let pad_ny = spec.pad_ny;
        let nx = spec.nx;
        let ny = spec.ny;
        let half_nx = pad_nx / 2;
        let r2c_stride = half_nx + 1;
        let r2c_len = pad_ny * r2c_stride;

        let ke_r2c = if self.f32_state.entropy_cache_key.is_some() {
            &self.f32_state.entropy_kernel_cache_r2c
        } else {
            &self.f32_state.entropy_buf_r2c
        };

        // 1) grid_1_r2c * R2C(K_e) -> C2R yields h_1 in packed spatial layout.
        for (dst, (&g1, &ke)) in self.f32_state.conv_buf[..r2c_len]
            .iter_mut()
            .zip(self.f32_state.grid_1_r2c.iter().zip(ke_r2c.iter()))
        {
            *dst = g1.scale(ke.re);
        }
        self.f32_state.r2c_ws.c2r_2d_pruned_inverse(
            &mut self.f32_state.conv_buf[..r2c_len],
            pad_nx,
            pad_ny,
            ny,
        )?;

        let h1 = &mut self.h1;
        self.ibfft.gather_g_dual_r2c_real_f32(
            spec,
            &self.f32_state.conv_buf[..r2c_len],
            |pos, acc| {
                h1[pos] = acc;
            },
        );

        // 2) (grid_x + i grid_y) * FFT(K_e) (even in kx) -> IFFT yields h_2 + i * h_3.
        for ky in 0..pad_ny {
            let ke_row = &ke_r2c[ky * r2c_stride..(ky + 1) * r2c_stride];
            let row_off = ky * pad_nx;
            let dst_row = &mut self.f32_state.conv_buf[row_off..row_off + pad_nx];
            let gxy_row = &self.f32_state.grid_xy_fft[row_off..row_off + pad_nx];
            for kx in 0..=half_nx {
                dst_row[kx] = gxy_row[kx].scale(ke_row[kx].re);
            }
            for kx in (half_nx + 1)..pad_nx {
                dst_row[kx] = gxy_row[kx].scale(ke_row[pad_nx - kx].re);
            }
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

use egraph_core::{CoreResult, Scalar};

use crate::fft::Complex64;
use crate::ibfft::IbFftGridSpec;

use super::FitField2d;
use super::compensation::{
    KernelCompensationPolicy, build_compensated_k1_k2_nonneg, build_raw_k1_k2_nonneg,
    compensated_axis_weights, eval_curvature_compensated,
};
use super::compensation_he::{apply_he_optimal_nonneg_f64, apply_he_separable_f64};
use super::types::{EntropyCacheKey, EntropyKernel, FitFieldOutput, KlCacheKey};

impl<S: Scalar> FitField2d<S> {
    pub(super) fn build_kl_kernel_fft(&mut self, spec: &IbFftGridSpec) -> CoreResult<bool> {
        let pad_nx = spec.pad_nx;
        let pad_ny = spec.pad_ny;
        let half_nx = pad_nx / 2;
        let half_ny = pad_ny / 2;
        let kernel = self.config.repulsion_kernel;
        let comp = self.config.kernel_compensation;
        let tol = self.config.kernel_cache_tolerance;
        let key = KlCacheKey::from_spec(spec, kernel, comp);

        if tol > 0.0
            && self
                .kl_cache_key
                .as_ref()
                .is_some_and(|cached| cached.matches(&key, tol))
        {
            return Ok(true);
        }

        let screen_inv_sq = kernel.screen_inv_sq(spec);
        let pad_len = pad_nx * pad_ny;
        let dst_buf = if tol > 0.0 {
            self.kl_kernel_cache.resize(pad_len, Complex64::ZERO);
            &mut self.kl_kernel_cache
        } else {
            self.kl_cache_key = None;
            self.ibfft.kernel_buf.resize(pad_len, Complex64::ZERO);
            &mut self.ibfft.kernel_buf
        };

        // Pack even real kernels K_1 + i * K_2 into one complex FFT:
        // because both kernels are circularly even, Re(FFT) = FFT(K_1) and Im(FFT) = FFT(K_2).
        match comp {
            KernelCompensationPolicy::CurvatureCompensated { scale } => {
                let a = 1.0 + spec.softening_sq;
                let (hx2_1, hy2_1) =
                    compensated_axis_weights(1.0, spec.hx, spec.hy, spec.softening_sq, scale);
                let (hx2_2, hy2_2) =
                    compensated_axis_weights(2.0, spec.hx, spec.hy, spec.softening_sq, scale);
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
                        let dx_sq = dx * dx;
                        let r2 = dx_sq + dy_sq;
                        let g1 = eval_curvature_compensated(r2, dx_sq, dy_sq, 1.0, a, hx2_1, hy2_1);
                        let g2 = eval_curvature_compensated(r2, dx_sq, dy_sq, 2.0, a, hx2_2, hy2_2);
                        dst_buf[row + u] = Complex64::new(g1, g2);
                    }
                }
            }
            KernelCompensationPolicy::None
            | KernelCompensationPolicy::HockneyEastwoodSeparable { .. }
            | KernelCompensationPolicy::HockneyEastwoodOptimalNonneg { .. } => {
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
                        let (k1, k2) =
                            kernel.eval_k1_k2(dx * dx + dy_sq, spec.softening_sq, screen_inv_sq);
                        dst_buf[row + u] = Complex64::new(k1, k2);
                    }
                }
            }
        }
        self.ws.fft_2d(dst_buf, pad_nx, pad_ny, false)?;

        let (g1_nonneg, g2_nonneg) = match comp {
            KernelCompensationPolicy::None => build_raw_k1_k2_nonneg(spec, kernel, screen_inv_sq),
            KernelCompensationPolicy::CurvatureCompensated { scale } => {
                build_compensated_k1_k2_nonneg(spec, scale)
            }
            KernelCompensationPolicy::HockneyEastwoodSeparable { blend } => {
                if blend == 0.0 {
                    build_raw_k1_k2_nonneg(spec, kernel, screen_inv_sq)
                } else {
                    apply_he_separable_f64(dst_buf, pad_nx, pad_ny, blend)
                }
            }
            KernelCompensationPolicy::HockneyEastwoodOptimalNonneg { blend } => {
                if blend == 0.0 {
                    build_raw_k1_k2_nonneg(spec, kernel, screen_inv_sq)
                } else {
                    apply_he_optimal_nonneg_f64(
                        dst_buf,
                        pad_nx,
                        pad_ny,
                        spec.hx,
                        spec.hy,
                        spec.softening_sq,
                        blend,
                    )?
                }
            }
        };
        self.kl_g1_nonneg = g1_nonneg;
        self.kl_g2_nonneg = g2_nonneg;

        if tol > 0.0 {
            self.kl_cache_key = Some(key);
        }
        Ok(false)
    }

    pub(super) fn convolve_c1(&mut self, spec: &IbFftGridSpec) -> CoreResult<(f64, f64)> {
        let pad_nx = spec.pad_nx;
        let pad_ny = spec.pad_ny;
        let nx = spec.nx;
        let ny = spec.ny;

        let kf_buf = if self.kl_cache_key.is_some() {
            &self.kl_kernel_cache
        } else {
            &self.ibfft.kernel_buf
        };

        // 1) grid_1 * (FFT(K_1) + i FFT(K_2)) -> IFFT yields phi_1_z + i * phi_1_k2.
        for (dst, (&g1, &kf)) in self
            .ibfft
            .conv_buf
            .iter_mut()
            .zip(self.ibfft.grid_1_fft.iter().zip(kf_buf.iter()))
        {
            *dst = g1 * kf;
        }
        self.ws
            .fft_2d_pruned_inverse(&mut self.ibfft.conv_buf, pad_nx, pad_ny, nx, ny)?;

        let mut total_z = 0.0_f64;
        let mut total_z2 = 0.0_f64;
        let phi_1_k2 = &mut self.phi_1_k2;
        self.ibfft.gather_g_dual_c1_f64(
            spec,
            &self.ibfft.conv_buf,
            &self.kl_g1_nonneg,
            &self.kl_g2_nonneg,
            |pos, acc_z, acc_k2, self_z, self_z2| {
                total_z += (acc_z - self_z).max(0.0);
                total_z2 += (acc_k2 - self_z2).max(0.0);
                phi_1_k2[pos] = acc_k2;
            },
        );

        // 2) (grid_x + i grid_y) * FFT(K_2) -> IFFT yields phi_x_k2 + i * phi_y_k2.
        for (dst, (&gxy, &kf)) in self
            .ibfft
            .conv_buf
            .iter_mut()
            .zip(self.ibfft.grid_xy_fft.iter().zip(kf_buf.iter()))
        {
            *dst = gxy.scale(kf.im);
        }
        self.ws
            .fft_2d_pruned_inverse(&mut self.ibfft.conv_buf, pad_nx, pad_ny, nx, ny)?;

        Ok((total_z, total_z2))
    }

    pub(super) fn gather_and_assemble_kl(
        &self,
        n: usize,
        spec: &IbFftGridSpec,
        total_z: f64,
        total_z2: f64,
        out: &mut FitFieldOutput<S>,
    ) {
        self.ibfft.gather_g_dual_re_im_f64(
            spec,
            &self.ibfft.conv_buf,
            |pos, orig_idx, qx, qy, acc_x, acc_y| {
                let phi_1_k2 = self.phi_1_k2[pos];
                let idx = orig_idx as usize;
                out.kl_repulsion_x[idx] = S::from_f64(qx * phi_1_k2 - acc_x);
                out.kl_repulsion_y[idx] = S::from_f64(qy * phi_1_k2 - acc_y);
            },
        );

        let denom = total_z.max(1e-12);
        out.total_z = S::from_f64(denom);
        out.total_z2 = S::from_f64(total_z2.max(0.0));

        let kernel = self.config.repulsion_kernel;
        let screen_inv_sq = kernel.screen_inv_sq(spec);
        let max_norm = kernel.max_normalized_repulsion_norm(screen_inv_sq);
        let inv_denom = 1.0 / denom;

        // Normalize by global Z and enforce kernel-specific upper bound on ||F_rep / Z||.
        for i in 0..n {
            let mut fx = out.kl_repulsion_x[i].to_f64() * inv_denom;
            let mut fy = out.kl_repulsion_y[i].to_f64() * inv_denom;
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
            out.kl_repulsion_x[i] = S::from_f64(fx);
            out.kl_repulsion_y[i] = S::from_f64(fy);
        }
    }

    pub(super) fn build_entropy_kernel_fft(&mut self, spec: &IbFftGridSpec) -> CoreResult<bool> {
        let pad_nx = spec.pad_nx;
        let pad_ny = spec.pad_ny;
        let tol = self.config.kernel_cache_tolerance;
        let entropy_kernel = self.config.entropy_kernel;
        let eps_r = self.config.epsilon_r;
        let key = EntropyCacheKey::from_spec(spec, entropy_kernel, eps_r);

        if tol > 0.0
            && self
                .entropy_cache_key
                .as_ref()
                .is_some_and(|cached| cached.matches(&key, tol))
        {
            return Ok(true);
        }

        let eps_eff = eps_r + spec.softening_sq;
        let soft_min = spec.softening_sq.max(1e-12);
        let pad_len = pad_nx * pad_ny;
        let dst_buf = if tol > 0.0 {
            self.entropy_kernel_cache.resize(pad_len, Complex64::ZERO);
            &mut self.entropy_kernel_cache
        } else {
            self.entropy_cache_key = None;
            self.ibfft.kernel_buf.resize(pad_len, Complex64::ZERO);
            &mut self.ibfft.kernel_buf
        };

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
                let r2 = dx * dx + dy_sq;
                let ke = match entropy_kernel {
                    EntropyKernel::InverseSquaredSoftened => 1.0 / (eps_eff + r2),
                    EntropyKernel::InverseDistanceLinear => {
                        let r = if r2 == 0.0 && spec.softening_sq == 0.0 {
                            (0.5 * spec.hx.min(spec.hy)).max(1e-6)
                        } else {
                            (r2 + soft_min).sqrt()
                        };
                        1.0 / (r * (r + eps_r))
                    }
                };
                dst_buf[row + u] = Complex64::new(ke, 0.0);
            }
        }
        self.ws.fft_2d(dst_buf, pad_nx, pad_ny, false)?;
        if tol > 0.0 {
            self.entropy_cache_key = Some(key);
        }
        Ok(false)
    }

    pub(super) fn convolve_c2(&mut self, spec: &IbFftGridSpec) -> CoreResult<()> {
        let pad_nx = spec.pad_nx;
        let pad_ny = spec.pad_ny;
        let nx = spec.nx;
        let ny = spec.ny;

        let kf_buf = if self.entropy_cache_key.is_some() {
            &self.entropy_kernel_cache
        } else {
            &self.ibfft.kernel_buf
        };

        // 1) grid_1 * FFT(K_e) -> IFFT yields h_1.
        for (dst, (&g1, &kf)) in self
            .ibfft
            .conv_buf
            .iter_mut()
            .zip(self.ibfft.grid_1_fft.iter().zip(kf_buf.iter()))
        {
            *dst = g1.scale(kf.re);
        }
        self.ws
            .fft_2d_pruned_inverse(&mut self.ibfft.conv_buf, pad_nx, pad_ny, nx, ny)?;

        let h1 = &mut self.h1;
        self.ibfft.gather_g_dual_re_f64(
            spec,
            &self.ibfft.conv_buf,
            |pos, _orig_idx, _qx, _qy, acc| {
                h1[pos] = acc;
            },
        );

        // 2) (grid_x + i grid_y) * FFT(K_e) -> IFFT yields h_2 + i * h_3.
        for (dst, (&gxy, &kf)) in self
            .ibfft
            .conv_buf
            .iter_mut()
            .zip(self.ibfft.grid_xy_fft.iter().zip(kf_buf.iter()))
        {
            *dst = gxy.scale(kf.re);
        }
        self.ws
            .fft_2d_pruned_inverse(&mut self.ibfft.conv_buf, pad_nx, pad_ny, nx, ny)
    }

    pub(super) fn gather_and_assemble_entropy(
        &self,
        spec: &IbFftGridSpec,
        out: &mut FitFieldOutput<S>,
    ) {
        self.ibfft.gather_g_dual_re_im_f64(
            spec,
            &self.ibfft.conv_buf,
            |pos, orig_idx, qx, qy, acc_2, acc_3| {
                let h1 = self.h1[pos];
                let idx = orig_idx as usize;
                out.entropy_repulsion_x[idx] = S::from_f64(qx * h1 - acc_2);
                out.entropy_repulsion_y[idx] = S::from_f64(qy * h1 - acc_3);
            },
        );
    }
}

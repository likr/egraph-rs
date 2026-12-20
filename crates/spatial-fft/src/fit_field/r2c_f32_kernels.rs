use egraph_core::{CoreResult, Scalar};

use crate::Complex32;
use crate::ibfft::IbFftGridSpec;

use super::FitField2d;
use super::compensation::{
    KernelCompensationPolicy, apply_he_separable_f32, build_compensated_k1_k2_nonneg,
    build_raw_k1_k2_nonneg, compensated_axis_weights, eval_curvature_compensated,
};
use super::types::{EntropyCacheKey, EntropyKernel, KlCacheKey};

impl<S: Scalar> FitField2d<S> {
    pub(super) fn build_kl_kernel_fft_f32(&mut self, spec: &IbFftGridSpec) -> CoreResult<bool> {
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
                        dst_buf[row + u] = Complex32::new(g1 as f32, g2 as f32);
                    }
                }
            }
            KernelCompensationPolicy::None
            | KernelCompensationPolicy::HockneyEastwoodSeparable { .. } => {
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
                        dst_buf[row + u] = Complex32::new(k1 as f32, k2 as f32);
                    }
                }
            }
        }
        self.f32_state.ws.fft_2d(dst_buf, pad_nx, pad_ny, false)?;

        let (g1_nonneg, g2_nonneg) = match comp {
            KernelCompensationPolicy::None => build_raw_k1_k2_nonneg(spec, kernel, screen_inv_sq),
            KernelCompensationPolicy::CurvatureCompensated { scale } => {
                build_compensated_k1_k2_nonneg(spec, scale)
            }
            KernelCompensationPolicy::HockneyEastwoodSeparable { blend } => {
                if blend == 0.0 {
                    build_raw_k1_k2_nonneg(spec, kernel, screen_inv_sq)
                } else {
                    apply_he_separable_f32(dst_buf, pad_nx, pad_ny, blend)
                }
            }
        };
        self.kl_g1_nonneg = g1_nonneg;
        self.kl_g2_nonneg = g2_nonneg;

        if tol > 0.0 {
            self.f32_state.kl_cache_key = Some(key);
        }
        Ok(false)
    }

    pub(super) fn build_entropy_kernel_fft_f32(
        &mut self,
        spec: &IbFftGridSpec,
    ) -> CoreResult<bool> {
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
}

#[inline]
pub(super) fn mul_complex_slice_f32(dst: &mut [Complex32], a: &[Complex32], b: &[Complex32]) {
    let n = dst.len().min(a.len()).min(b.len());
    for i in 0..n {
        dst[i] = a[i] * b[i];
    }
}

#[inline]
pub(super) fn scale_im_slice_f32(dst: &mut [Complex32], a: &[Complex32], b: &[Complex32]) {
    let n = dst.len().min(a.len()).min(b.len());
    for i in 0..n {
        dst[i] = a[i].scale(b[i].im);
    }
}

#[inline]
pub(super) fn scale_re_slice_f32(dst: &mut [Complex32], a: &[Complex32], b: &[Complex32]) {
    let n = dst.len().min(a.len()).min(b.len());
    for i in 0..n {
        dst[i] = a[i].scale(b[i].re);
    }
}

#[inline]
pub(super) fn convolve_c1_conj_row_f32(
    dst_tail: &mut [Complex32],
    r2c_conj: &[Complex32],
    kf_tail: &[Complex32],
    pad_nx: usize,
    start_kx: usize,
) {
    for kx in start_kx..pad_nx {
        dst_tail[kx - start_kx] = r2c_conj[pad_nx - kx].conj() * kf_tail[kx - start_kx];
    }
}

#[inline]
pub(super) fn scale_re_rev_row_f32(
    dst_tail: &mut [Complex32],
    gxy_tail: &[Complex32],
    ke_row: &[Complex32],
    pad_nx: usize,
    start_kx: usize,
) {
    for kx in start_kx..pad_nx {
        dst_tail[kx - start_kx] = gxy_tail[kx - start_kx].scale(ke_row[pad_nx - kx].re);
    }
}

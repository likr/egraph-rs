use egraph_core::{CoreResult, Scalar};

use crate::Complex32;
use crate::ibfft::IbFftGridSpec;

use super::FitField2d;
use super::types::{EntropyCacheKey, EntropyKernel, KlCacheKey};

impl<S: Scalar> FitField2d<S> {
    pub(super) fn build_kl_kernel_fft_f32(&mut self, spec: &IbFftGridSpec) -> CoreResult<bool> {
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
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::{
            vfmaq_f32, vld1q_f32, vmulq_f32, vrev64q_f32, vst1q_f32, vtrn1q_f32, vtrn2q_f32,
        };
        let n2 = n & !1usize;
        // SAFETY: `Complex32` is `#[repr(C)]` `{ re: f32, im: f32 }`, and `n2 <= n <= len`.
        unsafe {
            let sign_arr = [-1.0_f32, 1.0, -1.0, 1.0];
            let sign = vld1q_f32(sign_arr.as_ptr());
            let mut i = 0usize;
            while i < n2 {
                let va = vld1q_f32(a.as_ptr().add(i).cast::<f32>());
                let vb = vld1q_f32(b.as_ptr().add(i).cast::<f32>());
                let a_re = vtrn1q_f32(va, va);
                let a_im = vtrn2q_f32(va, va);
                let b_sw = vrev64q_f32(vb);
                let prod = vfmaq_f32(vmulq_f32(a_re, vb), vmulq_f32(a_im, b_sw), sign);
                vst1q_f32(dst.as_mut_ptr().add(i).cast::<f32>(), prod);
                i += 2;
            }
        }
        if n2 < n {
            dst[n2] = a[n2] * b[n2];
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for i in 0..n {
        dst[i] = a[i] * b[i];
    }
}

#[inline]
pub(super) fn scale_im_slice_f32(dst: &mut [Complex32], a: &[Complex32], b: &[Complex32]) {
    let n = dst.len().min(a.len()).min(b.len());
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::{vld1q_f32, vmulq_f32, vst1q_f32, vtrn2q_f32};
        let n4 = n & !3usize;
        // SAFETY: `Complex32` is `#[repr(C)]` `{ re: f32, im: f32 }`, and `n4 <= n <= len`.
        unsafe {
            let mut i = 0usize;
            while i < n4 {
                let va0 = vld1q_f32(a.as_ptr().add(i).cast::<f32>());
                let vb0 = vld1q_f32(b.as_ptr().add(i).cast::<f32>());
                let va1 = vld1q_f32(a.as_ptr().add(i + 2).cast::<f32>());
                let vb1 = vld1q_f32(b.as_ptr().add(i + 2).cast::<f32>());
                let s0 = vmulq_f32(va0, vtrn2q_f32(vb0, vb0));
                let s1 = vmulq_f32(va1, vtrn2q_f32(vb1, vb1));
                vst1q_f32(dst.as_mut_ptr().add(i).cast::<f32>(), s0);
                vst1q_f32(dst.as_mut_ptr().add(i + 2).cast::<f32>(), s1);
                i += 4;
            }
        }
        for i in n4..n {
            dst[i] = a[i].scale(b[i].im);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for i in 0..n {
        dst[i] = a[i].scale(b[i].im);
    }
}

#[inline]
pub(super) fn scale_re_slice_f32(dst: &mut [Complex32], a: &[Complex32], b: &[Complex32]) {
    let n = dst.len().min(a.len()).min(b.len());
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::{vld1q_f32, vmulq_f32, vst1q_f32, vtrn1q_f32};
        let n4 = n & !3usize;
        // SAFETY: `Complex32` is `#[repr(C)]` `{ re: f32, im: f32 }`, and `n4 <= n <= len`.
        unsafe {
            let mut i = 0usize;
            while i < n4 {
                let va0 = vld1q_f32(a.as_ptr().add(i).cast::<f32>());
                let vb0 = vld1q_f32(b.as_ptr().add(i).cast::<f32>());
                let va1 = vld1q_f32(a.as_ptr().add(i + 2).cast::<f32>());
                let vb1 = vld1q_f32(b.as_ptr().add(i + 2).cast::<f32>());
                let s0 = vmulq_f32(va0, vtrn1q_f32(vb0, vb0));
                let s1 = vmulq_f32(va1, vtrn1q_f32(vb1, vb1));
                vst1q_f32(dst.as_mut_ptr().add(i).cast::<f32>(), s0);
                vst1q_f32(dst.as_mut_ptr().add(i + 2).cast::<f32>(), s1);
                i += 4;
            }
        }
        for i in n4..n {
            dst[i] = a[i].scale(b[i].re);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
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
    let mut kx = start_kx;
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::{
            vextq_u64, vfmaq_f32, vld1q_f32, vmulq_f32, vreinterpretq_f32_u64,
            vreinterpretq_u64_f32, vrev64q_f32, vst1q_f32, vtrn1q_f32, vtrn2q_f32,
        };
        // SAFETY: `kx + 1 < pad_nx` ensures `pad_nx - kx - 1 ..= pad_nx - kx` in `r2c_conj`
        // and `kx - start_kx .. kx - start_kx + 2` in `dst_tail`/`kf_tail` are in bounds.
        unsafe {
            let sgn = vld1q_f32([-1.0_f32, 1.0, -1.0, 1.0].as_ptr());
            let conj_sgn = vld1q_f32([1.0_f32, -1.0, 1.0, -1.0].as_ptr());
            let rc_p = r2c_conj.as_ptr().cast::<f32>();
            let k_p = kf_tail.as_ptr().cast::<f32>();
            let d_p = dst_tail.as_mut_ptr().cast::<f32>();
            while kx + 1 < pad_nx {
                let c0 = vld1q_f32(rc_p.add((pad_nx - kx - 1) * 2));
                let c0_sw = vreinterpretq_f32_u64(vextq_u64(
                    vreinterpretq_u64_f32(c0),
                    vreinterpretq_u64_f32(c0),
                    1,
                ));
                let a = vmulq_f32(c0_sw, conj_sgn);
                let off = (kx - start_kx) * 2;
                let b = vld1q_f32(k_p.add(off));
                let b_re = vtrn1q_f32(b, b);
                let b_im = vmulq_f32(vtrn2q_f32(b, b), sgn);
                let prod = vfmaq_f32(vmulq_f32(a, b_re), vrev64q_f32(a), b_im);
                vst1q_f32(d_p.add(off), prod);
                kx += 2;
            }
        }
    }
    while kx < pad_nx {
        dst_tail[kx - start_kx] = r2c_conj[pad_nx - kx].conj() * kf_tail[kx - start_kx];
        kx += 1;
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
    let mut kx = start_kx;
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::{
            vextq_u64, vld1q_f32, vmulq_f32, vreinterpretq_f32_u64, vreinterpretq_u64_f32,
            vst1q_f32, vtrn1q_f32,
        };
        // SAFETY: `kx + 1 < pad_nx` ensures `pad_nx - kx - 1 ..= pad_nx - kx` in `ke_row`
        // and `kx - start_kx .. kx - start_kx + 2` in `dst_tail`/`gxy_tail` are in bounds.
        unsafe {
            let k_p = ke_row.as_ptr().cast::<f32>();
            let g_p = gxy_tail.as_ptr().cast::<f32>();
            let d_p = dst_tail.as_mut_ptr().cast::<f32>();
            while kx + 1 < pad_nx {
                let kp = vld1q_f32(k_p.add((pad_nx - kx - 1) * 2));
                let k_sw = vreinterpretq_f32_u64(vextq_u64(
                    vreinterpretq_u64_f32(kp),
                    vreinterpretq_u64_f32(kp),
                    1,
                ));
                let k_re = vtrn1q_f32(k_sw, k_sw);
                let off = (kx - start_kx) * 2;
                let g = vld1q_f32(g_p.add(off));
                vst1q_f32(d_p.add(off), vmulq_f32(g, k_re));
                kx += 2;
            }
        }
    }
    while kx < pad_nx {
        dst_tail[kx - start_kx] = gxy_tail[kx - start_kx].scale(ke_row[pad_nx - kx].re);
        kx += 1;
    }
}

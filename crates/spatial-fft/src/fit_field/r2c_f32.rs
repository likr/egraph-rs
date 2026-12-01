//! Paired-real `Complex32` 2D FFT field evaluation path for `FitField2d<f32>`.
//!
//! Packs particle charges `(1, qx + i * qy)`, radial kernels `(K_1 + i * K_2)`, and potentials
//! `(phi_0, phi_x + i * phi_y)` over `2*nx x 2*ny` zero-padded open-boundary grids using
//! [`Fft2dWorkspaceF32`], keeping `FitFieldStats` call counts (`5` KL-only / `8` fused) identical
//! to `FitField2d<f64>` while halving FFT memory and arithmetic width.

use egraph_core::{CoreResult, Scalar};

use crate::Complex32;
use crate::fft::Fft2dWorkspaceF32;
use crate::ibfft::IbFftGridSpec;

use super::FitField2d;
use super::kernels::eval_self_z_separable;
use super::types::{FitFieldOutput, FitFieldStats};

/// Lazy `Complex32` FFT state used exclusively when `FitField2d<S>` is instantiated with `S = f32`.
#[derive(Debug, Clone)]
pub(super) struct F32FieldState {
    pub(super) ws: Fft2dWorkspaceF32,
    grid_1_fft: Vec<Complex32>,
    grid_xy_fft: Vec<Complex32>,
    kernel_buf: Vec<Complex32>,
    conv_buf: Vec<Complex32>,
}

impl Default for F32FieldState {
    fn default() -> Self {
        Self {
            ws: Fft2dWorkspaceF32::new(),
            grid_1_fft: Vec::new(),
            grid_xy_fft: Vec::new(),
            kernel_buf: Vec::new(),
            conv_buf: Vec::new(),
        }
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
        let count_before = self.f32_state.ws.fft_2d_call_count();
        let Some(spec) = self
            .ibfft
            .prepare_g_dual_spec(xs, ys, "FitField2d::evaluate_xy")?
        else {
            return Ok(());
        };

        let pad_len = spec.pad_nx * spec.pad_ny;
        self.f32_state.grid_1_fft.resize(pad_len, Complex32::ZERO);
        self.f32_state.grid_1_fft.fill(Complex32::ZERO);
        self.f32_state.grid_xy_fft.resize(pad_len, Complex32::ZERO);
        self.f32_state.grid_xy_fft.fill(Complex32::ZERO);
        self.f32_state.kernel_buf.resize(pad_len, Complex32::ZERO);
        self.f32_state.conv_buf.resize(pad_len, Complex32::ZERO);

        self.ibfft.scatter_g_dual_f32(
            &spec,
            &mut self.f32_state.grid_1_fft,
            &mut self.f32_state.grid_xy_fft,
        );

        self.f32_state.ws.fft_2d_pruned_forward(
            &mut self.f32_state.grid_1_fft,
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

        // --- C1: Student-t KL repulsion (1 kernel FFT + 2 inverse FFTs) ---
        self.build_kl_kernel_fft_f32(&spec)?;
        let total_z = self.convolve_c1_f32(&spec)?;
        self.gather_and_assemble_kl_f32(&spec, total_z, out);

        let mut kernel_fwds = 1u64;
        let mut inv_ffts = 2u64;

        // --- C2: Entropy repulsion reusing the exact same particle forward FFTs ---
        if self.config.compute_entropy {
            self.build_entropy_kernel_fft_f32(&spec)?;
            self.convolve_c2_f32(&spec)?;
            self.gather_and_assemble_entropy_f32(&spec, out);
            kernel_fwds += 1;
            inv_ffts += 2;
        }

        let total_calls = self.f32_state.ws.fft_2d_call_count() - count_before;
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

    fn build_kl_kernel_fft_f32(&mut self, spec: &IbFftGridSpec) -> CoreResult<()> {
        let pad_nx = spec.pad_nx;
        let pad_ny = spec.pad_ny;
        let half_nx = pad_nx / 2;
        let half_ny = pad_ny / 2;
        let kernel = self.config.repulsion_kernel;
        let screen_inv_sq = kernel.screen_inv_sq(spec);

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
                self.f32_state.kernel_buf[row + u] = Complex32::new(k1 as f32, k2 as f32);
            }
        }
        self.f32_state
            .ws
            .fft_2d(&mut self.f32_state.kernel_buf, pad_nx, pad_ny, false)
    }

    fn convolve_c1_f32(&mut self, spec: &IbFftGridSpec) -> CoreResult<f64> {
        let pad_nx = spec.pad_nx;
        let pad_ny = spec.pad_ny;
        let nx = spec.nx;
        let ny = spec.ny;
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

        // 1) grid_1 * (FFT(K_1) + i FFT(K_2)) -> IFFT yields phi_1_z + i * phi_1_k2.
        for (dst, (&g1, &kf)) in self.f32_state.conv_buf.iter_mut().zip(
            self.f32_state
                .grid_1_fft
                .iter()
                .zip(self.f32_state.kernel_buf.iter()),
        ) {
            *dst = g1 * kf;
        }
        self.f32_state.ws.fft_2d_pruned_inverse(
            &mut self.f32_state.conv_buf,
            pad_nx,
            pad_ny,
            nx,
            ny,
        )?;

        let mut total_z = 0.0_f64;
        self.ibfft.gather_g_dual_re_im_f32(
            spec,
            &self.f32_state.conv_buf,
            |pos, p, acc_z, acc_k2| {
                let self_z = eval_self_z_separable(&p.wu, &p.wv, &k1_nonneg, stencil_len);
                total_z += (acc_z - self_z).max(0.0);
                self.phi_1_k2[pos] = acc_k2;
            },
        );

        // 2) (grid_x + i grid_y) * FFT(K_2) -> IFFT yields phi_x_k2 + i * phi_y_k2.
        for (dst, (&gxy, &kf)) in self.f32_state.conv_buf.iter_mut().zip(
            self.f32_state
                .grid_xy_fft
                .iter()
                .zip(self.f32_state.kernel_buf.iter()),
        ) {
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
            |pos, p, acc_x, acc_y| {
                let phi_1_k2 = self.phi_1_k2[pos];
                let mut fx = (p.qx * phi_1_k2 - acc_x) * inv_denom;
                let mut fy = (p.qy * phi_1_k2 - acc_y) * inv_denom;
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
                let idx = p.orig_idx as usize;
                out.kl_repulsion_x[idx] = S::from_f64(fx);
                out.kl_repulsion_y[idx] = S::from_f64(fy);
            },
        );
    }

    fn build_entropy_kernel_fft_f32(&mut self, spec: &IbFftGridSpec) -> CoreResult<()> {
        let eps_eff = self.config.epsilon_r + spec.softening_sq;
        let pad_nx = spec.pad_nx;
        let pad_ny = spec.pad_ny;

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
                self.f32_state.kernel_buf[row + u] =
                    Complex32::new((1.0 / (eps_eff + dx * dx + dy_sq)) as f32, 0.0);
            }
        }
        self.f32_state
            .ws
            .fft_2d(&mut self.f32_state.kernel_buf, pad_nx, pad_ny, false)
    }

    fn convolve_c2_f32(&mut self, spec: &IbFftGridSpec) -> CoreResult<()> {
        let pad_nx = spec.pad_nx;
        let pad_ny = spec.pad_ny;
        let nx = spec.nx;
        let ny = spec.ny;

        // 1) grid_1 * FFT(K_e) -> IFFT yields h_1.
        for (dst, (&g1, &kf)) in self.f32_state.conv_buf.iter_mut().zip(
            self.f32_state
                .grid_1_fft
                .iter()
                .zip(self.f32_state.kernel_buf.iter()),
        ) {
            *dst = g1.scale(kf.re);
        }
        self.f32_state.ws.fft_2d_pruned_inverse(
            &mut self.f32_state.conv_buf,
            pad_nx,
            pad_ny,
            nx,
            ny,
        )?;

        self.ibfft
            .gather_g_dual_re_f32(spec, &self.f32_state.conv_buf, |pos, _p, acc| {
                self.h1[pos] = acc;
            });

        // 2) (grid_x + i grid_y) * FFT(K_e) -> IFFT yields h_2 + i * h_3.
        for (dst, (&gxy, &kf)) in self.f32_state.conv_buf.iter_mut().zip(
            self.f32_state
                .grid_xy_fft
                .iter()
                .zip(self.f32_state.kernel_buf.iter()),
        ) {
            *dst = gxy.scale(kf.re);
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
            |pos, p, acc_2, acc_3| {
                let h1 = self.h1[pos];
                let idx = p.orig_idx as usize;
                out.entropy_repulsion_x[idx] = S::from_f64(p.qx * h1 - acc_2);
                out.entropy_repulsion_y[idx] = S::from_f64(p.qy * h1 - acc_3);
            },
        );
    }
}

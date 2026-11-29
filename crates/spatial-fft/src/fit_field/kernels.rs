use egraph_core::{CoreResult, Scalar};

use crate::fft::Complex64;
use crate::ibfft::{IbFftGridSpec, cell_grid_indices};

use super::FitField2d;
use super::types::FitFieldOutput;

/// Computes folded 1D stencil autocorrelation `A~(d)` for lags `d in 0..len`:
/// `A~(0) = sum_k w[k]^2`, `A~(d) = 2 * sum_k w[k] * w[k + d]` for `d >= 1`.
#[inline]
fn stencil_autocorr_1d(w: &[f64; 4], len: usize) -> [f64; 4] {
    let mut a = [0.0_f64; 4];
    let mut s0 = 0.0;
    for &wk in &w[..len] {
        s0 += wk * wk;
    }
    a[0] = s0;
    for d in 1..len {
        let mut s = 0.0;
        for k in 0..(len - d) {
            s += w[k] * w[k + d];
        }
        a[d] = 2.0 * s;
    }
    a
}

/// Evaluates the self-interaction contribution `self_z` in O(len^2) operations using
/// separability of the tensor-product stencil weights and even symmetry of `K_1(dx^2 + dy^2)`.
#[inline]
pub(super) fn eval_self_z_separable(
    wu: &[f64; 4],
    wv: &[f64; 4],
    k1_nonneg: &[[f64; 4]; 4],
    len: usize,
) -> f64 {
    let au = stencil_autocorr_1d(wu, len);
    let av = stencil_autocorr_1d(wv, len);
    let mut sum = 0.0;
    for du in 0..len {
        let aud = au[du];
        let mut inner = 0.0;
        for dv in 0..len {
            inner += av[dv] * k1_nonneg[du][dv];
        }
        sum += aud * inner;
    }
    sum
}

impl<S: Scalar> FitField2d<S> {
    pub(super) fn build_kl_kernel_fft(&mut self, spec: &IbFftGridSpec) -> CoreResult<()> {
        let pad_nx = spec.pad_nx;
        let pad_ny = spec.pad_ny;
        let half_nx = pad_nx / 2;
        let half_ny = pad_ny / 2;
        let kernel = self.config.repulsion_kernel;
        let screen_inv_sq = kernel.screen_inv_sq(spec);

        // Pack even real kernels K_1 + i * K_2 into one complex FFT:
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
                self.ibfft.kernel_buf[row + u] = Complex64::new(k1, k2);
            }
        }
        self.ws
            .fft_2d(&mut self.ibfft.kernel_buf, pad_nx, pad_ny, false)
    }

    pub(super) fn convolve_c1(&mut self, spec: &IbFftGridSpec) -> CoreResult<f64> {
        let pad_nx = spec.pad_nx;
        let pad_ny = spec.pad_ny;
        let nx = spec.nx;
        let ny = spec.ny;
        let order = spec.effective_order;
        let stencil_len = order.stencil_len();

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
        for (dst, (&g1, &kf)) in self.ibfft.conv_buf.iter_mut().zip(
            self.ibfft
                .grid_1_fft
                .iter()
                .zip(self.ibfft.kernel_buf.iter()),
        ) {
            *dst = g1 * kf;
        }
        self.ws
            .fft_2d_pruned_inverse(&mut self.ibfft.conv_buf, pad_nx, pad_ny, nx, ny)?;

        let mut total_z = 0.0_f64;
        for cell in &self.ibfft.active_cells {
            let (u_idx, v_idx, len) = cell_grid_indices(cell.u0, cell.v0, order);
            let mut tile_re = [[0.0_f64; 4]; 4];
            let mut tile_im = [[0.0_f64; 4]; 4];
            for k in 0..len {
                let row_off = v_idx[k] * pad_nx;
                for l in 0..len {
                    let val = self.ibfft.conv_buf[row_off + u_idx[l]];
                    tile_re[k][l] = val.re;
                    tile_im[k][l] = val.im;
                }
            }
            for pos in cell.start..cell.end {
                let p = &self.ibfft.binned[pos];
                let mut acc_z = 0.0;
                let mut acc_k2 = 0.0;
                for k in 0..len {
                    let mut rz = 0.0;
                    let mut rk2 = 0.0;
                    for l in 0..len {
                        rz += p.wu[l] * tile_re[k][l];
                        rk2 += p.wu[l] * tile_im[k][l];
                    }
                    acc_z += p.wv[k] * rz;
                    acc_k2 += p.wv[k] * rk2;
                }
                let self_z = eval_self_z_separable(&p.wu, &p.wv, &k1_nonneg, len);
                total_z += (acc_z - self_z).max(0.0);
                self.phi_1_k2[pos] = acc_k2;
            }
        }

        // 2) (grid_x + i grid_y) * FFT(K_2) -> IFFT yields phi_x_k2 + i * phi_y_k2.
        for (dst, (&gxy, &kf)) in self.ibfft.conv_buf.iter_mut().zip(
            self.ibfft
                .grid_xy_fft
                .iter()
                .zip(self.ibfft.kernel_buf.iter()),
        ) {
            *dst = gxy.scale(kf.im);
        }
        self.ws
            .fft_2d_pruned_inverse(&mut self.ibfft.conv_buf, pad_nx, pad_ny, nx, ny)?;

        Ok(total_z)
    }

    pub(super) fn gather_and_assemble_kl(
        &self,
        n: usize,
        spec: &IbFftGridSpec,
        total_z: f64,
        out: &mut FitFieldOutput<S>,
    ) {
        let order = spec.effective_order;
        let pad_nx = spec.pad_nx;

        // Accumulate raw unnormalized forces directly in output buffer before normalizing by total_z.
        for cell in &self.ibfft.active_cells {
            let (u_idx, v_idx, len) = cell_grid_indices(cell.u0, cell.v0, order);
            let mut tile_re = [[0.0_f64; 4]; 4];
            let mut tile_im = [[0.0_f64; 4]; 4];
            for k in 0..len {
                let row_off = v_idx[k] * pad_nx;
                for l in 0..len {
                    let val = self.ibfft.conv_buf[row_off + u_idx[l]];
                    tile_re[k][l] = val.re;
                    tile_im[k][l] = val.im;
                }
            }
            for pos in cell.start..cell.end {
                let p = &self.ibfft.binned[pos];
                let mut acc_x = 0.0;
                let mut acc_y = 0.0;
                for k in 0..len {
                    let mut rx = 0.0;
                    let mut ry = 0.0;
                    for l in 0..len {
                        rx += p.wu[l] * tile_re[k][l];
                        ry += p.wu[l] * tile_im[k][l];
                    }
                    acc_x += p.wv[k] * rx;
                    acc_y += p.wv[k] * ry;
                }
                let phi_1_k2 = self.phi_1_k2[pos];
                let idx = p.orig_idx as usize;
                out.kl_repulsion_x[idx] = S::from_f64(p.qx * phi_1_k2 - acc_x);
                out.kl_repulsion_y[idx] = S::from_f64(p.qy * phi_1_k2 - acc_y);
            }
        }

        let denom = total_z.max(1e-12);
        out.total_z = S::from_f64(denom);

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

    pub(super) fn build_entropy_kernel_fft(&mut self, spec: &IbFftGridSpec) -> CoreResult<()> {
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
                self.ibfft.kernel_buf[row + u] =
                    Complex64::new(1.0 / (eps_eff + dx * dx + dy_sq), 0.0);
            }
        }
        self.ws
            .fft_2d(&mut self.ibfft.kernel_buf, pad_nx, pad_ny, false)
    }

    pub(super) fn convolve_c2(&mut self, spec: &IbFftGridSpec) -> CoreResult<()> {
        let pad_nx = spec.pad_nx;
        let pad_ny = spec.pad_ny;
        let order = spec.effective_order;
        let nx = spec.nx;
        let ny = spec.ny;

        // 1) grid_1 * FFT(K_e) -> IFFT yields h_1.
        for (dst, (&g1, &kf)) in self.ibfft.conv_buf.iter_mut().zip(
            self.ibfft
                .grid_1_fft
                .iter()
                .zip(self.ibfft.kernel_buf.iter()),
        ) {
            *dst = g1.scale(kf.re);
        }
        self.ws
            .fft_2d_pruned_inverse(&mut self.ibfft.conv_buf, pad_nx, pad_ny, nx, ny)?;

        for cell in &self.ibfft.active_cells {
            let (u_idx, v_idx, len) = cell_grid_indices(cell.u0, cell.v0, order);
            let mut tile_re = [[0.0_f64; 4]; 4];
            for k in 0..len {
                let row_off = v_idx[k] * pad_nx;
                for l in 0..len {
                    tile_re[k][l] = self.ibfft.conv_buf[row_off + u_idx[l]].re;
                }
            }
            for pos in cell.start..cell.end {
                let p = &self.ibfft.binned[pos];
                let mut acc = 0.0;
                for k in 0..len {
                    let mut r = 0.0;
                    for l in 0..len {
                        r += p.wu[l] * tile_re[k][l];
                    }
                    acc += p.wv[k] * r;
                }
                self.h1[pos] = acc;
            }
        }

        // 2) (grid_x + i grid_y) * FFT(K_e) -> IFFT yields h_2 + i * h_3.
        for (dst, (&gxy, &kf)) in self.ibfft.conv_buf.iter_mut().zip(
            self.ibfft
                .grid_xy_fft
                .iter()
                .zip(self.ibfft.kernel_buf.iter()),
        ) {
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
        let order = spec.effective_order;
        let pad_nx = spec.pad_nx;
        for cell in &self.ibfft.active_cells {
            let (u_idx, v_idx, len) = cell_grid_indices(cell.u0, cell.v0, order);
            let mut tile_re = [[0.0_f64; 4]; 4];
            let mut tile_im = [[0.0_f64; 4]; 4];
            for k in 0..len {
                let row_off = v_idx[k] * pad_nx;
                for l in 0..len {
                    let val = self.ibfft.conv_buf[row_off + u_idx[l]];
                    tile_re[k][l] = val.re;
                    tile_im[k][l] = val.im;
                }
            }
            for pos in cell.start..cell.end {
                let p = &self.ibfft.binned[pos];
                let mut acc_2 = 0.0;
                let mut acc_3 = 0.0;
                for k in 0..len {
                    let mut r2 = 0.0;
                    let mut r3 = 0.0;
                    for l in 0..len {
                        r2 += p.wu[l] * tile_re[k][l];
                        r3 += p.wu[l] * tile_im[k][l];
                    }
                    acc_2 += p.wv[k] * r2;
                    acc_3 += p.wv[k] * r3;
                }
                let h1 = self.h1[pos];
                let idx = p.orig_idx as usize;
                out.entropy_repulsion_x[idx] = S::from_f64(p.qx * h1 - acc_2);
                out.entropy_repulsion_y[idx] = S::from_f64(p.qy * h1 - acc_3);
            }
        }
    }
}

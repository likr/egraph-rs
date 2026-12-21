use egraph_core::Scalar;

use crate::Complex64;

use super::IbFft2d;
use super::grid_spec::{CompactCubicParticleF64, IbFftGridSpec, cubic_weights};

#[inline(always)]
fn self_z_cubic_f64(wu: &[f64; 4], wv: &[f64; 4], k1_rows: &[[f64; 4]; 4]) -> f64 {
    let au0 = wu[0] * wu[0] + wu[1] * wu[1] + wu[2] * wu[2] + wu[3] * wu[3];
    let au1 = 2.0 * (wu[0] * wu[1] + wu[1] * wu[2] + wu[2] * wu[3]);
    let au2 = 2.0 * (wu[0] * wu[2] + wu[1] * wu[3]);
    let au3 = 2.0 * (wu[0] * wu[3]);
    let av0 = wv[0] * wv[0] + wv[1] * wv[1] + wv[2] * wv[2] + wv[3] * wv[3];
    let av1 = 2.0 * (wv[0] * wv[1] + wv[1] * wv[2] + wv[2] * wv[3]);
    let av2 = 2.0 * (wv[0] * wv[2] + wv[1] * wv[3]);
    let av3 = 2.0 * (wv[0] * wv[3]);
    let r0 = k1_rows[0][0] * av0 + k1_rows[0][1] * av1 + k1_rows[0][2] * av2 + k1_rows[0][3] * av3;
    let r1 = k1_rows[1][0] * av0 + k1_rows[1][1] * av1 + k1_rows[1][2] * av2 + k1_rows[1][3] * av3;
    let r2 = k1_rows[2][0] * av0 + k1_rows[2][1] * av1 + k1_rows[2][2] * av2 + k1_rows[2][3] * av3;
    let r3 = k1_rows[3][0] * av0 + k1_rows[3][1] * av1 + k1_rows[3][2] * av2 + k1_rows[3][3] * av3;
    au0 * r0 + au1 * r1 + au2 * r2 + au3 * r3
}

#[inline(always)]
fn read_cubic_real_row_f64(
    grid_r2c: &[Complex64],
    row: usize,
    u_start: usize,
    stride: usize,
) -> [f64; 4] {
    let base = row * stride;
    let c = base + (u_start >> 1);
    let s0 = grid_r2c[c];
    let s1 = grid_r2c[c + 1];
    if (u_start & 1) == 0 {
        [s0.re, s0.im, s1.re, s1.im]
    } else {
        let s2 = grid_r2c[c + 2];
        [s0.im, s1.re, s1.im, s2.re]
    }
}

impl<S: Scalar> IbFft2d<S> {
    pub(super) fn bin_particles_cubic_f64_pass1(
        &mut self,
        xs: &[S],
        ys: &[S],
        spec: &IbFftGridSpec,
        inv_hx: f64,
        inv_hy: f64,
    ) {
        let n = xs.len();
        if self.scratch_bins.len() != n {
            self.scratch_bins.resize(n, 0);
        }
        if self.scratch_cubic_f64.len() != n {
            self.scratch_cubic_f64
                .resize(n, CompactCubicParticleF64::default());
        }
        let scratch_bins = &mut self.scratch_bins[..n];
        let scratch_parts = &mut self.scratch_cubic_f64[..n];
        let origin_x = spec.center_x + spec.bbox_min_x;
        let origin_y = spec.center_y + spec.bbox_min_y;
        let nx = spec.nx;
        let nx_max = (nx as isize) - 3;
        let ny_max = (spec.ny as isize) - 3;
        assert!(
            xs.len() >= n
                && ys.len() >= n
                && nx_max >= 1
                && ny_max >= 1
                && nx * spec.ny <= self.bin_counts.len()
                && (nx * spec.ny).div_ceil(64) <= self.active_bits.len()
        );
        // SAFETY: Bounds `0..n` and `0..nx*ny` verified above; `1 <= u0 <= nx - 3`, `1 <= v0 <= ny - 3`.
        unsafe {
            for i in 0..n {
                let x = xs.get_unchecked(i).to_f64();
                let y = ys.get_unchecked(i).to_f64();
                let qx = x - spec.center_x;
                let qy = y - spec.center_y;
                let u_real = (x - origin_x) * inv_hx;
                let v_real = (y - origin_y) * inv_hy;
                let u0 = (u_real.floor() as isize).clamp(1, nx_max) as usize;
                let v0 = (v_real.floor() as isize).clamp(1, ny_max) as usize;
                let tu = (u_real - (u0 as f64)).clamp(0.0, 1.0);
                let tv = (v_real - (v0 as f64)).clamp(0.0, 1.0);
                let bin = v0 * nx + u0;
                *self.bin_counts.get_unchecked_mut(bin) += 1;
                *self.active_bits.get_unchecked_mut(bin >> 6) |= 1u64 << (bin & 63);
                *scratch_bins.get_unchecked_mut(i) = bin as u32;
                *scratch_parts.get_unchecked_mut(i) = CompactCubicParticleF64 {
                    qx,
                    qy,
                    tu,
                    tv,
                    orig_idx: i as u32,
                };
            }
        }
    }

    pub(super) fn scatter_g_dual_cubic_f64_direct(
        &self,
        spec: &IbFftGridSpec,
        grid_1_r2c: &mut [Complex64],
        grid_xy: &mut [Complex64],
    ) {
        let pad_nx = spec.pad_nx;
        let r2c_stride = pad_nx / 2 + 1;
        for cell in &self.active_cells {
            let u_start = cell.u0 - 1;
            let v_start = cell.v0 - 1;
            let mut l1 = [[0.0_f64; 4]; 4];
            let mut lx = [[0.0_f64; 4]; 4];
            let mut ly = [[0.0_f64; 4]; 4];
            for p in &self.binned_cubic_f64[cell.start..cell.end] {
                let wu = cubic_weights(p.tu);
                let wv = cubic_weights(p.tv);
                for k in 0..4 {
                    let wvk = wv[k];
                    for l in 0..4 {
                        let w = wvk * wu[l];
                        l1[k][l] += w;
                        lx[k][l] += w * p.qx;
                        ly[k][l] += w * p.qy;
                    }
                }
            }
            let even_u = (u_start & 1) == 0;
            let c0 = u_start >> 1;
            for k in 0..4 {
                let v = v_start + k;
                let r_base = v * r2c_stride + c0;
                if even_u {
                    grid_1_r2c[r_base].re += l1[k][0];
                    grid_1_r2c[r_base].im += l1[k][1];
                    grid_1_r2c[r_base + 1].re += l1[k][2];
                    grid_1_r2c[r_base + 1].im += l1[k][3];
                } else {
                    grid_1_r2c[r_base].im += l1[k][0];
                    grid_1_r2c[r_base + 1].re += l1[k][1];
                    grid_1_r2c[r_base + 1].im += l1[k][2];
                    grid_1_r2c[r_base + 2].re += l1[k][3];
                }
                let g_base = v * pad_nx + u_start;
                for l in 0..4 {
                    grid_xy[g_base + l].re += lx[k][l];
                    grid_xy[g_base + l].im += ly[k][l];
                }
            }
        }
    }

    pub(crate) fn gather_c1_cubic_f64(
        &self,
        spec: &IbFftGridSpec,
        grid: &[Complex64],
        k1_nonneg: &[[f64; 4]; 4],
        k2_nonneg: &[[f64; 4]; 4],
        phi_1_k2: &mut [f64],
    ) -> (f64, f64) {
        let pad_nx = spec.pad_nx;
        let mut total_z = 0.0_f64;
        let mut total_z2 = 0.0_f64;
        for cell in &self.active_cells {
            let u_start = cell.u0 - 1;
            let v_start = cell.v0 - 1;
            let slice = &self.binned_cubic_f64[cell.start..cell.end];
            let dst = &mut phi_1_k2[cell.start..cell.end];
            let mut tile_re = [[0.0_f64; 4]; 4];
            let mut tile_im = [[0.0_f64; 4]; 4];
            for k in 0..4 {
                let row_off = (v_start + k) * pad_nx + u_start;
                for l in 0..4 {
                    let val = grid[row_off + l];
                    tile_re[k][l] = val.re;
                    tile_im[k][l] = val.im;
                }
            }
            for (p, out) in slice.iter().zip(dst.iter_mut()) {
                let wu = cubic_weights(p.tu);
                let wv = cubic_weights(p.tv);
                let (mut az, mut ak2) = (0.0_f64, 0.0_f64);
                for k in 0..4 {
                    let (mut rz, mut rk2) = (0.0_f64, 0.0_f64);
                    for l in 0..4 {
                        rz += wu[l] * tile_re[k][l];
                        rk2 += wu[l] * tile_im[k][l];
                    }
                    az += wv[k] * rz;
                    ak2 += wv[k] * rk2;
                }
                let sz = self_z_cubic_f64(&wu, &wv, k1_nonneg);
                let sz2 = self_z_cubic_f64(&wu, &wv, k2_nonneg);
                total_z += (az - sz).max(0.0);
                total_z2 += (ak2 - sz2).max(0.0);
                *out = ak2;
            }
        }
        (total_z, total_z2)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn assemble_kl_cubic_f64(
        &self,
        spec: &IbFftGridSpec,
        grid: &[Complex64],
        phi_1_k2: &[f64],
        inv_denom: f64,
        max_norm: f64,
        out_x: &mut [S],
        out_y: &mut [S],
    ) {
        let pad_nx = spec.pad_nx;
        let max_norm_sq = max_norm * max_norm;
        for cell in &self.active_cells {
            let u_start = cell.u0 - 1;
            let v_start = cell.v0 - 1;
            let slice = &self.binned_cubic_f64[cell.start..cell.end];
            let phi_slice = &phi_1_k2[cell.start..cell.end];
            let mut tile_re = [[0.0_f64; 4]; 4];
            let mut tile_im = [[0.0_f64; 4]; 4];
            for k in 0..4 {
                let row_off = (v_start + k) * pad_nx + u_start;
                for l in 0..4 {
                    let val = grid[row_off + l];
                    tile_re[k][l] = val.re;
                    tile_im[k][l] = val.im;
                }
            }
            for (p, &k2) in slice.iter().zip(phi_slice.iter()) {
                let wu = cubic_weights(p.tu);
                let wv = cubic_weights(p.tv);
                let (mut ax, mut ay) = (0.0_f64, 0.0_f64);
                for k in 0..4 {
                    let (mut rx, mut ry) = (0.0_f64, 0.0_f64);
                    for l in 0..4 {
                        rx += wu[l] * tile_re[k][l];
                        ry += wu[l] * tile_im[k][l];
                    }
                    ax += wv[k] * rx;
                    ay += wv[k] * ry;
                }
                let mut fx = (p.qx * k2 - ax) * inv_denom;
                let mut fy = (p.qy * k2 - ay) * inv_denom;
                let n2 = fx * fx + fy * fy;
                if !n2.is_finite() || n2 > max_norm_sq {
                    let norm = if n2.is_finite() {
                        n2.sqrt()
                    } else {
                        fx.hypot(fy)
                    };
                    if norm > max_norm {
                        let s = max_norm / norm;
                        fx *= s;
                        fy *= s;
                    }
                }
                let idx = p.orig_idx as usize;
                out_x[idx] = S::from_f64(fx);
                out_y[idx] = S::from_f64(fy);
            }
        }
    }

    pub(crate) fn gather_r2c_real_cubic_f64(
        &self,
        spec: &IbFftGridSpec,
        grid_r2c: &[Complex64],
        h1: &mut [f64],
    ) {
        let stride = spec.pad_nx / 2 + 1;
        for cell in &self.active_cells {
            let u_start = cell.u0 - 1;
            let v_start = cell.v0 - 1;
            let slice = &self.binned_cubic_f64[cell.start..cell.end];
            let dst = &mut h1[cell.start..cell.end];
            let tile = [
                read_cubic_real_row_f64(grid_r2c, v_start, u_start, stride),
                read_cubic_real_row_f64(grid_r2c, v_start + 1, u_start, stride),
                read_cubic_real_row_f64(grid_r2c, v_start + 2, u_start, stride),
                read_cubic_real_row_f64(grid_r2c, v_start + 3, u_start, stride),
            ];
            for (p, out) in slice.iter().zip(dst.iter_mut()) {
                let wu = cubic_weights(p.tu);
                let wv = cubic_weights(p.tv);
                let mut acc = 0.0_f64;
                for k in 0..4 {
                    let mut r = 0.0_f64;
                    for l in 0..4 {
                        r += wu[l] * tile[k][l];
                    }
                    acc += wv[k] * r;
                }
                *out = acc;
            }
        }
    }

    pub(crate) fn assemble_entropy_cubic_f64(
        &self,
        spec: &IbFftGridSpec,
        grid: &[Complex64],
        h1: &[f64],
        out_x: &mut [S],
        out_y: &mut [S],
    ) {
        let pad_nx = spec.pad_nx;
        for cell in &self.active_cells {
            let u_start = cell.u0 - 1;
            let v_start = cell.v0 - 1;
            let slice = &self.binned_cubic_f64[cell.start..cell.end];
            let h1_slice = &h1[cell.start..cell.end];
            let mut tile_re = [[0.0_f64; 4]; 4];
            let mut tile_im = [[0.0_f64; 4]; 4];
            for k in 0..4 {
                let row_off = (v_start + k) * pad_nx + u_start;
                for l in 0..4 {
                    let val = grid[row_off + l];
                    tile_re[k][l] = val.re;
                    tile_im[k][l] = val.im;
                }
            }
            for (p, &hv) in slice.iter().zip(h1_slice.iter()) {
                let wu = cubic_weights(p.tu);
                let wv = cubic_weights(p.tv);
                let (mut ax, mut ay) = (0.0_f64, 0.0_f64);
                for k in 0..4 {
                    let (mut rx, mut ry) = (0.0_f64, 0.0_f64);
                    for l in 0..4 {
                        rx += wu[l] * tile_re[k][l];
                        ry += wu[l] * tile_im[k][l];
                    }
                    ax += wv[k] * rx;
                    ay += wv[k] * ry;
                }
                let idx = p.orig_idx as usize;
                out_x[idx] = S::from_f64(p.qx * hv - ax);
                out_y[idx] = S::from_f64(p.qy * hv - ay);
            }
        }
    }
}

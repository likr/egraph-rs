use egraph_core::Scalar;

use crate::Complex64;

use super::IbFft2d;
use super::config::InterpolationOrder;
use super::grid_spec::{
    BilinearCoeffsF64, CompactBinnedParticleF64, IbFftGridSpec, eval_self_z_bilinear_hoisted_f64,
};

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn store_kl_force_f64<S: Scalar>(
    p: &CompactBinnedParticleF64,
    phi_k2: f64,
    acc_x: f64,
    acc_y: f64,
    inv_denom: f64,
    max_norm: f64,
    max_norm_sq: f64,
    out_x: &mut [S],
    out_y: &mut [S],
) {
    let mut fx = (p.qx * phi_k2 - acc_x) * inv_denom;
    let mut fy = (p.qy * phi_k2 - acc_y) * inv_denom;
    let n2 = fx * fx + fy * fy;
    if !n2.is_finite() || n2 > max_norm_sq {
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
    }
    let idx = p.orig_idx as usize;
    out_x[idx] = S::from_f64(fx);
    out_y[idx] = S::from_f64(fy);
}

#[inline]
fn scatter_g_dual_cell_sums_f64(
    slice: &[CompactBinnedParticleF64],
) -> (f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64) {
    let (mut s_wu, mut s_wv, mut s_wuv) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut s_x, mut s_x_wu, mut s_x_wv, mut s_x_wuv) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut s_y, mut s_y_wu, mut s_y_wv, mut s_y_wuv) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for p in slice {
        let (wu0, wv0, qx, qy) = (p.wu0, p.wv0, p.qx, p.qy);
        let wuv = wu0 * wv0;
        s_wu += wu0;
        s_wv += wv0;
        s_wuv += wuv;
        s_x += qx;
        s_x_wu += qx * wu0;
        s_x_wv += qx * wv0;
        s_x_wuv += qx * wuv;
        s_y += qy;
        s_y_wu += qy * wu0;
        s_y_wv += qy * wv0;
        s_y_wuv += qy * wuv;
    }
    (
        s_wu, s_wv, s_wuv, s_x, s_x_wu, s_x_wv, s_x_wuv, s_y, s_y_wu, s_y_wv, s_y_wuv,
    )
}

impl<S: Scalar> IbFft2d<S> {
    pub(super) fn bin_particles_bilinear_f64_pass1(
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
        if self.scratch_bilinear_f64.len() != n {
            self.scratch_bilinear_f64
                .resize(n, CompactBinnedParticleF64::default());
        }
        let scratch_bins = &mut self.scratch_bins[..n];
        let scratch_parts = &mut self.scratch_bilinear_f64[..n];
        let origin_x = spec.center_x + spec.bbox_min_x;
        let origin_y = spec.center_y + spec.bbox_min_y;
        let nx = spec.nx;
        let nx_max = (nx as isize) - 2;
        let ny_max = (spec.ny as isize) - 2;
        assert!(
            xs.len() >= n
                && ys.len() >= n
                && nx_max >= 0
                && ny_max >= 0
                && nx * spec.ny <= self.bin_counts.len()
                && (nx * spec.ny).div_ceil(64) <= self.active_bits.len()
        );
        // SAFETY: Bounds `0..n` and `0..nx*ny` verified above; `u0 <= nx - 2` and `v0 <= ny - 2`.
        unsafe {
            for i in 0..n {
                let x = xs.get_unchecked(i).to_f64();
                let y = ys.get_unchecked(i).to_f64();
                let qx = x - spec.center_x;
                let qy = y - spec.center_y;
                let u_real = (x - origin_x) * inv_hx;
                let v_real = (y - origin_y) * inv_hy;
                let u0 = (u_real.floor() as isize).clamp(0, nx_max) as usize;
                let v0 = (v_real.floor() as isize).clamp(0, ny_max) as usize;
                let wu0 = 1.0 - (u_real - (u0 as f64)).clamp(0.0, 1.0);
                let wv0 = 1.0 - (v_real - (v0 as f64)).clamp(0.0, 1.0);
                let bin = v0 * nx + u0;
                *self.bin_counts.get_unchecked_mut(bin) += 1;
                *self.active_bits.get_unchecked_mut(bin >> 6) |= 1u64 << (bin & 63);
                *scratch_bins.get_unchecked_mut(i) = bin as u32;
                *scratch_parts.get_unchecked_mut(i) = CompactBinnedParticleF64 {
                    qx,
                    qy,
                    wu0,
                    wv0,
                    orig_idx: i as u32,
                };
            }
        }
    }

    pub(crate) fn scatter_g_dual_r2c_f64(
        &self,
        spec: &IbFftGridSpec,
        grid_1_r2c: &mut [Complex64],
        grid_xy: &mut [Complex64],
    ) {
        if matches!(spec.order, InterpolationOrder::Cubic) && !self.binned_cubic_f64.is_empty() {
            self.scatter_g_dual_cubic_f64_direct(spec, grid_1_r2c, grid_xy);
            return;
        }
        let pad_nx = spec.pad_nx;
        let r2c_stride = pad_nx / 2 + 1;
        for cell in &self.active_cells {
            let u0 = cell.u0;
            let v0 = cell.v0;
            let slice = &self.binned_bilinear_f64[cell.start..cell.end];
            let s_1 = slice.len() as f64;
            let (s_wu, s_wv, s_wuv, s_x, s_x_wu, s_x_wv, s_x_wuv, s_y, s_y_wu, s_y_wv, s_y_wuv) =
                scatter_g_dual_cell_sums_f64(slice);
            let (l00, l01, l10, l11) =
                (s_wuv, s_wv - s_wuv, s_wu - s_wuv, s_1 - s_wu - s_wv + s_wuv);
            let (lx00, lx01, lx10, lx11) = (
                s_x_wuv,
                s_x_wv - s_x_wuv,
                s_x_wu - s_x_wuv,
                s_x - s_x_wu - s_x_wv + s_x_wuv,
            );
            let (ly00, ly01, ly10, ly11) = (
                s_y_wuv,
                s_y_wv - s_y_wuv,
                s_y_wu - s_y_wuv,
                s_y - s_y_wu - s_y_wv + s_y_wuv,
            );
            let r0 = v0 * r2c_stride + (u0 >> 1);
            let r1 = r0 + r2c_stride;
            if (u0 & 1) == 0 {
                grid_1_r2c[r0].re += l00;
                grid_1_r2c[r0].im += l01;
                grid_1_r2c[r1].re += l10;
                grid_1_r2c[r1].im += l11;
            } else {
                grid_1_r2c[r0].im += l00;
                grid_1_r2c[r0 + 1].re += l01;
                grid_1_r2c[r1].im += l10;
                grid_1_r2c[r1 + 1].re += l11;
            }
            let c0 = v0 * pad_nx + u0;
            let c1 = c0 + pad_nx;
            grid_xy[c0].re += lx00;
            grid_xy[c0].im += ly00;
            grid_xy[c0 + 1].re += lx01;
            grid_xy[c0 + 1].im += ly01;
            grid_xy[c1].re += lx10;
            grid_xy[c1].im += ly10;
            grid_xy[c1 + 1].re += lx11;
            grid_xy[c1 + 1].im += ly11;
        }
    }

    pub(crate) fn gather_c1_bilinear_f64(
        &self,
        spec: &IbFftGridSpec,
        grid: &[Complex64],
        k1_nonneg: &[[f64; 4]; 4],
        k2_nonneg: &[[f64; 4]; 4],
        phi_1_k2: &mut [f64],
    ) -> (f64, f64) {
        let pad_nx = spec.pad_nx;
        let k1_self = BilinearCoeffsF64::new(
            k1_nonneg[1][1],
            k1_nonneg[0][1],
            k1_nonneg[1][0],
            k1_nonneg[0][0],
        );
        let k2_self = BilinearCoeffsF64::new(
            k2_nonneg[1][1],
            k2_nonneg[0][1],
            k2_nonneg[1][0],
            k2_nonneg[0][0],
        );
        let mut total_z = 0.0_f64;
        let mut total_z2 = 0.0_f64;
        for cell in &self.active_cells {
            let (coeff_re, coeff_im) =
                BilinearCoeffsF64::from_complex_grid(grid, cell.u0, cell.v0, pad_nx);
            let slice = &self.binned_bilinear_f64[cell.start..cell.end];
            let dst = &mut phi_1_k2[cell.start..cell.end];
            for (p, out_k2) in slice.iter().zip(dst.iter_mut()) {
                let wu0 = p.wu0;
                let wv0 = p.wv0;
                let acc_z = coeff_re.eval(wu0, wv0);
                let acc_k2 = coeff_im.eval(wu0, wv0);
                let self_z = eval_self_z_bilinear_hoisted_f64(wu0, wv0, k1_self);
                let self_z2 = eval_self_z_bilinear_hoisted_f64(wu0, wv0, k2_self);
                total_z += (acc_z - self_z).max(0.0);
                total_z2 += (acc_k2 - self_z2).max(0.0);
                *out_k2 = acc_k2;
            }
        }
        (total_z, total_z2)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn assemble_kl_bilinear_f64(
        &self,
        spec: &IbFftGridSpec,
        grid: &[Complex64],
        phi_1_k2: &[f64],
        inv_denom: f64,
        max_norm: f64,
        out_x: &mut [S],
        out_y: &mut [S],
    ) {
        assert!(out_x.len() >= self.num_points && out_y.len() >= self.num_points);
        let pad_nx = spec.pad_nx;
        let max_norm_sq = max_norm * max_norm;
        for cell in &self.active_cells {
            let (coeff_re, coeff_im) =
                BilinearCoeffsF64::from_complex_grid(grid, cell.u0, cell.v0, pad_nx);
            let slice = &self.binned_bilinear_f64[cell.start..cell.end];
            let phi_slice = &phi_1_k2[cell.start..cell.end];
            for (p, &phi_k2) in slice.iter().zip(phi_slice.iter()) {
                store_kl_force_f64(
                    p,
                    phi_k2,
                    coeff_re.eval(p.wu0, p.wv0),
                    coeff_im.eval(p.wu0, p.wv0),
                    inv_denom,
                    max_norm,
                    max_norm_sq,
                    out_x,
                    out_y,
                );
            }
        }
    }

    pub(crate) fn gather_r2c_real_bilinear_f64(
        &self,
        spec: &IbFftGridSpec,
        grid_r2c: &[Complex64],
        h1: &mut [f64],
    ) {
        let stride = spec.pad_nx / 2 + 1;
        for cell in &self.active_cells {
            let c_re = BilinearCoeffsF64::from_real_grid(grid_r2c, cell.u0, cell.v0, stride);
            let slice = &self.binned_bilinear_f64[cell.start..cell.end];
            let dst = &mut h1[cell.start..cell.end];
            for (p, out) in slice.iter().zip(dst.iter_mut()) {
                *out = c_re.eval(p.wu0, p.wv0);
            }
        }
    }

    pub(crate) fn assemble_entropy_bilinear_f64(
        &self,
        spec: &IbFftGridSpec,
        grid: &[Complex64],
        h1: &[f64],
        out_x: &mut [S],
        out_y: &mut [S],
    ) {
        assert!(out_x.len() >= self.num_points && out_y.len() >= self.num_points);
        let pad_nx = spec.pad_nx;
        for cell in &self.active_cells {
            let (coeff_re, coeff_im) =
                BilinearCoeffsF64::from_complex_grid(grid, cell.u0, cell.v0, pad_nx);
            let slice = &self.binned_bilinear_f64[cell.start..cell.end];
            let h1_slice = &h1[cell.start..cell.end];
            for (p, &h1_val) in slice.iter().zip(h1_slice.iter()) {
                let acc_2 = coeff_re.eval(p.wu0, p.wv0);
                let acc_3 = coeff_im.eval(p.wu0, p.wv0);
                let idx = p.orig_idx as usize;
                out_x[idx] = S::from_f64(p.qx * h1_val - acc_2);
                out_y[idx] = S::from_f64(p.qy * h1_val - acc_3);
            }
        }
    }
}

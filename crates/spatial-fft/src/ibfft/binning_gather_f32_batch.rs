use egraph_core::Scalar;

use crate::Complex32;

use super::IbFft2d;
use super::grid_spec::{
    BilinearCoeffsF32, CompactBinnedParticleF32, IbFftGridSpec, eval_self_z_bilinear_hoisted_f32,
};

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn store_kl_force<S: Scalar>(
    p: &CompactBinnedParticleF32,
    phi_k2: f64,
    acc_x: f64,
    acc_y: f64,
    inv_denom: f64,
    max_norm: f64,
    max_norm_sq: f64,
    out_x: &mut [S],
    out_y: &mut [S],
) {
    let mut fx = (f64::from(p.qx) * phi_k2 - acc_x) * inv_denom;
    let mut fy = (f64::from(p.qy) * phi_k2 - acc_y) * inv_denom;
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

impl<S: Scalar> IbFft2d<S> {
    /// Vectorizable batch C1 gather for bilinear `f32` bins, returning `(total_z, total_z2)` and
    /// filling `phi_1_k2[..n]`.
    pub(crate) fn gather_c1_bilinear_f32(
        &self,
        spec: &IbFftGridSpec,
        grid: &[Complex32],
        k1_nonneg: &[[f64; 4]; 4],
        k2_nonneg: &[[f64; 4]; 4],
        phi_1_k2: &mut [f32],
    ) -> (f64, f64) {
        let pad_nx = spec.pad_nx;
        let k1_self = BilinearCoeffsF32::new(
            k1_nonneg[1][1] as f32,
            k1_nonneg[0][1] as f32,
            k1_nonneg[1][0] as f32,
            k1_nonneg[0][0] as f32,
        );
        let k2_self = BilinearCoeffsF32::new(
            k2_nonneg[1][1] as f32,
            k2_nonneg[0][1] as f32,
            k2_nonneg[1][0] as f32,
            k2_nonneg[0][0] as f32,
        );
        let mut total_z = 0.0_f64;
        let mut total_z2 = 0.0_f64;
        for cell in &self.active_cells {
            let (coeff_re, coeff_im) =
                BilinearCoeffsF32::from_complex_grid(grid, cell.u0, cell.v0, pad_nx);
            let slice = &self.binned_bilinear_f32[cell.start..cell.end];
            let dst = &mut phi_1_k2[cell.start..cell.end];
            for (p, out_k2) in slice.iter().zip(dst.iter_mut()) {
                let wu0 = p.wu0;
                let wv0 = p.wv0;
                let acc_z = coeff_re.eval(wu0, wv0);
                let acc_k2 = coeff_im.eval(wu0, wv0);
                let self_z = eval_self_z_bilinear_hoisted_f32(wu0, wv0, k1_self);
                let self_z2 = eval_self_z_bilinear_hoisted_f32(wu0, wv0, k2_self);
                total_z += (acc_z - self_z).max(0.0);
                total_z2 += (acc_k2 - self_z2).max(0.0);
                *out_k2 = acc_k2 as f32;
            }
        }
        (total_z, total_z2)
    }

    /// Direct bilinear `f32` KL force assembly avoiding closure dispatch.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn assemble_kl_bilinear_f32(
        &self,
        spec: &IbFftGridSpec,
        grid: &[Complex32],
        phi_1_k2: &[f32],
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
                BilinearCoeffsF32::from_complex_grid(grid, cell.u0, cell.v0, pad_nx);
            let slice = &self.binned_bilinear_f32[cell.start..cell.end];
            let phi_slice = &phi_1_k2[cell.start..cell.end];
            for (p, &phi_k2) in slice.iter().zip(phi_slice.iter()) {
                store_kl_force(
                    p,
                    f64::from(phi_k2),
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

    /// Direct bilinear `f32` C2 `h_1` gather from packed R2C output.
    pub(crate) fn gather_r2c_real_bilinear_f32(
        &self,
        spec: &IbFftGridSpec,
        grid_r2c: &[Complex32],
        h1: &mut [f32],
    ) {
        let stride = spec.pad_nx / 2 + 1;
        for cell in &self.active_cells {
            let c_re = BilinearCoeffsF32::from_real_grid(grid_r2c, cell.u0, cell.v0, stride);
            let slice = &self.binned_bilinear_f32[cell.start..cell.end];
            let dst = &mut h1[cell.start..cell.end];
            for (p, out) in slice.iter().zip(dst.iter_mut()) {
                *out = c_re.eval(p.wu0, p.wv0) as f32;
            }
        }
    }

    /// Direct bilinear `f32` entropy force assembly avoiding closure dispatch.
    pub(crate) fn assemble_entropy_bilinear_f32(
        &self,
        spec: &IbFftGridSpec,
        grid: &[Complex32],
        h1: &[f32],
        out_x: &mut [S],
        out_y: &mut [S],
    ) {
        assert!(out_x.len() >= self.num_points && out_y.len() >= self.num_points);
        let pad_nx = spec.pad_nx;
        for cell in &self.active_cells {
            let (coeff_re, coeff_im) =
                BilinearCoeffsF32::from_complex_grid(grid, cell.u0, cell.v0, pad_nx);
            let slice = &self.binned_bilinear_f32[cell.start..cell.end];
            let h1_slice = &h1[cell.start..cell.end];
            for (p, &h1_val) in slice.iter().zip(h1_slice.iter()) {
                let acc_2 = coeff_re.eval(p.wu0, p.wv0);
                let acc_3 = coeff_im.eval(p.wu0, p.wv0);
                let idx = p.orig_idx as usize;
                out_x[idx] = S::from_f64(f64::from(p.qx) * f64::from(h1_val) - acc_2);
                out_y[idx] = S::from_f64(f64::from(p.qy) * f64::from(h1_val) - acc_3);
            }
        }
    }
}

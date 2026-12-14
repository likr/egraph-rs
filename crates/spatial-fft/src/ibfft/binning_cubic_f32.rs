use egraph_core::Scalar;

use crate::Complex32;

use super::IbFft2d;
use super::grid_spec::{CompactCubicParticleF32, IbFftGridSpec};

#[inline(always)]
pub(super) fn cubic_weights_f32(t: f32) -> [f32; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        0.5 * (t3 - t2),
    ]
}

impl<S: Scalar> IbFft2d<S> {
    pub(super) fn bin_particles_cubic_f32_pass1(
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
        if self.scratch_cubic_f32.len() != n {
            self.scratch_cubic_f32
                .resize(n, CompactCubicParticleF32::default());
        }
        let scratch_bins = &mut self.scratch_bins[..n];
        let scratch_parts = &mut self.scratch_cubic_f32[..n];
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
                let tu = (u_real - (u0 as f64)).clamp(0.0, 1.0) as f32;
                let tv = (v_real - (v0 as f64)).clamp(0.0, 1.0) as f32;
                let bin = v0 * nx + u0;
                *self.bin_counts.get_unchecked_mut(bin) += 1;
                *self.active_bits.get_unchecked_mut(bin >> 6) |= 1u64 << (bin & 63);
                *scratch_bins.get_unchecked_mut(i) = bin as u32;
                *scratch_parts.get_unchecked_mut(i) = CompactCubicParticleF32 {
                    qx: qx as f32,
                    qy: qy as f32,
                    tu,
                    tv,
                    orig_idx: i as u32,
                };
            }
        }
    }

    pub(super) fn scatter_g_dual_cubic_f32_direct(
        &self,
        spec: &IbFftGridSpec,
        grid_1_r2c: &mut [Complex32],
        grid_xy: &mut [Complex32],
    ) {
        let pad_nx = spec.pad_nx;
        let r2c_stride = pad_nx / 2 + 1;
        for cell in &self.active_cells {
            let u_start = cell.u0 - 1;
            let v_start = cell.v0 - 1;
            let mut l1 = [[0.0_f32; 4]; 4];
            let mut lx = [[0.0_f32; 4]; 4];
            let mut ly = [[0.0_f32; 4]; 4];
            for p in &self.binned_cubic_f32[cell.start..cell.end] {
                let wu = cubic_weights_f32(p.tu);
                let wv = cubic_weights_f32(p.tv);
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
            for k in 0..4 {
                let v = v_start + k;
                for l in 0..4 {
                    let u = u_start + l;
                    let slot = &mut grid_1_r2c[v * r2c_stride + (u >> 1)];
                    if (u & 1) == 0 {
                        slot.re += l1[k][l];
                    } else {
                        slot.im += l1[k][l];
                    }
                    let dst = &mut grid_xy[v * pad_nx + u];
                    dst.re += lx[k][l];
                    dst.im += ly[k][l];
                }
            }
        }
    }
}

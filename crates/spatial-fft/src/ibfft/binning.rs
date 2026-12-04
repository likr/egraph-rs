use std::any::TypeId;

use egraph_core::Scalar;

use crate::Complex32;

use super::IbFft2d;
use super::config::{
    BinnedParticle, CompactBinnedParticleF32, CompactBinnedParticleF64, DualCell, IbFftGridSpec,
    InterpolationOrder, bilinear_axis, cell_grid_indices, cell_origin_axis, stencil_axis,
};

impl<S: Scalar> IbFft2d<S> {
    pub(crate) fn bin_particles_g_dual(&mut self, xs: &[S], ys: &[S], spec: &IbFftGridSpec) {
        let n = xs.len();
        let grid_cells = spec.nx * spec.ny;
        if self.bin_counts.len() < grid_cells {
            self.bin_counts.resize(grid_cells, 0);
            self.bin_dense.resize(grid_cells, 0);
        }

        self.active_bin_ids.clear();

        let inv_hx = 1.0 / spec.hx;
        let inv_hy = 1.0 / spec.hy;
        let order = spec.effective_order;

        // Pass 1: count active cells using cell origins only (no particle writes yet).
        for i in 0..n {
            let qx = xs[i].to_f64() - spec.center_x;
            let qy = ys[i].to_f64() - spec.center_y;
            let u_real = (qx - spec.bbox_min_x) * inv_hx;
            let v_real = (qy - spec.bbox_min_y) * inv_hy;
            let u0 = cell_origin_axis(u_real, spec.nx, order);
            let v0 = cell_origin_axis(v_real, spec.ny, order);
            let bin = v0 * spec.nx + u0;
            if self.bin_counts[bin] == 0 {
                self.active_bin_ids.push(bin);
            }
            self.bin_counts[bin] += 1;
        }

        // Deterministic row-major order over active G_dual cells.
        self.active_bin_ids.sort_unstable();
        let num_active = self.active_bin_ids.len();
        self.active_cells.clear();
        self.active_cells.reserve(num_active);
        self.active_cursors.clear();
        self.active_cursors.reserve(num_active);

        let mut offset = 0usize;
        for (dense, &bin) in self.active_bin_ids.iter().enumerate() {
            let count = self.bin_counts[bin] as usize;
            self.bin_dense[bin] = dense as u32;
            self.active_cells.push(DualCell {
                u0: bin % spec.nx,
                v0: bin / spec.nx,
                start: offset,
                end: offset + count,
            });
            self.active_cursors.push(offset);
            offset += count;
        }

        // Pass 2: compute 1D stencil weights once per axis and scatter particles into cell order.
        match order {
            InterpolationOrder::Bilinear if TypeId::of::<S>() == TypeId::of::<f32>() => {
                self.binned.clear();
                self.binned_bilinear_f64.clear();
                self.binned_bilinear_f32
                    .resize(n, CompactBinnedParticleF32::default());
                for i in 0..n {
                    let qx = xs[i].to_f64() - spec.center_x;
                    let qy = ys[i].to_f64() - spec.center_y;
                    let u_real = (qx - spec.bbox_min_x) * inv_hx;
                    let v_real = (qy - spec.bbox_min_y) * inv_hy;
                    let (u0, wu0) = bilinear_axis(u_real, spec.nx);
                    let (v0, wv0) = bilinear_axis(v_real, spec.ny);
                    let bin = v0 * spec.nx + u0;
                    let dense = self.bin_dense[bin] as usize;
                    let pos = self.active_cursors[dense];
                    self.active_cursors[dense] = pos + 1;
                    self.binned_bilinear_f32[pos] = CompactBinnedParticleF32 {
                        qx: qx as f32,
                        qy: qy as f32,
                        wu0: wu0 as f32,
                        wv0: wv0 as f32,
                        orig_idx: i as u32,
                    };
                }
            }
            InterpolationOrder::Bilinear => {
                self.binned.clear();
                self.binned_bilinear_f32.clear();
                self.binned_bilinear_f64
                    .resize(n, CompactBinnedParticleF64::default());
                for i in 0..n {
                    let qx = xs[i].to_f64() - spec.center_x;
                    let qy = ys[i].to_f64() - spec.center_y;
                    let u_real = (qx - spec.bbox_min_x) * inv_hx;
                    let v_real = (qy - spec.bbox_min_y) * inv_hy;
                    let (u0, wu0) = bilinear_axis(u_real, spec.nx);
                    let (v0, wv0) = bilinear_axis(v_real, spec.ny);
                    let bin = v0 * spec.nx + u0;
                    let dense = self.bin_dense[bin] as usize;
                    let pos = self.active_cursors[dense];
                    self.active_cursors[dense] = pos + 1;
                    self.binned_bilinear_f64[pos] = CompactBinnedParticleF64 {
                        qx,
                        qy,
                        wu0,
                        wv0,
                        orig_idx: i as u32,
                    };
                }
            }
            InterpolationOrder::Cubic => {
                self.binned_bilinear_f64.clear();
                self.binned_bilinear_f32.clear();
                self.binned.resize(n, BinnedParticle::default());
                for i in 0..n {
                    let qx = xs[i].to_f64() - spec.center_x;
                    let qy = ys[i].to_f64() - spec.center_y;
                    let u_real = (qx - spec.bbox_min_x) * inv_hx;
                    let v_real = (qy - spec.bbox_min_y) * inv_hy;
                    let (u0, wu) = stencil_axis(u_real, spec.nx, InterpolationOrder::Cubic);
                    let (v0, wv) = stencil_axis(v_real, spec.ny, InterpolationOrder::Cubic);
                    let bin = v0 * spec.nx + u0;
                    let dense = self.bin_dense[bin] as usize;
                    let pos = self.active_cursors[dense];
                    self.active_cursors[dense] = pos + 1;
                    self.binned[pos] = BinnedParticle {
                        orig_idx: i as u32,
                        qx,
                        qy,
                        wu,
                        wv,
                    };
                }
            }
        }

        // Clear only touched bins so next prepare() starts clean in O(active_bins).
        for &bin in &self.active_bin_ids {
            self.bin_counts[bin] = 0;
        }
    }

    fn scatter_g_dual_cells_slice<F>(&self, spec: &IbFftGridSpec, mut add_entry: F)
    where
        F: FnMut(usize, usize, f64, f64, f64),
    {
        let order = spec.effective_order;
        let is_f32 = TypeId::of::<S>() == TypeId::of::<f32>();

        match order {
            InterpolationOrder::Bilinear if is_f32 => {
                for cell in &self.active_cells {
                    let u0 = cell.u0;
                    let v0 = cell.v0;
                    let mut l1 = [[0.0_f64; 2]; 2];
                    let mut lx = [[0.0_f64; 2]; 2];
                    let mut ly = [[0.0_f64; 2]; 2];
                    for p in &self.binned_bilinear_f32[cell.start..cell.end] {
                        let wu0 = f64::from(p.wu0);
                        let wu1 = 1.0 - wu0;
                        let wv0 = f64::from(p.wv0);
                        let wv1 = 1.0 - wv0;
                        let qx = f64::from(p.qx);
                        let qy = f64::from(p.qy);

                        let w00 = wv0 * wu0;
                        let w01 = wv0 * wu1;
                        let w10 = wv1 * wu0;
                        let w11 = wv1 * wu1;
                        l1[0][0] += w00;
                        l1[0][1] += w01;
                        l1[1][0] += w10;
                        l1[1][1] += w11;
                        lx[0][0] += w00 * qx;
                        lx[0][1] += w01 * qx;
                        lx[1][0] += w10 * qx;
                        lx[1][1] += w11 * qx;
                        ly[0][0] += w00 * qy;
                        ly[0][1] += w01 * qy;
                        ly[1][0] += w10 * qy;
                        ly[1][1] += w11 * qy;
                    }
                    add_entry(u0, v0, l1[0][0], lx[0][0], ly[0][0]);
                    add_entry(u0 + 1, v0, l1[0][1], lx[0][1], ly[0][1]);
                    add_entry(u0, v0 + 1, l1[1][0], lx[1][0], ly[1][0]);
                    add_entry(u0 + 1, v0 + 1, l1[1][1], lx[1][1], ly[1][1]);
                }
            }
            InterpolationOrder::Bilinear => {
                for cell in &self.active_cells {
                    let u0 = cell.u0;
                    let v0 = cell.v0;
                    let mut l1 = [[0.0_f64; 2]; 2];
                    let mut lx = [[0.0_f64; 2]; 2];
                    let mut ly = [[0.0_f64; 2]; 2];
                    for p in &self.binned_bilinear_f64[cell.start..cell.end] {
                        let wu0 = p.wu0;
                        let wu1 = 1.0 - wu0;
                        let wv0 = p.wv0;
                        let wv1 = 1.0 - wv0;

                        let w00 = wv0 * wu0;
                        let w01 = wv0 * wu1;
                        let w10 = wv1 * wu0;
                        let w11 = wv1 * wu1;
                        l1[0][0] += w00;
                        l1[0][1] += w01;
                        l1[1][0] += w10;
                        l1[1][1] += w11;
                        lx[0][0] += w00 * p.qx;
                        lx[0][1] += w01 * p.qx;
                        lx[1][0] += w10 * p.qx;
                        lx[1][1] += w11 * p.qx;
                        ly[0][0] += w00 * p.qy;
                        ly[0][1] += w01 * p.qy;
                        ly[1][0] += w10 * p.qy;
                        ly[1][1] += w11 * p.qy;
                    }
                    add_entry(u0, v0, l1[0][0], lx[0][0], ly[0][0]);
                    add_entry(u0 + 1, v0, l1[0][1], lx[0][1], ly[0][1]);
                    add_entry(u0, v0 + 1, l1[1][0], lx[1][0], ly[1][0]);
                    add_entry(u0 + 1, v0 + 1, l1[1][1], lx[1][1], ly[1][1]);
                }
            }
            InterpolationOrder::Cubic => {
                for cell in &self.active_cells {
                    let (u_idx, v_idx, len) = cell_grid_indices(cell.u0, cell.v0, order);
                    let mut local_1 = [[0.0_f64; 4]; 4];
                    let mut local_x = [[0.0_f64; 4]; 4];
                    let mut local_y = [[0.0_f64; 4]; 4];

                    for p in &self.binned[cell.start..cell.end] {
                        for k in 0..len {
                            let w_k = p.wv[k];
                            for l in 0..len {
                                let w = w_k * p.wu[l];
                                local_1[k][l] += w;
                                local_x[k][l] += w * p.qx;
                                local_y[k][l] += w * p.qy;
                            }
                        }
                    }

                    for k in 0..len {
                        let v = v_idx[k];
                        for l in 0..len {
                            add_entry(u_idx[l], v, local_1[k][l], local_x[k][l], local_y[k][l]);
                        }
                    }
                }
            }
        }
    }

    pub(super) fn scatter_g_dual(&mut self, spec: &IbFftGridSpec) {
        let pad_nx = spec.pad_nx;
        let mut grid_1 = std::mem::take(&mut self.grid_1_fft);
        let mut grid_xy = std::mem::take(&mut self.grid_xy_fft);
        self.scatter_g_dual_cells_slice(spec, |u, v, w1, wx, wy| {
            let idx = v * pad_nx + u;
            grid_1[idx].re += w1;
            grid_xy[idx].re += wx;
            grid_xy[idx].im += wy;
        });
        self.grid_1_fft = grid_1;
        self.grid_xy_fft = grid_xy;
    }

    pub(crate) fn scatter_g_dual_r2c_f32(
        &self,
        spec: &IbFftGridSpec,
        grid_1_r2c: &mut [Complex32],
        grid_xy: &mut [Complex32],
    ) {
        let pad_nx = spec.pad_nx;
        let r2c_stride = pad_nx / 2 + 1;
        self.scatter_g_dual_cells_slice(spec, |u, v, w1, wx, wy| {
            let slot = &mut grid_1_r2c[v * r2c_stride + (u >> 1)];
            if (u & 1) == 0 {
                slot.re += w1 as f32;
            } else {
                slot.im += w1 as f32;
            }
            let idx = v * pad_nx + u;
            grid_xy[idx].re += wx as f32;
            grid_xy[idx].im += wy as f32;
        });
    }
}

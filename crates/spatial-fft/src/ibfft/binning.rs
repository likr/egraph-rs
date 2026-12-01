use egraph_core::Scalar;

use crate::Complex32;

use super::IbFft2d;
use super::config::{
    BinnedParticle, DualCell, IbFftGridSpec, cell_grid_indices, cell_origin_axis, stencil_axis,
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
        self.binned.resize(n, BinnedParticle::default());

        let inv_hx = 1.0 / spec.hx;
        let inv_hy = 1.0 / spec.hy;
        let order = spec.effective_order;

        // Pass 1: count active cells using cell origins only (no BinnedParticle writes yet).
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
        for i in 0..n {
            let qx = xs[i].to_f64() - spec.center_x;
            let qy = ys[i].to_f64() - spec.center_y;
            let u_real = (qx - spec.bbox_min_x) * inv_hx;
            let v_real = (qy - spec.bbox_min_y) * inv_hy;
            let (u0, wu) = stencil_axis(u_real, spec.nx, order);
            let (v0, wv) = stencil_axis(v_real, spec.ny, order);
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

        // Clear only touched bins so next prepare() starts clean in O(active_bins).
        for &bin in &self.active_bin_ids {
            self.bin_counts[bin] = 0;
        }
    }

    fn scatter_g_dual_cells_slice<F>(
        active_cells: &[DualCell],
        binned: &[BinnedParticle],
        spec: &IbFftGridSpec,
        mut add_entry: F,
    ) where
        F: FnMut(usize, f64, f64, f64),
    {
        let order = spec.effective_order;
        let pad_nx = spec.pad_nx;

        for cell in active_cells {
            let (u_idx, v_idx, len) = cell_grid_indices(cell.u0, cell.v0, order);
            let mut local_1 = [[0.0_f64; 4]; 4];
            let mut local_x = [[0.0_f64; 4]; 4];
            let mut local_y = [[0.0_f64; 4]; 4];

            for p in &binned[cell.start..cell.end] {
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
                let row_off = v_idx[k] * pad_nx;
                for l in 0..len {
                    add_entry(
                        row_off + u_idx[l],
                        local_1[k][l],
                        local_x[k][l],
                        local_y[k][l],
                    );
                }
            }
        }
    }

    pub(super) fn scatter_g_dual(&mut self, spec: &IbFftGridSpec) {
        let grid_1 = &mut self.grid_1_fft;
        let grid_xy = &mut self.grid_xy_fft;
        Self::scatter_g_dual_cells_slice(
            &self.active_cells,
            &self.binned,
            spec,
            |idx, w1, wx, wy| {
                grid_1[idx].re += w1;
                grid_xy[idx].re += wx;
                grid_xy[idx].im += wy;
            },
        );
    }

    pub(crate) fn scatter_g_dual_f32(
        &self,
        spec: &IbFftGridSpec,
        grid_1: &mut [Complex32],
        grid_xy: &mut [Complex32],
    ) {
        Self::scatter_g_dual_cells_slice(
            &self.active_cells,
            &self.binned,
            spec,
            |idx, w1, wx, wy| {
                grid_1[idx].re += w1 as f32;
                grid_xy[idx].re += wx as f32;
                grid_xy[idx].im += wy as f32;
            },
        );
    }

    pub(crate) fn gather_g_dual_re_f32<F>(
        &self,
        spec: &IbFftGridSpec,
        grid: &[Complex32],
        mut on_particle: F,
    ) where
        F: FnMut(usize, &BinnedParticle, f64),
    {
        let order = spec.effective_order;
        let pad_nx = spec.pad_nx;
        for cell in &self.active_cells {
            let (u_idx, v_idx, len) = cell_grid_indices(cell.u0, cell.v0, order);
            let mut tile_re = [[0.0_f64; 4]; 4];
            for k in 0..len {
                let row_off = v_idx[k] * pad_nx;
                for l in 0..len {
                    tile_re[k][l] = grid[row_off + u_idx[l]].re as f64;
                }
            }
            for (offset, p) in self.binned[cell.start..cell.end].iter().enumerate() {
                let pos = cell.start + offset;
                let mut acc = 0.0;
                for k in 0..len {
                    let mut r = 0.0;
                    for l in 0..len {
                        r += p.wu[l] * tile_re[k][l];
                    }
                    acc += p.wv[k] * r;
                }
                on_particle(pos, p, acc);
            }
        }
    }

    pub(crate) fn gather_g_dual_re_im_f32<F>(
        &self,
        spec: &IbFftGridSpec,
        grid: &[Complex32],
        mut on_particle: F,
    ) where
        F: FnMut(usize, &BinnedParticle, f64, f64),
    {
        let order = spec.effective_order;
        let pad_nx = spec.pad_nx;
        for cell in &self.active_cells {
            let (u_idx, v_idx, len) = cell_grid_indices(cell.u0, cell.v0, order);
            let mut tile_re = [[0.0_f64; 4]; 4];
            let mut tile_im = [[0.0_f64; 4]; 4];
            for k in 0..len {
                let row_off = v_idx[k] * pad_nx;
                for l in 0..len {
                    let val = grid[row_off + u_idx[l]];
                    tile_re[k][l] = val.re as f64;
                    tile_im[k][l] = val.im as f64;
                }
            }
            for (offset, p) in self.binned[cell.start..cell.end].iter().enumerate() {
                let pos = cell.start + offset;
                let mut acc_re = 0.0;
                let mut acc_im = 0.0;
                for k in 0..len {
                    let mut r_re = 0.0;
                    let mut r_im = 0.0;
                    for l in 0..len {
                        r_re += p.wu[l] * tile_re[k][l];
                        r_im += p.wu[l] * tile_im[k][l];
                    }
                    acc_re += p.wv[k] * r_re;
                    acc_im += p.wv[k] * r_im;
                }
                on_particle(pos, p, acc_re, acc_im);
            }
        }
    }
}

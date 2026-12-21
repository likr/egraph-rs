use std::any::TypeId;

use egraph_core::Scalar;

use crate::Complex32;

use super::config::InterpolationOrder;
use super::grid_spec::{
    BinnedParticle, CompactBinnedParticleF32, CompactBinnedParticleF64, CompactCubicParticleF32,
    CompactCubicParticleF64, DualCell, IbFftGridSpec, bilinear_axis, cell_grid_indices,
    cell_origin_axis, stencil_axis,
};
use super::{BinStorageMode, IbFft2d};

const CACHE_TILE_U: usize = 32;
const CACHE_TILE_V: usize = 16;

impl<S: Scalar> IbFft2d<S> {
    #[allow(dead_code)]
    pub(crate) fn bin_particles_g_dual(&mut self, xs: &[S], ys: &[S], spec: &IbFftGridSpec) {
        let mode = if TypeId::of::<S>() == TypeId::of::<f32>() {
            BinStorageMode::CompactBilinearF32
        } else {
            BinStorageMode::StandardF64
        };
        self.bin_particles_g_dual_with_mode(xs, ys, spec, mode);
    }

    fn order_active_cells_cache_blocked(&mut self, nx: usize, ny: usize) {
        let m = self.active_cells.len();
        if m <= 1 || (nx <= CACHE_TILE_U && ny <= CACHE_TILE_V) {
            return;
        }
        let tile_cols = nx.div_ceil(CACHE_TILE_U);
        let tile_rows = ny.div_ceil(CACHE_TILE_V);
        let num_tiles = tile_cols * tile_rows;
        self.tile_counts.resize(num_tiles, 0);
        self.tile_counts.fill(0);
        self.tile_offsets.resize(num_tiles, 0);

        for cell in &self.active_cells {
            let tid = (cell.v0 / CACHE_TILE_V) * tile_cols + (cell.u0 / CACHE_TILE_U);
            self.tile_counts[tid] += 1;
        }
        let mut acc = 0u32;
        for tid in 0..num_tiles {
            self.tile_offsets[tid] = acc;
            acc += self.tile_counts[tid];
        }
        self.scratch_cells.resize(m, DualCell::default());
        for &cell in &self.active_cells {
            let tid = (cell.v0 / CACHE_TILE_V) * tile_cols + (cell.u0 / CACHE_TILE_U);
            let dst = self.tile_offsets[tid] as usize;
            self.tile_offsets[tid] = (dst + 1) as u32;
            self.scratch_cells[dst] = cell;
        }
        std::mem::swap(&mut self.active_cells, &mut self.scratch_cells);
    }

    pub(crate) fn bin_particles_g_dual_with_mode(
        &mut self,
        xs: &[S],
        ys: &[S],
        spec: &IbFftGridSpec,
        mode: BinStorageMode,
    ) {
        let n = xs.len();
        let grid_cells = spec.nx * spec.ny;
        let bit_words = grid_cells.div_ceil(64);
        if self.bin_counts.len() < grid_cells {
            self.bin_counts.resize(grid_cells, 0);
            self.bin_dense.resize(grid_cells, 0);
        }
        if self.active_bits.len() < bit_words {
            self.active_bits.resize(bit_words, 0);
        }

        let inv_hx = 1.0 / spec.hx;
        let inv_hy = 1.0 / spec.hy;
        let order = spec.order;
        let use_bilinear_f32 = matches!(
            mode,
            BinStorageMode::CompactBilinearF32 | BinStorageMode::CompactAllF32
        );
        let use_cubic_f32 = matches!(mode, BinStorageMode::CompactAllF32);
        let use_compact_f64 = matches!(mode, BinStorageMode::CompactAllF64);
        let single_pass_bilinear_f32 =
            matches!(order, InterpolationOrder::Bilinear) && use_bilinear_f32;
        let single_pass_cubic_f32 = matches!(order, InterpolationOrder::Cubic) && use_cubic_f32;
        let single_pass_bilinear_f64 =
            matches!(order, InterpolationOrder::Bilinear) && use_compact_f64;
        let single_pass_cubic_f64 = matches!(order, InterpolationOrder::Cubic) && use_compact_f64;

        // Pass 1: count active cells; for compact bins, compute weights/coords in the same pass.
        if single_pass_bilinear_f32 {
            self.bin_particles_bilinear_f32_pass1(xs, ys, spec, inv_hx, inv_hy);
        } else if single_pass_cubic_f32 {
            self.bin_particles_cubic_f32_pass1(xs, ys, spec, inv_hx, inv_hy);
        } else if single_pass_bilinear_f64 {
            self.bin_particles_bilinear_f64_pass1(xs, ys, spec, inv_hx, inv_hy);
        } else if single_pass_cubic_f64 {
            self.bin_particles_cubic_f64_pass1(xs, ys, spec, inv_hx, inv_hy);
        } else {
            let ab_ptr = self.active_bits.as_mut_ptr();
            for i in 0..n {
                let qx = xs[i].to_f64() - spec.center_x;
                let qy = ys[i].to_f64() - spec.center_y;
                let u_real = (qx - spec.bbox_min_x) * inv_hx;
                let v_real = (qy - spec.bbox_min_y) * inv_hy;
                let u0 = cell_origin_axis(u_real, spec.nx, order);
                let v0 = cell_origin_axis(v_real, spec.ny, order);
                let bin = v0 * spec.nx + u0;
                self.bin_counts[bin] += 1;
                // SAFETY: `bin < grid_cells <= bit_words * 64 <= active_bits.len() * 64`.
                unsafe {
                    *ab_ptr.add(bin >> 6) |= 1u64 << (bin & 63);
                }
            }
        }

        // Deterministic bitset scan, then 2D cache-blocked (32x16) cell ordering for L1 locality.
        self.active_cells.clear();
        let nx = spec.nx;
        // SAFETY: `bit_words <= active_bits.len()` and every set bit corresponds to `bin < grid_cells`.
        unsafe {
            let ab_ptr = self.active_bits.as_mut_ptr();
            let bc_ptr = self.bin_counts.as_mut_ptr();
            if nx.is_power_of_two() {
                let shift = nx.trailing_zeros();
                let mask = nx - 1;
                for word_idx in 0..bit_words {
                    let mut w = *ab_ptr.add(word_idx);
                    if w == 0 {
                        continue;
                    }
                    *ab_ptr.add(word_idx) = 0;
                    let base = word_idx << 6;
                    while w != 0 {
                        let bit = w.trailing_zeros() as usize;
                        w &= w - 1;
                        let bin = base + bit;
                        let count = *bc_ptr.add(bin) as usize;
                        *bc_ptr.add(bin) = 0;
                        self.active_cells.push(DualCell {
                            u0: bin & mask,
                            v0: bin >> shift,
                            start: bin,
                            end: count,
                        });
                    }
                }
            } else {
                for word_idx in 0..bit_words {
                    let mut w = *ab_ptr.add(word_idx);
                    if w == 0 {
                        continue;
                    }
                    *ab_ptr.add(word_idx) = 0;
                    let base = word_idx << 6;
                    while w != 0 {
                        let bit = w.trailing_zeros() as usize;
                        w &= w - 1;
                        let bin = base + bit;
                        let count = *bc_ptr.add(bin) as usize;
                        *bc_ptr.add(bin) = 0;
                        let v0 = bin / nx;
                        self.active_cells.push(DualCell {
                            u0: bin - v0 * nx,
                            v0,
                            start: bin,
                            end: count,
                        });
                    }
                }
            }
        }
        self.order_active_cells_cache_blocked(nx, spec.ny);
        let mut offset = 0usize;
        for cell in &mut self.active_cells {
            let bin = cell.start;
            let count = cell.end;
            self.bin_dense[bin] = offset as u32;
            cell.start = offset;
            cell.end = offset + count;
            offset += count;
        }

        // Pass 2: scatter precomputed particles or compute 1D stencil weights for StandardF64.
        match order {
            InterpolationOrder::Bilinear if use_bilinear_f32 => {
                self.binned.clear();
                self.binned_bilinear_f64.clear();
                self.binned_cubic_f64.clear();
                self.binned_cubic_f32.clear();
                if self.binned_bilinear_f32.len() != n {
                    self.binned_bilinear_f32
                        .resize(n, CompactBinnedParticleF32::default());
                }
                assert!(
                    self.scratch_bins.len() >= n
                        && self.scratch_bilinear_f32.len() >= n
                        && self.bin_dense.len() >= grid_cells
                        && self.binned_bilinear_f32.len() >= n
                );
                // SAFETY: Every `scratch_bins[i] < grid_cells`, and prefix sums over `bin_counts`
                // keep `pos < offset == n <= binned_bilinear_f32.len()`.
                unsafe {
                    let scratch_bins = self.scratch_bins.as_ptr();
                    let scratch_parts = self.scratch_bilinear_f32.as_ptr();
                    let bin_dense = self.bin_dense.as_mut_ptr();
                    let binned = self.binned_bilinear_f32.as_mut_ptr();
                    for i in 0..n {
                        let bin = *scratch_bins.add(i) as usize;
                        let pos = *bin_dense.add(bin) as usize;
                        *bin_dense.add(bin) = (pos + 1) as u32;
                        *binned.add(pos) = *scratch_parts.add(i);
                    }
                }
            }
            InterpolationOrder::Bilinear if use_compact_f64 => {
                self.binned.clear();
                self.binned_bilinear_f32.clear();
                self.binned_cubic_f64.clear();
                self.binned_cubic_f32.clear();
                if self.binned_bilinear_f64.len() != n {
                    self.binned_bilinear_f64
                        .resize(n, CompactBinnedParticleF64::default());
                }
                assert!(
                    self.scratch_bins.len() >= n
                        && self.scratch_bilinear_f64.len() >= n
                        && self.bin_dense.len() >= grid_cells
                        && self.binned_bilinear_f64.len() >= n
                );
                // SAFETY: Every `scratch_bins[i] < grid_cells`, and prefix sums over `bin_counts`
                // keep `pos < offset == n <= binned_bilinear_f64.len()`.
                unsafe {
                    let scratch_bins = self.scratch_bins.as_ptr();
                    let scratch_parts = self.scratch_bilinear_f64.as_ptr();
                    let bin_dense = self.bin_dense.as_mut_ptr();
                    let binned = self.binned_bilinear_f64.as_mut_ptr();
                    for i in 0..n {
                        let bin = *scratch_bins.add(i) as usize;
                        let pos = *bin_dense.add(bin) as usize;
                        *bin_dense.add(bin) = (pos + 1) as u32;
                        *binned.add(pos) = *scratch_parts.add(i);
                    }
                }
            }
            InterpolationOrder::Bilinear => {
                self.binned.clear();
                self.binned_bilinear_f32.clear();
                self.binned_cubic_f64.clear();
                self.binned_cubic_f32.clear();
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
                    let pos = self.bin_dense[bin] as usize;
                    self.bin_dense[bin] = (pos + 1) as u32;
                    self.binned_bilinear_f64[pos] = CompactBinnedParticleF64 {
                        qx,
                        qy,
                        wu0,
                        wv0,
                        orig_idx: i as u32,
                    };
                }
            }
            InterpolationOrder::Cubic if use_cubic_f32 => {
                self.binned.clear();
                self.binned_bilinear_f64.clear();
                self.binned_bilinear_f32.clear();
                self.binned_cubic_f64.clear();
                if self.binned_cubic_f32.len() != n {
                    self.binned_cubic_f32
                        .resize(n, CompactCubicParticleF32::default());
                }
                assert!(
                    self.scratch_bins.len() >= n
                        && self.scratch_cubic_f32.len() >= n
                        && self.bin_dense.len() >= grid_cells
                        && self.binned_cubic_f32.len() >= n
                );
                // SAFETY: Every `scratch_bins[i] < grid_cells`, and prefix sums over `bin_counts`
                // keep `pos < offset == n <= binned_cubic_f32.len()`.
                unsafe {
                    let scratch_bins = self.scratch_bins.as_ptr();
                    let scratch_parts = self.scratch_cubic_f32.as_ptr();
                    let bin_dense = self.bin_dense.as_mut_ptr();
                    let binned = self.binned_cubic_f32.as_mut_ptr();
                    for i in 0..n {
                        let bin = *scratch_bins.add(i) as usize;
                        let pos = *bin_dense.add(bin) as usize;
                        *bin_dense.add(bin) = (pos + 1) as u32;
                        *binned.add(pos) = *scratch_parts.add(i);
                    }
                }
            }
            InterpolationOrder::Cubic if use_compact_f64 => {
                self.binned.clear();
                self.binned_bilinear_f64.clear();
                self.binned_bilinear_f32.clear();
                self.binned_cubic_f32.clear();
                if self.binned_cubic_f64.len() != n {
                    self.binned_cubic_f64
                        .resize(n, CompactCubicParticleF64::default());
                }
                assert!(
                    self.scratch_bins.len() >= n
                        && self.scratch_cubic_f64.len() >= n
                        && self.bin_dense.len() >= grid_cells
                        && self.binned_cubic_f64.len() >= n
                );
                // SAFETY: Every `scratch_bins[i] < grid_cells`, and prefix sums over `bin_counts`
                // keep `pos < offset == n <= binned_cubic_f64.len()`.
                unsafe {
                    let scratch_bins = self.scratch_bins.as_ptr();
                    let scratch_parts = self.scratch_cubic_f64.as_ptr();
                    let bin_dense = self.bin_dense.as_mut_ptr();
                    let binned = self.binned_cubic_f64.as_mut_ptr();
                    for i in 0..n {
                        let bin = *scratch_bins.add(i) as usize;
                        let pos = *bin_dense.add(bin) as usize;
                        *bin_dense.add(bin) = (pos + 1) as u32;
                        *binned.add(pos) = *scratch_parts.add(i);
                    }
                }
            }
            InterpolationOrder::Cubic => {
                self.binned_bilinear_f64.clear();
                self.binned_bilinear_f32.clear();
                self.binned_cubic_f64.clear();
                self.binned_cubic_f32.clear();
                self.binned.resize(n, BinnedParticle::default());
                for i in 0..n {
                    let qx = xs[i].to_f64() - spec.center_x;
                    let qy = ys[i].to_f64() - spec.center_y;
                    let u_real = (qx - spec.bbox_min_x) * inv_hx;
                    let v_real = (qy - spec.bbox_min_y) * inv_hy;
                    let (u0, wu) = stencil_axis(u_real, spec.nx, InterpolationOrder::Cubic);
                    let (v0, wv) = stencil_axis(v_real, spec.ny, InterpolationOrder::Cubic);
                    let bin = v0 * spec.nx + u0;
                    let pos = self.bin_dense[bin] as usize;
                    self.bin_dense[bin] = (pos + 1) as u32;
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
    }

    fn scatter_g_dual_cells_slice<F>(&self, spec: &IbFftGridSpec, mut add_entry: F)
    where
        F: FnMut(usize, usize, f64, f64, f64),
    {
        let order = spec.order;
        let is_f32 = !self.binned_bilinear_f32.is_empty();

        match order {
            InterpolationOrder::Bilinear if is_f32 => {
                self.scatter_g_dual_bilinear_f32_cells(add_entry);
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
        if matches!(spec.order, InterpolationOrder::Cubic) && !self.binned_cubic_f32.is_empty() {
            self.scatter_g_dual_cubic_f32_direct(spec, grid_1_r2c, grid_xy);
            return;
        }
        if matches!(spec.order, InterpolationOrder::Bilinear)
            && !self.binned_bilinear_f32.is_empty()
        {
            self.scatter_g_dual_bilinear_f32_direct(spec, grid_1_r2c, grid_xy);
            return;
        }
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

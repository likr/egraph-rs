use std::any::TypeId;

use egraph_core::Scalar;

use crate::Complex32;

use super::config::{
    BinnedParticle, CompactBinnedParticleF32, CompactBinnedParticleF64, CompactCubicParticleF32,
    DualCell, IbFftGridSpec, InterpolationOrder, bilinear_axis, cell_grid_indices,
    cell_origin_axis, stencil_axis,
};
use super::{BinStorageMode, IbFft2d};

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
        let order = spec.effective_order;
        let use_bilinear_f32 = !matches!(mode, BinStorageMode::StandardF64);
        let use_cubic_f32 = matches!(mode, BinStorageMode::CompactAllF32);
        let single_pass_bilinear_f32 =
            matches!(order, InterpolationOrder::Bilinear) && use_bilinear_f32;
        let single_pass_cubic_f32 = matches!(order, InterpolationOrder::Cubic) && use_cubic_f32;

        // Pass 1: count active cells; for compact f32 bins, compute weights once too.
        if single_pass_bilinear_f32 {
            self.bin_particles_bilinear_f32_pass1(xs, ys, spec, inv_hx, inv_hy);
        } else if single_pass_cubic_f32 {
            self.bin_particles_cubic_f32_pass1(xs, ys, spec, inv_hx, inv_hy);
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

        // Deterministic row-major order over active G_dual cells via L1-resident bitset scan.
        self.active_cells.clear();
        let mut offset = 0usize;
        let nx = spec.nx;
        // SAFETY: `bit_words <= active_bits.len()` and every set bit corresponds to `bin < grid_cells`.
        unsafe {
            let ab_ptr = self.active_bits.as_mut_ptr();
            let bc_ptr = self.bin_counts.as_mut_ptr();
            let bd_ptr = self.bin_dense.as_mut_ptr();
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
                        *bd_ptr.add(bin) = offset as u32;
                        self.active_cells.push(DualCell {
                            u0: bin & mask,
                            v0: bin >> shift,
                            start: offset,
                            end: offset + count,
                        });
                        offset += count;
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
                        *bd_ptr.add(bin) = offset as u32;
                        let v0 = bin / nx;
                        self.active_cells.push(DualCell {
                            u0: bin - v0 * nx,
                            v0,
                            start: offset,
                            end: offset + count,
                        });
                        offset += count;
                    }
                }
            }
        }

        // Pass 2: scatter precomputed particles or compute 1D stencil weights for f64/cubic.
        match order {
            InterpolationOrder::Bilinear if use_bilinear_f32 => {
                self.binned.clear();
                self.binned_bilinear_f64.clear();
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
            InterpolationOrder::Bilinear => {
                self.binned.clear();
                self.binned_bilinear_f32.clear();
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
            InterpolationOrder::Cubic => {
                self.binned_bilinear_f64.clear();
                self.binned_bilinear_f32.clear();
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
        let order = spec.effective_order;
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
        if matches!(spec.effective_order, InterpolationOrder::Cubic)
            && !self.binned_cubic_f32.is_empty()
        {
            self.scatter_g_dual_cubic_f32_direct(spec, grid_1_r2c, grid_xy);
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

pub(super) fn bounds_scalar<S: Scalar>(
    xs_rem: &[S],
    ys_rem: &[S],
    mut min_x: f64,
    mut min_y: f64,
) -> Option<(f64, f64, f64, f64)> {
    let (mut min_x0, mut max_x0, mut min_y0, mut max_y0) = (min_x, min_x, min_y, min_y);
    let (mut min_x1, mut max_x1, mut min_y1, mut max_y1) = (min_x, min_x, min_y, min_y);
    let mut all_finite = true;
    let mut idx = 0usize;
    let chunks_end = xs_rem.len() & !3usize;
    while idx < chunks_end {
        let (x0, y0) = (xs_rem[idx].to_f64(), ys_rem[idx].to_f64());
        let (x1, y1) = (xs_rem[idx + 1].to_f64(), ys_rem[idx + 1].to_f64());
        let (x2, y2) = (xs_rem[idx + 2].to_f64(), ys_rem[idx + 2].to_f64());
        let (x3, y3) = (xs_rem[idx + 3].to_f64(), ys_rem[idx + 3].to_f64());
        all_finite &= x0.is_finite()
            & y0.is_finite()
            & x1.is_finite()
            & y1.is_finite()
            & x2.is_finite()
            & y2.is_finite()
            & x3.is_finite()
            & y3.is_finite();
        min_x0 = min_x0.min(x0).min(x2);
        max_x0 = max_x0.max(x0).max(x2);
        min_y0 = min_y0.min(y0).min(y2);
        max_y0 = max_y0.max(y0).max(y2);
        min_x1 = min_x1.min(x1).min(x3);
        max_x1 = max_x1.max(x1).max(x3);
        min_y1 = min_y1.min(y1).min(y3);
        max_y1 = max_y1.max(y1).max(y3);
        idx += 4;
    }
    min_x = min_x0.min(min_x1);
    let mut max_x = max_x0.max(max_x1);
    min_y = min_y0.min(min_y1);
    let mut max_y = max_y0.max(max_y1);
    while idx < xs_rem.len() {
        let (x, y) = (xs_rem[idx].to_f64(), ys_rem[idx].to_f64());
        all_finite &= x.is_finite() & y.is_finite();
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
        idx += 1;
    }
    all_finite.then_some((min_x, max_x, min_y, max_y))
}

#[cfg(target_arch = "aarch64")]
pub(super) fn bounds_f64_neon(xs: &[f64], ys: &[f64]) -> Option<(f64, f64, f64, f64)> {
    use std::arch::aarch64::{
        vandq_u64, vcltq_u64, vdupq_n_f64, vdupq_n_u64, vgetq_lane_f64, vld1q_f64, vmaxnmq_f64,
        vminnmq_f64, vminvq_u32, vreinterpretq_u32_u64, vreinterpretq_u64_f64,
    };

    let n = xs.len();
    let vec_end = n & !1usize;
    // SAFETY: Caller runs on aarch64 and verified `xs.len() == ys.len() >= 2`.
    unsafe {
        let (xs_ptr, ys_ptr) = (xs.as_ptr(), ys.as_ptr());
        let abs_mask = vdupq_n_u64(0x7FFF_FFFF_FFFF_FFFF);
        let inf_bits = vdupq_n_u64(0x7FF0_0000_0000_0000);
        let (mut min_xv, mut min_yv) = (vdupq_n_f64(xs[0]), vdupq_n_f64(ys[0]));
        let (mut max_xv, mut max_yv) = (min_xv, min_yv);
        let (mut min_xv1, mut min_yv1) = (min_xv, min_yv);
        let (mut max_xv1, mut max_yv1) = (min_xv, min_yv);
        let mut all_ok = vdupq_n_u64(u64::MAX);
        let mut all_ok1 = all_ok;
        let vec4_end = n & !3usize;
        let mut i = 0usize;
        while i < vec4_end {
            let (xv0, yv0) = (vld1q_f64(xs_ptr.add(i)), vld1q_f64(ys_ptr.add(i)));
            let (xv1, yv1) = (vld1q_f64(xs_ptr.add(i + 2)), vld1q_f64(ys_ptr.add(i + 2)));
            let fx0 = vcltq_u64(vandq_u64(vreinterpretq_u64_f64(xv0), abs_mask), inf_bits);
            let fy0 = vcltq_u64(vandq_u64(vreinterpretq_u64_f64(yv0), abs_mask), inf_bits);
            let fx1 = vcltq_u64(vandq_u64(vreinterpretq_u64_f64(xv1), abs_mask), inf_bits);
            let fy1 = vcltq_u64(vandq_u64(vreinterpretq_u64_f64(yv1), abs_mask), inf_bits);
            all_ok = vandq_u64(all_ok, vandq_u64(fx0, fy0));
            all_ok1 = vandq_u64(all_ok1, vandq_u64(fx1, fy1));
            min_xv = vminnmq_f64(min_xv, xv0);
            max_xv = vmaxnmq_f64(max_xv, xv0);
            min_yv = vminnmq_f64(min_yv, yv0);
            max_yv = vmaxnmq_f64(max_yv, yv0);
            min_xv1 = vminnmq_f64(min_xv1, xv1);
            max_xv1 = vmaxnmq_f64(max_xv1, xv1);
            min_yv1 = vminnmq_f64(min_yv1, yv1);
            max_yv1 = vmaxnmq_f64(max_yv1, yv1);
            i += 4;
        }
        all_ok = vandq_u64(all_ok, all_ok1);
        min_xv = vminnmq_f64(min_xv, min_xv1);
        max_xv = vmaxnmq_f64(max_xv, max_xv1);
        min_yv = vminnmq_f64(min_yv, min_yv1);
        max_yv = vmaxnmq_f64(max_yv, max_yv1);
        while i < vec_end {
            let (xv, yv) = (vld1q_f64(xs_ptr.add(i)), vld1q_f64(ys_ptr.add(i)));
            let fx = vcltq_u64(vandq_u64(vreinterpretq_u64_f64(xv), abs_mask), inf_bits);
            let fy = vcltq_u64(vandq_u64(vreinterpretq_u64_f64(yv), abs_mask), inf_bits);
            all_ok = vandq_u64(all_ok, vandq_u64(fx, fy));
            min_xv = vminnmq_f64(min_xv, xv);
            max_xv = vmaxnmq_f64(max_xv, xv);
            min_yv = vminnmq_f64(min_yv, yv);
            max_yv = vmaxnmq_f64(max_yv, yv);
            i += 2;
        }
        if vminvq_u32(vreinterpretq_u32_u64(all_ok)) == 0 {
            return None;
        }
        let mut min_x = vgetq_lane_f64::<0>(min_xv).min(vgetq_lane_f64::<1>(min_xv));
        let mut max_x = vgetq_lane_f64::<0>(max_xv).max(vgetq_lane_f64::<1>(max_xv));
        let mut min_y = vgetq_lane_f64::<0>(min_yv).min(vgetq_lane_f64::<1>(min_yv));
        let mut max_y = vgetq_lane_f64::<0>(max_yv).max(vgetq_lane_f64::<1>(max_yv));
        if vec_end < n {
            let (x, y) = (*xs_ptr.add(vec_end), *ys_ptr.add(vec_end));
            if !x.is_finite() || !y.is_finite() {
                return None;
            }
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
        Some((min_x, max_x, min_y, max_y))
    }
}

use crate::Complex32;

use super::kernels::smooth_fft_1d_dispatched;
use super::plan::{SmoothPlan1d, ensure_smooth_plan_pair};

#[derive(Debug, Clone, Default)]
pub(super) struct Batch8Bufs {
    #[cfg(target_arch = "aarch64")]
    pub(super) soa_a: Vec<f32>,
    #[cfg(target_arch = "aarch64")]
    pub(super) soa_b: Vec<f32>,
    #[cfg(not(target_arch = "aarch64"))]
    pub(super) re: Vec<[f32; 8]>,
    #[cfg(not(target_arch = "aarch64"))]
    pub(super) im: Vec<[f32; 8]>,
    #[cfg(not(target_arch = "aarch64"))]
    pub(super) scr_re: Vec<[f32; 8]>,
    #[cfg(not(target_arch = "aarch64"))]
    pub(super) scr_im: Vec<[f32; 8]>,
}

impl Batch8Bufs {
    #[cfg(target_arch = "aarch64")]
    fn ensure_len(&mut self, len: usize) {
        let need = len * 16;
        if self.soa_a.len() < need {
            self.soa_a.resize(need, 0.0);
        }
        if self.soa_b.len() < need {
            self.soa_b.resize(need, 0.0);
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    fn ensure_len(&mut self, len: usize) {
        if self.re.len() < len {
            self.re.resize(len, [0.0; 8]);
        }
        if self.im.len() < len {
            self.im.resize(len, [0.0; 8]);
        }
        if self.scr_re.len() < len {
            self.scr_re.resize(len, [0.0; 8]);
        }
        if self.scr_im.len() < len {
            self.scr_im.resize(len, [0.0; 8]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn transform_columns_batch8_f32(
    data: &mut [Complex32],
    stride: usize,
    height: usize,
    active_cols: usize,
    active_read_rows: usize,
    active_write_rows: usize,
    batch: &mut Batch8Bufs,
    col_buf: &mut Vec<Complex32>,
    scratch: &mut [Complex32],
    col_plan: &SmoothPlan1d<Complex32>,
    inverse: bool,
) {
    batch.ensure_len(height);
    let mut col = 0usize;
    while col + 8 <= active_cols {
        #[cfg(target_arch = "aarch64")]
        {
            let max_rows = active_read_rows.max(active_write_rows);
            assert!(
                (max_rows == 0 || (max_rows - 1) * stride + col + 8 <= data.len())
                    && batch.soa_a.len() >= height * 16
                    && batch.soa_b.len() >= height * 16
            );
            // SAFETY: Bounds verified above (`max_rows <= height`).
            unsafe {
                super::batch8_pack_neon::pack_8cols_to_soa8(
                    data,
                    stride,
                    col,
                    active_read_rows,
                    height,
                    &mut batch.soa_a,
                );
                let out_in_a = super::batch8_neon::smooth_fft_soa8_neon(
                    &mut batch.soa_a,
                    &mut batch.soa_b,
                    col_plan,
                    inverse,
                );
                let out_soa = if out_in_a { &batch.soa_a } else { &batch.soa_b };
                super::batch8_pack_neon::unpack_soa8_to_8cols(
                    out_soa,
                    data,
                    stride,
                    col,
                    active_write_rows,
                    inverse.then_some(1.0_f32 / (height as f32)),
                );
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            for r in 0..active_read_rows {
                let row = &data[r * stride + col..r * stride + col + 8];
                batch.re[r] = std::array::from_fn(|l| row[l].re);
                batch.im[r] = std::array::from_fn(|l| row[l].im);
            }
            if active_read_rows < height {
                batch.re[active_read_rows..height].fill([0.0; 8]);
                batch.im[active_read_rows..height].fill([0.0; 8]);
            }
            super::kernels_batch8_scalar::fft_1d_batch8_f32(batch, col_plan, inverse);
            for r in 0..active_write_rows {
                let row = &mut data[r * stride + col..r * stride + col + 8];
                let vr = batch.re[r];
                let vi = batch.im[r];
                for l in 0..8 {
                    row[l] = Complex32::new(vr[l], vi[l]);
                }
            }
        }
        col += 8;
    }
    if col < active_cols {
        if col_buf.len() < height {
            col_buf.resize(height, Complex32::ZERO);
        }
        let cslice = &mut col_buf[..height];
        for c in col..active_cols {
            for r in 0..active_read_rows {
                cslice[r] = data[r * stride + c];
            }
            if active_read_rows < height {
                cslice[active_read_rows..height].fill(Complex32::ZERO);
            }
            smooth_fft_1d_dispatched(cslice, scratch, col_plan, inverse);
            for r in 0..active_write_rows {
                data[r * stride + c] = cslice[r];
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn transform_rows_batch8_f32(
    data: &mut [Complex32],
    stride: usize,
    row_len: usize,
    active_rows: usize,
    batch: &mut Batch8Bufs,
    scratch: &mut [Complex32],
    row_plan: &SmoothPlan1d<Complex32>,
    inverse: bool,
) {
    batch.ensure_len(row_len);
    let mut row = 0usize;
    while row + 8 <= active_rows {
        #[cfg(target_arch = "aarch64")]
        {
            assert!(
                (row + 7) * stride + row_len <= data.len()
                    && batch.soa_a.len() >= row_len * 16
                    && batch.soa_b.len() >= row_len * 16
            );
            // SAFETY: Bounds verified above (`row + 8 <= active_rows`).
            unsafe {
                super::batch8_pack_neon::pack_8rows_to_soa8(
                    data,
                    stride,
                    row,
                    row_len,
                    &mut batch.soa_a,
                );
                let out_in_a = super::batch8_neon::smooth_fft_soa8_neon(
                    &mut batch.soa_a,
                    &mut batch.soa_b,
                    row_plan,
                    inverse,
                );
                let out_soa = if out_in_a { &batch.soa_a } else { &batch.soa_b };
                super::batch8_pack_neon::unpack_soa8_to_8rows(
                    out_soa,
                    data,
                    stride,
                    row,
                    row_len,
                    inverse.then_some(1.0_f32 / (row_len as f32)),
                );
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let base = row * stride;
            for c in 0..row_len {
                let mut vr = [0.0_f32; 8];
                let mut vi = [0.0_f32; 8];
                for l in 0..8 {
                    let v = data[base + l * stride + c];
                    vr[l] = v.re;
                    vi[l] = v.im;
                }
                batch.re[c] = vr;
                batch.im[c] = vi;
            }
            super::kernels_batch8_scalar::fft_1d_batch8_f32(batch, row_plan, inverse);
            for c in 0..row_len {
                let vr = batch.re[c];
                let vi = batch.im[c];
                for l in 0..8 {
                    data[base + l * stride + c] = Complex32::new(vr[l], vi[l]);
                }
            }
        }
        row += 8;
    }
    while row < active_rows {
        let start = row * stride;
        smooth_fft_1d_dispatched(
            &mut data[start..start + row_len],
            scratch,
            row_plan,
            inverse,
        );
        row += 1;
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn smooth_fft_2d_pruned_f32_batch8(
    plans: &mut [SmoothPlan1d<Complex32>; 2],
    next_plan_slot: &mut usize,
    scratch: &mut Vec<Complex32>,
    col_buf: &mut Vec<Complex32>,
    batch: &mut Batch8Bufs,
    data: &mut [Complex32],
    width: usize,
    height: usize,
    active_cols: usize,
    active_read_rows: usize,
    active_write_rows: usize,
    inverse: bool,
) {
    let (row_slot, col_slot) = ensure_smooth_plan_pair(plans, next_plan_slot, width, height);
    let max_dim = width.max(height);
    if scratch.len() < max_dim {
        scratch.resize(max_dim, Complex32::ZERO);
    }
    if width > 1 {
        let row_plan = &plans[row_slot];
        transform_rows_batch8_f32(
            data,
            width,
            width,
            active_read_rows,
            batch,
            scratch,
            row_plan,
            inverse,
        );
    }
    if height > 1 {
        let col_plan = &plans[col_slot];
        transform_columns_batch8_f32(
            data,
            width,
            height,
            active_cols,
            active_read_rows,
            active_write_rows,
            batch,
            col_buf,
            scratch,
            col_plan,
            inverse,
        );
    }
}

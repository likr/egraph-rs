use super::kernels::smooth_fft_1d_dispatched;
use super::kernels_batch8_scalar::{Batch8Float, fft_1d_batch8};
use super::plan::{SmoothComplex, SmoothPlan1d, ensure_smooth_plan_pair};

#[derive(Debug, Clone)]
pub(super) struct Batch8Bufs<T: Copy + Default> {
    pub(super) re: Vec<[T; 8]>,
    pub(super) im: Vec<[T; 8]>,
    pub(super) scr_re: Vec<[T; 8]>,
    pub(super) scr_im: Vec<[T; 8]>,
}

impl<T: Copy + Default> Default for Batch8Bufs<T> {
    fn default() -> Self {
        Self {
            re: Vec::new(),
            im: Vec::new(),
            scr_re: Vec::new(),
            scr_im: Vec::new(),
        }
    }
}

impl<T: Batch8Float> Batch8Bufs<T> {
    pub(super) fn ensure_len(&mut self, len: usize) {
        if self.re.len() < len {
            self.re.resize(len, [T::ZERO; 8]);
        }
        if self.im.len() < len {
            self.im.resize(len, [T::ZERO; 8]);
        }
        if self.scr_re.len() < len {
            self.scr_re.resize(len, [T::ZERO; 8]);
        }
        if self.scr_im.len() < len {
            self.scr_im.resize(len, [T::ZERO; 8]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn transform_columns_batch8<T: Batch8Float>(
    data: &mut [T::Complex],
    stride: usize,
    height: usize,
    active_cols: usize,
    active_read_rows: usize,
    active_write_rows: usize,
    batch: &mut Batch8Bufs<T>,
    col_buf: &mut Vec<T::Complex>,
    scratch: &mut [T::Complex],
    col_plan: &SmoothPlan1d<T::Complex>,
    inverse: bool,
) {
    batch.ensure_len(height);
    let mut col = 0usize;
    while col + 8 <= active_cols {
        for r in 0..active_read_rows {
            let row = &data[r * stride + col..r * stride + col + 8];
            let mut vr = [T::ZERO; 8];
            let mut vi = [T::ZERO; 8];
            for l in 0..8 {
                let (re, im) = T::complex_parts(row[l]);
                vr[l] = re;
                vi[l] = im;
            }
            batch.re[r] = vr;
            batch.im[r] = vi;
        }
        if active_read_rows < height {
            batch.re[active_read_rows..height].fill([T::ZERO; 8]);
            batch.im[active_read_rows..height].fill([T::ZERO; 8]);
        }
        fft_1d_batch8(batch, col_plan, inverse);
        for r in 0..active_write_rows {
            let row = &mut data[r * stride + col..r * stride + col + 8];
            let vr = batch.re[r];
            let vi = batch.im[r];
            for l in 0..8 {
                row[l] = T::make_complex(vr[l], vi[l]);
            }
        }
        col += 8;
    }
    if col < active_cols {
        if col_buf.len() < height {
            col_buf.resize(height, T::Complex::ZERO);
        }
        let cslice = &mut col_buf[..height];
        for c in col..active_cols {
            for r in 0..active_read_rows {
                cslice[r] = data[r * stride + c];
            }
            if active_read_rows < height {
                cslice[active_read_rows..height].fill(T::Complex::ZERO);
            }
            smooth_fft_1d_dispatched(cslice, scratch, col_plan, inverse);
            for r in 0..active_write_rows {
                data[r * stride + c] = cslice[r];
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn transform_rows_batch8<T: Batch8Float>(
    data: &mut [T::Complex],
    stride: usize,
    row_len: usize,
    active_rows: usize,
    batch: &mut Batch8Bufs<T>,
    scratch: &mut [T::Complex],
    row_plan: &SmoothPlan1d<T::Complex>,
    inverse: bool,
) {
    batch.ensure_len(row_len);
    let mut row = 0usize;
    while row + 8 <= active_rows {
        let base = row * stride;
        for c in 0..row_len {
            let mut vr = [T::ZERO; 8];
            let mut vi = [T::ZERO; 8];
            for l in 0..8 {
                let (re, im) = T::complex_parts(data[base + l * stride + c]);
                vr[l] = re;
                vi[l] = im;
            }
            batch.re[c] = vr;
            batch.im[c] = vi;
        }
        fft_1d_batch8(batch, row_plan, inverse);
        for c in 0..row_len {
            let vr = batch.re[c];
            let vi = batch.im[c];
            for l in 0..8 {
                data[base + l * stride + c] = T::make_complex(vr[l], vi[l]);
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
pub(super) fn smooth_fft_2d_pruned_batch8<T: Batch8Float>(
    plans: &mut [SmoothPlan1d<T::Complex>; 2],
    next_plan_slot: &mut usize,
    scratch: &mut Vec<T::Complex>,
    col_buf: &mut Vec<T::Complex>,
    batch: &mut Batch8Bufs<T>,
    data: &mut [T::Complex],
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
        scratch.resize(max_dim, T::Complex::ZERO);
    }
    if width > 1 {
        let row_plan = &plans[row_slot];
        transform_rows_batch8(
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
        transform_columns_batch8(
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

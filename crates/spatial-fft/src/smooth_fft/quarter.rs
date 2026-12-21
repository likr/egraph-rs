use egraph_core::{CoreError, CoreResult};

use super::is_smooth_235;
use super::kernels::smooth_fft_1d_dispatched;
use super::kernels_batch8::Batch8Bufs;
use super::kernels_batch8_scalar::{Batch8Float, fft_1d_batch8};
use super::plan::{SmoothComplex, SmoothPlan1d};

pub(super) fn validate_quarter_dims(
    buf_len: usize,
    pad_nx: usize,
    pad_ny: usize,
    context: &'static str,
) -> CoreResult<(usize, usize)> {
    if pad_nx < 2 || !pad_nx.is_multiple_of(2) || !is_smooth_235(pad_nx) {
        return Err(CoreError::invalid_input(format!(
            "D2-even quarter FFT pad_nx must be an even {{2,3,5}}-smooth integer >= 2, got {pad_nx}"
        )));
    }
    if pad_ny < 2 || !pad_ny.is_multiple_of(2) || !is_smooth_235(pad_ny) {
        return Err(CoreError::invalid_input(format!(
            "D2-even quarter FFT pad_ny must be an even {{2,3,5}}-smooth integer >= 2, got {pad_ny}"
        )));
    }
    let q_stride = pad_nx / 2 + 1;
    let q_rows = pad_ny / 2 + 1;
    let expected = q_rows
        .checked_mul(q_stride)
        .ok_or_else(|| CoreError::invalid_input("D2-even quarter FFT dimensions overflow usize"))?;
    if buf_len != expected {
        return Err(CoreError::dimension_mismatch(expected, buf_len, context));
    }
    Ok((q_stride, q_rows))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn fft_2d_d2_even_quarter_complex_batch8<T: Batch8Float>(
    quarter: &mut [T::Complex],
    pad_nx: usize,
    pad_ny: usize,
    batch: &mut Batch8Bufs<T>,
    row_buf: &mut Vec<T::Complex>,
    scratch: &mut Vec<T::Complex>,
    row_plan: &SmoothPlan1d<T::Complex>,
    col_plan: &SmoothPlan1d<T::Complex>,
) {
    let half_nx = pad_nx / 2;
    let half_ny = pad_ny / 2;
    let q_stride = half_nx + 1;
    let q_rows = half_ny + 1;
    let max_dim = pad_nx.max(pad_ny);
    batch.ensure_len(max_dim);
    if row_buf.len() < max_dim {
        row_buf.resize(max_dim, T::Complex::ZERO);
    }
    if scratch.len() < max_dim {
        scratch.resize(max_dim, T::Complex::ZERO);
    }

    // 1. Row transforms over v in 0..=half_ny using even mirror symmetry along u.
    let mut v = 0usize;
    while v + 8 <= q_rows {
        for u in 0..=half_nx {
            let mut vr = [T::ZERO; 8];
            let mut vi = [T::ZERO; 8];
            for l in 0..8 {
                let (re, im) = T::complex_parts(quarter[(v + l) * q_stride + u]);
                vr[l] = re;
                vi[l] = im;
            }
            batch.re[u] = vr;
            batch.im[u] = vi;
            if u >= 1 && u < half_nx {
                batch.re[pad_nx - u] = vr;
                batch.im[pad_nx - u] = vi;
            }
        }
        fft_1d_batch8(batch, row_plan, false);
        for kx in 0..=half_nx {
            let vr = batch.re[kx];
            let vi = batch.im[kx];
            for l in 0..8 {
                quarter[(v + l) * q_stride + kx] = T::make_complex(vr[l], vi[l]);
            }
        }
        v += 8;
    }
    while v < q_rows {
        let q_row = &mut quarter[v * q_stride..(v + 1) * q_stride];
        row_buf[..q_stride].copy_from_slice(q_row);
        for u in 1..half_nx {
            row_buf[pad_nx - u] = q_row[u];
        }
        smooth_fft_1d_dispatched(&mut row_buf[..pad_nx], scratch, row_plan, false);
        q_row.copy_from_slice(&row_buf[..q_stride]);
        v += 1;
    }

    // 2. Column transforms over kx in 0..=half_nx using even mirror symmetry along v.
    let mut kx = 0usize;
    while kx + 8 <= q_stride {
        for row_v in 0..=half_ny {
            let mut vr = [T::ZERO; 8];
            let mut vi = [T::ZERO; 8];
            let base = row_v * q_stride + kx;
            for l in 0..8 {
                let (re, im) = T::complex_parts(quarter[base + l]);
                vr[l] = re;
                vi[l] = im;
            }
            batch.re[row_v] = vr;
            batch.im[row_v] = vi;
            if row_v >= 1 && row_v < half_ny {
                batch.re[pad_ny - row_v] = vr;
                batch.im[pad_ny - row_v] = vi;
            }
        }
        fft_1d_batch8(batch, col_plan, false);
        for ky in 0..=half_ny {
            let vr = batch.re[ky];
            let vi = batch.im[ky];
            let base = ky * q_stride + kx;
            for l in 0..8 {
                quarter[base + l] = T::make_complex(vr[l], vi[l]);
            }
        }
        kx += 8;
    }
    while kx < q_stride {
        for row_v in 0..=half_ny {
            let val = quarter[row_v * q_stride + kx];
            row_buf[row_v] = val;
            if row_v >= 1 && row_v < half_ny {
                row_buf[pad_ny - row_v] = val;
            }
        }
        smooth_fft_1d_dispatched(&mut row_buf[..pad_ny], scratch, col_plan, false);
        for ky in 0..=half_ny {
            quarter[ky * q_stride + kx] = row_buf[ky];
        }
        kx += 1;
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn fft_2d_d2_even_quarter_real_batch8<T: Batch8Float>(
    quarter: &mut [T],
    pad_nx: usize,
    pad_ny: usize,
    batch: &mut Batch8Bufs<T>,
    row_buf: &mut Vec<T::Complex>,
    scratch: &mut Vec<T::Complex>,
    row_plan: &SmoothPlan1d<T::Complex>,
    col_plan: &SmoothPlan1d<T::Complex>,
) {
    let half_nx = pad_nx / 2;
    let half_ny = pad_ny / 2;
    let q_stride = half_nx + 1;
    let q_rows = half_ny + 1;
    let max_dim = pad_nx.max(pad_ny);
    batch.ensure_len(max_dim);
    if row_buf.len() < max_dim {
        row_buf.resize(max_dim, T::Complex::ZERO);
    }
    if scratch.len() < max_dim {
        scratch.resize(max_dim, T::Complex::ZERO);
    }

    // 1. Row transforms: pack pairs of real-even rows into (re, im) -> 16 rows per batch8 call.
    let num_row_pairs = q_rows / 2;
    let mut pair = 0usize;
    while pair + 8 <= num_row_pairs {
        for u in 0..=half_nx {
            let mut vr = [T::ZERO; 8];
            let mut vi = [T::ZERO; 8];
            for l in 0..8 {
                let va = (pair + l) * 2;
                vr[l] = quarter[va * q_stride + u];
                vi[l] = quarter[(va + 1) * q_stride + u];
            }
            batch.re[u] = vr;
            batch.im[u] = vi;
            if u >= 1 && u < half_nx {
                batch.re[pad_nx - u] = vr;
                batch.im[pad_nx - u] = vi;
            }
        }
        fft_1d_batch8(batch, row_plan, false);
        for kx in 0..=half_nx {
            let vr = batch.re[kx];
            let vi = batch.im[kx];
            for l in 0..8 {
                let va = (pair + l) * 2;
                quarter[va * q_stride + kx] = vr[l];
                quarter[(va + 1) * q_stride + kx] = vi[l];
            }
        }
        pair += 8;
    }
    while pair < num_row_pairs {
        let va = pair * 2;
        let vb = va + 1;
        for u in 0..=half_nx {
            let c = T::make_complex(quarter[va * q_stride + u], quarter[vb * q_stride + u]);
            row_buf[u] = c;
            if u >= 1 && u < half_nx {
                row_buf[pad_nx - u] = c;
            }
        }
        smooth_fft_1d_dispatched(&mut row_buf[..pad_nx], scratch, row_plan, false);
        for kx in 0..=half_nx {
            let (ra, rb) = T::complex_parts(row_buf[kx]);
            quarter[va * q_stride + kx] = ra;
            quarter[vb * q_stride + kx] = rb;
        }
        pair += 1;
    }
    if !q_rows.is_multiple_of(2) {
        let v_last = q_rows - 1;
        for u in 0..=half_nx {
            let c = T::make_complex(quarter[v_last * q_stride + u], T::ZERO);
            row_buf[u] = c;
            if u >= 1 && u < half_nx {
                row_buf[pad_nx - u] = c;
            }
        }
        smooth_fft_1d_dispatched(&mut row_buf[..pad_nx], scratch, row_plan, false);
        for kx in 0..=half_nx {
            quarter[v_last * q_stride + kx] = T::complex_parts(row_buf[kx]).0;
        }
    }

    // 2. Column transforms: pack pairs of real-even columns into (re, im) -> 16 cols per batch8 call.
    let num_col_pairs = q_stride / 2;
    let mut cpair = 0usize;
    while cpair + 8 <= num_col_pairs {
        for v in 0..=half_ny {
            let mut vr = [T::ZERO; 8];
            let mut vi = [T::ZERO; 8];
            let row_base = v * q_stride;
            for l in 0..8 {
                let kxa = (cpair + l) * 2;
                vr[l] = quarter[row_base + kxa];
                vi[l] = quarter[row_base + kxa + 1];
            }
            batch.re[v] = vr;
            batch.im[v] = vi;
            if v >= 1 && v < half_ny {
                batch.re[pad_ny - v] = vr;
                batch.im[pad_ny - v] = vi;
            }
        }
        fft_1d_batch8(batch, col_plan, false);
        for ky in 0..=half_ny {
            let vr = batch.re[ky];
            let vi = batch.im[ky];
            let row_base = ky * q_stride;
            for l in 0..8 {
                let kxa = (cpair + l) * 2;
                quarter[row_base + kxa] = vr[l];
                quarter[row_base + kxa + 1] = vi[l];
            }
        }
        cpair += 8;
    }
    while cpair < num_col_pairs {
        let kxa = cpair * 2;
        let kxb = kxa + 1;
        for v in 0..=half_ny {
            let row_base = v * q_stride;
            let c = T::make_complex(quarter[row_base + kxa], quarter[row_base + kxb]);
            row_buf[v] = c;
            if v >= 1 && v < half_ny {
                row_buf[pad_ny - v] = c;
            }
        }
        smooth_fft_1d_dispatched(&mut row_buf[..pad_ny], scratch, col_plan, false);
        for (ky, &val) in row_buf.iter().enumerate().take(half_ny + 1) {
            let (ca, cb) = T::complex_parts(val);
            let row_base = ky * q_stride;
            quarter[row_base + kxa] = ca;
            quarter[row_base + kxb] = cb;
        }
        cpair += 1;
    }
    if !q_stride.is_multiple_of(2) {
        let kx_last = q_stride - 1;
        for v in 0..=half_ny {
            let c = T::make_complex(quarter[v * q_stride + kx_last], T::ZERO);
            row_buf[v] = c;
            if v >= 1 && v < half_ny {
                row_buf[pad_ny - v] = c;
            }
        }
        smooth_fft_1d_dispatched(&mut row_buf[..pad_ny], scratch, col_plan, false);
        for ky in 0..=half_ny {
            quarter[ky * q_stride + kx_last] = T::complex_parts(row_buf[ky]).0;
        }
    }
}

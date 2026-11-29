use super::Complex64;

const TILE_W: usize = 8;

/// Dispatches an in-place 1D Radix-4/2 Cooley-Tukey FFT using precomputed bit-reversal swap
/// pairs and forward unit-root twiddles.
#[inline]
pub(super) fn fft_1d_dispatched(
    data: &mut [Complex64],
    swaps: &[(u32, u32)],
    twiddles_fwd: &[Complex64],
    inverse: bool,
) {
    if inverse {
        fft_1d_core::<true>(data, swaps, twiddles_fwd);
    } else {
        fft_1d_core::<false>(data, swaps, twiddles_fwd);
    }
}

fn fft_1d_core<const INVERSE: bool>(
    data: &mut [Complex64],
    swaps: &[(u32, u32)],
    twiddles_fwd: &[Complex64],
) {
    let n = data.len();
    if n <= 1 {
        return;
    }

    for &(i, j) in swaps {
        data.swap(i as usize, j as usize);
    }

    // Specialized zero-multiplication base stage: len=4 when log2(n) is even, len=2 when odd.
    let mut quarter = if n.trailing_zeros().is_multiple_of(2) {
        let mut base = 0usize;
        while base < n {
            let a0 = data[base];
            let a1 = data[base + 1];
            let a2 = data[base + 2];
            let a3 = data[base + 3];
            let s0 = a0 + a1;
            let d0 = a0 - a1;
            let s1 = a2 + a3;
            let d1 = a2 - a3;
            let d1_rot = if INVERSE {
                Complex64::new(-d1.im, d1.re)
            } else {
                Complex64::new(d1.im, -d1.re)
            };
            data[base] = s0 + s1;
            data[base + 1] = d0 + d1_rot;
            data[base + 2] = s0 - s1;
            data[base + 3] = d0 - d1_rot;
            base += 4;
        }
        4usize
    } else {
        let mut base = 0usize;
        while base < n {
            let a0 = data[base];
            let a1 = data[base + 1];
            data[base] = a0 + a1;
            data[base + 1] = a0 - a1;
            base += 2;
        }
        2usize
    };

    // Remaining Radix-4 DIT stages: after Radix-2 bit-reversal, sub-block offsets
    // (0, q, 2q, 3q) hold residues (0, 2, 1, 3) so w2 multiplies +q and w1 multiplies +2q.
    while 4 * quarter <= n {
        let len = 4 * quarter;
        let step = n / len;
        let q = quarter;
        let q2 = 2 * q;
        let q3 = 3 * q;
        let mut base = 0usize;
        while base < n {
            for k in 0..q {
                let tw_idx = k * step;
                let t1 = twiddles_fwd[tw_idx];
                let t2 = twiddles_fwd[2 * tw_idx];
                let t3 = twiddles_fwd[3 * tw_idx];
                let (w1, w2, w3) = if INVERSE {
                    (t1.conj(), t2.conj(), t3.conj())
                } else {
                    (t1, t2, t3)
                };
                let i0 = base + k;
                let i1 = i0 + q;
                let i2 = i0 + q2;
                let i3 = i0 + q3;
                let b0 = data[i0];
                let b1 = data[i1] * w2;
                let b2 = data[i2] * w1;
                let b3 = data[i3] * w3;
                let s0 = b0 + b1;
                let d0 = b0 - b1;
                let s1 = b2 + b3;
                let d1 = b2 - b3;
                let d1_rot = if INVERSE {
                    Complex64::new(-d1.im, d1.re)
                } else {
                    Complex64::new(d1.im, -d1.re)
                };
                data[i0] = s0 + s1;
                data[i1] = d0 + d1_rot;
                data[i2] = s0 - s1;
                data[i3] = d0 - d1_rot;
            }
            base += len;
        }
        quarter = len;
    }

    if INVERSE {
        let inv_n = 1.0 / (n as f64);
        for val in data.iter_mut() {
            *val = val.scale(inv_n);
        }
    }
}

/// Transforms columns `col_start..col_end` in `TILE_W` column blocks via contiguous `col_buf`.
///
/// Only rows `0..active_read_rows` are gathered from `data` (remaining rows up to `height` are
/// zero-filled), and only rows `0..active_write_rows` are scattered back to `data`.
#[allow(clippy::too_many_arguments)]
pub(super) fn transform_columns(
    data: &mut [Complex64],
    width: usize,
    height: usize,
    col_start: usize,
    col_end: usize,
    active_read_rows: usize,
    active_write_rows: usize,
    col_buf: &mut Vec<Complex64>,
    swaps: &[(u32, u32)],
    twiddles_fwd: &[Complex64],
    inverse: bool,
) {
    let needed = TILE_W * height;
    if col_buf.len() < needed {
        col_buf.resize(needed, Complex64::ZERO);
    }

    let mut col = col_start;
    while col < col_end {
        let tile = (col_end - col).min(TILE_W);
        for row in 0..active_read_rows {
            let src_row = row * width + col;
            for t in 0..tile {
                col_buf[t * height + row] = data[src_row + t];
            }
        }
        if active_read_rows < height {
            for t in 0..tile {
                col_buf[t * height + active_read_rows..(t + 1) * height].fill(Complex64::ZERO);
            }
        }
        for t in 0..tile {
            let col_slice = &mut col_buf[t * height..(t + 1) * height];
            fft_1d_dispatched(col_slice, swaps, twiddles_fwd, inverse);
        }
        for row in 0..active_write_rows {
            let dst_row = row * width + col;
            for t in 0..tile {
                data[dst_row + t] = col_buf[t * height + row];
            }
        }
        col += tile;
    }
}

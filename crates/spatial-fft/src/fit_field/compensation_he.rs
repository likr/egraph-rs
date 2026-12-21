use std::f64::consts::TAU;

use crate::fft::Complex64;
use crate::fft_r2c::Complex32;

/// Evaluates the 1D separable Hockney-Eastwood bilinear multiplier
/// `M_HE(theta) = (sin(theta/2) / (theta/2))^4 / ((2 + cos(theta)) / 3)^2`.
#[inline]
pub(super) fn m_he_1d(theta: f64) -> f64 {
    let t = theta.abs();
    if t < 1e-4 {
        let t2 = t * t;
        let t4 = t2 * t2;
        let t6 = t4 * t2;
        return 1.0 + t2 / 6.0 + t4 / 80.0 - t6 / 10_080.0;
    }
    let half = 0.5 * t;
    let sinc = half.sin() / half;
    let s2 = sinc * sinc;
    let s4 = s2 * s2;
    let sigma = (2.0 + t.cos()) / 3.0;
    s4 / (sigma * sigma)
}

#[cfg(test)]
#[inline]
fn build_m_he_axis(n: usize) -> Vec<f64> {
    let half = n / 2;
    let scale = TAU / (n as f64);
    (0..n)
        .map(|k| {
            let signed = if k <= half {
                k as f64
            } else {
                k as f64 - n as f64
            };
            m_he_1d(signed * scale)
        })
        .collect()
}

/// Applies the blended separable Hockney-Eastwood multiplier to an `f64` real-even packed
/// kernel spectrum `FFT(K_1) + i * FFT(K_2)` and returns the exact spatial `2x2` origin values
/// `(G_1[du][dv], G_2[du][dv])` via D2-even inverse DFT without extra 2D FFT allocations.
#[cfg(test)]
pub(super) fn apply_he_separable_f64(
    buf: &mut [Complex64],
    pad_nx: usize,
    pad_ny: usize,
    blend: f64,
) -> ([[f64; 4]; 4], [[f64; 4]; 4]) {
    let mx = build_m_he_axis(pad_nx);
    let my = build_m_he_axis(pad_ny);
    let cos_x: Vec<f64> = (0..pad_nx)
        .map(|kx| (TAU * (kx as f64) / (pad_nx as f64)).cos())
        .collect();
    let cos_y: Vec<f64> = (0..pad_ny)
        .map(|ky| (TAU * (ky as f64) / (pad_ny as f64)).cos())
        .collect();

    let mut g1_acc = [[0.0_f64; 2]; 2];
    let mut g2_acc = [[0.0_f64; 2]; 2];

    for ky in 0..pad_ny {
        let my_k = my[ky];
        let cy = cos_y[ky];
        let row = ky * pad_nx;
        let (mut r1_0, mut r1_1) = (0.0_f64, 0.0_f64);
        let (mut r2_0, mut r2_1) = (0.0_f64, 0.0_f64);
        for kx in 0..pad_nx {
            let mult = 1.0 + blend * (mx[kx] * my_k - 1.0);
            let slot = &mut buf[row + kx];
            slot.re *= mult;
            slot.im *= mult;
            let cx = cos_x[kx];
            r1_0 += slot.re;
            r1_1 += slot.re * cx;
            r2_0 += slot.im;
            r2_1 += slot.im * cx;
        }
        g1_acc[0][0] += r1_0;
        g1_acc[1][0] += r1_1;
        g1_acc[0][1] += r1_0 * cy;
        g1_acc[1][1] += r1_1 * cy;
        g2_acc[0][0] += r2_0;
        g2_acc[1][0] += r2_1;
        g2_acc[0][1] += r2_0 * cy;
        g2_acc[1][1] += r2_1 * cy;
    }

    let inv_area = 1.0 / ((pad_nx * pad_ny) as f64);
    let mut g1_nonneg = [[0.0_f64; 4]; 4];
    let mut g2_nonneg = [[0.0_f64; 4]; 4];
    for du in 0..2 {
        for dv in 0..2 {
            g1_nonneg[du][dv] = g1_acc[du][dv] * inv_area;
            g2_nonneg[du][dv] = g2_acc[du][dv] * inv_area;
        }
    }
    (g1_nonneg, g2_nonneg)
}

/// Applies the blended separable Hockney-Eastwood multiplier to an `f32` real-even packed
/// kernel spectrum `FFT(K_1) + i * FFT(K_2)` and returns the exact spatial `2x2` origin values
/// `(G_1[du][dv], G_2[du][dv])` in `f64` precision.
#[cfg(test)]
pub(super) fn apply_he_separable_f32(
    buf: &mut [Complex32],
    pad_nx: usize,
    pad_ny: usize,
    blend: f64,
) -> ([[f64; 4]; 4], [[f64; 4]; 4]) {
    let mx = build_m_he_axis(pad_nx);
    let my = build_m_he_axis(pad_ny);
    let cos_x: Vec<f64> = (0..pad_nx)
        .map(|kx| (TAU * (kx as f64) / (pad_nx as f64)).cos())
        .collect();
    let cos_y: Vec<f64> = (0..pad_ny)
        .map(|ky| (TAU * (ky as f64) / (pad_ny as f64)).cos())
        .collect();

    let mut g1_acc = [[0.0_f64; 2]; 2];
    let mut g2_acc = [[0.0_f64; 2]; 2];

    for ky in 0..pad_ny {
        let my_k = my[ky];
        let cy = cos_y[ky];
        let row = ky * pad_nx;
        let (mut r1_0, mut r1_1) = (0.0_f64, 0.0_f64);
        let (mut r2_0, mut r2_1) = (0.0_f64, 0.0_f64);
        for kx in 0..pad_nx {
            let mult = 1.0 + blend * (mx[kx] * my_k - 1.0);
            let slot = &mut buf[row + kx];
            let re = f64::from(slot.re) * mult;
            let im = f64::from(slot.im) * mult;
            slot.re = re as f32;
            slot.im = im as f32;
            let cx = cos_x[kx];
            r1_0 += re;
            r1_1 += re * cx;
            r2_0 += im;
            r2_1 += im * cx;
        }
        g1_acc[0][0] += r1_0;
        g1_acc[1][0] += r1_1;
        g1_acc[0][1] += r1_0 * cy;
        g1_acc[1][1] += r1_1 * cy;
        g2_acc[0][0] += r2_0;
        g2_acc[1][0] += r2_1;
        g2_acc[0][1] += r2_0 * cy;
        g2_acc[1][1] += r2_1 * cy;
    }

    let inv_area = 1.0 / ((pad_nx * pad_ny) as f64);
    let mut g1_nonneg = [[0.0_f64; 4]; 4];
    let mut g2_nonneg = [[0.0_f64; 4]; 4];
    for du in 0..2 {
        for dv in 0..2 {
            g1_nonneg[du][dv] = g1_acc[du][dv] * inv_area;
            g2_nonneg[du][dv] = g2_acc[du][dv] * inv_area;
        }
    }
    (g1_nonneg, g2_nonneg)
}

/// Quarter-spectrum `[0..=pad_ny/2] x [0..=pad_nx/2]` variant of [`apply_he_separable_f64`].
pub(super) fn apply_he_separable_quarter_f64(
    quarter: &mut [Complex64],
    pad_nx: usize,
    pad_ny: usize,
    blend: f64,
) -> ([[f64; 4]; 4], [[f64; 4]; 4]) {
    let half_nx = pad_nx / 2;
    let half_ny = pad_ny / 2;
    let q_stride = half_nx + 1;
    let scale_x = TAU / (pad_nx as f64);
    let scale_y = TAU / (pad_ny as f64);
    let cos_x: Vec<f64> = (0..=half_nx)
        .map(|kx| ((kx as f64) * scale_x).cos())
        .collect();
    let cos_y: Vec<f64> = (0..=half_ny)
        .map(|ky| ((ky as f64) * scale_y).cos())
        .collect();
    let mx_full: Vec<f64> = (0..=half_nx)
        .map(|kx| m_he_1d((kx as f64) * scale_x))
        .collect();
    let my_full: Vec<f64> = (0..=half_ny)
        .map(|ky| m_he_1d((ky as f64) * scale_y))
        .collect();

    let mut g1_acc = [[0.0_f64; 2]; 2];
    let mut g2_acc = [[0.0_f64; 2]; 2];

    for ky in 0..=half_ny {
        let my_k = my_full[ky];
        let cy = cos_y[ky];
        let wy = if ky == 0 || ky == half_ny { 1.0 } else { 2.0 };
        let row = ky * q_stride;
        let (mut r1_0, mut r1_1) = (0.0_f64, 0.0_f64);
        let (mut r2_0, mut r2_1) = (0.0_f64, 0.0_f64);
        for kx in 0..=half_nx {
            let wx = if kx == 0 || kx == half_nx { 1.0 } else { 2.0 };
            let mult = 1.0 + blend * (mx_full[kx] * my_k - 1.0);
            let slot = &mut quarter[row + kx];
            slot.re *= mult;
            slot.im *= mult;
            let cx = cos_x[kx];
            let re_w = wx * slot.re;
            let im_w = wx * slot.im;
            r1_0 += re_w;
            r1_1 += re_w * cx;
            r2_0 += im_w;
            r2_1 += im_w * cx;
        }
        g1_acc[0][0] += wy * r1_0;
        g1_acc[1][0] += wy * r1_1;
        g1_acc[0][1] += wy * r1_0 * cy;
        g1_acc[1][1] += wy * r1_1 * cy;
        g2_acc[0][0] += wy * r2_0;
        g2_acc[1][0] += wy * r2_1;
        g2_acc[0][1] += wy * r2_0 * cy;
        g2_acc[1][1] += wy * r2_1 * cy;
    }

    let inv_area = 1.0 / ((pad_nx * pad_ny) as f64);
    let mut g1_nonneg = [[0.0_f64; 4]; 4];
    let mut g2_nonneg = [[0.0_f64; 4]; 4];
    for du in 0..2 {
        for dv in 0..2 {
            g1_nonneg[du][dv] = g1_acc[du][dv] * inv_area;
            g2_nonneg[du][dv] = g2_acc[du][dv] * inv_area;
        }
    }
    (g1_nonneg, g2_nonneg)
}

/// Quarter-spectrum `[0..=pad_ny/2] x [0..=pad_nx/2]` variant of [`apply_he_separable_f32`].
pub(super) fn apply_he_separable_quarter_f32(
    quarter: &mut [Complex32],
    pad_nx: usize,
    pad_ny: usize,
    blend: f64,
) -> ([[f64; 4]; 4], [[f64; 4]; 4]) {
    let half_nx = pad_nx / 2;
    let half_ny = pad_ny / 2;
    let q_stride = half_nx + 1;
    let scale_x = TAU / (pad_nx as f64);
    let scale_y = TAU / (pad_ny as f64);
    let cos_x: Vec<f64> = (0..=half_nx)
        .map(|kx| ((kx as f64) * scale_x).cos())
        .collect();
    let cos_y: Vec<f64> = (0..=half_ny)
        .map(|ky| ((ky as f64) * scale_y).cos())
        .collect();
    let mx: Vec<f64> = (0..=half_nx)
        .map(|kx| m_he_1d((kx as f64) * scale_x))
        .collect();
    let my: Vec<f64> = (0..=half_ny)
        .map(|ky| m_he_1d((ky as f64) * scale_y))
        .collect();

    let mut g1_acc = [[0.0_f64; 2]; 2];
    let mut g2_acc = [[0.0_f64; 2]; 2];

    for ky in 0..=half_ny {
        let my_k = my[ky];
        let cy = cos_y[ky];
        let wy = if ky == 0 || ky == half_ny { 1.0 } else { 2.0 };
        let row = ky * q_stride;
        let (mut r1_0, mut r1_1) = (0.0_f64, 0.0_f64);
        let (mut r2_0, mut r2_1) = (0.0_f64, 0.0_f64);
        for kx in 0..=half_nx {
            let wx = if kx == 0 || kx == half_nx { 1.0 } else { 2.0 };
            let mult = 1.0 + blend * (mx[kx] * my_k - 1.0);
            let slot = &mut quarter[row + kx];
            let re = f64::from(slot.re) * mult;
            let im = f64::from(slot.im) * mult;
            slot.re = re as f32;
            slot.im = im as f32;
            let cx = cos_x[kx];
            let re_w = wx * re;
            let im_w = wx * im;
            r1_0 += re_w;
            r1_1 += re_w * cx;
            r2_0 += im_w;
            r2_1 += im_w * cx;
        }
        g1_acc[0][0] += wy * r1_0;
        g1_acc[1][0] += wy * r1_1;
        g1_acc[0][1] += wy * r1_0 * cy;
        g1_acc[1][1] += wy * r1_1 * cy;
        g2_acc[0][0] += wy * r2_0;
        g2_acc[1][0] += wy * r2_1;
        g2_acc[0][1] += wy * r2_0 * cy;
        g2_acc[1][1] += wy * r2_1 * cy;
    }

    let inv_area = 1.0 / ((pad_nx * pad_ny) as f64);
    let mut g1_nonneg = [[0.0_f64; 4]; 4];
    let mut g2_nonneg = [[0.0_f64; 4]; 4];
    for du in 0..2 {
        for dv in 0..2 {
            g1_nonneg[du][dv] = g1_acc[du][dv] * inv_area;
            g2_nonneg[du][dv] = g2_acc[du][dv] * inv_area;
        }
    }
    (g1_nonneg, g2_nonneg)
}

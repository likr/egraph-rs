use std::f64::consts::{PI, TAU};

use egraph_core::CoreResult;

use crate::fft::Complex64;
use crate::fft_r2c::Complex32;
use crate::smooth_fft::SmoothFft2dWorkspace;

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

#[inline]
fn sinc2(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 1e-4 {
        let x2 = ax * ax;
        let x4 = x2 * x2;
        return 1.0 - x2 / 3.0 + (2.0 / 45.0) * x4;
    }
    let s = ax.sin() / ax;
    s * s
}

/// Evaluates modified Bessel functions `(K_0(z), K_1(z))` for `z > 0` to ~1e-15 relative
/// accuracy using the Schwinger hyperbolic-cosine integral and trapezoidal quadrature.
#[inline]
pub(super) fn bessel_k0_k1(z: f64) -> (f64, f64) {
    if !z.is_finite() || z <= 0.0 {
        return (0.0, 0.0);
    }
    if z > 700.0 {
        return (0.0, 0.0);
    }
    let t_max = (1.0 + 40.0 / z).acosh();
    let steps = if z >= 0.2 { 32usize } else { 48usize };
    let dt = t_max / (steps as f64);
    let mut s0 = 0.5_f64;
    let mut s1 = 0.5_f64;
    for i in 1..steps {
        let t = (i as f64) * dt;
        let ct = t.cosh();
        let w = (-z * (ct - 1.0)).exp();
        s0 += w;
        s1 += ct * w;
    }
    let scale = dt * (-z).exp();
    (s0 * scale, s1 * scale)
}

/// Computes the alias-corrected 2D optimal Hockney-Eastwood quarter-spectrum `(G_1, G_2)` and
/// diagonal Hessian weights `Sigma_4(theta_x)^2 * Sigma_4(theta_y)^2`, solving the
/// constant-condition-number (`kappa = 81`) non-negative QP via adaptive-restart FISTA when any
/// spatial entry is negative, and blending `(1 - blend) * K_raw + blend * G_opt_nonneg`.
pub(super) type HeOriginTables = ([[f64; 4]; 4], [[f64; 4]; 4]);

#[allow(clippy::too_many_arguments)]
pub(super) fn apply_he_optimal_nonneg_quarter_f64(
    quarter: &mut [Complex64],
    pad_nx: usize,
    pad_ny: usize,
    hx: f64,
    hy: f64,
    softening_sq: f64,
    blend: f64,
) -> CoreResult<HeOriginTables> {
    let half_nx = pad_nx / 2;
    let half_ny = pad_ny / 2;
    let q_stride = half_nx + 1;
    let q_len = (half_ny + 1) * q_stride;
    debug_assert_eq!(quarter.len(), q_len);

    let a = 1.0 + softening_sq;
    let sqrt_a = a.sqrt();
    let inv_area = 1.0 / (hx * hy);
    let scale_x = TAU / (pad_nx as f64);
    let scale_y = TAU / (pad_ny as f64);
    let mx_lim = ((3.5 * hx / sqrt_a).ceil() as isize).clamp(2, 14);
    let my_lim = ((3.5 * hy / sqrt_a).ceil() as isize).clamp(2, 14);

    let k_raw_q = quarter.to_vec();
    let mut g_opt_q = vec![Complex64::ZERO; q_len];
    let mut w_q = vec![0.0_f64; q_len];

    for ky in 0..=half_ny {
        let th_y0 = (ky as f64) * scale_y;
        let sy4 = (2.0 + th_y0.cos()) / 3.0;
        let wy0 = sinc2(0.5 * th_y0).powi(2);
        let row = ky * q_stride;
        for kx in 0..=half_nx {
            let th_x0 = (kx as f64) * scale_x;
            let sx4 = (2.0 + th_x0.cos()) / 3.0;
            let sig = sx4 * sy4;
            let denom = sig * sig;
            let w0 = sinc2(0.5 * th_x0).powi(2) * wy0;
            let m_sep = w0 / denom;

            let mut corr_k1 = 0.0_f64;
            let mut corr_k2 = 0.0_f64;
            for m1 in -mx_lim..=mx_lim {
                let th_x = th_x0 + TAU * (m1 as f64);
                let wx2 = sinc2(0.5 * th_x).powi(2);
                let qx = th_x / hx;
                for m2 in -my_lim..=my_lim {
                    if m1 == 0 && m2 == 0 {
                        continue;
                    }
                    let th_y = th_y0 + TAU * (m2 as f64);
                    let wm = wx2 * sinc2(0.5 * th_y).powi(2);
                    let q = qx.hypot(th_y / hy);
                    let z = sqrt_a * q;
                    let (k0z, k1z) = bessel_k0_k1(z);
                    let k1_hat = TAU * k0z;
                    let k2_hat = PI * (q / sqrt_a) * k1z;
                    let diff_w = w0 - wm;
                    corr_k1 += diff_w * k1_hat;
                    corr_k2 += diff_w * k2_hat;
                }
            }

            let raw = k_raw_q[row + kx];
            g_opt_q[row + kx] = Complex64::new(
                raw.re * m_sep - inv_area * corr_k1 / denom,
                raw.im * m_sep - inv_area * corr_k2 / denom,
            );
            w_q[row + kx] = denom;
        }
    }

    let mut local_ws = SmoothFft2dWorkspace::new();
    let inv_grid = 1.0 / ((pad_nx * pad_ny) as f64);
    let mut x_spatial = g_opt_q.clone();
    local_ws.fft_2d_d2_even_quarter(&mut x_spatial, pad_nx, pad_ny)?;
    let mut min_re = f64::INFINITY;
    let mut min_im = f64::INFINITY;
    for slot in &mut x_spatial {
        slot.re *= inv_grid;
        slot.im *= inv_grid;
        min_re = min_re.min(slot.re);
        min_im = min_im.min(slot.im);
    }

    let mut g_opt_hat = g_opt_q.clone();
    if min_re < 0.0 || min_im < 0.0 {
        let need_re = min_re < 0.0;
        let need_im = min_im < 0.0;
        let mut x1: Vec<f64> = x_spatial
            .iter()
            .map(|c| if need_re { c.re.max(0.0) } else { c.re })
            .collect();
        let mut x2: Vec<f64> = x_spatial
            .iter()
            .map(|c| if need_im { c.im.max(0.0) } else { c.im })
            .collect();
        let mut y1 = x1.clone();
        let mut y2 = x2.clone();
        let mut t1 = 1.0_f64;
        let mut t2 = 1.0_f64;
        let mut grad_buf = vec![Complex64::ZERO; q_len];

        for _ in 0..80 {
            for idx in 0..q_len {
                grad_buf[idx] = Complex64::new(y1[idx], y2[idx]);
            }
            local_ws.fft_2d_d2_even_quarter(&mut grad_buf, pad_nx, pad_ny)?;
            for idx in 0..q_len {
                let w = w_q[idx];
                let d = grad_buf[idx] - g_opt_q[idx];
                grad_buf[idx] = Complex64::new(w * d.re, w * d.im);
            }
            local_ws.fft_2d_d2_even_quarter(&mut grad_buf, pad_nx, pad_ny)?;

            let mut max_step_re = 0.0_f64;
            let mut max_step_im = 0.0_f64;
            let mut dot1 = 0.0_f64;
            let mut dot2 = 0.0_f64;
            for ky in 0..=half_ny {
                let wy = if ky == 0 || ky == half_ny { 1.0 } else { 2.0 };
                let row = ky * q_stride;
                for kx in 0..=half_nx {
                    let wx = if kx == 0 || kx == half_nx { 1.0 } else { 2.0 };
                    let mult = wx * wy;
                    let idx = row + kx;
                    let g = grad_buf[idx];
                    if need_re {
                        let nx1 = (y1[idx] - g.re * inv_grid).max(0.0);
                        let dx1 = nx1 - x1[idx];
                        max_step_re = max_step_re.max(dx1.abs());
                        dot1 += mult * (y1[idx] - nx1) * dx1;
                        grad_buf[idx].re = nx1;
                    }
                    if need_im {
                        let nx2 = (y2[idx] - g.im * inv_grid).max(0.0);
                        let dx2 = nx2 - x2[idx];
                        max_step_im = max_step_im.max(dx2.abs());
                        dot2 += mult * (y2[idx] - nx2) * dx2;
                        grad_buf[idx].im = nx2;
                    }
                }
            }

            if need_re {
                if dot1 > 0.0 {
                    t1 = 1.0;
                    for idx in 0..q_len {
                        let nx1 = grad_buf[idx].re;
                        x1[idx] = nx1;
                        y1[idx] = nx1;
                    }
                } else {
                    let t1_next = 0.5 * (1.0 + (1.0 + 4.0 * t1 * t1).sqrt());
                    let b1 = (t1 - 1.0) / t1_next;
                    for idx in 0..q_len {
                        let nx1 = grad_buf[idx].re;
                        y1[idx] = nx1 + b1 * (nx1 - x1[idx]);
                        x1[idx] = nx1;
                    }
                    t1 = t1_next;
                }
            }
            if need_im {
                if dot2 > 0.0 {
                    t2 = 1.0;
                    for idx in 0..q_len {
                        let nx2 = grad_buf[idx].im;
                        x2[idx] = nx2;
                        y2[idx] = nx2;
                    }
                } else {
                    let t2_next = 0.5 * (1.0 + (1.0 + 4.0 * t2 * t2).sqrt());
                    let b2 = (t2 - 1.0) / t2_next;
                    for idx in 0..q_len {
                        let nx2 = grad_buf[idx].im;
                        y2[idx] = nx2 + b2 * (nx2 - x2[idx]);
                        x2[idx] = nx2;
                    }
                    t2 = t2_next;
                }
            }

            let tol_re = 1e-10 * x1[0].max(1.0);
            let tol_im = 1e-10 * x2[0].max(1.0);
            if (!need_re || max_step_re <= tol_re) && (!need_im || max_step_im <= tol_im) {
                break;
            }
        }

        for idx in 0..q_len {
            x_spatial[idx] = Complex64::new(x1[idx], x2[idx]);
        }
        g_opt_hat.copy_from_slice(&x_spatial);
        local_ws.fft_2d_d2_even_quarter(&mut g_opt_hat, pad_nx, pad_ny)?;
    }

    let mut g1_nonneg = [[0.0_f64; 4]; 4];
    let mut g2_nonneg = [[0.0_f64; 4]; 4];
    if blend >= 1.0 - 1e-15 {
        quarter.copy_from_slice(&g_opt_hat);
        for du in 0..2 {
            for dv in 0..2 {
                let s = x_spatial[dv * q_stride + du];
                g1_nonneg[du][dv] = s.re;
                g2_nonneg[du][dv] = s.im;
            }
        }
    } else {
        let mut raw_spatial = k_raw_q.clone();
        local_ws.fft_2d_d2_even_quarter(&mut raw_spatial, pad_nx, pad_ny)?;
        let one_minus = 1.0 - blend;
        for idx in 0..q_len {
            let r = k_raw_q[idx];
            let o = g_opt_hat[idx];
            quarter[idx] = Complex64::new(
                one_minus * r.re + blend * o.re,
                one_minus * r.im + blend * o.im,
            );
        }
        for du in 0..2 {
            for dv in 0..2 {
                let rs = raw_spatial[dv * q_stride + du];
                let os = x_spatial[dv * q_stride + du];
                g1_nonneg[du][dv] = one_minus * (rs.re * inv_grid) + blend * os.re;
                g2_nonneg[du][dv] = one_minus * (rs.im * inv_grid) + blend * os.im;
            }
        }
    }
    Ok((g1_nonneg, g2_nonneg))
}

/// Full-spectrum `[0..pad_ny) x [0..pad_nx)` wrapper of [`apply_he_optimal_nonneg_quarter_f64`].
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn apply_he_optimal_nonneg_f64(
    buf: &mut [Complex64],
    pad_nx: usize,
    pad_ny: usize,
    hx: f64,
    hy: f64,
    softening_sq: f64,
    blend: f64,
) -> CoreResult<HeOriginTables> {
    let (half_nx, half_ny) = (pad_nx / 2, pad_ny / 2);
    let q_stride = half_nx + 1;
    let mut quarter = vec![Complex64::ZERO; (half_ny + 1) * q_stride];
    for ky in 0..=half_ny {
        quarter[ky * q_stride..(ky + 1) * q_stride]
            .copy_from_slice(&buf[ky * pad_nx..ky * pad_nx + q_stride]);
    }
    let res = apply_he_optimal_nonneg_quarter_f64(
        &mut quarter,
        pad_nx,
        pad_ny,
        hx,
        hy,
        softening_sq,
        blend,
    )?;
    for ky in 0..pad_ny {
        let m_y = if ky <= half_ny { ky } else { pad_ny - ky };
        for kx in 0..pad_nx {
            let m_x = if kx <= half_nx { kx } else { pad_nx - kx };
            buf[ky * pad_nx + kx] = quarter[m_y * q_stride + m_x];
        }
    }
    Ok(res)
}

/// `f32` quarter-spectrum wrapper of [`apply_he_optimal_nonneg_quarter_f64`].
#[allow(clippy::too_many_arguments)]
pub(super) fn apply_he_optimal_nonneg_quarter_f32(
    quarter: &mut [Complex32],
    pad_nx: usize,
    pad_ny: usize,
    hx: f64,
    hy: f64,
    softening_sq: f64,
    blend: f64,
) -> CoreResult<HeOriginTables> {
    let mut q64: Vec<Complex64> = quarter
        .iter()
        .map(|c| Complex64::new(f64::from(c.re), f64::from(c.im)))
        .collect();
    let res =
        apply_he_optimal_nonneg_quarter_f64(&mut q64, pad_nx, pad_ny, hx, hy, softening_sq, blend)?;
    for (dst, src) in quarter.iter_mut().zip(q64.iter()) {
        dst.re = src.re as f32;
        dst.im = src.im as f32;
    }
    Ok(res)
}

#[cfg(test)]
pub(super) fn apply_he_separable_f64(
    buf: &mut [Complex64],
    pad_nx: usize,
    pad_ny: usize,
    blend: f64,
) -> ([[f64; 4]; 4], [[f64; 4]; 4]) {
    let half_nx = pad_nx / 2;
    let half_ny = pad_ny / 2;
    let q_stride = half_nx + 1;
    let mut quarter = vec![Complex64::ZERO; (half_ny + 1) * q_stride];
    for ky in 0..=half_ny {
        quarter[ky * q_stride..(ky + 1) * q_stride]
            .copy_from_slice(&buf[ky * pad_nx..ky * pad_nx + q_stride]);
    }
    let res = apply_he_separable_quarter_f64(&mut quarter, pad_nx, pad_ny, blend);
    for ky in 0..pad_ny {
        let m_y = if ky <= half_ny { ky } else { pad_ny - ky };
        for kx in 0..pad_nx {
            let m_x = if kx <= half_nx { kx } else { pad_nx - kx };
            buf[ky * pad_nx + kx] = quarter[m_y * q_stride + m_x];
        }
    }
    res
}

/// `f32` wrapper of [`apply_he_separable_f64`].
#[cfg(test)]
pub(super) fn apply_he_separable_f32(
    buf: &mut [Complex32],
    pad_nx: usize,
    pad_ny: usize,
    blend: f64,
) -> ([[f64; 4]; 4], [[f64; 4]; 4]) {
    let mut b64: Vec<Complex64> = buf
        .iter()
        .map(|c| Complex64::new(f64::from(c.re), f64::from(c.im)))
        .collect();
    let res = apply_he_separable_f64(&mut b64, pad_nx, pad_ny, blend);
    for (dst, src) in buf.iter_mut().zip(b64.iter()) {
        dst.re = src.re as f32;
        dst.im = src.im as f32;
    }
    res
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
    let (mut g1_nonneg, mut g2_nonneg) = ([[0.0_f64; 4]; 4], [[0.0_f64; 4]; 4]);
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
) -> HeOriginTables {
    let mut q64: Vec<Complex64> = quarter
        .iter()
        .map(|c| Complex64::new(f64::from(c.re), f64::from(c.im)))
        .collect();
    let res = apply_he_separable_quarter_f64(&mut q64, pad_nx, pad_ny, blend);
    for (dst, src) in quarter.iter_mut().zip(q64.iter()) {
        dst.re = src.re as f32;
        dst.im = src.im as f32;
    }
    res
}

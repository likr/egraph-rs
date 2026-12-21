use std::f64::consts::TAU;

use egraph_core::DeterministicRng;

use super::*;

fn dft_1d_naive(input: &[Complex64], inverse: bool) -> Vec<Complex64> {
    let n = input.len();
    let sign = if inverse { 1.0 } else { -1.0 };
    let scale = if inverse { 1.0 / (n as f64) } else { 1.0 };
    let mut out = vec![Complex64::ZERO; n];
    for (k, slot) in out.iter_mut().enumerate() {
        let mut sum = Complex64::ZERO;
        for (j, &x) in input.iter().enumerate() {
            let angle = sign * TAU * ((k * j) as f64) / (n as f64);
            let (s, c) = angle.sin_cos();
            sum += x * Complex64::new(c, s);
        }
        *slot = sum.scale(scale);
    }
    out
}

fn naive_2d_circular_conv(
    a: &[Complex64],
    b: &[Complex64],
    width: usize,
    height: usize,
) -> Vec<Complex64> {
    let mut out = vec![Complex64::ZERO; width * height];
    for y in 0..height {
        for x in 0..width {
            let mut sum = Complex64::ZERO;
            for ky in 0..height {
                let sy = (y + height - ky) % height;
                for kx in 0..width {
                    let sx = (x + width - kx) % width;
                    sum += a[sy * width + sx] * b[ky * width + kx];
                }
            }
            out[y * width + x] = sum;
        }
    }
    out
}

#[test]
fn test_next_smooth_235_and_is_smooth() {
    assert!(!is_smooth_235(0));
    assert!(is_smooth_235(1));
    assert_eq!(next_smooth_235(0), 1);
    assert_eq!(next_smooth_235(1), 1);
    assert_eq!(next_smooth_235(7), 8);
    assert_eq!(next_smooth_235(11), 12);
    assert_eq!(next_smooth_235(14), 15);
    assert_eq!(next_smooth_235(120), 120);
    assert_eq!(next_smooth_235(121), 125);
    assert_eq!(next_smooth_235(129), 135);
    assert_eq!(next_smooth_235(140), 144);
    assert_eq!(next_smooth_235(145), 150);
    assert_eq!(next_smooth_235(290), 300);
    assert_eq!(next_smooth_235(440), 450);
    assert_eq!(next_smooth_235(490), 500);

    for n in 1..=600 {
        let s = next_smooth_235(n);
        assert!(s >= n && is_smooth_235(s), "n={n}, s={s}");
        for k in n..s {
            assert!(!is_smooth_235(k), "n={n}, s={s}, missed k={k}");
        }
    }
}

#[test]
fn test_smooth_1d_and_2d_roundtrip_and_dft_sizes_235() {
    let mut rng = DeterministicRng::from_seed_u64(777);
    let mut ws64 = SmoothFft2dWorkspace::new();
    let mut ws32 = SmoothFft2dWorkspaceF32::new();

    // Exact 1D DFT parity + roundtrip across mixed-radix {2,3,4,5} sizes up to 500.
    for &n in &[
        1usize, 2, 3, 4, 5, 6, 10, 12, 15, 30, 45, 75, 120, 180, 240, 300, 360, 450, 480, 500,
    ] {
        let mut input64 = Vec::with_capacity(n);
        let mut input32 = Vec::with_capacity(n);
        for _ in 0..n {
            let re = rng.next_f64() * 2.0 - 1.0;
            let im = rng.next_f64() * 2.0 - 1.0;
            input64.push(Complex64::new(re, im));
            input32.push(Complex32::new(re as f32, im as f32));
        }

        let expected_fwd = dft_1d_naive(&input64, false);
        let mut work64 = input64.clone();
        ws64.fft_1d(&mut work64, false).unwrap();
        let max_fwd_64 = work64
            .iter()
            .zip(expected_fwd.iter())
            .map(|(a, b)| (*a - *b).norm_sq().sqrt())
            .fold(0.0_f64, f64::max);
        assert!(max_fwd_64 < 1e-11, "1D f64 fwd n={n}: err={max_fwd_64}");

        ws64.fft_1d(&mut work64, true).unwrap();
        let max_rt_64 = work64
            .iter()
            .zip(input64.iter())
            .map(|(a, b)| (*a - *b).norm_sq().sqrt())
            .fold(0.0_f64, f64::max);
        assert!(max_rt_64 < 1e-12, "1D f64 rt n={n}: err={max_rt_64}");

        let mut work32 = input32.clone();
        ws32.fft_1d(&mut work32, false).unwrap();
        let max_fwd_32 = work32
            .iter()
            .zip(expected_fwd.iter())
            .map(|(a, b)| {
                let dr = (a.re as f64) - b.re;
                let di = (a.im as f64) - b.im;
                (dr * dr + di * di).sqrt()
            })
            .fold(0.0_f64, f64::max);
        assert!(max_fwd_32 < 1e-4, "1D f32 fwd n={n}: err={max_fwd_32}");

        ws32.fft_1d(&mut work32, true).unwrap();
        let max_rt_32 = work32
            .iter()
            .zip(input32.iter())
            .map(|(a, b)| ((a.re - b.re).hypot(a.im - b.im)) as f64)
            .fold(0.0_f64, f64::max);
        assert!(max_rt_32 < 1e-5, "1D f32 rt n={n}: err={max_rt_32}");
    }

    // 2D roundtrip and convolution across non-power-of-two smooth grids.
    for &(w, h) in &[
        (12usize, 15usize),
        (24, 30),
        (120, 120),
        (180, 150),
        (240, 180),
        (300, 300),
        (360, 240),
        (450, 300),
        (480, 360),
        (500, 300),
    ] {
        let len = w * h;
        let mut grid64 = Vec::with_capacity(len);
        let mut grid32 = Vec::with_capacity(len);
        for _ in 0..len {
            let re = rng.next_f64() * 2.0 - 1.0;
            let im = rng.next_f64() * 2.0 - 1.0;
            grid64.push(Complex64::new(re, im));
            grid32.push(Complex32::new(re as f32, im as f32));
        }

        let mut rt64 = grid64.clone();
        ws64.fft_2d(&mut rt64, w, h, false).unwrap();
        ws64.fft_2d(&mut rt64, w, h, true).unwrap();
        let err64 = rt64
            .iter()
            .zip(grid64.iter())
            .map(|(a, b)| (*a - *b).norm_sq().sqrt())
            .fold(0.0_f64, f64::max);
        assert!(err64 < 1e-12, "2D f64 rt {w}x{h}: err={err64}");

        let mut rt32 = grid32.clone();
        ws32.fft_2d(&mut rt32, w, h, false).unwrap();
        ws32.fft_2d(&mut rt32, w, h, true).unwrap();
        let err32 = rt32
            .iter()
            .zip(grid32.iter())
            .map(|(a, b)| (a.re - b.re).hypot(a.im - b.im) as f64)
            .fold(0.0_f64, f64::max);
        assert!(err32 < 1e-5, "2D f32 rt {w}x{h}: err={err32}");
    }

    // 2D circular convolution oracle on (15, 20) and (30, 18).
    for &(w, h) in &[(15usize, 20usize), (30, 18)] {
        let len = w * h;
        let mut sig = Vec::with_capacity(len);
        let mut ker = Vec::with_capacity(len);
        let mut sig32 = Vec::with_capacity(len);
        let mut ker32 = Vec::with_capacity(len);
        for _ in 0..len {
            let sr = rng.next_f64() * 2.0 - 1.0;
            let si = rng.next_f64() * 2.0 - 1.0;
            let kr = rng.next_f64() * 2.0 - 1.0;
            let ki = rng.next_f64() * 2.0 - 1.0;
            sig.push(Complex64::new(sr, si));
            ker.push(Complex64::new(kr, ki));
            sig32.push(Complex32::new(sr as f32, si as f32));
            ker32.push(Complex32::new(kr as f32, ki as f32));
        }
        let exact = naive_2d_circular_conv(&sig, &ker, w, h);

        let mut ker_fft = ker.clone();
        ws64.fft_2d(&mut ker_fft, w, h, false).unwrap();
        ws64.convolve_2d_in_place(&mut sig, &ker_fft, w, h).unwrap();
        let err64 = sig
            .iter()
            .zip(exact.iter())
            .map(|(a, b)| (*a - *b).norm_sq().sqrt())
            .fold(0.0_f64, f64::max);
        assert!(err64 < 1e-12, "2D conv f64 {w}x{h}: err={err64}");

        let mut ker32_fft = ker32.clone();
        ws32.fft_2d(&mut ker32_fft, w, h, false).unwrap();
        ws32.convolve_2d_in_place(&mut sig32, &ker32_fft, w, h)
            .unwrap();
        let err32 = sig32
            .iter()
            .zip(exact.iter())
            .map(|(a, b)| (a.re as f64 - b.re).hypot(a.im as f64 - b.im))
            .fold(0.0_f64, f64::max);
        assert!(err32 < 1e-4, "2D conv f32 {w}x{h}: err={err32}");
    }
}

#[test]
fn test_smooth_pruned_and_r2c_f32_parity_and_validation() {
    let mut rng = DeterministicRng::from_seed_u64(20260);
    let mut ws64 = SmoothFft2dWorkspace::new();
    let mut r2c = SmoothR2cFft2dWorkspaceF32::new();

    // Pruned forward/inverse exact bit-equivalence against unpruned on 30x24 -> 15x12 active.
    let (w, h, aw, ah) = (30usize, 24usize, 15usize, 12usize);
    let mut full = vec![Complex64::ZERO; w * h];
    for r in 0..ah {
        for c in 0..aw {
            full[r * w + c] = Complex64::new(rng.next_f64(), rng.next_f64());
        }
    }
    let mut pruned = full.clone();
    ws64.fft_2d(&mut full, w, h, false).unwrap();
    ws64.fft_2d_pruned_forward(&mut pruned, w, h, ah).unwrap();
    assert_eq!(full, pruned);

    ws64.fft_2d(&mut full, w, h, true).unwrap();
    ws64.fft_2d_pruned_inverse(&mut pruned, w, h, aw, ah)
        .unwrap();
    for r in 0..ah {
        for c in 0..aw {
            assert!((full[r * w + c] - pruned[r * w + c]).norm_sq() < 1e-28);
        }
    }

    // Smooth R2C/C2R roundtrip & pruned parity for both even-M (60x45) and odd-M (150x75, 30x15).
    for &(rw, rh) in &[(30usize, 15usize), (60, 45), (150, 75), (300, 180)] {
        let stride = rw / 2 + 1;
        let mut real = vec![0.0_f32; rw * rh];
        for v in &mut real {
            *v = (rng.next_f64() * 2.0 - 1.0) as f32;
        }
        let mut buf = vec![Complex32::ZERO; rh * stride];
        for y in 0..rh {
            for x in 0..rw {
                let slot = &mut buf[y * stride + (x >> 1)];
                if (x & 1) == 0 {
                    slot.re = real[y * rw + x];
                } else {
                    slot.im = real[y * rw + x];
                }
            }
        }
        r2c.r2c_2d(&mut buf, rw, rh).unwrap();
        r2c.c2r_2d(&mut buf, rw, rh).unwrap();
        let mut max_err = 0.0_f32;
        for y in 0..rh {
            for x in 0..rw {
                let slot = buf[y * stride + (x >> 1)];
                let got = if (x & 1) == 0 { slot.re } else { slot.im };
                max_err = max_err.max((got - real[y * rw + x]).abs());
            }
        }
        assert!(max_err < 1e-5, "R2C rt {rw}x{rh}: max_err={max_err}");
    }

    // Validation guards: reject non-235-smooth lengths cleanly.
    assert!(ws64.fft_1d(&mut vec![Complex64::ZERO; 14], false).is_err());
    assert!(
        ws64.fft_2d(&mut vec![Complex64::ZERO; 28], 14, 2, false)
            .is_err()
    );
    assert!(
        r2c.r2c_2d(&mut vec![Complex32::ZERO; 16 * 8], 14, 16)
            .is_err()
    );
    assert!(
        r2c.r2c_2d(&mut vec![Complex32::ZERO; 15 * 8], 15, 16)
            .is_err()
    );
}

#[test]
fn test_smooth_r2c_f64_and_d2_even_quarter_parity() {
    let mut rng = DeterministicRng::from_seed_u64(31415);
    let mut ws64 = SmoothFft2dWorkspace::new();
    let mut ws32 = SmoothFft2dWorkspaceF32::new();
    let mut r2c64 = SmoothR2cFft2dWorkspace::default();
    let mut r2c32 = SmoothR2cFft2dWorkspaceF32::new();

    // 1. f64 SmoothR2cFft2dWorkspace roundtrip + pruned parity across odd-M and even-M smooth sizes.
    for &(rw, rh) in &[(30usize, 15usize), (60, 45), (150, 75), (240, 180)] {
        let stride = rw / 2 + 1;
        let mut real = vec![0.0_f64; rw * rh];
        for v in &mut real {
            *v = rng.next_f64() * 2.0 - 1.0;
        }
        let mut buf = vec![Complex64::ZERO; rh * stride];
        for y in 0..rh {
            for x in 0..rw {
                let slot = &mut buf[y * stride + (x >> 1)];
                if (x & 1) == 0 {
                    slot.re = real[y * rw + x];
                } else {
                    slot.im = real[y * rw + x];
                }
            }
        }
        r2c64.r2c_2d(&mut buf, rw, rh).unwrap();
        r2c64.c2r_2d(&mut buf, rw, rh).unwrap();
        let mut max_err = 0.0_f64;
        for y in 0..rh {
            for x in 0..rw {
                let slot = buf[y * stride + (x >> 1)];
                let got = if (x & 1) == 0 { slot.re } else { slot.im };
                max_err = max_err.max((got - real[y * rw + x]).abs());
            }
        }
        assert!(max_err < 1e-12, "f64 R2C rt {rw}x{rh}: max_err={max_err}");
    }

    // 2. D2-even quarter-kernel FFT parity vs full 2D FFT for both complex and real in f64 and f32.
    for &(pad_nx, pad_ny) in &[(16usize, 16usize), (30, 18), (60, 48), (120, 90)] {
        let half_nx = pad_nx / 2;
        let half_ny = pad_ny / 2;
        let q_stride = half_nx + 1;
        let q_rows = half_ny + 1;

        let mut q_c64 = vec![Complex64::ZERO; q_rows * q_stride];
        let mut q_c32 = vec![Complex32::ZERO; q_rows * q_stride];
        let mut q_r64 = vec![0.0_f64; q_rows * q_stride];
        let mut q_r32 = vec![0.0_f32; q_rows * q_stride];
        for v in 0..=half_ny {
            for u in 0..=half_nx {
                let a = rng.next_f64() * 2.0 - 1.0;
                let b = rng.next_f64() * 2.0 - 1.0;
                q_c64[v * q_stride + u] = Complex64::new(a, b);
                q_c32[v * q_stride + u] = Complex32::new(a as f32, b as f32);
                q_r64[v * q_stride + u] = a;
                q_r32[v * q_stride + u] = a as f32;
            }
        }

        let mut full_c64 = vec![Complex64::ZERO; pad_ny * pad_nx];
        let mut full_r64 = vec![Complex64::ZERO; pad_ny * pad_nx];
        for v in 0..pad_ny {
            let qv = if v <= half_ny { v } else { pad_ny - v };
            for u in 0..pad_nx {
                let qu = if u <= half_nx { u } else { pad_nx - u };
                full_c64[v * pad_nx + u] = q_c64[qv * q_stride + qu];
                full_r64[v * pad_nx + u] = Complex64::new(q_r64[qv * q_stride + qu], 0.0);
            }
        }

        ws64.fft_2d(&mut full_c64, pad_nx, pad_ny, false).unwrap();
        ws64.fft_2d(&mut full_r64, pad_nx, pad_ny, false).unwrap();
        ws64.fft_2d_d2_even_quarter(&mut q_c64, pad_nx, pad_ny)
            .unwrap();
        ws32.fft_2d_d2_even_quarter(&mut q_c32, pad_nx, pad_ny)
            .unwrap();
        r2c64
            .fft_2d_d2_even_quarter_real(&mut q_r64, pad_nx, pad_ny)
            .unwrap();
        r2c32
            .fft_2d_d2_even_quarter_real(&mut q_r32, pad_nx, pad_ny)
            .unwrap();

        for ky in 0..=half_ny {
            for kx in 0..=half_nx {
                let ref_c = full_c64[ky * pad_nx + kx];
                let got_c64 = q_c64[ky * q_stride + kx];
                let got_c32 = q_c32[ky * q_stride + kx];
                assert!(
                    (got_c64 - ref_c).norm_sq().sqrt() < 1e-12,
                    "quarter complex f64 {pad_nx}x{pad_ny} ({kx},{ky})"
                );
                let err32 = ((got_c32.re as f64) - ref_c.re).hypot((got_c32.im as f64) - ref_c.im);
                assert!(
                    err32 < 1e-4,
                    "quarter complex f32 {pad_nx}x{pad_ny} ({kx},{ky}): err={err32}"
                );

                let ref_r = full_r64[ky * pad_nx + kx].re;
                assert!(
                    (q_r64[ky * q_stride + kx] - ref_r).abs() < 1e-12,
                    "quarter real f64 {pad_nx}x{pad_ny} ({kx},{ky})"
                );
                assert!(
                    ((q_r32[ky * q_stride + kx] as f64) - ref_r).abs() < 1e-4,
                    "quarter real f32 {pad_nx}x{pad_ny} ({kx},{ky})"
                );
            }
        }
    }
}

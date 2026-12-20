use super::compensation::{
    KernelCompensationPolicy, alpha_crit_anisotropic, apply_he_separable_f32,
    apply_he_separable_f64, compensated_axis_weights, eval_curvature_compensated, m_he_1d,
};
use super::*;
use crate::Complex32;
use crate::fft::Complex64;
use crate::ibfft::{IbFftConfig, InterpolationOrder, KernelSofteningPolicy};
use crate::smooth_fft::{SmoothFft2dWorkspace, SmoothFft2dWorkspaceF32};

fn exact_cauchy_sums_and_forces(
    xs: &[f64],
    ys: &[f64],
    softening_sq: f64,
) -> (Vec<f64>, Vec<f64>, f64, f64) {
    let n = xs.len();
    let a = 1.0 + softening_sq;
    let mut fx = vec![0.0; n];
    let mut fy = vec![0.0; n];
    let mut z1 = 0.0;
    let mut z2 = 0.0;
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let dx = xs[i] - xs[j];
            let dy = ys[i] - ys[j];
            let k1 = 1.0 / (a + dx * dx + dy * dy);
            let k2 = k1 * k1;
            z1 += k1;
            z2 += k2;
            fx[i] += k2 * dx;
            fy[i] += k2 * dy;
        }
    }
    let denom = z1.max(1e-12);
    for i in 0..n {
        fx[i] /= denom;
        fy[i] /= denom;
    }
    (fx, fy, denom, z2)
}

#[test]
fn test_curvature_compensated_positivity_across_anisotropic_ratios() {
    for gamma in [1.0_f64, 2.0_f64] {
        for softening_sq in [0.0_f64, 0.25_f64] {
            let a = 1.0 + softening_sq;
            for ratio in [0.1_f64, 0.25, 0.5, 1.0, 2.0, 4.0, 10.0] {
                let hx = 1.6_f64;
                let hy = hx / ratio;
                let (hx2, hy2) = compensated_axis_weights(gamma, hx, hy, softening_sq, 0.99);
                let mut min_val = f64::INFINITY;
                for v in -40..=40 {
                    let dy = (v as f64) * 0.25 * hy;
                    for u in -40..=40 {
                        let dx = (u as f64) * 0.25 * hx;
                        let val = eval_curvature_compensated(
                            dx * dx + dy * dy,
                            dx * dx,
                            dy * dy,
                            gamma,
                            a,
                            hx2,
                            hy2,
                        );
                        min_val = min_val.min(val);
                    }
                }
                assert!(
                    min_val > 0.0,
                    "gamma={gamma}, s2={softening_sq}, ratio={ratio}: min_val={min_val}"
                );

                // Verify exact sharpness slightly above alpha_crit directly at the quadratic vertex.
                let crit = alpha_crit_anisotropic(gamma, hx, hy, softening_sq);
                if crit < 1.0 {
                    let alpha_over = 1.02 * crit;
                    let (hmax, hmin, is_x) = if hx >= hy {
                        (hx, hy, true)
                    } else {
                        (hy, hx, false)
                    };
                    let b_coef = gamma * ((2.0 * gamma + 1.0) * hmax * hmax - hmin * hmin) / 3.0;
                    let u_vert = (0.5 * alpha_over * b_coef - a).max(0.0);
                    let (dx_sq, dy_sq) = if is_x { (u_vert, 0.0) } else { (0.0, u_vert) };
                    let val_over = eval_curvature_compensated(
                        u_vert,
                        dx_sq,
                        dy_sq,
                        gamma,
                        a,
                        alpha_over * hx * hx,
                        alpha_over * hy * hy,
                    );
                    assert!(
                        val_over < 0.0,
                        "expected negative dip above alpha_crit for gamma={gamma}, ratio={ratio}, val_over={val_over}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_he_separable_origin_extraction_matches_full_ifft_f64_and_f32() {
    let (nx, ny) = (16usize, 16usize);
    let (pad_nx, pad_ny) = (nx * 2, ny * 2);
    let (hx, hy) = (0.35_f64, 0.42_f64);
    let mut buf64 = vec![Complex64::ZERO; pad_nx * pad_ny];
    let mut buf32 = vec![Complex32::ZERO; pad_nx * pad_ny];
    for v in 0..pad_ny {
        let dy = if v <= pad_ny / 2 {
            v as f64 * hy
        } else {
            (v as f64 - pad_ny as f64) * hy
        };
        for u in 0..pad_nx {
            let dx = if u <= pad_nx / 2 {
                u as f64 * hx
            } else {
                (u as f64 - pad_nx as f64) * hx
            };
            let k1 = 1.0 / (1.0 + dx * dx + dy * dy);
            let k2 = k1 * k1;
            buf64[v * pad_nx + u] = Complex64::new(k1, k2);
            buf32[v * pad_nx + u] = Complex32::new(k1 as f32, k2 as f32);
        }
    }

    let mut ws64 = SmoothFft2dWorkspace::new();
    ws64.fft_2d(&mut buf64, pad_nx, pad_ny, false).unwrap();
    let (g1_64, g2_64) = apply_he_separable_f64(&mut buf64, pad_nx, pad_ny, 1.0);
    ws64.fft_2d(&mut buf64, pad_nx, pad_ny, true).unwrap();
    for du in 0..2 {
        for dv in 0..2 {
            let val = buf64[dv * pad_nx + du];
            assert!((g1_64[du][dv] - val.re).abs() < 1e-12);
            assert!((g2_64[du][dv] - val.im).abs() < 1e-12);
        }
    }

    let mut ws32 = SmoothFft2dWorkspaceF32::new();
    ws32.fft_2d(&mut buf32, pad_nx, pad_ny, false).unwrap();
    let (g1_32, g2_32) = apply_he_separable_f32(&mut buf32, pad_nx, pad_ny, 1.0);
    ws32.fft_2d(&mut buf32, pad_nx, pad_ny, true).unwrap();
    for du in 0..2 {
        for dv in 0..2 {
            let val = buf32[dv * pad_nx + du];
            assert!((g1_32[du][dv] - f64::from(val.re)).abs() < 1e-5);
            assert!((g2_32[du][dv] - f64::from(val.im)).abs() < 1e-5);
        }
    }

    // Confirm bounded 1D multiplier near 0 and Nyquist.
    assert!((m_he_1d(0.0) - 1.0).abs() < 1e-15);
    assert!((m_he_1d(1e-5) - (1.0 + 1e-10 / 6.0)).abs() < 1e-15);
    assert!((m_he_1d(std::f64::consts::PI) - 144.0 / std::f64::consts::PI.powi(4)).abs() < 1e-12);
}

#[test]
fn test_compensation_improves_cauchy_accuracy_and_f64_f32_parity() {
    // 20x20 non-grid-aligned jittered cloud inside [-4, 4]^2 on a fixed 32x32 grid (h ~ 0.30).
    let side = 20usize;
    let mut xs = Vec::with_capacity(side * side);
    let mut ys = Vec::with_capacity(side * side);
    for j in 0..side {
        for i in 0..side {
            let seed = (j * side + i) as f64;
            let jx = 0.11 * (seed * 1.618_033_9).sin();
            let jy = 0.11 * (seed * std::f64::consts::E).cos();
            xs.push(-4.0 + 8.0 * (i as f64) / ((side - 1) as f64) + jx);
            ys.push(-4.0 + 8.0 * (j as f64) / ((side - 1) as f64) + jy);
        }
    }
    let (ex_fx, ex_fy, ex_z1, ex_z2) = exact_cauchy_sums_and_forces(&xs, &ys, 0.0);
    let f_norm = ex_fx
        .iter()
        .zip(&ex_fy)
        .map(|(x, y)| x * x + y * y)
        .sum::<f64>()
        .sqrt();

    let eval_f64 = |policy: KernelCompensationPolicy| {
        let cfg = FitFieldConfig::default()
            .with_ibfft(
                IbFftConfig::default()
                    .with_fixed_grid(32, 32)
                    .with_softening_policy(KernelSofteningPolicy::Fixed(0.0)),
            )
            .with_compute_entropy(false)
            .with_kernel_compensation(policy);
        let mut field = FitField2d::<f64>::new(cfg).unwrap();
        let mut out = FitFieldOutput::new();
        field.evaluate_xy(&xs, &ys, &mut out).unwrap();
        assert_eq!(out.stats.total_fft_2d_calls, 5);
        out
    };

    let raw = eval_f64(KernelCompensationPolicy::None);
    let curv = eval_f64(KernelCompensationPolicy::CurvatureCompensated { scale: 0.99 });
    let he = eval_f64(KernelCompensationPolicy::HockneyEastwoodSeparable { blend: 1.0 });
    let he0 = eval_f64(KernelCompensationPolicy::HockneyEastwoodSeparable { blend: 0.0 });

    let rel_err = |out: &FitFieldOutput<f64>| {
        let num = out
            .kl_repulsion_x
            .iter()
            .zip(&out.kl_repulsion_y)
            .zip(ex_fx.iter().zip(&ex_fy))
            .map(|((ax, ay), (bx, by))| (ax - bx).powi(2) + (ay - by).powi(2))
            .sum::<f64>()
            .sqrt();
        num / f_norm
    };
    let e_raw = rel_err(&raw);
    let e_curv = rel_err(&curv);
    let e_he = rel_err(&he);
    assert!(
        e_curv < 0.5 * e_raw,
        "expected curvature comp to halve force error: raw={e_raw}, curv={e_curv}"
    );
    assert!(
        e_he < 0.5 * e_raw,
        "expected HE separable to halve force error: raw={e_raw}, he={e_he}"
    );
    assert!(
        (curv.total_z - ex_z1).abs() < 0.5 * (raw.total_z - ex_z1).abs(),
        "expected compensated g1_self_2x2 to improve total_z: raw={}, curv={}, exact={ex_z1}",
        raw.total_z,
        curv.total_z
    );
    assert!(
        (he.total_z - ex_z1).abs() < 0.5 * (raw.total_z - ex_z1).abs(),
        "expected HE g1_self_2x2 to improve total_z: raw={}, he={}, exact={ex_z1}",
        raw.total_z,
        he.total_z
    );
    assert!((he0.total_z - raw.total_z).abs() < 1e-12);
    assert!((he0.total_z2 - raw.total_z2).abs() < 1e-12);

    // Check exact total_z2 and V_Q(1) = 1 - Z2 / Z1.
    assert!((raw.total_z2 - ex_z2).abs() / ex_z2 < 0.03);
    assert!((curv.total_z2 - ex_z2).abs() / ex_z2 < 0.01);
    let vq_curv = 1.0 - curv.total_z2 / curv.total_z;
    let vq_exact = 1.0 - ex_z2 / ex_z1;
    assert!(vq_curv > 0.0 && vq_curv < 1.0);
    assert!((vq_curv - vq_exact).abs() < 0.01);

    // Check f32 parity against f64 for both compensated policies.
    let xs32: Vec<f32> = xs.iter().map(|&v| v as f32).collect();
    let ys32: Vec<f32> = ys.iter().map(|&v| v as f32).collect();
    for (policy, ref_out) in [
        (
            KernelCompensationPolicy::CurvatureCompensated { scale: 0.99 },
            &curv,
        ),
        (
            KernelCompensationPolicy::HockneyEastwoodSeparable { blend: 1.0 },
            &he,
        ),
    ] {
        let cfg32 = FitFieldConfig::default()
            .with_ibfft(IbFftConfig::default().with_fixed_grid(32, 32))
            .with_compute_entropy(false)
            .with_kernel_compensation(policy);
        let mut field32 = FitField2d::<f32>::new(cfg32).unwrap();
        let mut out32 = FitFieldOutput::<f32>::new();
        field32.evaluate_xy(&xs32, &ys32, &mut out32).unwrap();
        assert_eq!(out32.stats.total_fft_2d_calls, 5);
        assert!(
            (f64::from(out32.total_z) - ref_out.total_z).abs() / ref_out.total_z < 1e-4,
            "{policy:?}: z mismatch {} vs {}",
            out32.total_z,
            ref_out.total_z
        );
        assert!(
            (f64::from(out32.total_z2) - ref_out.total_z2).abs() / ref_out.total_z2 < 1e-4,
            "{policy:?}: z2 mismatch {} vs {}",
            out32.total_z2,
            ref_out.total_z2
        );
        let mut max_df = 0.0_f64;
        for i in 0..xs.len() {
            let df = (f64::from(out32.kl_repulsion_x[i]) - ref_out.kl_repulsion_x[i])
                .hypot(f64::from(out32.kl_repulsion_y[i]) - ref_out.kl_repulsion_y[i]);
            max_df = max_df.max(df);
        }
        assert!(max_df < 1e-4, "{policy:?}: max_df={max_df}");
    }
}

#[test]
fn test_compensation_validation_fail_fast_and_cache_invalidation() {
    for invalid in [
        KernelCompensationPolicy::CurvatureCompensated { scale: 0.0 },
        KernelCompensationPolicy::CurvatureCompensated { scale: -0.2 },
        KernelCompensationPolicy::CurvatureCompensated { scale: 1.01 },
        KernelCompensationPolicy::CurvatureCompensated { scale: f64::NAN },
        KernelCompensationPolicy::CurvatureCompensated {
            scale: f64::INFINITY,
        },
        KernelCompensationPolicy::HockneyEastwoodSeparable { blend: -0.01 },
        KernelCompensationPolicy::HockneyEastwoodSeparable { blend: 1.01 },
        KernelCompensationPolicy::HockneyEastwoodSeparable { blend: f64::NAN },
        KernelCompensationPolicy::HockneyEastwoodSeparable {
            blend: f64::INFINITY,
        },
    ] {
        let cfg = FitFieldConfig::default().with_kernel_compensation(invalid);
        assert!(
            FitField2d::<f64>::new(cfg).is_err(),
            "expected err: {invalid:?}"
        );
    }

    for policy in [
        KernelCompensationPolicy::CurvatureCompensated { scale: 0.99 },
        KernelCompensationPolicy::HockneyEastwoodSeparable { blend: 0.5 },
    ] {
        let cubic_cfg = FitFieldConfig::default()
            .with_order(InterpolationOrder::Cubic)
            .with_kernel_compensation(policy);
        assert!(FitField2d::<f64>::new(cubic_cfg).is_err());

        for non_cauchy in [
            FieldRepulsionKernel::GeneralizedCauchy { gamma: 1.5 },
            FieldRepulsionKernel::ScreenedCauchy {
                screen_frac: 0.35,
                min_screen: 2.0,
            },
        ] {
            let cfg = FitFieldConfig::default()
                .with_repulsion_kernel(non_cauchy)
                .with_kernel_compensation(policy);
            assert!(FitField2d::<f64>::new(cfg).is_err());
        }
    }

    // Verify setters fail fast without mutating state and invalidate KL cache on policy switch.
    let xs = vec![-1.5, -0.5, 0.5, 1.5];
    let ys = vec![-1.0, 1.0, -0.8, 0.9];
    let mut field = FitField2d::<f64>::new(
        FitFieldConfig::default()
            .with_ibfft(IbFftConfig::default().with_fixed_grid(32, 32))
            .with_compute_entropy(false),
    )
    .unwrap();
    let mut out = FitFieldOutput::new();
    field.evaluate_xy(&xs, &ys, &mut out).unwrap();
    assert_eq!(out.stats.kernel_forward_ffts, 1);

    field.evaluate_xy(&xs, &ys, &mut out).unwrap();
    assert_eq!(out.stats.kernel_cache_hits, 1);

    field
        .set_kernel_compensation(KernelCompensationPolicy::CurvatureCompensated { scale: 0.99 })
        .unwrap();
    assert!(
        field
            .set_repulsion_kernel(FieldRepulsionKernel::GeneralizedCauchy { gamma: 2.0 })
            .is_err()
    );
    assert_eq!(
        field.config().repulsion_kernel,
        FieldRepulsionKernel::Cauchy
    );

    field.evaluate_xy(&xs, &ys, &mut out).unwrap();
    assert_eq!(out.stats.kernel_cache_hits, 0);
    assert_eq!(out.stats.kernel_forward_ffts, 1);

    field
        .set_kernel_compensation(KernelCompensationPolicy::HockneyEastwoodSeparable { blend: 1.0 })
        .unwrap();
    field.evaluate_xy(&xs, &ys, &mut out).unwrap();
    assert_eq!(out.stats.kernel_cache_hits, 0);
    assert_eq!(out.stats.kernel_forward_ffts, 1);

    // n < 2 leaves total_z2 == 0.0.
    field.evaluate_xy(&[0.0], &[0.0], &mut out).unwrap();
    assert_eq!(out.total_z2, 0.0);
}

#[test]
fn test_total_z2_cubic_f64_and_f32_and_set_config_cache_invalidation() {
    let xs = vec![-2.4, -1.1, 0.2, 1.3, 2.5, -0.4, 1.8, -1.7];
    let ys = vec![-1.9, 1.4, -0.6, 2.1, -1.3, 0.9, 0.5, -0.2];
    let (_, _, ex_z1, ex_z2) = exact_cauchy_sums_and_forces(&xs, &ys, 0.0);

    let cfg64 = FitFieldConfig::default()
        .with_ibfft(
            IbFftConfig::default()
                .with_order(InterpolationOrder::Cubic)
                .with_fixed_grid(32, 32),
        )
        .with_compute_entropy(false);
    let mut f64_eval = FitField2d::<f64>::new(cfg64).unwrap();
    let mut out64 = FitFieldOutput::new();
    f64_eval.evaluate_xy(&xs, &ys, &mut out64).unwrap();
    assert!((out64.total_z - ex_z1).abs() / ex_z1 < 0.01);
    assert!((out64.total_z2 - ex_z2).abs() / ex_z2 < 0.01);

    let xs32: Vec<f32> = xs.iter().map(|&v| v as f32).collect();
    let ys32: Vec<f32> = ys.iter().map(|&v| v as f32).collect();
    let cfg32 = FitFieldConfig::default()
        .with_ibfft(
            IbFftConfig::default()
                .with_order(InterpolationOrder::Cubic)
                .with_fixed_grid(32, 32),
        )
        .with_compute_entropy(false);
    let mut f32_eval = FitField2d::<f32>::new(cfg32).unwrap();
    let mut out32 = FitFieldOutput::<f32>::new();
    f32_eval.evaluate_xy(&xs32, &ys32, &mut out32).unwrap();
    assert!((f64::from(out32.total_z2) - ex_z2).abs() / ex_z2 < 0.01);

    // Reject incompatible set_config without mutating existing valid config.
    let bad = FitFieldConfig::default()
        .with_order(InterpolationOrder::Cubic)
        .with_kernel_compensation(KernelCompensationPolicy::CurvatureCompensated { scale: 0.9 });
    assert!(f64_eval.set_config(bad).is_err());
    assert_eq!(
        f64_eval.config().kernel_compensation,
        KernelCompensationPolicy::None
    );

    // Verify set_config invalidates KL cache when compensation changes.
    let mut f_bil = FitField2d::<f64>::new(
        FitFieldConfig::default()
            .with_ibfft(IbFftConfig::default().with_fixed_grid(32, 32))
            .with_compute_entropy(false),
    )
    .unwrap();
    f_bil.evaluate_xy(&xs, &ys, &mut out64).unwrap();
    let new_cfg = FitFieldConfig::default()
        .with_ibfft(IbFftConfig::default().with_fixed_grid(32, 32))
        .with_compute_entropy(false)
        .with_kernel_compensation(KernelCompensationPolicy::CurvatureCompensated { scale: 0.95 });
    f_bil.set_config(new_cfg).unwrap();
    f_bil.evaluate_xy(&xs, &ys, &mut out64).unwrap();
    assert_eq!(out64.stats.kernel_cache_hits, 0);
    assert_eq!(out64.stats.kernel_forward_ffts, 1);
}

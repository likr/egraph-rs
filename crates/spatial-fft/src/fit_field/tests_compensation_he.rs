use crate::fft::Complex64;
use crate::fit_field::compensation_he::{
    apply_he_optimal_nonneg_quarter_f64, apply_he_separable_quarter_f64,
};
use crate::fit_field::{
    FieldRepulsionKernel, FitField2d, FitFieldConfig, FitFieldOutput, KernelCompensationPolicy,
};
use crate::ibfft::{IbFftConfig, InterpolationOrder, KernelSofteningPolicy};
use crate::smooth_fft::SmoothFft2dWorkspace;

#[test]
fn optimal_nonneg_2d_he_stays_nonnegative_for_large_h_and_fixes_separable_breakdown() {
    for h in [0.5_f64, 0.75, 1.0, 1.5, 3.0] {
        let (pad_nx, pad_ny) = (64usize, 64usize);
        let half_nx = pad_nx / 2;
        let half_ny = pad_ny / 2;
        let q_stride = half_nx + 1;
        let mut quarter = vec![Complex64::ZERO; (half_ny + 1) * q_stride];
        for v in 0..=half_ny {
            let dy = (v as f64) * h;
            for u in 0..=half_nx {
                let dx = (u as f64) * h;
                let k1 = 1.0 / (1.0 + dx * dx + dy * dy);
                quarter[v * q_stride + u] = Complex64::new(k1, k1 * k1);
            }
        }
        let mut ws = SmoothFft2dWorkspace::new();
        ws.fft_2d_d2_even_quarter(&mut quarter, pad_nx, pad_ny)
            .unwrap();

        // Confirm separable HE goes negative for h >= 0.5 on K_2.
        let mut q_sep = quarter.clone();
        apply_he_separable_quarter_f64(&mut q_sep, pad_nx, pad_ny, 1.0);
        ws.fft_2d_d2_even_quarter(&mut q_sep, pad_nx, pad_ny)
            .unwrap();
        let inv = 1.0 / ((pad_nx * pad_ny) as f64);
        let min_k2_sep = q_sep
            .iter()
            .map(|c| c.im * inv)
            .fold(f64::INFINITY, f64::min);
        assert!(
            min_k2_sep < 0.0,
            "expected separable HE K2 < 0 at h={h}, got {min_k2_sep}"
        );

        // Optimal non-negative 2D HE must remain >= 0 everywhere on both K_1 and K_2.
        let mut q_opt = quarter.clone();
        let (g1_nn, g2_nn) =
            apply_he_optimal_nonneg_quarter_f64(&mut q_opt, pad_nx, pad_ny, h, h, 0.0, 1.0)
                .unwrap();
        ws.fft_2d_d2_even_quarter(&mut q_opt, pad_nx, pad_ny)
            .unwrap();
        let min_k1_opt = q_opt
            .iter()
            .map(|c| c.re * inv)
            .fold(f64::INFINITY, f64::min);
        let min_k2_opt = q_opt
            .iter()
            .map(|c| c.im * inv)
            .fold(f64::INFINITY, f64::min);
        assert!(
            min_k1_opt >= -1e-12,
            "h={h}: optimal K1 negative {min_k1_opt}"
        );
        assert!(
            min_k2_opt >= -1e-12,
            "h={h}: optimal K2 negative {min_k2_opt}"
        );
        assert!((g1_nn[0][0] - q_opt[0].re * inv).abs() < 1e-10);
        assert!((g2_nn[0][0] - q_opt[0].im * inv).abs() < 1e-10);
    }

    // End-to-end FitField2d evaluation with HockneyEastwoodOptimalNonneg at h ~ 1.5.
    let xs: Vec<f64> = (0..16).map(|i| -20.0 + (i as f64) * 2.66).collect();
    let ys: Vec<f64> = (0..16)
        .map(|i| -20.0 + ((i * 5) % 16) as f64 * 2.66)
        .collect();
    let cfg = FitFieldConfig::default()
        .with_ibfft(
            IbFftConfig::default()
                .with_fixed_grid(32, 32)
                .with_softening_policy(KernelSofteningPolicy::Fixed(0.0)),
        )
        .with_compute_entropy(false)
        .with_kernel_compensation(KernelCompensationPolicy::hockney_eastwood_optimal_nonneg(
            1.0,
        ));
    let mut field = FitField2d::<f64>::new(cfg).unwrap();
    let mut out = FitFieldOutput::new();
    field.evaluate_xy(&xs, &ys, &mut out).unwrap();
    assert!(out.total_z > 0.0 && out.total_z2 > 0.0);
    assert!(out.kl_repulsion_x.iter().all(|v| v.is_finite()));
    assert!(out.kl_repulsion_y.iter().all(|v| v.is_finite()));
}

#[test]
fn all_four_compensation_policies_work_and_differ_across_f64_and_f32() {
    let xs: Vec<f64> = (0..12).map(|i| -12.0 + (i as f64) * 2.2).collect();
    let ys: Vec<f64> = (0..12)
        .map(|i| -10.0 + ((i * 7) % 12) as f64 * 1.8)
        .collect();
    let eval_f64 = |policy: KernelCompensationPolicy| -> (f64, f64) {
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
        assert!(out.kl_repulsion_x.iter().all(|v| v.is_finite()));
        (out.total_z, out.total_z2)
    };
    let eval_f32 = |policy: KernelCompensationPolicy| -> (f64, f64) {
        let xs32: Vec<f32> = xs.iter().map(|&v| v as f32).collect();
        let ys32: Vec<f32> = ys.iter().map(|&v| v as f32).collect();
        let cfg = FitFieldConfig::default()
            .with_ibfft(
                IbFftConfig::default()
                    .with_fixed_grid(32, 32)
                    .with_softening_policy(KernelSofteningPolicy::Fixed(0.0)),
            )
            .with_compute_entropy(false)
            .with_kernel_compensation(policy);
        let mut field = FitField2d::<f32>::new(cfg).unwrap();
        let mut out = FitFieldOutput::new();
        field.evaluate_xy(&xs32, &ys32, &mut out).unwrap();
        assert!(out.kl_repulsion_x.iter().all(|v| v.is_finite()));
        (f64::from(out.total_z), f64::from(out.total_z2))
    };

    let raw = eval_f64(KernelCompensationPolicy::None);
    let curv = eval_f64(KernelCompensationPolicy::CurvatureCompensated { scale: 0.99 });
    let he_sep = eval_f64(KernelCompensationPolicy::hockney_eastwood_separable(1.0));
    let he_opt = eval_f64(KernelCompensationPolicy::hockney_eastwood_optimal_nonneg(
        1.0,
    ));
    let he_opt0 = eval_f64(KernelCompensationPolicy::hockney_eastwood_optimal_nonneg(
        0.0,
    ));

    assert!((he_opt0.0 - raw.0).abs() < 1e-12 && (he_opt0.1 - raw.1).abs() < 1e-12);
    assert!((raw.0 - curv.0).abs() > 1e-4);
    assert!((raw.0 - he_sep.0).abs() > 1e-4);
    assert!((raw.0 - he_opt.0).abs() > 1e-4);
    assert!(
        (he_sep.0 - he_opt.0).abs() > 1e-4 || (he_sep.1 - he_opt.1).abs() > 1e-4,
        "separable HE and optimal nonneg HE must differ: sep={he_sep:?} opt={he_opt:?}"
    );

    let sep32 = eval_f32(KernelCompensationPolicy::hockney_eastwood_separable(1.0));
    let opt32 = eval_f32(KernelCompensationPolicy::hockney_eastwood_optimal_nonneg(
        1.0,
    ));
    assert!((sep32.0 - he_sep.0).abs() / he_sep.0 < 1e-3);
    assert!((opt32.0 - he_opt.0).abs() / he_opt.0 < 1e-3);
    assert!((sep32.0 - opt32.0).abs() > 1e-4 || (sep32.1 - opt32.1).abs() > 1e-4);

    // Validation & compatibility fail-fast checks for HockneyEastwoodOptimalNonneg.
    for bad in [-0.01, 1.01, f64::NAN, f64::INFINITY] {
        assert!(
            KernelCompensationPolicy::hockney_eastwood_optimal_nonneg(bad)
                .validate()
                .is_err()
        );
    }
    let pol = KernelCompensationPolicy::hockney_eastwood_optimal_nonneg(1.0);
    assert!(
        pol.validate_compatibility(InterpolationOrder::Cubic, FieldRepulsionKernel::Cauchy)
            .is_err()
    );
    assert!(
        pol.validate_compatibility(
            InterpolationOrder::Bilinear,
            FieldRepulsionKernel::GeneralizedCauchy { gamma: 1.5 }
        )
        .is_err()
    );
}

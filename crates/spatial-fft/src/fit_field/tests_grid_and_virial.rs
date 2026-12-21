use egraph_core::CoreError;

use super::compensation::{
    KernelCompensationPolicy, compensated_axis_weights, eval_curvature_compensated,
    min_softening_sq_for_curvature_compensation, validate_curvature_compensation_for_virial,
};
use super::*;
use crate::ibfft::{
    GridOriginPhasePolicy, IbFftConfig, IbFftGridPolicy, InterpolationOrder, KernelSofteningPolicy,
};

#[test]
fn test_piecewise_min_softening_sq_exact_values_and_continuity() {
    assert_eq!(min_softening_sq_for_curvature_compensation(0.0), 0.0);
    assert!(min_softening_sq_for_curvature_compensation(-0.1).is_nan());
    assert!(min_softening_sq_for_curvature_compensation(f64::NAN).is_nan());
    assert!(min_softening_sq_for_curvature_compensation(f64::INFINITY).is_nan());

    let h_clip = 3.0 * (2.0_f64 / 5.0).sqrt();
    let h_zero = 3.0 / 2.0_f64.sqrt();
    let expected = [
        (0.5_f64, -0.5 - 0.25 / 3.0 + (18.25_f64).sqrt() / 6.0),
        (1.0, 1.0 / 3.0),
        (1.5, 0.5),
        (h_clip, 0.6),
        (2.0, 1.0 / 3.0),
        (h_zero, 0.0),
        (2.5, 0.0),
    ];
    for (h, s2_exp) in expected {
        let got = min_softening_sq_for_curvature_compensation(h);
        assert!(
            (got - s2_exp).abs() < 1e-12,
            "h={h}: got {got}, expected {s2_exp}"
        );
    }

    // Verify continuity across both piecewise breakpoints.
    let eps = 1e-7;
    assert!(
        (min_softening_sq_for_curvature_compensation(h_clip - eps)
            - min_softening_sq_for_curvature_compensation(h_clip + eps))
        .abs()
            < 1e-6
    );
    assert!(
        (min_softening_sq_for_curvature_compensation(h_zero - eps)
            - min_softening_sq_for_curvature_compensation(h_zero + eps))
        .abs()
            < 1e-6
    );

    // Check G_1(0) vs G_2(0) right at and slightly below a_min(h).
    for h in [1.0_f64, 2.0, 2.5] {
        let s2_min = min_softening_sq_for_curvature_compensation(h);
        let a = 1.0 + s2_min;
        let (hx1, hy1) = compensated_axis_weights(1.0, h, h, s2_min, 1.0);
        let (hx2, hy2) = compensated_axis_weights(2.0, h, h, s2_min, 1.0);
        let g1 = eval_curvature_compensated(0.0, 0.0, 0.0, 1.0, a, hx1, hy1);
        let g2 = eval_curvature_compensated(0.0, 0.0, 0.0, 2.0, a, hx2, hy2);
        assert!(g1 + 1e-12 >= g2, "h={h}: g1={g1} < g2={g2} at a_min");
        if h == 2.5 {
            assert!(g1 > g2);
        } else {
            assert!((g1 - g2).abs() < 1e-12);
            let s2_bad = s2_min - 0.05;
            let a_bad = 1.0 + s2_bad;
            let (bx1, by1) = compensated_axis_weights(1.0, h, h, s2_bad, 1.0);
            let (bx2, by2) = compensated_axis_weights(2.0, h, h, s2_bad, 1.0);
            let g1_bad = eval_curvature_compensated(0.0, 0.0, 0.0, 1.0, a_bad, bx1, by1);
            let g2_bad = eval_curvature_compensated(0.0, 0.0, 0.0, 2.0, a_bad, bx2, by2);
            assert!(g1_bad < g2_bad, "h={h}: expected g1 < g2 below a_min");
        }
    }
}

#[test]
fn test_opt_in_virial_guard_and_two_cluster_counterexample() {
    assert!(validate_curvature_compensation_for_virial(1.0, 0.0).is_err());
    assert!(validate_curvature_compensation_for_virial(2.0, 0.1).is_err());
    assert!(validate_curvature_compensation_for_virial(1.0, 1.0 / 3.0).is_ok());
    assert!(validate_curvature_compensation_for_virial(2.0, 1.0 / 3.0).is_ok());
    assert!(validate_curvature_compensation_for_virial(2.5, 0.0).is_ok());
    assert!(matches!(
        validate_curvature_compensation_for_virial(-1.0, 0.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        validate_curvature_compensation_for_virial(f64::NAN, 0.0),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert!(
        KernelCompensationPolicy::None
            .validate_positive_virial(1.0, 0.0)
            .is_ok()
    );
    assert!(
        KernelCompensationPolicy::HockneyEastwoodSeparable { blend: 1.0 }
            .validate_positive_virial(1.0, 0.0)
            .is_ok()
    );
    assert!(
        KernelCompensationPolicy::CurvatureCompensated { scale: 1.0 }
            .validate_positive_virial(1.0, 0.0)
            .is_err()
    );

    // Dense two-cluster counterexample on grid nodes `(6, 6)` and `(26, 26)` (hx = hy = 0.45):
    // unsoftened CurvatureCompensated gives Z_2 > Z (V_Q < 0), while
    // `min_softening_sq_for_curvature_compensation(h_max)` restores V_Q >= 0.
    let mut xs = vec![-6.0_f64, 6.0];
    let mut ys = vec![-6.0_f64, 6.0];
    for i in 0..80 {
        let ang = (i as f64) * 2.399_963_229_728_653_3;
        let r = 0.005 * ((i as f64 + 0.5) / 80.0).sqrt();
        xs.push(-4.5 + r * ang.cos());
        ys.push(-4.5 + r * ang.sin());
        xs.push(4.5 + r * ang.cos());
        ys.push(4.5 + r * ang.sin());
    }
    let cfg_raw = FitFieldConfig::default()
        .with_ibfft(
            IbFftConfig::default()
                .with_fixed_grid(32, 32)
                .with_softening_policy(KernelSofteningPolicy::Fixed(0.0)),
        )
        .with_compute_entropy(false)
        .with_kernel_compensation(KernelCompensationPolicy::CurvatureCompensated { scale: 1.0 });
    let mut field = FitField2d::<f64>::new(cfg_raw).unwrap();
    let mut out = FitFieldOutput::new();
    field.evaluate_xy(&xs, &ys, &mut out).unwrap();
    let h_max = field
        .grid_spec()
        .unwrap()
        .hx
        .max(field.grid_spec().unwrap().hy);
    assert!(
        out.total_z2 > out.total_z,
        "expected V_Q < 0 collapse at a=1.0, got z={}, z2={}",
        out.total_z,
        out.total_z2
    );
    assert!(
        field
            .config()
            .kernel_compensation
            .validate_positive_virial(h_max, 0.0)
            .is_err()
    );

    let s2_safe = min_softening_sq_for_curvature_compensation(h_max);
    let cfg_safe = FitFieldConfig::default()
        .with_ibfft(
            IbFftConfig::default()
                .with_fixed_grid(32, 32)
                .with_softening_policy(KernelSofteningPolicy::Fixed(s2_safe)),
        )
        .with_compute_entropy(false)
        .with_kernel_compensation(KernelCompensationPolicy::CurvatureCompensated { scale: 1.0 });
    let mut field_safe = FitField2d::<f64>::new(cfg_safe).unwrap();
    field_safe.evaluate_xy(&xs, &ys, &mut out).unwrap();
    assert!(out.total_z >= out.total_z2);
    assert!(
        field_safe
            .config()
            .kernel_compensation
            .validate_positive_virial(h_max, s2_safe)
            .is_ok()
    );
}

#[test]
fn test_opt_in_min_grid_dim_32_and_8_bounds_and_parity() {
    // Default min_grid_dim remains 64.
    assert_eq!(
        IbFftGridPolicy::default(),
        IbFftGridPolicy::SpanScaled {
            intervals: 25,
            min_grid_dim: 64,
            max_grid_dim: 512,
        }
    );

    // Invalid non-power-of-two or < 8 (Bilinear) / < 32 (Cubic) fail fast.
    for bad in [0usize, 2, 4, 6, 12, 24, 48] {
        assert!(matches!(
            IbFftConfig::default()
                .with_span_scaled_grid(16, bad, 64)
                .validate(),
            Err(CoreError::InvalidInput(_))
        ));
    }
    assert!(
        IbFftConfig::default()
            .with_span_scaled_grid(8, 8, 64)
            .validate()
            .is_ok()
    );
    assert!(
        IbFftConfig::default()
            .with_span_scaled_grid(25, 32, 512)
            .validate()
            .is_ok()
    );
    assert!(matches!(
        IbFftConfig::default()
            .with_order(InterpolationOrder::Cubic)
            .with_span_scaled_grid(16, 16, 64)
            .validate(),
        Err(CoreError::InvalidInput(_))
    ));

    // Compact cloud selects 32x32 under min_grid_dim=32 and matches Fixed(32, 32) bit-for-bit.
    let xs = vec![-2.0, -0.8, 0.3, 1.4, 2.2, -1.1, 0.9, 1.7];
    let ys = vec![-1.5, 1.1, -0.4, 1.8, -0.9, 0.6, 0.2, -1.2];
    let mut f_span32 = FitField2d::<f64>::new(
        FitFieldConfig::default()
            .with_ibfft(IbFftConfig::default().with_span_scaled_grid(25, 32, 512))
            .with_compute_entropy(false),
    )
    .unwrap();
    let mut f_fix32 = FitField2d::<f64>::new(
        FitFieldConfig::default()
            .with_ibfft(IbFftConfig::default().with_fixed_grid(32, 32))
            .with_compute_entropy(false),
    )
    .unwrap();
    let mut out_span = FitFieldOutput::new();
    let mut out_fix = FitFieldOutput::new();
    f_span32.evaluate_xy(&xs, &ys, &mut out_span).unwrap();
    f_fix32.evaluate_xy(&xs, &ys, &mut out_fix).unwrap();
    assert_eq!(f_span32.grid_spec().unwrap().nx, 32);
    assert_eq!(f_span32.grid_spec().unwrap().ny, 32);
    assert_eq!(out_span.total_z.to_bits(), out_fix.total_z.to_bits());
    assert_eq!(out_span.kl_repulsion_x, out_fix.kl_repulsion_x);
    assert_eq!(out_span.kl_repulsion_y, out_fix.kl_repulsion_y);

    // Bilinear min_grid_dim=8 runs cleanly in both f64 and f32.
    let mut f8_64 = FitField2d::<f64>::new(
        FitFieldConfig::default()
            .with_ibfft(IbFftConfig::default().with_fixed_grid(8, 8))
            .with_compute_entropy(false),
    )
    .unwrap();
    f8_64.evaluate_xy(&xs, &ys, &mut out_span).unwrap();
    assert!(out_span.total_z.is_finite() && out_span.kl_repulsion_x.iter().all(|v| v.is_finite()));

    let xs32: Vec<f32> = xs.iter().map(|&v| v as f32).collect();
    let ys32: Vec<f32> = ys.iter().map(|&v| v as f32).collect();
    let mut f8_32 = FitField2d::<f32>::new(
        FitFieldConfig::default()
            .with_ibfft(IbFftConfig::default().with_fixed_grid(8, 8))
            .with_compute_entropy(false),
    )
    .unwrap();
    let mut out32 = FitFieldOutput::<f32>::new();
    f8_32.evaluate_xy(&xs32, &ys32, &mut out32).unwrap();
    assert!(out32.total_z.is_finite() && out32.kl_repulsion_x.iter().all(|v| v.is_finite()));
}

#[test]
fn kronecker_r2_phase_preserves_grid_geometry_and_kernel_cache_hits() {
    assert_eq!(GridOriginPhasePolicy::Fixed.phase_offset(0), (0.0, 0.0));
    assert_eq!(GridOriginPhasePolicy::Fixed.phase_offset(17), (0.0, 0.0));
    assert_eq!(
        GridOriginPhasePolicy::KroneckerR2.phase_offset(0),
        (0.0, 0.0)
    );

    let mut sum_x = 0.0_f64;
    let mut sum_y = 0.0_f64;
    for step in 1..=1000_u64 {
        let (px, py) = GridOriginPhasePolicy::KroneckerR2.phase_offset(step);
        assert!((-0.5..0.5).contains(&px) && (-0.5..0.5).contains(&py));
        sum_x += px;
        sum_y += py;
    }
    assert!((sum_x / 1000.0).abs() < 0.01);
    assert!((sum_y / 1000.0).abs() < 0.01);

    // Non-finite phase offsets fail fast.
    let cfg = IbFftConfig::default();
    assert!(matches!(
        crate::ibfft::IbFftGridSpec::from_bounds_with_phase(
            -1.0,
            1.0,
            -1.0,
            1.0,
            &cfg,
            true,
            f64::NAN,
            0.0,
        ),
        Err(CoreError::NonFiniteValue { .. })
    ));

    let xs = vec![-2.0, -0.8, 0.3, 1.4, 2.2, -1.1, 0.9, 1.7];
    let ys = vec![-1.5, 1.1, -0.4, 1.8, -0.9, 0.6, 0.2, -1.2];
    let mut field = FitField2d::<f64>::new(
        FitFieldConfig::default()
            .with_ibfft(
                IbFftConfig::default()
                    .with_grid_origin_phase_policy(GridOriginPhasePolicy::KroneckerR2),
            )
            .with_compute_entropy(false),
    )
    .unwrap();
    let mut out0 = FitFieldOutput::new();
    let mut out1 = FitFieldOutput::new();
    let mut out2 = FitFieldOutput::new();
    field.evaluate_xy(&xs, &ys, &mut out0).unwrap();
    let spec0 = field.grid_spec().unwrap().clone();
    assert_eq!(out0.stats.kernel_forward_ffts, 1);
    assert_eq!(out0.stats.kernel_cache_hits, 0);

    field.evaluate_xy(&xs, &ys, &mut out1).unwrap();
    let spec1 = field.grid_spec().unwrap().clone();
    assert_eq!(spec1.nx, spec0.nx);
    assert_eq!(spec1.ny, spec0.ny);
    assert_eq!(spec1.hx.to_bits(), spec0.hx.to_bits());
    assert_eq!(spec1.hy.to_bits(), spec0.hy.to_bits());
    assert_ne!(spec1.bbox_min_x.to_bits(), spec0.bbox_min_x.to_bits());
    assert_ne!(spec1.bbox_min_y.to_bits(), spec0.bbox_min_y.to_bits());
    assert_eq!(out1.stats.kernel_forward_ffts, 0);
    assert_eq!(out1.stats.kernel_cache_hits, 1);

    field.reset_phase_step();
    field.evaluate_xy(&xs, &ys, &mut out2).unwrap();
    assert_eq!(out2.total_z.to_bits(), out0.total_z.to_bits());
    assert_eq!(out2.kl_repulsion_x, out0.kl_repulsion_x);
    assert_eq!(out2.kl_repulsion_y, out0.kl_repulsion_y);

    // f32 R2C path preserves exact geometry and kernel cache hits across phase shifts.
    let xs32: Vec<f32> = xs.iter().map(|&v| v as f32).collect();
    let ys32: Vec<f32> = ys.iter().map(|&v| v as f32).collect();
    let mut f32_field = FitField2d::<f32>::new(
        FitFieldConfig::default()
            .with_ibfft(
                IbFftConfig::default()
                    .with_grid_origin_phase_policy(GridOriginPhasePolicy::KroneckerR2),
            )
            .with_compute_entropy(false),
    )
    .unwrap();
    let mut out32_0 = FitFieldOutput::<f32>::new();
    let mut out32_1 = FitFieldOutput::<f32>::new();
    f32_field.evaluate_xy(&xs32, &ys32, &mut out32_0).unwrap();
    let s32_0 = f32_field.grid_spec().unwrap().clone();
    f32_field.evaluate_xy(&xs32, &ys32, &mut out32_1).unwrap();
    let s32_1 = f32_field.grid_spec().unwrap().clone();
    assert_eq!(s32_1.hx.to_bits(), s32_0.hx.to_bits());
    assert_eq!(s32_1.hy.to_bits(), s32_0.hy.to_bits());
    assert_ne!(s32_1.bbox_min_x.to_bits(), s32_0.bbox_min_x.to_bits());
    assert_eq!(out32_1.stats.kernel_forward_ffts, 0);
    assert_eq!(out32_1.stats.kernel_cache_hits, 1);
}

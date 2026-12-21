use super::*;
use crate::ibfft::{GridOriginPhasePolicy, IbFftConfig, InterpolationOrder};
use egraph_core::Layout2d;

fn assert_vec_close_f64(actual: &[f64], expected: &[f64], tol: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: len mismatch");
    let mut max_diff = 0.0_f64;
    for (&a, &b) in actual.iter().zip(expected.iter()) {
        max_diff = max_diff.max((a - b).abs());
    }
    assert!(
        max_diff <= tol,
        "{label}: max_diff={max_diff:.3e} > tol={tol:.3e}"
    );
}

#[test]
fn test_fit_field_f64_r2c_matches_c2c_reference_bilinear_and_cubic_entropy_and_compensation() {
    let layout = Layout2d::<f64>::init(160, 42, 7.5).unwrap();

    // 1. Bilinear & Cubic x compute_entropy (false, true) x EntropyKernel variants
    for order in [InterpolationOrder::Bilinear, InterpolationOrder::Cubic] {
        for compute_entropy in [false, true] {
            for ek in [
                EntropyKernel::InverseSquaredSoftened,
                EntropyKernel::InverseDistanceLinear,
            ] {
                if !compute_entropy && ek == EntropyKernel::InverseDistanceLinear {
                    continue;
                }
                let cfg = FitFieldConfig::default()
                    .with_order(order)
                    .with_compute_entropy(compute_entropy)
                    .with_entropy_kernel(ek)
                    .with_kernel_cache_tolerance(0.0);
                let mut r2c = FitField2d::<f64>::new(cfg.clone()).unwrap();
                let mut c2c = FitField2d::<f64>::new(cfg).unwrap();
                let mut out_r2c = FitFieldOutput::<f64>::new();
                let mut out_c2c = FitFieldOutput::<f64>::new();

                r2c.evaluate(&layout, &mut out_r2c).unwrap();
                c2c.evaluate_xy_c2c_reference(layout.x(), layout.y(), &mut out_c2c)
                    .unwrap();

                assert_eq!(out_r2c.stats, out_c2c.stats);
                assert_eq!(r2c.grid_spec(), c2c.grid_spec());
                assert!(
                    (out_r2c.total_z - out_c2c.total_z).abs() <= 1e-12 * out_c2c.total_z.max(1.0)
                );
                assert!(
                    (out_r2c.total_z2 - out_c2c.total_z2).abs()
                        <= 1e-12 * out_c2c.total_z2.max(1.0)
                );
                assert_vec_close_f64(
                    &out_r2c.kl_repulsion_x,
                    &out_c2c.kl_repulsion_x,
                    1e-12,
                    &format!("{order:?} ent={compute_entropy} {ek:?} kl_x"),
                );
                assert_vec_close_f64(
                    &out_r2c.kl_repulsion_y,
                    &out_c2c.kl_repulsion_y,
                    1e-12,
                    &format!("{order:?} ent={compute_entropy} {ek:?} kl_y"),
                );
                if compute_entropy {
                    assert_vec_close_f64(
                        &out_r2c.entropy_repulsion_x,
                        &out_c2c.entropy_repulsion_x,
                        1e-12,
                        &format!("{order:?} {ek:?} ent_x"),
                    );
                    assert_vec_close_f64(
                        &out_r2c.entropy_repulsion_y,
                        &out_c2c.entropy_repulsion_y,
                        1e-12,
                        &format!("{order:?} {ek:?} ent_y"),
                    );
                }
            }
        }
    }

    // 2. Compensation policies (None, CurvatureCompensated, HockneyEastwoodSeparable)
    for comp in [
        KernelCompensationPolicy::None,
        KernelCompensationPolicy::CurvatureCompensated { scale: 0.99 },
        KernelCompensationPolicy::HockneyEastwoodSeparable { blend: 1.0 },
    ] {
        let cfg = FitFieldConfig::default()
            .with_ibfft(IbFftConfig::default().with_fixed_grid(30, 24))
            .with_compute_entropy(true)
            .with_kernel_compensation(comp)
            .with_kernel_cache_tolerance(0.0);
        let mut r2c = FitField2d::<f64>::new(cfg.clone()).unwrap();
        let mut c2c = FitField2d::<f64>::new(cfg).unwrap();
        let mut out_r2c = FitFieldOutput::<f64>::new();
        let mut out_c2c = FitFieldOutput::<f64>::new();

        r2c.evaluate(&layout, &mut out_r2c).unwrap();
        c2c.evaluate_xy_c2c_reference(layout.x(), layout.y(), &mut out_c2c)
            .unwrap();

        assert_eq!(out_r2c.stats, out_c2c.stats);
        assert!((out_r2c.total_z - out_c2c.total_z).abs() <= 1e-12 * out_c2c.total_z.max(1.0));
        assert!((out_r2c.total_z2 - out_c2c.total_z2).abs() <= 1e-12 * out_c2c.total_z2.max(1.0));
        assert_vec_close_f64(
            &out_r2c.kl_repulsion_x,
            &out_c2c.kl_repulsion_x,
            1e-12,
            &format!("{comp:?} kl_x"),
        );
        assert_vec_close_f64(
            &out_r2c.kl_repulsion_y,
            &out_c2c.kl_repulsion_y,
            1e-12,
            &format!("{comp:?} kl_y"),
        );
        assert_vec_close_f64(
            &out_r2c.entropy_repulsion_x,
            &out_c2c.entropy_repulsion_x,
            1e-12,
            &format!("{comp:?} ent_x"),
        );
        assert_vec_close_f64(
            &out_r2c.entropy_repulsion_y,
            &out_c2c.entropy_repulsion_y,
            1e-12,
            &format!("{comp:?} ent_y"),
        );
    }
}

#[test]
fn test_fit_field_f64_r2c_kernel_cache_hit_miss_and_f32_quarter_parity() {
    let base = Layout2d::<f64>::init(128, 99, 6.0).unwrap();
    let perturbed = Layout2d::from_xy(
        base.x().iter().map(|&v| v * 1.0004).collect(),
        base.y().iter().map(|&v| v * 0.9997).collect(),
    )
    .unwrap();
    let far = Layout2d::from_xy(
        base.x().iter().map(|&v| v * 1.05).collect(),
        base.y().iter().map(|&v| v * 1.05).collect(),
    )
    .unwrap();

    for order in [InterpolationOrder::Bilinear, InterpolationOrder::Cubic] {
        for compute_entropy in [false, true] {
            let cfg = FitFieldConfig::default()
                .with_ibfft(
                    IbFftConfig::default()
                        .with_order(order)
                        .with_grid_origin_phase_policy(GridOriginPhasePolicy::KroneckerR2),
                )
                .with_compute_entropy(compute_entropy)
                .with_kernel_cache_tolerance(0.005);
            let mut r2c = FitField2d::<f64>::new(cfg.clone()).unwrap();
            let mut c2c = FitField2d::<f64>::new(cfg).unwrap();
            let mut out_r2c = FitFieldOutput::<f64>::new();
            let mut out_c2c = FitFieldOutput::<f64>::new();

            let expected_k = if compute_entropy { 2 } else { 1 };
            let expected_uncached = if compute_entropy { 8 } else { 5 };

            // Call 1: cache miss
            r2c.evaluate(&base, &mut out_r2c).unwrap();
            c2c.evaluate_xy_c2c_reference(base.x(), base.y(), &mut out_c2c)
                .unwrap();
            assert_eq!(out_r2c.stats.kernel_cache_hits, 0);
            assert_eq!(out_r2c.stats.kernel_forward_ffts, expected_k);
            assert_eq!(out_r2c.stats.total_fft_2d_calls, expected_uncached);
            assert_eq!(out_r2c.stats, out_c2c.stats);
            assert_vec_close_f64(
                &out_r2c.kl_repulsion_x,
                &out_c2c.kl_repulsion_x,
                1e-12,
                "cache miss kl_x",
            );

            // Call 2: cache hit
            r2c.evaluate(&perturbed, &mut out_r2c).unwrap();
            c2c.evaluate_xy_c2c_reference(perturbed.x(), perturbed.y(), &mut out_c2c)
                .unwrap();
            assert_eq!(out_r2c.stats.kernel_cache_hits, expected_k);
            assert_eq!(out_r2c.stats.kernel_forward_ffts, 0);
            assert_eq!(
                out_r2c.stats.total_fft_2d_calls,
                expected_uncached - expected_k
            );
            assert_eq!(out_r2c.stats, out_c2c.stats);
            assert_vec_close_f64(
                &out_r2c.kl_repulsion_x,
                &out_c2c.kl_repulsion_x,
                1e-12,
                "cache hit kl_x",
            );
            if compute_entropy {
                assert_vec_close_f64(
                    &out_r2c.entropy_repulsion_x,
                    &out_c2c.entropy_repulsion_x,
                    1e-12,
                    "cache hit ent_x",
                );
            }

            // Call 3: cache miss on domain expansion
            r2c.evaluate(&far, &mut out_r2c).unwrap();
            c2c.evaluate_xy_c2c_reference(far.x(), far.y(), &mut out_c2c)
                .unwrap();
            assert_eq!(out_r2c.stats.kernel_cache_hits, 0);
            assert_eq!(out_r2c.stats.kernel_forward_ffts, expected_k);
            assert_eq!(out_r2c.stats.total_fft_2d_calls, expected_uncached);
            assert_vec_close_f64(
                &out_r2c.kl_repulsion_y,
                &out_c2c.kl_repulsion_y,
                1e-12,
                "cache miss far kl_y",
            );
        }
    }

    // Verify f64 and f32 agree within <= 1e-5 relative error across wide smooth grids (tile-blocked).
    let wide = Layout2d::<f64>::init(240, 17, 14.0).unwrap();
    let wide32 = Layout2d::from_xy(
        wide.x().iter().map(|&v| v as f32).collect(),
        wide.y().iter().map(|&v| v as f32).collect(),
    )
    .unwrap();
    let cfg = FitFieldConfig::default()
        .with_order(InterpolationOrder::Bilinear)
        .with_compute_entropy(true);
    let mut f64_eval = FitField2d::<f64>::new(cfg.clone()).unwrap();
    let mut f32_eval = FitField2d::<f32>::new(cfg).unwrap();
    let mut out64 = FitFieldOutput::<f64>::new();
    let mut out32 = FitFieldOutput::<f32>::new();
    f64_eval.evaluate(&wide, &mut out64).unwrap();
    f32_eval.evaluate(&wide32, &mut out32).unwrap();
    assert_eq!(out64.stats, out32.stats);
    let mut err_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    for i in 0..wide.len() {
        let ex = f64::from(out32.kl_repulsion_x[i]) - out64.kl_repulsion_x[i];
        let ey = f64::from(out32.kl_repulsion_y[i]) - out64.kl_repulsion_y[i];
        err_sq += ex * ex + ey * ey;
        ref_sq += out64.kl_repulsion_x[i].powi(2) + out64.kl_repulsion_y[i].powi(2);
    }
    let rel = (err_sq / ref_sq.max(1e-18)).sqrt();
    assert!(rel <= 1e-5, "wide tile-blocked f32 vs f64 rel={rel}");
}

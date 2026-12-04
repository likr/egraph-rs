use super::*;
use crate::ibfft::InterpolationOrder;
use egraph_core::DeterministicRng;

fn rel_l2(ax: &[f64], ay: &[f64], bx: &[f64], by: &[f64]) -> f64 {
    let mut err_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    for i in 0..ax.len() {
        let dx = ax[i] - bx[i];
        let dy = ay[i] - by[i];
        err_sq += dx * dx + dy * dy;
        ref_sq += bx[i] * bx[i] + by[i] * by[i];
    }
    (err_sq / ref_sq.max(1e-18)).sqrt()
}

fn brute_force_entropy_linear(layout: &Layout2d<f64>, epsilon_r: f64) -> (Vec<f64>, Vec<f64>) {
    let n = layout.len();
    let mut ex = vec![0.0; n];
    let mut ey = vec![0.0; n];
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let dx = layout.x()[i] - layout.x()[j];
            let dy = layout.y()[i] - layout.y()[j];
            let r = (dx * dx + dy * dy).sqrt();
            if r > 0.0 {
                let mult = 1.0 / (r * (r + epsilon_r));
                ex[i] += mult * dx;
                ey[i] += mult * dy;
            }
        }
    }
    (ex, ey)
}

#[test]
fn test_fit_field_kernel_cache_hits_accuracy_and_stage_config() {
    let base = Layout2d::<f64>::init(128, 42, 6.0).unwrap();
    let perturbed = Layout2d::from_xy(
        base.x().iter().map(|&v| v * 1.0004).collect(),
        base.y().iter().map(|&v| v * 0.9997).collect(),
    )
    .unwrap();

    for compute_entropy in [false, true] {
        let mut cached_field = FitField2d::<f64>::new(
            FitFieldConfig::default()
                .with_compute_entropy(compute_entropy)
                .with_kernel_cache_tolerance(0.005),
        )
        .unwrap();
        let mut uncached_field = FitField2d::<f64>::new(
            FitFieldConfig::default()
                .with_compute_entropy(compute_entropy)
                .with_kernel_cache_tolerance(0.0),
        )
        .unwrap();

        let mut out_1 = FitFieldOutput::new();
        let mut out_2 = FitFieldOutput::new();
        let mut out_ref = FitFieldOutput::new();

        // Call 1: uncached counts (8 fused / 5 KL-only).
        cached_field.evaluate(&base, &mut out_1).unwrap();
        let expected_kernels = if compute_entropy { 2 } else { 1 };
        let expected_uncached_total = if compute_entropy { 8 } else { 5 };
        assert_eq!(out_1.stats.particle_forward_ffts, 2);
        assert_eq!(out_1.stats.kernel_forward_ffts, expected_kernels);
        assert_eq!(out_1.stats.kernel_cache_hits, 0);
        assert_eq!(out_1.stats.total_fft_2d_calls, expected_uncached_total);

        // Call 2 within 0.5% domain change: all kernel forward FFTs hit cache.
        cached_field.evaluate(&perturbed, &mut out_2).unwrap();
        assert_eq!(out_2.stats.particle_forward_ffts, 2);
        assert_eq!(out_2.stats.kernel_forward_ffts, 0);
        assert_eq!(out_2.stats.kernel_cache_hits, expected_kernels);
        assert_eq!(
            out_2.stats.total_fft_2d_calls,
            expected_uncached_total - expected_kernels
        );

        // Compare cached result against exact uncached evaluation (tol = 0.0).
        uncached_field.evaluate(&perturbed, &mut out_ref).unwrap();
        assert_eq!(out_ref.stats.kernel_cache_hits, 0);
        assert_eq!(out_ref.stats.kernel_forward_ffts, expected_kernels);

        let kl_err = rel_l2(
            &out_2.kl_repulsion_x,
            &out_2.kl_repulsion_y,
            &out_ref.kl_repulsion_x,
            &out_ref.kl_repulsion_y,
        );
        assert!(
            kl_err < 1e-3,
            "compute_entropy={compute_entropy}: kl_err={kl_err}"
        );
        if compute_entropy {
            let ent_err = rel_l2(
                &out_2.entropy_repulsion_x,
                &out_2.entropy_repulsion_y,
                &out_ref.entropy_repulsion_x,
                &out_ref.entropy_repulsion_y,
            );
            assert!(ent_err < 1e-3, "ent_err={ent_err}");
        }
    }

    // Stage transition via update_stage_config preserves KL kernel FFT cache even when
    // entropy is turned on or epsilon_r / entropy_kernel change.
    let mut staged = FitField2d::<f64>::new(
        FitFieldConfig::default()
            .with_compute_entropy(false)
            .with_epsilon_r(0.05),
    )
    .unwrap();
    let mut out = FitFieldOutput::new();
    staged.evaluate(&base, &mut out).unwrap();
    assert_eq!(out.stats.kernel_forward_ffts, 1);
    assert_eq!(out.stats.kernel_cache_hits, 0);

    staged
        .update_stage_config(0.1, true, EntropyKernel::InverseDistanceLinear)
        .unwrap();
    staged.evaluate(&perturbed, &mut out).unwrap();
    assert_eq!(out.stats.kernel_cache_hits, 1);
    assert_eq!(out.stats.kernel_forward_ffts, 1);
    assert_eq!(out.stats.total_fft_2d_calls, 7);

    // Subsequent step at same stage hits both KL and Entropy caches (0 kernel FFTs).
    staged.evaluate(&base, &mut out).unwrap();
    assert_eq!(out.stats.kernel_cache_hits, 2);
    assert_eq!(out.stats.kernel_forward_ffts, 0);
    assert_eq!(out.stats.total_fft_2d_calls, 6);

    // Domain change > tolerance (2%) misses both caches.
    let far = Layout2d::from_xy(
        base.x().iter().map(|&v| v * 1.03).collect(),
        base.y().iter().map(|&v| v * 1.03).collect(),
    )
    .unwrap();
    staged.evaluate(&far, &mut out).unwrap();
    assert_eq!(out.stats.kernel_cache_hits, 0);
    assert_eq!(out.stats.kernel_forward_ffts, 2);
    assert_eq!(out.stats.total_fft_2d_calls, 8);
}

#[test]
fn test_fit_field_both_entropy_kernels_match_bruteforce_and_validation() {
    // Well-separated layout: both EntropyKernel variants match exact O(N^2) closely.
    let separated = Layout2d::from_xy(
        vec![-3.1, -1.8, -0.4, 0.2, 1.3, 2.7, -2.5, 2.1, 0.7, -1.0],
        vec![-2.2, 1.5, -0.7, 2.4, -1.9, 0.8, 2.6, -2.8, 0.3, -0.1],
    )
    .unwrap();
    let eps_r = 0.05;
    let (sep_lin_x, sep_lin_y) = brute_force_entropy_linear(&separated, eps_r);
    let mut field_sep = FitField2d::<f64>::new(
        FitFieldConfig::default()
            .with_order(InterpolationOrder::Cubic)
            .with_epsilon_r(eps_r)
            .with_entropy_kernel(EntropyKernel::InverseDistanceLinear),
    )
    .unwrap();
    let mut out_sep = FitFieldOutput::new();
    field_sep.evaluate(&separated, &mut out_sep).unwrap();
    let sep_lin_err = rel_l2(
        &out_sep.entropy_repulsion_x,
        &out_sep.entropy_repulsion_y,
        &sep_lin_x,
        &sep_lin_y,
    );
    assert!(
        sep_lin_err < 5e-3,
        "InverseDistanceLinear separated rel_l2={sep_lin_err}"
    );

    // Also test InverseSquaredSoftened on the separated layout.
    let mut sep_sq_x = vec![0.0; separated.len()];
    let mut sep_sq_y = vec![0.0; separated.len()];
    for i in 0..separated.len() {
        for j in 0..separated.len() {
            if i == j {
                continue;
            }
            let dx = separated.x()[i] - separated.x()[j];
            let dy = separated.y()[i] - separated.y()[j];
            let ke = 1.0 / (eps_r + dx * dx + dy * dy);
            sep_sq_x[i] += ke * dx;
            sep_sq_y[i] += ke * dy;
        }
    }
    field_sep
        .update_stage_config(eps_r, true, EntropyKernel::InverseSquaredSoftened)
        .unwrap();
    field_sep.evaluate(&separated, &mut out_sep).unwrap();
    let sep_sq_err = rel_l2(
        &out_sep.entropy_repulsion_x,
        &out_sep.entropy_repulsion_y,
        &sep_sq_x,
        &sep_sq_y,
    );
    assert!(
        sep_sq_err < 2e-3,
        "InverseSquaredSoftened separated rel_l2={sep_sq_err}"
    );

    // Random layout with close sub-cell pairs stays bounded and tracks brute force.
    let mut rng = DeterministicRng::from_seed_u64(5150);
    let n = 40usize;
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    for _ in 0..n {
        xs.push(rng.next_f64() * 8.0 - 4.0);
        ys.push(rng.next_f64() * 8.0 - 4.0);
    }
    let layout = Layout2d::from_xy(xs, ys).unwrap();

    let (ref_lin_x, ref_lin_y) = brute_force_entropy_linear(&layout, eps_r);
    let mut field = FitField2d::<f64>::new(
        FitFieldConfig::default()
            .with_order(InterpolationOrder::Cubic)
            .with_epsilon_r(eps_r)
            .with_entropy_kernel(EntropyKernel::InverseDistanceLinear),
    )
    .unwrap();
    let mut out = FitFieldOutput::new();
    field.evaluate(&layout, &mut out).unwrap();
    let lin_err = rel_l2(
        &out.entropy_repulsion_x,
        &out.entropy_repulsion_y,
        &ref_lin_x,
        &ref_lin_y,
    );
    assert!(
        lin_err < 6e-2,
        "InverseDistanceLinear random rel_l2={lin_err}"
    );

    // Validation guards for kernel_cache_tolerance and update_stage_config.
    assert!(matches!(
        FitField2d::<f64>::new(FitFieldConfig::default().with_kernel_cache_tolerance(-0.01)),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        FitField2d::<f64>::new(FitFieldConfig::default().with_kernel_cache_tolerance(f64::NAN)),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        field.update_stage_config(0.0, true, EntropyKernel::InverseSquaredSoftened),
        Err(CoreError::InvalidInput(_))
    ));
    // Config error must not mutate existing config.
    assert_eq!(field.config().epsilon_r, eps_r);
}

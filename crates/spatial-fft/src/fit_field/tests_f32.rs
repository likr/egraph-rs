use super::*;
use crate::ibfft::InterpolationOrder;
use egraph_core::{Layout2d, LayoutNd};

fn max_rel_err_vec(actual_x: &[f32], actual_y: &[f32], ref_x: &[f64], ref_y: &[f64]) -> f64 {
    let mut err_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    for i in 0..ref_x.len() {
        let ex = actual_x[i] as f64 - ref_x[i];
        let ey = actual_y[i] as f64 - ref_y[i];
        err_sq += ex * ex + ey * ey;
        ref_sq += ref_x[i] * ref_x[i] + ref_y[i] * ref_y[i];
    }
    (err_sq / ref_sq.max(1e-18)).sqrt()
}

#[test]
fn test_fit_field_f32_matches_f64_kl_only_and_fused_for_bilinear_and_cubic() {
    let layout32 = Layout2d::<f32>::init(64, 42, 5.0).unwrap();
    let xs64: Vec<f64> = layout32.x().iter().map(|&v| v as f64).collect();
    let ys64: Vec<f64> = layout32.y().iter().map(|&v| v as f64).collect();
    let layout64 = Layout2d::from_xy(xs64, ys64).unwrap();

    for order in [InterpolationOrder::Bilinear, InterpolationOrder::Cubic] {
        for compute_entropy in [false, true] {
            let cfg = FitFieldConfig::default()
                .with_order(order)
                .with_compute_entropy(compute_entropy);
            let mut field32 = FitField2d::<f32>::new(cfg.clone()).unwrap();
            let mut field64 = FitField2d::<f64>::new(cfg).unwrap();
            let mut out32 = FitFieldOutput::<f32>::new();
            let mut out64 = FitFieldOutput::<f64>::new();

            field32.reset_fft_2d_call_count();
            field64.reset_fft_2d_call_count();
            field32.evaluate(&layout32, &mut out32).unwrap();
            field64.evaluate(&layout64, &mut out64).unwrap();

            // Exact FitFieldStats call-count parity across f32 and f64.
            assert_eq!(out32.stats, out64.stats);
            let expected_calls = if compute_entropy { 8 } else { 5 };
            assert_eq!(out32.stats.particle_forward_ffts, 2);
            assert_eq!(
                out32.stats.kernel_forward_ffts,
                if compute_entropy { 2 } else { 1 }
            );
            assert_eq!(
                out32.stats.inverse_ffts,
                if compute_entropy { 4 } else { 2 }
            );
            assert_eq!(out32.stats.total_fft_2d_calls, expected_calls);
            assert_eq!(field32.fft_2d_call_count(), expected_calls);
            assert_eq!(field32.grid_spec(), field64.grid_spec());

            // Ensure Complex64 FFT buffers remain unallocated on the f32 path.
            assert_eq!(field32.ws.fft_2d_call_count(), 0);
            assert_eq!(field32.ibfft.grid_1_fft.capacity(), 0);
            assert_eq!(field32.ibfft.grid_xy_fft.capacity(), 0);
            assert_eq!(field32.ibfft.kernel_buf.capacity(), 0);
            assert_eq!(field32.ibfft.conv_buf.capacity(), 0);

            let z_rel = ((out32.total_z as f64) - out64.total_z).abs() / out64.total_z;
            assert!(
                z_rel < 1e-4,
                "{order:?} entropy={compute_entropy}: total_z rel={z_rel}"
            );

            let kl_rel = max_rel_err_vec(
                &out32.kl_repulsion_x,
                &out32.kl_repulsion_y,
                &out64.kl_repulsion_x,
                &out64.kl_repulsion_y,
            );
            assert!(
                kl_rel < 1e-4,
                "{order:?} entropy={compute_entropy}: kl_rel={kl_rel}"
            );

            if compute_entropy {
                let ent_rel = max_rel_err_vec(
                    &out32.entropy_repulsion_x,
                    &out32.entropy_repulsion_y,
                    &out64.entropy_repulsion_x,
                    &out64.entropy_repulsion_y,
                );
                assert!(
                    ent_rel < 1e-4,
                    "{order:?} entropy={compute_entropy}: ent_rel={ent_rel}"
                );
            } else {
                assert!(out32.entropy_repulsion_x.is_empty());
                assert!(out32.entropy_repulsion_y.is_empty());
            }
        }
    }
}

#[test]
fn test_fit_field_f32_matches_f64_across_repulsion_kernels() {
    let layout32 = Layout2d::<f32>::init(96, 17, 6.0).unwrap();
    let xs64: Vec<f64> = layout32.x().iter().map(|&v| v as f64).collect();
    let ys64: Vec<f64> = layout32.y().iter().map(|&v| v as f64).collect();
    let layout64 = Layout2d::from_xy(xs64, ys64).unwrap();

    let kernels = [
        FieldRepulsionKernel::Cauchy,
        FieldRepulsionKernel::GeneralizedCauchy { gamma: 1.5 },
        FieldRepulsionKernel::GeneralizedCauchy { gamma: 2.0 },
        FieldRepulsionKernel::ScreenedCauchy {
            screen_frac: 0.35,
            min_screen: 1.0,
        },
    ];

    for order in [InterpolationOrder::Bilinear, InterpolationOrder::Cubic] {
        let mut field32 = FitField2d::<f32>::new(
            FitFieldConfig::default()
                .with_order(order)
                .with_compute_entropy(true),
        )
        .unwrap();
        let mut field64 = FitField2d::<f64>::new(
            FitFieldConfig::default()
                .with_order(order)
                .with_compute_entropy(true),
        )
        .unwrap();
        let mut out32 = FitFieldOutput::<f32>::new();
        let mut out64 = FitFieldOutput::<f64>::new();

        for kernel in kernels {
            field32.set_repulsion_kernel(kernel).unwrap();
            field64.set_repulsion_kernel(kernel).unwrap();
            field32.evaluate(&layout32, &mut out32).unwrap();
            field64.evaluate(&layout64, &mut out64).unwrap();

            assert_eq!(out32.stats.total_fft_2d_calls, 8);
            assert_eq!(out32.stats, out64.stats);

            let z_rel = ((out32.total_z as f64) - out64.total_z).abs() / out64.total_z;
            let kl_rel = max_rel_err_vec(
                &out32.kl_repulsion_x,
                &out32.kl_repulsion_y,
                &out64.kl_repulsion_x,
                &out64.kl_repulsion_y,
            );
            let ent_rel = max_rel_err_vec(
                &out32.entropy_repulsion_x,
                &out32.entropy_repulsion_y,
                &out64.entropy_repulsion_x,
                &out64.entropy_repulsion_y,
            );
            assert!(
                z_rel < 1e-4 && kl_rel < 1e-4 && ent_rel < 1e-4,
                "{order:?} {kernel:?}: z_rel={z_rel}, kl_rel={kl_rel}, ent_rel={ent_rel}"
            );
        }
    }
}

#[test]
fn test_fit_field_f32_degenerate_collinear_small_and_euclidean() {
    let mut field = FitField2d::<f32>::default();
    let mut out = FitFieldOutput::<f32>::new();

    // n = 0
    let empty = Layout2d::<f32>::from_xy(vec![], vec![]).unwrap();
    field.evaluate(&empty, &mut out).unwrap();
    assert_eq!(field.fft_2d_call_count(), 0);
    assert_eq!(out.stats.total_fft_2d_calls, 0);
    assert!(out.kl_repulsion_x.is_empty());

    // n = 1
    let single = Layout2d::<f32>::from_xy(vec![1.5_f32], vec![-2.0_f32]).unwrap();
    field.evaluate(&single, &mut out).unwrap();
    assert_eq!(field.fft_2d_call_count(), 0);
    assert_eq!(out.kl_repulsion_x, vec![0.0_f32]);
    assert_eq!(out.kl_repulsion_y, vec![0.0_f32]);
    assert_eq!(out.entropy_repulsion_x, vec![0.0_f32]);
    assert_eq!(out.entropy_repulsion_y, vec![0.0_f32]);

    // n = 2
    let pair = Layout2d::<f32>::from_xy(vec![-1.0_f32, 1.0], vec![0.0_f32, 0.0]).unwrap();
    field.evaluate(&pair, &mut out).unwrap();
    assert_eq!(out.stats.total_fft_2d_calls, 8);
    assert!(out.total_z.is_finite() && out.total_z > 0.0);
    assert!(out.kl_repulsion_x.iter().all(|v| v.is_finite()));
    assert!(out.kl_repulsion_y.iter().all(|v| v.is_finite()));

    // All coincident points
    let coincident = Layout2d::<f32>::from_xy(vec![2.5_f32; 8], vec![-1.25_f32; 8]).unwrap();
    field.evaluate(&coincident, &mut out).unwrap();
    assert_eq!(out.stats.total_fft_2d_calls, 8);
    assert!(out.total_z.is_finite() && out.total_z > 0.0);
    assert!(out.kl_repulsion_x.iter().all(|v| v.is_finite()));
    assert!(out.kl_repulsion_y.iter().all(|v| v.is_finite()));
    assert!(out.entropy_repulsion_x.iter().all(|v| v.is_finite()));
    assert!(out.entropy_repulsion_y.iter().all(|v| v.is_finite()));

    // Collinear horizontal points + Cubic order
    let mut cubic_field =
        FitField2d::<f32>::new(FitFieldConfig::default().with_order(InterpolationOrder::Cubic))
            .unwrap();
    let collinear = Layout2d::<f32>::from_xy(
        (0..12).map(|i| i as f32 * 0.4 - 2.0).collect(),
        vec![0.75_f32; 12],
    )
    .unwrap();
    cubic_field.evaluate(&collinear, &mut out).unwrap();
    assert_eq!(out.stats.total_fft_2d_calls, 8);
    assert!(out.total_z.is_finite() && out.total_z > 0.0);
    assert!(out.kl_repulsion_x.iter().all(|v| v.is_finite()));
    assert!(out.kl_repulsion_y.iter().all(|v| v.is_finite()));
    assert!(out.entropy_repulsion_x.iter().all(|v| v.is_finite()));
    assert!(out.entropy_repulsion_y.iter().all(|v| v.is_finite()));

    // evaluate_euclidean parity on LayoutNd(dims=2)
    let mut flat = Vec::with_capacity(collinear.len() * 2);
    for (&x, &y) in collinear.x().iter().zip(collinear.y().iter()) {
        flat.push(x);
        flat.push(y);
    }
    let lnd = LayoutNd::from_flat(collinear.len(), 2, &flat).unwrap();
    let mut out_nd = FitFieldOutput::<f32>::new();
    cubic_field.evaluate_euclidean(&lnd, &mut out_nd).unwrap();
    assert_eq!(out.kl_repulsion_x, out_nd.kl_repulsion_x);
    assert_eq!(out.kl_repulsion_y, out_nd.kl_repulsion_y);
    assert_eq!(out.total_z, out_nd.total_z);

    // Non-finite inputs fail fast without poisoning stats.
    let bad = Layout2d::<f32>::from_xy(vec![0.0_f32, f32::NAN], vec![0.0, 1.0]).unwrap();
    assert!(matches!(
        cubic_field.evaluate(&bad, &mut out),
        Err(CoreError::NonFiniteValue { .. })
    ));
}

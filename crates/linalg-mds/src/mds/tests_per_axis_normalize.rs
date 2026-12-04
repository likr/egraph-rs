use egraph_core::{CoreError, DeterministicRng, Layout2d, Layout3d, LayoutNd};

use super::{per_axis_robust_normalize_euclidean_layout, per_axis_robust_normalize_layout_2d};

fn axis_mean_std(vals: &[f64]) -> (f64, f64) {
    let n = vals.len() as f64;
    let mean = vals.iter().sum::<f64>() / n;
    let var = vals.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / n;
    (mean, var.sqrt())
}

#[test]
fn test_per_axis_robust_normalize_anisotropic_and_outliers() {
    let n = 400usize;
    let mut rng = DeterministicRng::from_seed_u64(1234);
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    for i in 0..n {
        // Box-Muller normal samples with extreme 10000:1 aspect ratio: x ~ N(50, 100), y ~ N(-3, 0.01).
        let u1 = rng.next_f64().max(f64::MIN_POSITIVE);
        let u2 = rng.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let (s, c) = (std::f64::consts::TAU * u2).sin_cos();
        let mut x = 50.0 + 100.0 * (r * c);
        let mut y = -3.0 + 0.01 * (r * s);
        if i < 8 {
            // 2% extreme outliers on both axes.
            x += 1e6 * if i % 2 == 0 { 1.0 } else { -1.0 };
            y += 1e3 * if i % 2 == 0 { -1.0 } else { 1.0 };
        }
        xs.push(x);
        ys.push(y);
    }

    let mut layout = Layout2d::from_xy(xs, ys).unwrap();
    per_axis_robust_normalize_layout_2d(&mut layout, 1.5, 0.90, 42).unwrap();

    let (mx, sx) = axis_mean_std(&layout.x()[8..]);
    let (my, sy) = axis_mean_std(&layout.y()[8..]);
    assert!(mx.abs() < 0.2, "inlier x mean={mx}");
    assert!(my.abs() < 0.2, "inlier y mean={my}");
    assert!((sx - 1.5).abs() < 0.2, "inlier x std={sx}");
    assert!((sy - 1.5).abs() < 0.2, "inlier y std={sy}");
}

#[test]
fn test_per_axis_robust_normalize_edge_cases_f32_and_nd() {
    // N = 0
    let mut empty = Layout2d::<f64>::zeros(0);
    per_axis_robust_normalize_layout_2d(&mut empty, 1.0, 0.95, 7).unwrap();
    assert_eq!(empty.len(), 0);

    // N = 1 (including non-finite)
    let mut single = Layout2d::from_xy(vec![f64::NAN], vec![f64::INFINITY]).unwrap();
    per_axis_robust_normalize_layout_2d(&mut single, 1.0, 0.95, 7).unwrap();
    assert_eq!(single.x(), &[0.0]);
    assert_eq!(single.y(), &[0.0]);

    // Non-finite cleanup is deterministic across identical seeds.
    let mut a = Layout2d::from_xy(
        vec![f32::NAN, 1.0, 2.0, f32::NEG_INFINITY, 4.0],
        vec![10.0, f32::INFINITY, 20.0, 30.0, 40.0],
    )
    .unwrap();
    let mut b = a.clone();
    per_axis_robust_normalize_layout_2d(&mut a, 2.0, 0.95, 99).unwrap();
    per_axis_robust_normalize_layout_2d(&mut b, 2.0, 0.95, 99).unwrap();
    assert_eq!(a.x(), b.x());
    assert_eq!(a.y(), b.y());
    assert!(a.x().iter().all(|v| v.is_finite()));
    assert!(a.y().iter().all(|v| v.is_finite()));

    // Single collapsed axis gets deterministic Gaussian spread while varied axis is preserved.
    let mut collapsed_y =
        Layout2d::from_xy(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], vec![7.0; 6]).unwrap();
    per_axis_robust_normalize_layout_2d(&mut collapsed_y, 1.0, 0.95, 11).unwrap();
    let (_, std_y) = axis_mean_std(collapsed_y.y());
    assert!((std_y - 1.0).abs() < 1e-10, "collapsed axis std={std_y}");
    assert!(collapsed_y.x()[0] < collapsed_y.x()[5]);

    // 3D and ND layouts via per_axis_robust_normalize_euclidean_layout.
    let mut l3 = Layout3d::from_xyz(
        vec![0.0_f64, 100.0, 200.0, 300.0, 400.0],
        vec![0.0_f64, 0.01, 0.02, 0.03, 0.04],
        vec![-10.0_f64, -5.0, 0.0, 5.0, 10.0],
    )
    .unwrap();
    per_axis_robust_normalize_euclidean_layout(&mut l3, 1.0, 0.9, 5).unwrap();
    assert!(l3.x().iter().all(|v| v.is_finite()));
    assert!(l3.y().iter().all(|v| v.is_finite()));
    assert!(l3.z().iter().all(|v| v.is_finite()));
    // Anisotropic axes must now have comparable spans.
    let span_x = l3.x()[4] - l3.x()[0];
    let span_y = l3.y()[4] - l3.y()[0];
    assert!((span_x - span_y).abs() < 1e-10);

    let mut lnd = LayoutNd::from_flat(
        4,
        3,
        &[
            0.0_f64, 10.0, 0.0, 1.0, 20.0, 0.1, 2.0, 30.0, 0.2, 3.0, 40.0, 0.3,
        ],
    )
    .unwrap();
    per_axis_robust_normalize_euclidean_layout(&mut lnd, 1.0, 0.9, 5).unwrap();
    assert!(lnd.coords().iter().all(|v| v.is_finite()));
}

#[test]
fn test_per_axis_robust_normalize_validation_errors() {
    let mut l2 = Layout2d::from_xy(vec![0.0, 1.0], vec![0.0, 1.0]).unwrap();
    assert!(matches!(
        per_axis_robust_normalize_layout_2d(&mut l2, 0.0, 0.95, 42),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        per_axis_robust_normalize_layout_2d(&mut l2, -1.0, 0.95, 42),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        per_axis_robust_normalize_layout_2d(&mut l2, f64::NAN, 0.95, 42),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert!(matches!(
        per_axis_robust_normalize_layout_2d(&mut l2, 1.0, 0.0, 42),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        per_axis_robust_normalize_layout_2d(&mut l2, 1.0, 1.0, 42),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        per_axis_robust_normalize_layout_2d(&mut l2, 1.0, f64::INFINITY, 42),
        Err(CoreError::NonFiniteValue { .. })
    ));

    let mut l2_f32 = Layout2d::from_xy(vec![0.0_f32, 1.0], vec![0.0_f32, 1.0]).unwrap();
    assert!(matches!(
        per_axis_robust_normalize_layout_2d(&mut l2_f32, 1e40, 0.95, 42),
        Err(CoreError::NonFiniteValue { .. })
    ));
}

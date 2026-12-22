use super::*;
use crate::Layout2d;
use crate::error::CoreError;

#[test]
fn test_manifold_metric_defaults_validation_and_rollback() {
    let def = ManifoldMetric::default();
    assert_eq!(def.scale().to_bits(), 1.0_f64.to_bits());
    assert_eq!(def.aspect().to_bits(), 1.0_f64.to_bits());
    assert_eq!(def.poincare_eps_f64().to_bits(), 1e-5_f64.to_bits());
    assert_eq!(def.poincare_eps_f32().to_bits(), 1e-4_f32.to_bits());
    def.validate().unwrap();
    assert_eq!(ManifoldMetric::new(), def);

    let mut m = ManifoldMetric::default()
        .with_scale(2.5)
        .with_aspect(1.5)
        .with_poincare_eps_f64(1e-4)
        .with_poincare_eps_f32(1e-3);
    m.validate().unwrap();
    assert_eq!(m.scale(), 2.5);
    assert_eq!(m.aspect(), 1.5);
    assert_eq!(m.poincare_eps_f64(), 1e-4);
    assert_eq!(m.poincare_eps_f32(), 1e-3);

    // Invalid set_* rejects fail-fast and leaves prior state untouched.
    assert!(matches!(m.set_scale(0.0), Err(CoreError::InvalidInput(_))));
    assert_eq!(m.scale(), 2.5);
    assert!(matches!(
        m.set_aspect(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(m.aspect(), 1.5);
    assert!(matches!(
        m.set_poincare_eps_f64(0.5),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        m.set_poincare_eps_f64(0.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(m.poincare_eps_f64(), 1e-4);
    assert!(matches!(
        m.set_poincare_eps_f32(0.5_f32),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        m.set_poincare_eps_f32(f32::INFINITY),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(m.poincare_eps_f32(), 1e-3);

    m.set_poincare_eps_f64(0.01).unwrap();
    assert_eq!(m.poincare_eps_f64(), 0.01);
}

#[test]
fn test_manifold_layout_poincare_eps_and_clamping() {
    let mut layout64 =
        ManifoldLayout2d::<f64>::from_xy(ManifoldKind::HyperbolicPoincare, vec![0.0], vec![0.0])
            .unwrap();
    assert_eq!(layout64.poincare_eps().to_bits(), 1e-5_f64.to_bits());

    // Invalid eps rejected without mutating stored poincare_eps.
    assert!(matches!(
        layout64.set_poincare_eps(0.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        layout64.set_poincare_eps(0.5),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        layout64.set_poincare_eps(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(layout64.poincare_eps().to_bits(), 1e-5_f64.to_bits());

    // Custom eps clamps subsequent point projections strictly to 1 - eps.
    layout64.set_poincare_eps(0.1).unwrap();
    assert_eq!(layout64.poincare_eps(), 0.1);
    layout64.set_point(0, 0.99, 0.0).unwrap();
    assert!((layout64.x()[0] - 0.9).abs() < 1e-12);

    // f32 layout rejects values that underflow to 0.0 or round up to 0.5 in f32.
    let mut layout32 =
        ManifoldLayout2d::<f32>::from_xy(ManifoldKind::HyperbolicPoincare, vec![0.0], vec![0.0])
            .unwrap();
    assert_eq!(layout32.poincare_eps(), f64::from(1e-4_f32));
    assert!(matches!(
        layout32.set_poincare_eps(1e-50),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        layout32.set_poincare_eps(0.499_999_999),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(layout32.poincare_eps(), f64::from(1e-4_f32));

    layout32.set_poincare_eps(0.05).unwrap();
    assert!((layout32.poincare_eps() - f64::from(0.05_f32)).abs() < 1e-9);
    layout32.set_point(0, 0.99_f32, 0.0_f32).unwrap();
    assert!((layout32.x()[0] - 0.95_f32).abs() < 1e-6);
}

#[test]
fn test_from_layout_with_metric_preserves_custom_poincare_eps_and_validates() {
    let r = 1.0_f64 - 1e-12;
    let raw = Layout2d::from_xy(vec![r, 0.0], vec![0.0, r]).unwrap();

    // Default from_layout clamps to 1 - 1e-5.
    let clamped_default =
        ManifoldLayout2d::from_layout(ManifoldKind::HyperbolicPoincare, raw.clone()).unwrap();
    assert!((clamped_default.x()[0] - (1.0 - 1e-5)).abs() < 1e-15);

    // from_layout_with_metric applies the provided metric's poincare_eps during initial projection.
    let metric = ManifoldMetric::default().with_poincare_eps_f64(1e-12);
    let preserved = ManifoldLayout2d::from_layout_with_metric(
        ManifoldKind::HyperbolicPoincare,
        raw.clone(),
        metric,
    )
    .unwrap();
    assert_eq!(preserved.poincare_eps().to_bits(), 1e-12_f64.to_bits());
    assert_eq!(preserved.x()[0].to_bits(), r.to_bits());
    assert_eq!(preserved.y()[1].to_bits(), r.to_bits());

    // Invalid ManifoldMetric values are rejected fail-fast.
    for bad_metric in [
        ManifoldMetric::default().with_scale(0.0),
        ManifoldMetric::default().with_aspect(-1.0),
        ManifoldMetric::default().with_poincare_eps_f64(0.0),
        ManifoldMetric::default().with_poincare_eps_f64(0.5),
        ManifoldMetric::default().with_poincare_eps_f64(f64::NAN),
        ManifoldMetric::default().with_poincare_eps_f32(0.0_f32),
    ] {
        assert!(
            ManifoldLayout2d::from_layout_with_metric(
                ManifoldKind::HyperbolicPoincare,
                raw.clone(),
                bad_metric,
            )
            .is_err()
        );
    }
}

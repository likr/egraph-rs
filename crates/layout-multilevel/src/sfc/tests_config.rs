use super::*;

#[test]
fn test_sfc_config_r1_defaults_accessors_rollback_and_solver_config() {
    let def = SfcConfig::default();
    assert_eq!(def.curve(), SfcCurveKind::Hilbert);
    assert_eq!(def.scale().to_bits(), 100.0_f64.to_bits());
    assert_eq!(def.resolution_order(), None);
    assert_eq!(def.max_order(), 15);
    assert_eq!(def.seed(), 42);

    let mut cfg = SfcConfig::new()
        .with_curve(SfcCurveKind::Morton)
        .with_scale(40.0)
        .with_resolution_order(Some(4))
        .with_max_order(10)
        .with_seed(99);
    cfg.validate().unwrap();
    assert_eq!(cfg.curve(), SfcCurveKind::Morton);
    assert_eq!(cfg.scale(), 40.0);
    assert_eq!(cfg.resolution_order(), Some(4));
    assert_eq!(cfg.max_order(), 10);
    assert_eq!(cfg.seed(), 99);

    cfg.set_curve(SfcCurveKind::Hilbert)
        .unwrap()
        .set_scale(80.0)
        .unwrap()
        .set_resolution_order(Some(6))
        .unwrap()
        .set_max_order(8)
        .unwrap()
        .set_seed(7)
        .unwrap();
    assert_eq!(cfg.curve(), SfcCurveKind::Hilbert);
    assert_eq!(cfg.scale(), 80.0);
    assert_eq!(cfg.resolution_order(), Some(6));
    assert_eq!(cfg.max_order(), 8);
    assert_eq!(cfg.seed(), 7);

    let snapshot = cfg.clone();
    assert!(matches!(
        cfg.set_scale(0.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_scale(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_max_order(0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_max_order(16),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_max_order(5),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_resolution_order(Some(0)),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_resolution_order(Some(9)),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);

    let g = Graph::<()>::from_unweighted_edges(5, &[(0, 1), (1, 2), (2, 3)], false, false).unwrap();
    let solver = SfcLayout::<f64, ()>::from_config(&g, cfg.clone());
    assert_eq!(solver.config(), &cfg);

    let mut too_small_max_order = SfcLayout::<f64, ()>::new(&g).with_max_order(1);
    assert_eq!(too_small_max_order.config().max_order(), 1);
    assert!(matches!(
        too_small_max_order.generate(),
        Err(CoreError::InvalidInput(_))
    ));
}

use super::*;

#[test]
fn test_backbone_config_r1_defaults_accessors_rollback_and_solver_config() {
    let def = BackboneConfig::default();
    assert_eq!(def.retain_ratio().to_bits(), 0.2_f64.to_bits());
    assert_eq!(def.umst_weight_scale().to_bits(), 1.0_f64.to_bits());
    assert_eq!(def.non_backbone_weight_scale().to_bits(), 0.0_f64.to_bits());
    assert!(def.use_weights());
    assert_eq!(def.layout_mode(), BackboneLayoutMode::StressMajorization);
    assert_eq!(def.iterations(), 100);
    assert_eq!(def.seed(), 42);
    assert_eq!(def.weight_tie_eps().to_bits(), 1e-12_f64.to_bits());

    let mut cfg = BackboneConfig::new()
        .with_retain_ratio(0.3)
        .with_umst_weight_scale(2.0)
        .with_non_backbone_weight_scale(0.1)
        .with_use_weights(false)
        .with_layout_mode(BackboneLayoutMode::Sgd)
        .with_iterations(50)
        .with_seed(99)
        .with_weight_tie_eps(1e-9);
    cfg.validate().unwrap();
    assert_eq!(cfg.retain_ratio(), 0.3);
    assert_eq!(cfg.umst_weight_scale(), 2.0);
    assert_eq!(cfg.non_backbone_weight_scale(), 0.1);
    assert!(!cfg.use_weights());
    assert_eq!(cfg.layout_mode(), BackboneLayoutMode::Sgd);
    assert_eq!(cfg.iterations(), 50);
    assert_eq!(cfg.seed(), 99);
    assert_eq!(cfg.weight_tie_eps(), 1e-9);

    cfg.set_retain_ratio(0.4)
        .unwrap()
        .set_umst_weight_scale(1.5)
        .unwrap()
        .set_non_backbone_weight_scale(0.0)
        .unwrap()
        .set_use_weights(true)
        .unwrap()
        .set_layout_mode(BackboneLayoutMode::StressMajorization)
        .unwrap()
        .set_iterations(25)
        .unwrap()
        .set_seed(7)
        .unwrap()
        .set_weight_tie_eps(0.0)
        .unwrap();

    let snapshot = cfg.clone();
    assert!(matches!(
        cfg.set_retain_ratio(-0.01),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_retain_ratio(1.01),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_retain_ratio(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_umst_weight_scale(-1.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_non_backbone_weight_scale(f64::INFINITY),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_weight_tie_eps(-1e-12),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_weight_tie_eps(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg, snapshot);

    let g = Graph::<()>::from_unweighted_edges(4, &[(0, 1), (1, 2), (2, 3)], false, false).unwrap();
    let solver = BackboneSolver::<f64>::new_unweighted(&g, cfg.clone()).unwrap();
    assert_eq!(solver.config(), &cfg);
}

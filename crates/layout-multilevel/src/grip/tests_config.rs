use super::*;

#[test]
fn test_grip_config_r1_defaults_accessors_rollback_and_solver_config() {
    let def = GripConfig::default();
    assert_eq!(def.rounds_min(), 5);
    assert_eq!(def.rounds_max(), 30);
    assert_eq!(def.local_neighborhood_size(), 20);
    assert_eq!(def.repulsion_scale().to_bits(), 0.05_f64.to_bits());
    assert_eq!(def.edge_length().to_bits(), 1.0_f64.to_bits());
    assert_eq!(def.temp_r().to_bits(), 0.15_f64.to_bits());
    assert_eq!(def.temp_s().to_bits(), 3.0_f64.to_bits());
    assert_eq!(def.seed(), 42);
    assert_eq!(
        def.min_separation_sq_factor().to_bits(),
        1e-12_f64.to_bits()
    );
    assert_eq!(def.coincident_sq_factor().to_bits(), 1e-18_f64.to_bits());
    assert_eq!(def.treemap_padding().to_bits(), 0.08_f64.to_bits());

    let mut cfg = GripConfig::new()
        .with_rounds_min(3)
        .with_rounds_max(15)
        .with_local_neighborhood_size(10)
        .with_repulsion_scale(0.1)
        .with_edge_length(2.0)
        .with_temp_r(0.2)
        .with_temp_s(2.5)
        .with_seed(99)
        .with_min_separation_sq_factor(1e-10)
        .with_coincident_sq_factor(1e-16)
        .with_treemap_padding(0.12);
    cfg.validate().unwrap();
    assert_eq!(cfg.rounds_min(), 3);
    assert_eq!(cfg.rounds_max(), 15);
    assert_eq!(cfg.local_neighborhood_size(), 10);
    assert_eq!(cfg.repulsion_scale(), 0.1);
    assert_eq!(cfg.edge_length(), 2.0);
    assert_eq!(cfg.temp_r(), 0.2);
    assert_eq!(cfg.temp_s(), 2.5);
    assert_eq!(cfg.seed(), 99);
    assert_eq!(cfg.min_separation_sq_factor(), 1e-10);
    assert_eq!(cfg.coincident_sq_factor(), 1e-16);
    assert_eq!(cfg.treemap_padding(), 0.12);

    cfg.set_rounds_min(4)
        .unwrap()
        .set_rounds_max(20)
        .unwrap()
        .set_local_neighborhood_size(12)
        .unwrap()
        .set_repulsion_scale(0.0)
        .unwrap()
        .set_edge_length(1.5)
        .unwrap()
        .set_temp_r(0.0)
        .unwrap()
        .set_temp_s(0.0)
        .unwrap()
        .set_seed(7)
        .unwrap()
        .set_min_separation_sq_factor(1e-8)
        .unwrap()
        .set_coincident_sq_factor(0.0)
        .unwrap()
        .set_treemap_padding(0.0)
        .unwrap();

    let snapshot = cfg.clone();
    assert!(matches!(
        cfg.set_rounds_min(25),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_rounds_max(2),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_local_neighborhood_size(0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_repulsion_scale(-0.01),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_edge_length(0.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_temp_r(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_temp_s(-1.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_min_separation_sq_factor(0.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_min_separation_sq_factor(f64::INFINITY),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_coincident_sq_factor(-1e-18),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_coincident_sq_factor(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_treemap_padding(-0.01),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_treemap_padding(0.5),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_treemap_padding(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg, snapshot);

    let g = Graph::<()>::from_unweighted_edges(4, &[(0, 1), (2, 3)], false, false).unwrap();
    let mut solver = GripSolver::<f64>::new(&g, cfg.clone()).unwrap();
    assert_eq!(solver.config(), &cfg);
    let mut layout = Layout2d::<f64>::zeros(4);
    assert_eq!(solver.run(&mut layout).unwrap(), SolverStatus::Completed);
    assert!(layout.is_all_finite());
}

use super::*;

#[test]
fn test_cluster_refine_config_r1_defaults_accessors_rollback_and_solver_config() {
    let def = ClusterRefineConfig::default();
    assert_eq!(def.method(), ClusterRefineMethod::Kmeans);
    assert_eq!(def.max_iterations(), 10);
    assert_eq!(def.kmeans_n_init(), 5);
    assert_eq!(def.kmeans_max_iters(), 100);
    assert_eq!(def.shift_step().to_bits(), 1.0_f64.to_bits());
    assert_eq!(def.margin().to_bits(), 0.1_f64.to_bits());
    assert_eq!(def.seed(), 42);
    assert_eq!(def.geom_eps().to_bits(), 1e-12_f64.to_bits());

    let mut cfg = ClusterRefineConfig::new()
        .with_method(ClusterRefineMethod::Hac)
        .with_max_iterations(5)
        .with_kmeans_n_init(3)
        .with_kmeans_max_iters(50)
        .with_shift_step(0.5)
        .with_margin(0.2)
        .with_seed(99)
        .with_geom_eps(1e-9);
    cfg.validate().unwrap();
    assert_eq!(cfg.method(), ClusterRefineMethod::Hac);
    assert_eq!(cfg.max_iterations(), 5);
    assert_eq!(cfg.kmeans_n_init(), 3);
    assert_eq!(cfg.kmeans_max_iters(), 50);
    assert_eq!(cfg.shift_step(), 0.5);
    assert_eq!(cfg.margin(), 0.2);
    assert_eq!(cfg.seed(), 99);
    assert_eq!(cfg.geom_eps(), 1e-9);

    cfg.set_method(ClusterRefineMethod::Kmeans)
        .unwrap()
        .set_max_iterations(8)
        .unwrap()
        .set_kmeans_n_init(4)
        .unwrap()
        .set_kmeans_max_iters(80)
        .unwrap()
        .set_shift_step(0.0)
        .unwrap()
        .set_margin(0.0)
        .unwrap()
        .set_seed(7)
        .unwrap()
        .set_geom_eps(0.0)
        .unwrap();

    let snapshot = cfg.clone();
    assert!(matches!(
        cfg.set_kmeans_n_init(0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_kmeans_max_iters(0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_shift_step(-0.1),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_shift_step(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_margin(-0.1),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_margin(f64::INFINITY),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_geom_eps(-1e-12),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_geom_eps(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg, snapshot);

    let solver = ClusterRefineSolver::<f64>::new(&[0, 1, 0, 1], cfg.clone()).unwrap();
    assert_eq!(solver.config(), &cfg);
}

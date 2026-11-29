use egraph_core::{CoreError, Graph, IterativeSolver, Layout2d};

use super::{KamadaKawaiConfig, KamadaKawaiSolver};

#[test]
fn test_kamada_kawai_config_r1_defaults_accessors_rollback_and_solver_config() {
    let def = KamadaKawaiConfig::default();
    assert_eq!(def.eps().to_bits(), 1e-2_f64.to_bits());
    assert_eq!(def.max_inner_iters(), 50);
    assert_eq!(def.max_iterations(), None);
    assert_eq!(def.hessian_det_tol().to_bits(), 1e-12_f64.to_bits());
    assert_eq!(def.min_separation().to_bits(), 1e-12_f64.to_bits());
    assert_eq!(def.max_newton_step().to_bits(), 1e6_f64.to_bits());

    let mut cfg = KamadaKawaiConfig::new()
        .with_eps(1e-3)
        .with_max_inner_iters(25)
        .with_max_iterations(Some(30))
        .with_hessian_det_tol(1e-10)
        .with_min_separation(1e-10)
        .with_max_newton_step(500.0);
    cfg.validate().unwrap();

    cfg.set_eps(5e-3)
        .unwrap()
        .set_max_inner_iters(20)
        .unwrap()
        .set_max_iterations(Some(40))
        .unwrap()
        .set_hessian_det_tol(0.0)
        .unwrap()
        .set_min_separation(0.0)
        .unwrap()
        .set_max_newton_step(100.0)
        .unwrap();

    let snapshot = cfg.clone();
    assert!(matches!(cfg.set_eps(0.0), Err(CoreError::InvalidInput(_))));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_eps(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_max_inner_iters(0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_hessian_det_tol(-1e-12),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_hessian_det_tol(f64::INFINITY),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_min_separation(-1e-12),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_min_separation(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_max_newton_step(0.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_max_newton_step(f64::INFINITY),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg, snapshot);

    let g = Graph::<()>::from_unweighted_edges(3, &[(0, 1), (1, 2)], false, false).unwrap();
    let mut solver =
        KamadaKawaiSolver::<Layout2d<f64>>::from_unweighted_graph(&g, cfg.clone()).unwrap();
    assert_eq!(solver.config(), &cfg);
    let mut layout = Layout2d::from_xy(vec![0.0, 0.4, 1.2], vec![0.0, 0.3, 0.1]).unwrap();
    assert!(solver.run(&mut layout).unwrap().is_finished());
    assert!(layout.is_all_finite());
}

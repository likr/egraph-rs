use egraph_core::{CoreError, Graph, IterativeSolver, Layout2d, SolverStatus};

use super::{MaxentStressConfig, MaxentStressSolver};

#[test]
fn test_maxent_config_r1_defaults_accessors_rollback_and_solver_config() {
    let def = MaxentStressConfig::default();
    assert_eq!(def.q(), None);
    assert_eq!(def.alpha_init().to_bits(), 1.0_f64.to_bits());
    assert_eq!(def.alpha_decay().to_bits(), 0.3_f64.to_bits());
    assert_eq!(def.alpha_min().to_bits(), 0.008_f64.to_bits());
    assert_eq!(def.stages(), 5);
    assert_eq!(def.steps_per_stage(), 50);
    assert_eq!(def.tol().to_bits(), 1e-3_f64.to_bits());
    assert_eq!(def.cg_tol().to_bits(), 0.1_f64.to_bits());
    assert_eq!(def.cg_max_iters(), 10);
    assert_eq!(def.eps_sq().to_bits(), 1e-6_f64.to_bits());
    assert_eq!(def.collapsed_span_eps().to_bits(), 1e-12_f64.to_bits());
    assert_eq!(def.min_norm_sq_sum().to_bits(), 1e-12_f64.to_bits());
    assert_eq!(def.seed(), 42);

    let mut cfg = MaxentStressConfig::new()
        .with_q(Some(0.4))
        .with_alpha_init(0.8)
        .with_alpha_decay(0.5)
        .with_alpha_min(0.01)
        .with_stages(2)
        .with_steps_per_stage(4)
        .with_tol(1e-4)
        .with_cg_tol(0.05)
        .with_cg_max_iters(8)
        .with_eps_sq(1e-5)
        .with_collapsed_span_eps(1e-8)
        .with_min_norm_sq_sum(1e-9)
        .with_seed(99);
    cfg.validate().unwrap();

    cfg.set_q(None)
        .unwrap()
        .set_alpha_init(0.6)
        .unwrap()
        .set_alpha_decay(0.4)
        .unwrap()
        .set_alpha_min(0.005)
        .unwrap()
        .set_stages(1)
        .unwrap()
        .set_steps_per_stage(3)
        .unwrap()
        .set_tol(1e-5)
        .unwrap()
        .set_cg_tol(0.02)
        .unwrap()
        .set_cg_max_iters(12)
        .unwrap()
        .set_eps_sq(1e-4)
        .unwrap()
        .set_collapsed_span_eps(0.0)
        .unwrap()
        .set_min_norm_sq_sum(1e-10)
        .unwrap()
        .set_seed(77)
        .unwrap();

    let snapshot = cfg.clone();
    assert!(matches!(
        cfg.set_q(Some(-2.0)),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_q(Some(f64::NAN)),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_alpha_init(-0.1),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_alpha_decay(0.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_alpha_decay(1.1),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_alpha_min(-1.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_tol(-1e-6),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_cg_tol(-1e-6),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_cg_max_iters(0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_eps_sq(0.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_collapsed_span_eps(-1e-12),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_collapsed_span_eps(f64::INFINITY),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_min_norm_sq_sum(0.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_min_norm_sq_sum(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg, snapshot);

    let g = Graph::<()>::from_unweighted_edges(4, &[(0, 1), (1, 2), (2, 3)], false, false).unwrap();
    let mut solver =
        MaxentStressSolver::<Layout2d<f64>>::from_unweighted_graph(&g, cfg.clone()).unwrap();
    assert_eq!(solver.config(), &cfg);
    let mut layout = Layout2d::zeros(4);
    assert!(solver.run(&mut layout).unwrap().is_finished());
    assert!(layout.is_all_finite());

    // Setting collapsed_span_eps = 0.0 treats zeros as non-collapsed only if span >= 0.0 (no re-init).
    let mut solver_no_reinit = MaxentStressSolver::<Layout2d<f64>>::from_unweighted_graph(
        &g,
        MaxentStressConfig::new()
            .with_stages(1)
            .with_steps_per_stage(1)
            .with_collapsed_span_eps(0.0),
    )
    .unwrap();
    let mut zero_layout = Layout2d::zeros(4);
    assert_eq!(
        solver_no_reinit.run(&mut zero_layout).unwrap(),
        SolverStatus::Converged
    );
}

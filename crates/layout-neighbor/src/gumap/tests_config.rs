use egraph_core::{CoreError, Graph, IterativeSolver, Layout2d, SolverStatus};

use super::{GuMapConfig, GuMapSolver};

#[test]
fn test_gumap_config_bit_exact_defaults_and_r1_rollback() {
    let def = GuMapConfig::default();
    assert_eq!(def.iterations(), 200);
    assert_eq!(def.negative_sample_rate(), 5);
    assert_eq!(def.learning_rate().to_bits(), 1.0_f64.to_bits());
    assert_eq!(def.min_dist().to_bits(), 0.1_f64.to_bits());
    assert_eq!(def.spread().to_bits(), 1.0_f64.to_bits());
    assert_eq!(def.a(), None);
    assert_eq!(def.b(), None);
    assert_eq!(def.sigma_iters(), 64);
    assert_eq!(def.sigma_tolerance().to_bits(), 1e-5_f64.to_bits());
    assert!(def.symmetric_negative());
    assert_eq!(def.tier2_margin().to_bits(), 1.1_f64.to_bits());
    assert_eq!(def.min_dist_sq_clamp().to_bits(), 1e-8_f64.to_bits());
    assert_eq!(def.repulsive_dist_sq_eps().to_bits(), 1e-4_f64.to_bits());
    assert_eq!(def.grad_clamp().to_bits(), 4.0_f64.to_bits());
    assert_eq!(def.eps_dist().to_bits(), 1e-6_f64.to_bits());
    assert_eq!(def.seed(), 42);

    let mut cfg = def.clone();

    cfg.set_iterations(40).unwrap();
    assert_eq!(cfg.iterations(), 40);
    cfg.set_negative_sample_rate(3).unwrap();
    assert_eq!(cfg.negative_sample_rate(), 3);

    assert!(cfg.set_learning_rate(0.0).is_err());
    assert_eq!(cfg.learning_rate(), 1.0);
    cfg.set_learning_rate(0.5).unwrap();
    assert_eq!(cfg.learning_rate(), 0.5);

    assert!(cfg.set_min_dist(-0.1).is_err());
    assert_eq!(cfg.min_dist(), 0.1);
    assert!(cfg.set_spread(0.0).is_err());
    assert_eq!(cfg.spread(), 1.0);

    assert!(cfg.set_a(Some(0.0)).is_err());
    assert_eq!(cfg.a(), None);
    cfg.set_a(Some(1.8)).unwrap();
    assert_eq!(cfg.a(), Some(1.8));

    assert!(cfg.set_b(Some(-1.0)).is_err());
    assert_eq!(cfg.b(), None);
    cfg.set_b(Some(0.85)).unwrap();
    assert_eq!(cfg.b(), Some(0.85));

    assert!(cfg.set_sigma_iters(0).is_err());
    assert_eq!(cfg.sigma_iters(), 64);
    cfg.set_sigma_iters(32).unwrap();
    assert_eq!(cfg.sigma_iters(), 32);

    assert!(cfg.set_sigma_tolerance(0.0).is_err());
    assert_eq!(cfg.sigma_tolerance(), 1e-5);
    cfg.set_sigma_tolerance(1e-4).unwrap();
    assert_eq!(cfg.sigma_tolerance(), 1e-4);

    cfg.set_symmetric_negative(false).unwrap();
    assert!(!cfg.symmetric_negative());

    assert!(matches!(
        cfg.set_tier2_margin(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg.tier2_margin(), 1.1);
    assert!(cfg.set_tier2_margin(0.0).is_err());
    assert_eq!(cfg.tier2_margin(), 1.1);
    cfg.set_tier2_margin(1.3).unwrap();
    assert_eq!(cfg.tier2_margin(), 1.3);

    assert!(cfg.set_min_dist_sq_clamp(0.0).is_err());
    assert_eq!(cfg.min_dist_sq_clamp(), 1e-8);
    cfg.set_min_dist_sq_clamp(1e-7).unwrap();
    assert_eq!(cfg.min_dist_sq_clamp(), 1e-7);

    assert!(cfg.set_repulsive_dist_sq_eps(0.0).is_err());
    assert_eq!(cfg.repulsive_dist_sq_eps(), 1e-4);
    cfg.set_repulsive_dist_sq_eps(1e-3).unwrap();
    assert_eq!(cfg.repulsive_dist_sq_eps(), 1e-3);

    assert!(matches!(
        cfg.set_grad_clamp(f64::INFINITY),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg.grad_clamp(), 4.0);
    assert!(cfg.set_grad_clamp(0.0).is_err());
    assert_eq!(cfg.grad_clamp(), 4.0);
    cfg.set_grad_clamp(6.0).unwrap();
    assert_eq!(cfg.grad_clamp(), 6.0);

    assert!(cfg.set_eps_dist(0.0).is_err());
    assert_eq!(cfg.eps_dist(), 1e-6);
    cfg.set_eps_dist(1e-5).unwrap();
    assert_eq!(cfg.eps_dist(), 1e-5);

    cfg.set_seed(123).unwrap();
    assert_eq!(cfg.seed(), 123);

    // End-to-end smoke check using custom numerical fields.
    let g =
        Graph::<f64>::from_edges(4, &[(0, 1), (1, 2), (2, 3), (3, 0)], None, false, false).unwrap();
    let mut solver = GuMapSolver::<Layout2d<f64>>::new(&g, cfg).unwrap();
    let mut layout = Layout2d::<f64>::zeros(4);
    assert_eq!(solver.run(&mut layout).unwrap(), SolverStatus::Completed);
    assert!(layout.is_all_finite());
}

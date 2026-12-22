use egraph_core::{CoreError, Graph, IterativeSolver, Layout2d};

use crate::config_pacmap::PacmapGraphConfig;
use crate::config_snap::SnapTFdpConfig;
use crate::pacmap::PacmapGraphSolver;
use crate::snap_t_fdp::SnapTFdpSolver;

#[test]
fn test_pacmap_graph_config_r1_defaults_accessors_rollback_and_solver_config() {
    let def = PacmapGraphConfig::default();
    assert_eq!(def.n_neighbors(), 10);
    assert_eq!(def.mn_ratio().to_bits(), 0.5_f64.to_bits());
    assert_eq!(def.fp_ratio().to_bits(), 2.0_f64.to_bits());
    assert_eq!(def.phase_iterations(), [100, 100, 250]);
    assert_eq!(def.learning_rate().to_bits(), 1.0_f64.to_bits());
    assert_eq!(def.seed(), 42);
    assert!(!def.keep_all_1hop());
    assert_eq!(def.max_1hop_per_node(), None);
    assert_eq!(def.degree_weight_beta().to_bits(), 0.0_f64.to_bits());
    assert_eq!(def.num_landmarks(), 16);
    assert_eq!(def.adam_beta1().to_bits(), 0.9_f64.to_bits());
    assert_eq!(def.adam_beta2().to_bits(), 0.999_f64.to_bits());
    assert_eq!(def.adam_eps().to_bits(), 1e-7_f64.to_bits());

    let mut cfg = PacmapGraphConfig::new()
        .with_n_neighbors(6)
        .with_mn_ratio(0.25)
        .with_fp_ratio(1.5)
        .with_phase_iterations([2, 2, 3])
        .with_learning_rate(0.5)
        .with_seed(11)
        .with_keep_all_1hop(true)
        .with_max_1hop_per_node(Some(4))
        .with_degree_weight_beta(0.5)
        .with_num_landmarks(4)
        .with_adam_beta1(0.8)
        .with_adam_beta2(0.99)
        .with_adam_eps(1e-6);
    cfg.validate().unwrap();

    cfg.set_n_neighbors(4)
        .unwrap()
        .set_mn_ratio(0.5)
        .unwrap()
        .set_fp_ratio(1.0)
        .unwrap()
        .set_phase_iterations([1, 1, 2])
        .unwrap()
        .set_learning_rate(0.8)
        .unwrap()
        .set_seed(77)
        .unwrap()
        .set_keep_all_1hop(false)
        .unwrap()
        .set_max_1hop_per_node(None)
        .unwrap()
        .set_degree_weight_beta(0.0)
        .unwrap()
        .set_num_landmarks(8)
        .unwrap()
        .set_adam_beta1(0.0)
        .unwrap()
        .set_adam_beta2(0.0)
        .unwrap()
        .set_adam_eps(1e-8)
        .unwrap();

    let snapshot = cfg.clone();
    assert!(matches!(
        cfg.set_n_neighbors(0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_mn_ratio(-0.1),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_fp_ratio(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_learning_rate(0.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_max_1hop_per_node(Some(0)),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_degree_weight_beta(-0.1),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_num_landmarks(0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_phase_iterations([usize::MAX, 1, 0]),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_adam_beta1(-0.01),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_adam_beta1(1.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_adam_beta1(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_adam_beta2(1.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_adam_beta2(-0.1),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_adam_eps(0.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_adam_eps(f64::INFINITY),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg, snapshot);

    let g = Graph::<()>::from_unweighted_edges(
        6,
        &[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)],
        false,
        false,
    )
    .unwrap();
    let mut solver = PacmapGraphSolver::<Layout2d<f64>>::new(&g, cfg.clone()).unwrap();
    assert_eq!(solver.config(), &cfg);
    let mut layout = Layout2d::init(6, 7, 1.0).unwrap();
    assert!(solver.run(&mut layout).unwrap().is_finished());
    assert!(layout.is_all_finite());
}

#[test]
fn test_snap_t_fdp_config_r1_defaults_accessors_rollback_and_solver_config() {
    let def = SnapTFdpConfig::default();
    assert_eq!(def.iterations(), 200);
    assert_eq!(def.negatives_per_edge(), 3);
    assert_eq!(def.learning_rate().to_bits(), 1.0_f64.to_bits());
    assert_eq!(def.alpha().to_bits(), 1.0_f64.to_bits());
    assert_eq!(def.repulsion_scale().to_bits(), 1.0_f64.to_bits());
    assert_eq!(def.rho_start().to_bits(), 1.0_f64.to_bits());
    assert_eq!(def.rho_end().to_bits(), 0.35_f64.to_bits());
    assert_eq!(def.rho_power().to_bits(), 1.0_f64.to_bits());
    assert_eq!(def.degree_beta().to_bits(), 0.0_f64.to_bits());
    assert!(def.bounded_attraction());
    assert_eq!(def.seed(), 42);
    assert_eq!(def.max_attr_step().to_bits(), 0.49_f64.to_bits());
    assert_eq!(def.max_rep_step().to_bits(), 0.5_f64.to_bits());

    let mut cfg = SnapTFdpConfig::new()
        .with_iterations(8)
        .with_negatives_per_edge(2)
        .with_learning_rate(0.5)
        .with_alpha(0.8)
        .with_repulsion_scale(1.2)
        .with_rho_start(0.9)
        .with_rho_end(0.2)
        .with_rho_power(1.5)
        .with_degree_beta(0.25)
        .with_bounded_attraction(false)
        .with_seed(99)
        .with_max_attr_step(0.4)
        .with_max_rep_step(0.45);
    cfg.validate().unwrap();

    cfg.set_iterations(6)
        .unwrap()
        .set_negatives_per_edge(1)
        .unwrap()
        .set_learning_rate(0.6)
        .unwrap()
        .set_alpha(1.0)
        .unwrap()
        .set_repulsion_scale(1.0)
        .unwrap()
        .set_rho_start(1.0)
        .unwrap()
        .set_rho_end(0.1)
        .unwrap()
        .set_rho_power(2.0)
        .unwrap()
        .set_degree_beta(0.0)
        .unwrap()
        .set_bounded_attraction(true)
        .unwrap()
        .set_seed(13)
        .unwrap()
        .set_max_attr_step(0.3)
        .unwrap()
        .set_max_rep_step(0.35)
        .unwrap();

    let snapshot = cfg.clone();
    assert!(matches!(
        cfg.set_learning_rate(0.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_alpha(-0.1),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_repulsion_scale(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_rho_start(-0.1),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_rho_end(-0.1),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_rho_power(0.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_degree_beta(-0.1),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_max_attr_step(0.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_max_attr_step(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_max_rep_step(0.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_max_rep_step(f64::INFINITY),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg, snapshot);

    let g = Graph::<()>::from_unweighted_edges(
        6,
        &[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)],
        false,
        false,
    )
    .unwrap();
    let mut solver = SnapTFdpSolver::<Layout2d<f64>>::new(&g, cfg.clone()).unwrap();
    assert_eq!(solver.config(), &cfg);
    let mut layout = Layout2d::init(6, 7, 1.0).unwrap();
    assert!(solver.run(&mut layout).unwrap().is_finished());
    assert!(layout.is_all_finite());
}

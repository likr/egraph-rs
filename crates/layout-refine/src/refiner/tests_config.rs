use super::*;
use egraph_core::IterativeSolver;

#[test]
fn test_spatial_refiner_config_r1_defaults_accessors_rollback_and_solver_config() {
    let def = SpatialRefinerConfig::default();
    assert_eq!(def.iterations(), 4);
    assert_eq!(def.k_cap(), 32);
    assert_eq!(def.margin_scale().to_bits(), 1.2_f64.to_bits());
    assert_eq!(def.w_anchor().to_bits(), 1.0_f64.to_bits());
    assert_eq!(def.w_anchor2().to_bits(), 0.0_f64.to_bits());
    assert_eq!(def.w_fn().to_bits(), 0.0_f64.to_bits());
    assert_eq!(def.w_fp().to_bits(), 0.2_f64.to_bits());
    assert_eq!(def.fn_shrink().to_bits(), 0.88_f64.to_bits());
    assert_eq!(def.round_decay().to_bits(), 0.75_f64.to_bits());
    assert_eq!(def.k_cap_decay().to_bits(), 1.0_f64.to_bits());
    assert_eq!(def.k_cap_min(), 1);
    assert_eq!(def.sgd_iterations(), 20);
    assert_eq!(def.eps().to_bits(), 0.05_f64.to_bits());
    assert!(def.hinge_fp());
    assert_eq!(def.min_sep_ratio().to_bits(), 0.0_f64.to_bits());
    assert_eq!(def.w_sep().to_bits(), 0.0_f64.to_bits());
    assert_eq!(def.seed(), 42);
    assert_eq!(def.max_weight_ratio().to_bits(), 8100.0_f64.to_bits());
    assert_eq!(
        def.two_hop_strategy(),
        TwoHopRefinerStrategy::ExactNonHubCsr {
            non_hub_degree_threshold: Some(64),
        }
    );

    let mut cfg = SpatialRefinerConfig::new()
        .with_iterations(2)
        .with_k_cap(16)
        .with_margin_scale(1.5)
        .with_w_anchor(0.8)
        .with_w_anchor2(0.1)
        .with_w_fn(0.2)
        .with_w_fp(0.3)
        .with_fn_shrink(0.9)
        .with_round_decay(0.8)
        .with_k_cap_decay(0.9)
        .with_k_cap_min(2)
        .with_sgd_iterations(10)
        .with_eps(0.1)
        .with_hinge_fp(false)
        .with_min_sep_ratio(0.05)
        .with_w_sep(0.4)
        .with_seed(99)
        .with_max_weight_ratio(1000.0)
        .with_two_hop_strategy(TwoHopRefinerStrategy::SampledCapped {
            max_2hop_per_node: 16,
            non_hub_degree_threshold: Some(32),
        });
    cfg.validate().unwrap();

    cfg.set_iterations(3)
        .unwrap()
        .set_k_cap(24)
        .unwrap()
        .set_margin_scale(1.3)
        .unwrap()
        .set_w_anchor(1.0)
        .unwrap()
        .set_w_anchor2(0.0)
        .unwrap()
        .set_w_fn(0.0)
        .unwrap()
        .set_w_fp(0.25)
        .unwrap()
        .set_fn_shrink(0.85)
        .unwrap()
        .set_round_decay(0.75)
        .unwrap()
        .set_k_cap_decay(1.0)
        .unwrap()
        .set_k_cap_min(4)
        .unwrap()
        .set_sgd_iterations(15)
        .unwrap()
        .set_eps(0.05)
        .unwrap()
        .set_hinge_fp(true)
        .unwrap()
        .set_min_sep_ratio(0.0)
        .unwrap()
        .set_w_sep(0.0)
        .unwrap()
        .set_seed(7)
        .unwrap()
        .set_max_weight_ratio(1.0)
        .unwrap()
        .set_two_hop_strategy(TwoHopRefinerStrategy::OneHopOnly)
        .unwrap();

    assert_eq!(cfg.iterations(), 3);
    assert_eq!(cfg.k_cap(), 24);
    assert_eq!(cfg.margin_scale(), 1.3);
    assert_eq!(cfg.w_anchor(), 1.0);
    assert_eq!(cfg.w_anchor2(), 0.0);
    assert_eq!(cfg.w_fn(), 0.0);
    assert_eq!(cfg.w_fp(), 0.25);
    assert_eq!(cfg.fn_shrink(), 0.85);
    assert_eq!(cfg.round_decay(), 0.75);
    assert_eq!(cfg.k_cap_decay(), 1.0);
    assert_eq!(cfg.k_cap_min(), 4);
    assert_eq!(cfg.sgd_iterations(), 15);
    assert_eq!(cfg.eps(), 0.05);
    assert!(cfg.hinge_fp());
    assert_eq!(cfg.min_sep_ratio(), 0.0);
    assert_eq!(cfg.w_sep(), 0.0);
    assert_eq!(cfg.seed(), 7);
    assert_eq!(cfg.max_weight_ratio(), 1.0);
    assert_eq!(cfg.two_hop_strategy(), TwoHopRefinerStrategy::OneHopOnly);

    let snapshot = cfg.clone();
    assert!(matches!(cfg.set_k_cap(0), Err(CoreError::InvalidInput(_))));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_margin_scale(0.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_w_anchor(-0.1),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_fn_shrink(1.1),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_round_decay(0.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_k_cap_decay(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_k_cap_min(0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(cfg.set_eps(0.0), Err(CoreError::InvalidInput(_))));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_max_weight_ratio(0.99),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_max_weight_ratio(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_max_weight_ratio(f64::INFINITY),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert!(matches!(
        cfg.set_two_hop_strategy(TwoHopRefinerStrategy::SampledCapped {
            max_2hop_per_node: 0,
            non_hub_degree_threshold: None,
        }),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);

    // Explicit OneHopOnly strategy runs cleanly and helper functions work.
    let g = Graph::<()>::from_unweighted_edges(4, &[(0, 1), (1, 2), (2, 3)], false, false).unwrap();
    assert_eq!(estimate_two_hop_work(&g), 10);
    assert_eq!(default_non_hub_degree_threshold(400), 20);
    let mut refiner = SpatialIntruderRefiner::<f64>::new(&g, cfg.clone()).unwrap();
    assert_eq!(refiner.config(), &cfg);
    let mut layout = Layout2d::from_xy(vec![0.0, 1.0, 2.0, 3.0], vec![0.0; 4]).unwrap();
    assert!(refiner.run(&mut layout).unwrap().is_finished());
    assert!(layout.is_all_finite());
}

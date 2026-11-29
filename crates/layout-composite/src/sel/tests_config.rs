use super::*;

#[test]
fn test_sel_config_r1_defaults_accessors_rollback_and_solver_config() {
    let def = SelConfig::default();
    assert_eq!(def.tree_depth(), 5);
    assert_eq!(def.pq_max_pops(), 10);
    assert_eq!(def.mapping(), SelWeightMapping::Sigmoid);
    assert_eq!(def.layout_backend(), SelLayoutBackend::Fr);
    assert_eq!(def.iterations(), 200);
    assert_eq!(def.seed(), 42);
    assert_eq!(def.fr_config(), &None);
    assert_eq!(def.t_fdp_config(), &None);
    assert_eq!(def.fr_backend(), &FrBackend::default());
    assert_eq!(def.t_fdp_backend(), &TFdpBackend2d::default());
    assert_eq!(
        def.unassigned_entropy_sentinel().to_bits(),
        100.0_f64.to_bits()
    );

    let fr_cfg = FruchtermanReingoldConfig::new().with_iterations(25);
    let tfdp_cfg = TFdpConfig::new().with_iterations(15);
    let mut cfg = SelConfig::new()
        .with_tree_depth(3)
        .with_pq_max_pops(8)
        .with_mapping(SelWeightMapping::Linear)
        .with_layout_backend(SelLayoutBackend::TFdp)
        .with_iterations(50)
        .with_seed(99)
        .with_fr_config(Some(fr_cfg.clone()))
        .with_t_fdp_config(Some(tfdp_cfg.clone()))
        .with_fr_backend(FrBackend::grid())
        .with_t_fdp_backend(TFdpBackend2d::BarnesHut(
            egraph_layout_neighbor::BarnesHut::new(0.6),
        ))
        .with_unassigned_entropy_sentinel(50.0);
    cfg.validate().unwrap();
    assert_eq!(cfg.tree_depth(), 3);
    assert_eq!(cfg.pq_max_pops(), 8);
    assert_eq!(cfg.mapping(), SelWeightMapping::Linear);
    assert_eq!(cfg.layout_backend(), SelLayoutBackend::TFdp);
    assert_eq!(cfg.iterations(), 50);
    assert_eq!(cfg.seed(), 99);
    assert_eq!(cfg.fr_config(), &Some(fr_cfg));
    assert_eq!(cfg.t_fdp_config(), &Some(tfdp_cfg));
    assert_eq!(cfg.fr_backend(), &FrBackend::grid());
    assert_eq!(cfg.unassigned_entropy_sentinel(), 50.0);

    cfg.set_tree_depth(4)
        .unwrap()
        .set_pq_max_pops(6)
        .unwrap()
        .set_mapping(SelWeightMapping::Binary)
        .unwrap()
        .set_layout_backend(SelLayoutBackend::Fr)
        .unwrap()
        .set_iterations(30)
        .unwrap()
        .set_seed(7)
        .unwrap()
        .set_fr_config(None)
        .unwrap()
        .set_t_fdp_config(None)
        .unwrap()
        .set_fr_backend(FrBackend::default())
        .unwrap()
        .set_t_fdp_backend(TFdpBackend2d::default())
        .unwrap()
        .set_unassigned_entropy_sentinel(120.0)
        .unwrap();

    let snapshot = cfg.clone();
    assert!(matches!(
        cfg.set_tree_depth(0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_pq_max_pops(0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_unassigned_entropy_sentinel(0.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_unassigned_entropy_sentinel(-1.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_unassigned_entropy_sentinel(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_unassigned_entropy_sentinel(f64::INFINITY),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg, snapshot);
    assert!(cfg.set_fr_backend(FrBackend::barnes_hut(-0.5)).is_err());
    assert_eq!(cfg, snapshot);
    assert!(
        cfg.set_t_fdp_backend(TFdpBackend2d::BarnesHut(
            egraph_layout_neighbor::BarnesHut::new(-1.0)
        ))
        .is_err()
    );
    assert_eq!(cfg, snapshot);
    assert!(
        cfg.set_fr_config(Some(FruchtermanReingoldConfig::new().with_area(Some(-1.0))))
            .is_err()
    );
    assert_eq!(cfg, snapshot);
    assert!(
        cfg.set_t_fdp_config(Some(TFdpConfig::new().with_alpha(0.0)))
            .is_err()
    );
    assert_eq!(cfg, snapshot);

    let g = Graph::<()>::from_unweighted_edges(4, &[(0, 1), (1, 2), (2, 3), (3, 0)], false, false)
        .unwrap();
    let solver = SelLayoutSolver::<f64>::new_unweighted(&g, cfg.clone()).unwrap();
    assert_eq!(solver.config(), &cfg);
}

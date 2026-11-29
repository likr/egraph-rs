use super::*;
use egraph_layout_force::{ForceBackend, FrBackend};

#[test]
fn test_group_in_a_box_config_r1_defaults_accessors_rollback_and_solver_config() {
    let def = GroupInABoxConfig::default();
    assert_eq!(def.box_mode(), GibBoxLayoutMode::SquarifiedTreemap);
    assert_eq!(def.intra_mode(), GibIntraLayoutMode::Fr);
    assert_eq!(def.total_width().to_bits(), 100.0_f64.to_bits());
    assert_eq!(def.total_height().to_bits(), 100.0_f64.to_bits());
    assert_eq!(def.box_padding().to_bits(), 0.05_f64.to_bits());
    assert_eq!(def.intra_iterations(), 100);
    assert_eq!(def.fd_iterations(), 100);
    assert!(def.fit_bounds());
    assert_eq!(def.seed(), 42);
    assert_eq!(def.fr_backend(), &FrBackend::default());
    assert_eq!(def.yifan_hu_backend(), &ForceBackend::default());
    assert_eq!(def.geom_eps().to_bits(), 1e-12_f64.to_bits());

    let mut cfg = GroupInABoxConfig::new()
        .with_box_mode(GibBoxLayoutMode::ForceDirected)
        .with_intra_mode(GibIntraLayoutMode::YifanHu)
        .with_total_width(200.0)
        .with_total_height(150.0)
        .with_box_padding(0.1)
        .with_intra_iterations(25)
        .with_fd_iterations(30)
        .with_fit_bounds(false)
        .with_seed(99)
        .with_fr_backend(FrBackend::grid())
        .with_yifan_hu_backend(ForceBackend::exact())
        .with_geom_eps(1e-9);
    cfg.validate().unwrap();
    assert_eq!(cfg.box_mode(), GibBoxLayoutMode::ForceDirected);
    assert_eq!(cfg.intra_mode(), GibIntraLayoutMode::YifanHu);
    assert_eq!(cfg.total_width(), 200.0);
    assert_eq!(cfg.total_height(), 150.0);
    assert_eq!(cfg.box_padding(), 0.1);
    assert_eq!(cfg.intra_iterations(), 25);
    assert_eq!(cfg.fd_iterations(), 30);
    assert!(!cfg.fit_bounds());
    assert_eq!(cfg.seed(), 99);
    assert_eq!(cfg.fr_backend(), &FrBackend::grid());
    assert_eq!(cfg.yifan_hu_backend(), &ForceBackend::exact());
    assert_eq!(cfg.geom_eps(), 1e-9);

    cfg.set_box_mode(GibBoxLayoutMode::SquarifiedTreemap)
        .unwrap()
        .set_intra_mode(GibIntraLayoutMode::Fr)
        .unwrap()
        .set_total_width(80.0)
        .unwrap()
        .set_total_height(60.0)
        .unwrap()
        .set_box_padding(0.0)
        .unwrap()
        .set_intra_iterations(15)
        .unwrap()
        .set_fd_iterations(20)
        .unwrap()
        .set_fit_bounds(true)
        .unwrap()
        .set_seed(7)
        .unwrap()
        .set_fr_backend(FrBackend::default())
        .unwrap()
        .set_yifan_hu_backend(ForceBackend::barnes_hut(0.8))
        .unwrap()
        .set_geom_eps(0.0)
        .unwrap();

    let snapshot = cfg.clone();
    assert!(matches!(
        cfg.set_total_width(0.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_total_width(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_total_height(-1.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_box_padding(-0.01),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_box_padding(0.5),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_box_padding(f64::INFINITY),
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
    assert!(cfg.set_fr_backend(FrBackend::barnes_hut(-0.5)).is_err());
    assert_eq!(cfg, snapshot);
    assert!(
        cfg.set_yifan_hu_backend(ForceBackend::barnes_hut(-0.5))
            .is_err()
    );
    assert_eq!(cfg, snapshot);

    let g = Graph::<()>::from_unweighted_edges(4, &[(0, 1), (2, 3)], false, false).unwrap();
    let solver = GroupInABoxSolver::<f64>::new_unweighted(&g, &[0, 0, 1, 1], cfg.clone()).unwrap();
    assert_eq!(solver.config(), &cfg);
}

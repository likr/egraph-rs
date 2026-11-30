#[cfg(feature = "baselines")]
use egraph_core::NodeExtents2d;
use egraph_core::{CoreError, Layout2d, LayoutTransform};
use egraph_layout_constraints::{
    ConstraintProjector, PrismConfig, PrismOverlapRemoval, SeparationConstraint,
    TwinDeclutterConfig, TwinDeclutterer,
};
#[cfg(feature = "baselines")]
use egraph_layout_constraints::{
    ForbidConfig, ForbidOverlapRemoval, ForbidVariant, GTreeConfig, GTreeOverlapRemoval,
};

#[test]
fn test_prism_config_r1_defaults_accessors_rollback_and_solver_config() {
    let def = PrismConfig::default();
    assert_eq!(def.max_iterations(), 50);
    assert_eq!(def.max_scale_factor().to_bits(), 1.5_f64.to_bits());
    assert_eq!(def.cg_max_iters(), 80);
    assert_eq!(def.cg_tolerance().to_bits(), 1e-3_f64.to_bits());
    assert_eq!(def.padding().to_bits(), 0.0_f64.to_bits());
    assert_eq!(def.seed(), 42);
    assert_eq!(def.min_edge_dist().to_bits(), 1e-9_f64.to_bits());
    assert_eq!(def.min_weight_dist().to_bits(), 1e-6_f64.to_bits());
    assert_eq!(def.inner_majorization_iters(), 1);
    assert_eq!(def.overlap_weight_boost().to_bits(), 16.0_f64.to_bits());
    assert_eq!(def.ssor_omega().to_bits(), 1.2_f64.to_bits());
    assert_eq!(def.overlap_micro_dist_ratio().to_bits(), 1e-4_f64.to_bits());
    assert_eq!(def.stall_no_improve_streak(), 8);

    let mut cfg = PrismConfig::new()
        .with_max_iterations(25)
        .with_max_scale_factor(1.4)
        .with_cg_max_iters(40)
        .with_cg_tolerance(1e-4)
        .with_padding(0.5)
        .with_seed(77)
        .with_min_edge_dist(1e-8)
        .with_min_weight_dist(1e-5)
        .with_inner_majorization_iters(2)
        .with_overlap_weight_boost(8.0)
        .with_ssor_omega(1.1)
        .with_overlap_micro_dist_ratio(1e-3)
        .with_stall_no_improve_streak(4);
    cfg.validate().unwrap();

    cfg.set_max_iterations(15)
        .unwrap()
        .set_max_scale_factor(1.3)
        .unwrap()
        .set_cg_max_iters(60)
        .unwrap()
        .set_cg_tolerance(0.0)
        .unwrap()
        .set_padding(0.25)
        .unwrap()
        .set_seed(99)
        .unwrap()
        .set_min_edge_dist(1e-7)
        .unwrap()
        .set_min_weight_dist(1e-4)
        .unwrap()
        .set_inner_majorization_iters(3)
        .unwrap()
        .set_overlap_weight_boost(4.0)
        .unwrap()
        .set_ssor_omega(1.5)
        .unwrap()
        .set_overlap_micro_dist_ratio(0.0)
        .unwrap()
        .set_stall_no_improve_streak(5)
        .unwrap();

    let snapshot = cfg.clone();
    assert!(matches!(
        cfg.set_max_scale_factor(1.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_max_scale_factor(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_cg_max_iters(0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_cg_tolerance(-1e-3),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_padding(-0.1),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_min_edge_dist(0.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_min_weight_dist(0.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_inner_majorization_iters(0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_overlap_weight_boost(0.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_ssor_omega(0.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_ssor_omega(2.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_ssor_omega(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_overlap_micro_dist_ratio(-1e-4),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_stall_no_improve_streak(0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);

    let radii = [1.0_f64, 1.0];
    let solver = PrismOverlapRemoval::from_radii(&radii, cfg.clone()).unwrap();
    assert_eq!(solver.config(), &cfg);
}

#[cfg(feature = "baselines")]
#[test]
fn test_forbid_and_gtree_config_r1_defaults_accessors_rollback_and_solver_config() {
    let f_def = ForbidConfig::default();
    assert_eq!(f_def.variant(), ForbidVariant::SparseForbid);
    assert_eq!(f_def.max_scale_iters(), 20);
    assert_eq!(f_def.sgd_iterations(), 30);
    assert_eq!(f_def.sparse_k(), 30);
    assert_eq!(f_def.overlap_weight_k().to_bits(), 1.0_f64.to_bits());
    assert_eq!(f_def.scale_step().to_bits(), 0.1_f64.to_bits());
    assert_eq!(f_def.padding().to_bits(), 0.0_f64.to_bits());
    assert_eq!(f_def.seed(), 42);
    assert_eq!(f_def.min_edge_dist().to_bits(), 1e-9_f64.to_bits());
    assert_eq!(f_def.min_target_dist().to_bits(), 1e-6_f64.to_bits());
    assert_eq!(f_def.sgd2_eps().to_bits(), 0.01_f64.to_bits());

    let mut f_cfg = ForbidConfig::new()
        .with_variant(ForbidVariant::ForbidPrime)
        .with_max_scale_iters(10)
        .with_sgd_iterations(12)
        .with_sparse_k(15)
        .with_overlap_weight_k(1.5)
        .with_scale_step(0.05)
        .with_padding(0.2)
        .with_seed(11)
        .with_min_edge_dist(1e-8)
        .with_min_target_dist(1e-5)
        .with_sgd2_eps(0.02);
    f_cfg.validate().unwrap();

    f_cfg
        .set_variant(ForbidVariant::Forbid)
        .unwrap()
        .set_max_scale_iters(8)
        .unwrap()
        .set_sgd_iterations(15)
        .unwrap()
        .set_sparse_k(10)
        .unwrap()
        .set_overlap_weight_k(2.0)
        .unwrap()
        .set_scale_step(0.2)
        .unwrap()
        .set_padding(0.1)
        .unwrap()
        .set_seed(33)
        .unwrap()
        .set_min_edge_dist(1e-7)
        .unwrap()
        .set_min_target_dist(1e-4)
        .unwrap()
        .set_sgd2_eps(0.05)
        .unwrap();

    let f_snap = f_cfg.clone();
    assert!(matches!(
        f_cfg.set_overlap_weight_k(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(f_cfg, f_snap);
    assert!(matches!(
        f_cfg.set_scale_step(0.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(f_cfg, f_snap);
    assert!(matches!(
        f_cfg.set_padding(-0.1),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(f_cfg, f_snap);
    assert!(matches!(
        f_cfg.set_min_edge_dist(0.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(f_cfg, f_snap);
    assert!(matches!(
        f_cfg.set_min_target_dist(0.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(f_cfg, f_snap);
    assert!(matches!(
        f_cfg.set_sgd2_eps(0.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(f_cfg, f_snap);

    let radii = [1.0_f64, 1.0];
    let f_solver = ForbidOverlapRemoval::from_radii(&radii, f_cfg.clone()).unwrap();
    assert_eq!(f_solver.config(), &f_cfg);

    let g_def = GTreeConfig::default();
    assert_eq!(g_def.max_iterations(), 20);
    assert_eq!(g_def.padding().to_bits(), 0.0_f64.to_bits());
    assert_eq!(g_def.compact_t_max(), None);
    assert_eq!(g_def.seed(), 42);
    assert_eq!(g_def.min_edge_dist().to_bits(), 1e-9_f64.to_bits());
    assert_eq!(g_def.max_stage2_final_iters(), 32);

    let mut g_cfg = GTreeConfig::new()
        .with_max_iterations(12)
        .with_padding(0.5)
        .with_compact_t_max(Some(2.0))
        .with_seed(99)
        .with_min_edge_dist(0.0)
        .with_max_stage2_final_iters(16);
    g_cfg.validate().unwrap();

    g_cfg
        .set_max_iterations(15)
        .unwrap()
        .set_padding(0.25)
        .unwrap()
        .set_compact_t_max(None)
        .unwrap()
        .set_seed(55)
        .unwrap()
        .set_min_edge_dist(1e-8)
        .unwrap()
        .set_max_stage2_final_iters(8)
        .unwrap();

    let g_snap = g_cfg.clone();
    assert!(matches!(
        g_cfg.set_padding(-0.1),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(g_cfg, g_snap);
    assert!(matches!(
        g_cfg.set_compact_t_max(Some(1.0)),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(g_cfg, g_snap);
    assert!(matches!(
        g_cfg.set_compact_t_max(Some(f64::NAN)),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(g_cfg, g_snap);
    assert!(matches!(
        g_cfg.set_min_edge_dist(-1e-9),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(g_cfg, g_snap);
    assert!(matches!(
        g_cfg.set_min_edge_dist(f64::INFINITY),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(g_cfg, g_snap);

    let g_solver =
        GTreeOverlapRemoval::new(NodeExtents2d::from_radii(&radii).unwrap(), g_cfg.clone())
            .unwrap();
    assert_eq!(g_solver.config(), &g_cfg);
}

#[test]
fn test_constraint_projector_r1_accessors_rollback_and_fail_fast_before_mutation() {
    let mut proj = ConstraintProjector::<f64>::new(3);
    assert_eq!(proj.violation_tol().to_bits(), 1e-9_f64.to_bits());
    assert_eq!(proj.split_lm_tol().to_bits(), 1e-9_f64.to_bits());
    proj.validate().unwrap();

    proj = proj.with_violation_tol(1e-8).with_split_lm_tol(1e-7);
    assert_eq!(proj.violation_tol(), 1e-8);
    assert_eq!(proj.split_lm_tol(), 1e-7);

    proj.set_violation_tol(0.0).unwrap();
    proj.set_split_lm_tol(0.0).unwrap();
    assert_eq!(proj.violation_tol(), 0.0);
    assert_eq!(proj.split_lm_tol(), 0.0);

    assert!(matches!(
        proj.set_violation_tol(-1e-9),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(proj.violation_tol(), 0.0);
    assert!(matches!(
        proj.set_violation_tol(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(proj.violation_tol(), 0.0);
    assert!(matches!(
        proj.set_split_lm_tol(-1e-9),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(proj.split_lm_tol(), 0.0);
    assert!(matches!(
        proj.set_split_lm_tol(f64::INFINITY),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(proj.split_lm_tol(), 0.0);

    // Invalid deferred builder config fails fast in project_1d without mutating coords.
    let mut bad_viol = ConstraintProjector::<f64>::new(3).with_violation_tol(-1.0);
    let mut coords = [3.0, 1.0, 0.0];
    let constraints = [SeparationConstraint::new(0, 1, 1.0).unwrap()];
    assert!(matches!(
        bad_viol.project_1d(&mut coords, &constraints),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(coords, [3.0, 1.0, 0.0]);

    let mut bad_split = ConstraintProjector::<f64>::new(3).with_split_lm_tol(f64::NAN);
    assert!(matches!(
        bad_split.project_1d(&mut coords, &constraints),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(coords, [3.0, 1.0, 0.0]);
}

#[test]
fn test_twin_declutter_config_r1_defaults_accessors_rollback_and_solver_config() {
    let def = TwinDeclutterConfig::default();
    assert_eq!(def.eps_rel().to_bits(), 1e-6_f64.to_bits());
    assert_eq!(def.r_frac().to_bits(), 0.35_f64.to_bits());
    assert_eq!(def.r_cap_rel().to_bits(), 3e-3_f64.to_bits());
    assert_eq!(def.min_pair_rel().to_bits(), 5e-7_f64.to_bits());
    assert_eq!(def.iterations(), 4);
    assert_eq!(def.degenerate_diag_eps().to_bits(), 1e-12_f64.to_bits());

    let mut cfg = TwinDeclutterConfig::new()
        .with_eps_rel(1e-5)
        .with_r_frac(0.4)
        .with_r_cap_rel(5e-3)
        .with_min_pair_rel(1e-6)
        .with_iterations(2)
        .with_degenerate_diag_eps(1e-10);
    cfg.validate().unwrap();

    cfg.set_eps_rel(2e-5)
        .unwrap()
        .set_r_frac(0.3)
        .unwrap()
        .set_r_cap_rel(4e-3)
        .unwrap()
        .set_min_pair_rel(5e-7)
        .unwrap()
        .set_iterations(3)
        .unwrap()
        .set_degenerate_diag_eps(0.0)
        .unwrap();

    let snapshot = cfg.clone();
    assert!(matches!(
        cfg.set_eps_rel(-1e-6),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_r_frac(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_r_cap_rel(-0.1),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_min_pair_rel(-0.1),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_degenerate_diag_eps(-1e-12),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_degenerate_diag_eps(f64::INFINITY),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg, snapshot);

    let mut declutterer = TwinDeclutterer::<f64>::new(cfg.clone()).unwrap();
    assert_eq!(declutterer.config(), &cfg);
    let mut layout = Layout2d::from_xy(vec![0.0, 0.0, 1.0], vec![0.0, 0.0, 0.0]).unwrap();
    declutterer.apply(&mut layout).unwrap();
    assert!(layout.is_all_finite());
}

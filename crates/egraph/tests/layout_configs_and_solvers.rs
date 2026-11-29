#[cfg(feature = "layout")]
use egraph::prelude::*;

#[cfg(feature = "layout")]
fn cycle_graph(n: usize) -> Graph<f64> {
    let edges: Vec<(u32, u32)> = (0..n as u32).map(|i| (i, (i + 1) % (n as u32))).collect();
    Graph::<f64>::from_edges(n, &edges, None, false, false).expect("valid cycle graph")
}

#[cfg(feature = "layout")]
#[test]
fn neighbor_backends_and_configs_defaults_and_validation() {
    use egraph::layout::neighbor::{BarnesHut, Exact};

    let mut auto2 = Auto2d::default();
    assert_eq!(auto2.exact_threshold(), 256);
    auto2.set_exact_threshold(0).expect("threshold 0 allowed");
    assert_eq!(auto2.exact_threshold(), 0);
    auto2.set_exact_threshold(128).expect("threshold 128");
    assert_eq!(auto2.exact_threshold(), 128);
    assert!(auto2.validate().is_ok());

    let mut auto3 = Auto3d::default();
    assert_eq!(auto3.exact_threshold(), 256);
    auto3.set_exact_threshold(64).expect("threshold 64");
    assert_eq!(auto3.exact_threshold(), 64);
    assert!(auto3.set_theta(-0.1).is_err());
    assert!(auto3.set_theta(f64::NAN).is_err());
    assert_eq!(auto3.theta().to_bits(), 0.5_f64.to_bits());
    assert!(auto3.validate().is_ok());

    let mut exact = Exact::new();
    assert_eq!(exact.min_total_z().to_bits(), 1e-12_f64.to_bits());
    assert_eq!(exact.entropy_min_dist().to_bits(), 1e-12_f64.to_bits());
    assert!(exact.set_min_total_z(0.0).is_err());
    assert!(exact.set_entropy_min_dist(-1.0).is_err());
    assert_eq!(exact.min_total_z().to_bits(), 1e-12_f64.to_bits());
    assert_eq!(exact.entropy_min_dist().to_bits(), 1e-12_f64.to_bits());

    let mut bh = BarnesHut::default();
    assert_eq!(bh.quadtree_max_depth(), 32);
    assert_eq!(bh.coincident_dist_sq().to_bits(), 1e-12_f64.to_bits());
    assert!(bh.set_quadtree_max_depth(0).is_err());
    assert!(bh.set_quadtree_max_depth(usize::MAX).is_err());
    assert_eq!(bh.quadtree_max_depth(), 32);
    assert!(bh.set_coincident_dist_sq(f64::NAN).is_err());
    assert_eq!(bh.coincident_dist_sq().to_bits(), 1e-12_f64.to_bits());

    let mut ib = IbUmapConfig::default();
    assert_eq!(ib.max_2hop_per_node(), 32);
    assert_eq!(ib.repulsive_eps().to_bits(), 0.05_f64.to_bits());
    assert_eq!(ib.sigma_iters(), 64);
    assert_eq!(ib.sigma_tolerance().to_bits(), 1e-5_f64.to_bits());
    assert_eq!(ib.tier2_margin().to_bits(), 1.1_f64.to_bits());
    assert_eq!(ib.min_dist_sq_clamp().to_bits(), 1e-8_f64.to_bits());
    assert_eq!(ib.eps_dist().to_bits(), 1e-6_f64.to_bits());
    ib.set_max_2hop_per_node(16).expect("max_2hop 16");
    assert_eq!(ib.max_2hop_per_node(), 16);
    assert!(ib.set_sigma_iters(0).is_err());
    assert_eq!(ib.sigma_iters(), 64);
    assert!(ib.set_repulsive_eps(0.0).is_err());
    assert_eq!(ib.repulsive_eps().to_bits(), 0.05_f64.to_bits());
    assert!(ib.set_tier2_margin(0.0).is_err());
    assert_eq!(ib.tier2_margin().to_bits(), 1.1_f64.to_bits());

    let mut ts = TsNetConfig::default();
    assert_eq!(ts.min_lambda_sum().to_bits(), 1e-12_f64.to_bits());
    assert!(ts.set_min_lambda_sum(-1e-3).is_err());
    assert_eq!(ts.min_lambda_sum().to_bits(), 1e-12_f64.to_bits());

    let mut gu = GuMapConfig::default();
    assert_eq!(gu.tier2_margin().to_bits(), 1.1_f64.to_bits());
    assert_eq!(gu.min_dist_sq_clamp().to_bits(), 1e-8_f64.to_bits());
    assert_eq!(gu.repulsive_dist_sq_eps().to_bits(), 1e-4_f64.to_bits());
    assert_eq!(gu.grad_clamp().to_bits(), 4.0_f64.to_bits());
    assert_eq!(gu.eps_dist().to_bits(), 1e-6_f64.to_bits());
    assert!(gu.set_grad_clamp(f64::NAN).is_err());
    assert_eq!(gu.grad_clamp().to_bits(), 4.0_f64.to_bits());
    assert!(gu.set_repulsive_dist_sq_eps(0.0).is_err());
    assert_eq!(gu.repulsive_dist_sq_eps().to_bits(), 1e-4_f64.to_bits());

    let g = cycle_graph(8);
    let ts_s = TsNetSolver::<Layout2d<f64>>::pure_2hop(&g, TsNetConfig::pure_2hop().with_seed(11))
        .expect("tsnet");
    assert_eq!(ts_s.config().seed(), 11);

    let ib_s = IbUmapSolver::<Layout2d<f64>>::new(&g, IbUmapConfig::new().with_iterations(10))
        .expect("ib_umap");
    assert_eq!(ib_s.config().iterations(), 10);
    assert_eq!(ib_s.config().max_2hop_per_node(), 32);

    let tf_s =
        TFdpSolver::<Layout2d<f64>>::new(&g, TFdpConfig::new().with_iterations(12)).expect("tfdp");
    assert_eq!(tf_s.config().iterations, 12);

    let gu_s = GuMapSolver::<Layout2d<f64>>::new(&g, GuMapConfig::new().with_iterations(12))
        .expect("gumap");
    assert_eq!(gu_s.config().iterations(), 12);
}

#[cfg(feature = "layout")]
#[test]
fn sgd2_solver_config_getter_and_reset_schedule() {
    let g = cycle_graph(8);
    let cfg = Sgd2Config::new()
        .with_iterations(25)
        .with_eps(0.05)
        .with_step_scale(0.8)
        .with_batch_size(16)
        .with_damping(1e-3)
        .with_seed(7);
    let mut solver = Sgd2Solver::<Layout2d<f64>>::new(&g, cfg.clone()).expect("sgd2");
    assert_eq!(solver.config(), &cfg);

    let new_sched = SgdScheduleConfig::new(15)
        .with_eps(0.02)
        .with_step_scale(0.5);
    solver.reset_schedule(new_sched.clone(), 99).expect("reset");
    assert_eq!(solver.config().iterations, 15);
    assert_eq!(solver.config().eps.to_bits(), 0.02_f64.to_bits());
    assert_eq!(solver.config().step_scale.to_bits(), 0.5_f64.to_bits());
    assert_eq!(solver.config().seed, 99);
    assert_eq!(solver.config().batch_size, 16);
    assert_eq!(solver.config().damping.to_bits(), 1e-3_f64.to_bits());
}

#[cfg(feature = "layout")]
#[test]
fn default_layout_configs_and_solvers() {
    let g = cycle_graph(8);
    let ext = NodeExtents2d::uniform(g.num_nodes(), 0.25, 0.25).expect("extents");

    let mut fa2 = ForceAtlas2Config::default();
    assert_eq!(fa2.coulomb_eps_sq().to_bits(), 1e-6_f64.to_bits());
    assert_eq!(fa2.overlap_quadtree_max_depth(), 32);
    assert!(fa2.set_min_speed(0.0).is_err());
    assert_eq!(fa2.min_speed().to_bits(), 1e-4_f64.to_bits());
    let fa2_s =
        ForceAtlas2Solver::<Layout2d<f64>>::new(&g, fa2.clone().with_iterations(8)).expect("fa2");
    assert_eq!(fa2_s.config().iterations(), 8);

    let mut yh = YifanHuConfig::default();
    assert_eq!(yh.max_coarsen_levels(), 64);
    assert_eq!(
        yh.prolongation_jitter_factor().to_bits(),
        0.05_f64.to_bits()
    );
    assert!(yh.set_max_coarsen_levels(0).is_err());
    assert_eq!(yh.max_coarsen_levels(), 64);
    let yh_s =
        YifanHuSolver::<Layout2d<f64>>::new(&g, yh.with_max_iterations_per_level(8)).expect("yh");
    assert_eq!(yh_s.config().max_iterations_per_level(), 8);

    let mut kk = KamadaKawaiConfig::default();
    assert_eq!(kk.hessian_det_tol().to_bits(), 1e-12_f64.to_bits());
    assert_eq!(kk.max_newton_step().to_bits(), 1e6_f64.to_bits());
    assert!(kk.set_max_newton_step(0.0).is_err());
    assert_eq!(kk.max_newton_step().to_bits(), 1e6_f64.to_bits());
    let kk_s = KamadaKawaiSolver::<Layout2d<f64>>::from_graph(&g, kk.with_max_iterations(Some(5)))
        .expect("kk");
    assert_eq!(kk_s.config().max_iterations(), Some(5));

    let mut sm = StressMajorizationConfig::default();
    assert_eq!(sm.backtrack_alphas().len(), 6);
    assert!(sm.set_backtrack_alphas(vec![]).is_err());
    assert_eq!(sm.backtrack_alphas().len(), 6);
    let sm_s = StressMajorizationSolver::<Layout2d<f64>>::from_graph(&g, sm.with_max_iterations(5))
        .expect("sm");
    assert_eq!(sm_s.config().max_iterations(), 5);

    let mut pm = PacmapGraphConfig::default();
    assert_eq!(pm.adam_beta1().to_bits(), 0.9_f64.to_bits());
    assert_eq!(pm.adam_beta2().to_bits(), 0.999_f64.to_bits());
    assert_eq!(pm.adam_eps().to_bits(), 1e-7_f64.to_bits());
    assert!(pm.set_adam_beta1(1.0).is_err());
    assert_eq!(pm.adam_beta1().to_bits(), 0.9_f64.to_bits());
    let pm_s = PacmapGraphSolver::<Layout2d<f64>>::new(
        &g,
        pm.with_phase_iterations([2, 2, 2]).with_num_landmarks(4),
    )
    .expect("pacmap");
    assert_eq!(pm_s.config().num_landmarks(), 4);

    let mut sn = SnapTFdpConfig::default();
    assert_eq!(sn.max_attr_step().to_bits(), 0.49_f64.to_bits());
    assert_eq!(sn.max_rep_step().to_bits(), 0.5_f64.to_bits());
    assert!(sn.set_max_attr_step(0.0).is_err());
    assert_eq!(sn.max_attr_step().to_bits(), 0.49_f64.to_bits());
    let sn_s = SnapTFdpSolver::<Layout2d<f64>>::new(&g, sn.with_iterations(6)).expect("snap");
    assert_eq!(sn_s.config().iterations(), 6);

    let mut prism = PrismConfig::default();
    assert_eq!(prism.min_edge_dist().to_bits(), 1e-9_f64.to_bits());
    assert_eq!(prism.inner_majorization_iters(), 1);
    assert_eq!(prism.stall_no_improve_streak(), 8);
    assert!(prism.set_ssor_omega(2.0).is_err());
    assert_eq!(prism.ssor_omega().to_bits(), 1.2_f64.to_bits());
    let prism_s = PrismOverlapRemoval::new(ext, prism.with_max_iterations(4)).expect("prism");
    assert_eq!(prism_s.config().max_iterations(), 4);

    let mut proj = ConstraintProjector::<f64>::new(g.num_nodes());
    assert_eq!(proj.violation_tol().to_bits(), 1e-9_f64.to_bits());
    assert_eq!(proj.split_lm_tol().to_bits(), 1e-9_f64.to_bits());
    assert!(proj.set_violation_tol(-1.0).is_err());
    assert_eq!(proj.violation_tol().to_bits(), 1e-9_f64.to_bits());
    assert!(proj.set_split_lm_tol(f64::NAN).is_err());
    assert_eq!(proj.split_lm_tol().to_bits(), 1e-9_f64.to_bits());

    let mut td = TwinDeclutterConfig::default();
    assert_eq!(td.degenerate_diag_eps().to_bits(), 1e-12_f64.to_bits());
    assert!(td.set_degenerate_diag_eps(-1.0).is_err());
    assert_eq!(td.degenerate_diag_eps().to_bits(), 1e-12_f64.to_bits());
    let td_s = TwinDeclutterer::<f64>::new(td).expect("twin_declutterer");
    assert_eq!(
        td_s.config().degenerate_diag_eps().to_bits(),
        1e-12_f64.to_bits()
    );

    let mut sr = SpatialRefinerConfig::default();
    assert_eq!(sr.max_weight_ratio().to_bits(), 8100.0_f64.to_bits());
    assert_eq!(sr.exact_2hop_floor_work(), 100_000);
    assert_eq!(sr.exact_2hop_linear_factor(), 64);
    assert!(sr.set_max_weight_ratio(0.5).is_err());
    assert_eq!(sr.max_weight_ratio().to_bits(), 8100.0_f64.to_bits());
    let sr_s = SpatialIntruderRefiner::<f64>::new(&g, sr.with_iterations(4)).expect("refiner");
    assert_eq!(sr_s.config().iterations(), 4);
}

#[cfg(feature = "edge-routing")]
#[test]
fn edge_routing_fdeb_config_and_solver() {
    use egraph::core::{EdgePolylines, Layout2d};
    use egraph::edge_routing::{FdebConfig, FdebSolver};

    let mut fdeb = FdebConfig::default();
    assert_eq!(fdeb.min_edge_len().to_bits(), 1e-12_f64.to_bits());
    assert_eq!(fdeb.min_seg_dist().to_bits(), 1e-12_f64.to_bits());
    assert_eq!(fdeb.max_spring_alpha_kp().to_bits(), 0.45_f64.to_bits());
    assert!(fdeb.set_min_edge_len(0.0).is_err());
    assert_eq!(fdeb.min_edge_len().to_bits(), 1e-12_f64.to_bits());
    assert!(fdeb.set_max_spring_alpha_kp(0.0).is_err());
    assert!(fdeb.set_max_spring_alpha_kp(f64::NAN).is_err());
    assert_eq!(fdeb.max_spring_alpha_kp().to_bits(), 0.45_f64.to_bits());

    let pts =
        Layout2d::<f64>::from_xy(vec![0.0, 1.0, 0.0, 1.0], vec![0.0, 0.0, 1.0, 1.0]).expect("pts");
    let polylines = EdgePolylines::from_parts(&[0, 2, 4], pts).expect("polylines");
    let solver = FdebSolver::new(&polylines, fdeb.with_cycles(1)).expect("fdeb");
    assert_eq!(solver.config().cycles(), 1);
}

#[cfg(all(feature = "layout", feature = "baselines"))]
#[test]
fn baseline_layout_configs_and_solvers() {
    let g = cycle_graph(8);
    let ext = NodeExtents2d::uniform(g.num_nodes(), 0.25, 0.25).expect("extents");
    let labels = [0_u32, 0, 0, 0, 1, 1, 1, 1];

    let mut ll = LinLogConfig::default();
    assert_eq!(ll.isolated_node_mass().to_bits(), 1e-3_f64.to_bits());
    assert!(ll.set_max_speed(0.0).is_err());
    assert_eq!(ll.max_speed().to_bits(), 10.0_f64.to_bits());
    let ll_s = LinLogSolver::<Layout2d<f64>>::new(&g, ll.with_iterations(4)).expect("linlog");
    assert_eq!(ll_s.config().iterations(), 4);

    let mut fr = FruchtermanReingoldConfig::default();
    assert_eq!(fr.gravity_anchor_limit(), 16);
    assert!(fr.set_gravity_anchor_limit(0).is_err());
    assert_eq!(fr.gravity_anchor_limit(), 16);
    let fr_s =
        FruchtermanReingoldSolver::<Layout2d<f64>>::new(&g, fr.with_iterations(4)).expect("fr");
    assert_eq!(fr_s.config().iterations(), 4);

    let mut gem = GemConfig::default();
    assert_eq!(gem.min_dist_sq().to_bits(), 1e-12_f64.to_bits());
    assert_eq!(gem.min_norm().to_bits(), 1e-18_f64.to_bits());
    assert!(gem.set_min_norm(-1.0).is_err());
    assert!(gem.set_min_norm(f64::NAN).is_err());
    assert_eq!(gem.min_norm().to_bits(), 1e-18_f64.to_bits());
    let gem_s = GemSolver::<f64>::new(&g, gem.with_max_iterations(Some(4))).expect("gem");
    assert_eq!(gem_s.config().max_iterations(), Some(4));

    let mut mx = MaxentStressConfig::default();
    assert_eq!(mx.collapsed_span_eps().to_bits(), 1e-12_f64.to_bits());
    assert_eq!(mx.min_norm_sq_sum().to_bits(), 1e-12_f64.to_bits());
    assert!(mx.set_collapsed_span_eps(-1.0).is_err());
    assert!(mx.set_min_norm_sq_sum(0.0).is_err());
    assert_eq!(mx.collapsed_span_eps().to_bits(), 1e-12_f64.to_bits());
    assert_eq!(mx.min_norm_sq_sum().to_bits(), 1e-12_f64.to_bits());
    let mx_s =
        MaxentStressSolver::<Layout2d<f64>>::new(&g, mx.with_steps_per_stage(4)).expect("maxent");
    assert_eq!(mx_s.config().steps_per_stage(), 4);

    let mut fb = ForbidConfig::default();
    assert_eq!(fb.sgd2_eps().to_bits(), 0.01_f64.to_bits());
    assert!(fb.set_sgd2_eps(0.0).is_err());
    assert_eq!(fb.sgd2_eps().to_bits(), 0.01_f64.to_bits());
    let fb_s = ForbidOverlapRemoval::new(ext, fb.with_sgd_iterations(2)).expect("forbid");
    assert_eq!(fb_s.config().sgd_iterations(), 2);

    let mut gt = GTreeConfig::default();
    assert_eq!(gt.max_stage2_final_iters(), 32);
    assert_eq!(gt.min_edge_dist().to_bits(), 1e-9_f64.to_bits());
    assert!(gt.set_min_edge_dist(-1.0).is_err());
    assert_eq!(gt.min_edge_dist().to_bits(), 1e-9_f64.to_bits());
    let gt_s = GTreeOverlapRemoval::new(ext, gt.with_max_iterations(4)).expect("gtree");
    assert_eq!(gt_s.config().max_iterations(), 4);

    let mut cr = ClusterRefineConfig::default();
    assert_eq!(cr.geom_eps().to_bits(), 1e-12_f64.to_bits());
    assert!(cr.set_geom_eps(-1.0).is_err());
    assert!(cr.set_geom_eps(f64::NAN).is_err());
    assert_eq!(cr.geom_eps().to_bits(), 1e-12_f64.to_bits());
    let cr_s = ClusterRefineSolver::<f64>::new(&labels, cr).expect("cluster_refine");
    assert_eq!(cr_s.config().geom_eps().to_bits(), 1e-12_f64.to_bits());

    let mut sfc = SfcConfig::default();
    assert_eq!(sfc.max_order(), 15);
    assert!(sfc.set_max_order(16).is_err());
    assert!(sfc.set_max_order(0).is_err());
    assert_eq!(sfc.max_order(), 15);
    let sfc_g = SfcLayout::<f64, f64>::from_config(&g, sfc.with_seed(9));
    assert_eq!(sfc_g.config().seed(), 9);

    let mut grip = GripConfig::default();
    assert_eq!(grip.treemap_padding().to_bits(), 0.08_f64.to_bits());
    assert!(grip.set_treemap_padding(1.0).is_err());
    assert_eq!(grip.treemap_padding().to_bits(), 0.08_f64.to_bits());
    let grip_s = GripSolver::<f64>::new(&g, grip.with_seed(9)).expect("grip");
    assert_eq!(grip_s.config().seed(), 9);

    let mut bb = BackboneConfig::default();
    assert_eq!(bb.weight_tie_eps().to_bits(), 1e-12_f64.to_bits());
    assert!(bb.set_weight_tie_eps(-1.0).is_err());
    assert_eq!(bb.weight_tie_eps().to_bits(), 1e-12_f64.to_bits());
    let bb_s = BackboneSolver::<f64>::new(&g, bb.with_seed(9)).expect("backbone");
    assert_eq!(bb_s.config().seed(), 9);

    let mut sel = SelConfig::default();
    assert_eq!(
        sel.unassigned_entropy_sentinel().to_bits(),
        100.0_f64.to_bits()
    );
    assert!(sel.set_unassigned_entropy_sentinel(f64::NAN).is_err());
    assert_eq!(
        sel.unassigned_entropy_sentinel().to_bits(),
        100.0_f64.to_bits()
    );
    let sel_s = SelLayoutSolver::<f64>::new(&g, sel.with_seed(9)).expect("sel");
    assert_eq!(sel_s.config().seed(), 9);

    let mut gib = GroupInABoxConfig::default();
    assert_eq!(gib.geom_eps().to_bits(), 1e-12_f64.to_bits());
    assert!(gib.set_geom_eps(-1.0).is_err());
    assert!(gib.set_geom_eps(f64::NAN).is_err());
    assert_eq!(gib.geom_eps().to_bits(), 1e-12_f64.to_bits());
    let gib_s = GroupInABoxSolver::<f64>::new(&g, &labels, gib.with_seed(9)).expect("gib");
    assert_eq!(gib_s.config().seed(), 9);
}

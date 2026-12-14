use egraph_core::{Graph, IterativeSolver, Layout2d, SolverStatus};

use super::overlap_quadtree::OverlapQuadtree;
use super::{ForceAtlas2Config, ForceAtlas2Solver};

#[test]
fn test_force_atlas2_config_r1_accessors_defaults_and_rollback() {
    let def = ForceAtlas2Config::default();
    assert_eq!(def.iterations(), 200);
    assert!(!def.linlog_mode());
    assert!(!def.strong_gravity());
    assert_eq!(def.gravity().to_bits(), 1.0_f64.to_bits());
    assert_eq!(def.scaling_ratio().to_bits(), 2.0_f64.to_bits());
    assert_eq!(def.edge_weight_influence().to_bits(), 1.0_f64.to_bits());
    assert!(!def.outbound_attraction_distribution());
    assert_eq!(def.jitter_tolerance().to_bits(), 1.0_f64.to_bits());
    assert_eq!(def.max_displacement(), None);
    assert!(!def.prevent_overlap());
    assert_eq!(def.default_node_radius().to_bits(), 1.0_f64.to_bits());
    assert_eq!(
        def.default_max_displacement_base().to_bits(),
        50.0_f64.to_bits()
    );
    assert_eq!(def.coulomb_eps_sq().to_bits(), 1e-6_f64.to_bits());
    assert_eq!(def.min_speed().to_bits(), 1e-4_f64.to_bits());
    assert_eq!(def.overlap_dprime_min().to_bits(), 1e-6_f64.to_bits());
    assert_eq!(def.overlap_repulsion_k().to_bits(), 100.0_f64.to_bits());
    assert_eq!(def.overlap_quadtree_max_depth(), 32);
    assert_eq!(
        def.overlap_quadtree_coincident_sq().to_bits(),
        1e-12_f64.to_bits()
    );
    assert_eq!(def.seed(), 42);

    let mut cfg = ForceAtlas2Config::new()
        .with_default_max_displacement_base(30.0)
        .with_coulomb_eps_sq(1e-5)
        .with_min_speed(1e-3)
        .with_overlap_dprime_min(1e-5)
        .with_overlap_repulsion_k(50.0)
        .with_overlap_quadtree_max_depth(64)
        .with_overlap_quadtree_coincident_sq(1e-10);
    cfg.validate().unwrap();

    cfg.set_iterations(40)
        .unwrap()
        .set_linlog_mode(true)
        .unwrap()
        .set_strong_gravity(true)
        .unwrap()
        .set_gravity(0.5)
        .unwrap()
        .set_scaling_ratio(1.5)
        .unwrap()
        .set_edge_weight_influence(0.5)
        .unwrap()
        .set_outbound_attraction_distribution(true)
        .unwrap()
        .set_jitter_tolerance(2.0)
        .unwrap()
        .set_max_displacement(Some(20.0))
        .unwrap()
        .set_prevent_overlap(true)
        .unwrap()
        .set_default_node_radius(0.5)
        .unwrap()
        .set_default_max_displacement_base(25.0)
        .unwrap()
        .set_coulomb_eps_sq(1e-4)
        .unwrap()
        .set_min_speed(0.5)
        .unwrap()
        .set_overlap_dprime_min(1e-4)
        .unwrap()
        .set_overlap_repulsion_k(20.0)
        .unwrap()
        .set_overlap_quadtree_max_depth(48)
        .unwrap()
        .set_overlap_quadtree_coincident_sq(0.0)
        .unwrap()
        .set_seed(77)
        .unwrap();

    let snapshot = cfg.clone();
    assert!(cfg.set_gravity(-1.0).is_err());
    assert_eq!(cfg, snapshot);
    assert!(cfg.set_scaling_ratio(-0.1).is_err());
    assert_eq!(cfg, snapshot);
    assert!(cfg.set_edge_weight_influence(-0.1).is_err());
    assert_eq!(cfg, snapshot);
    assert!(cfg.set_jitter_tolerance(0.0).is_err());
    assert_eq!(cfg, snapshot);
    // Clamp ordering: min_speed <= 10.0 * jitter_tolerance.max(1.0)
    assert!(cfg.set_min_speed(25.0).is_err());
    assert_eq!(cfg, snapshot);
    assert!(cfg.set_min_speed(0.0).is_err());
    assert_eq!(cfg, snapshot);
    assert!(cfg.set_max_displacement(Some(0.0)).is_err());
    assert_eq!(cfg, snapshot);
    assert!(cfg.set_default_node_radius(-1.0).is_err());
    assert_eq!(cfg, snapshot);
    assert!(cfg.set_default_max_displacement_base(0.0).is_err());
    assert_eq!(cfg, snapshot);
    assert!(cfg.set_coulomb_eps_sq(0.0).is_err());
    assert_eq!(cfg, snapshot);
    assert!(cfg.set_overlap_dprime_min(0.0).is_err());
    assert_eq!(cfg, snapshot);
    assert!(cfg.set_overlap_repulsion_k(-1.0).is_err());
    assert_eq!(cfg, snapshot);
    assert!(cfg.set_overlap_quadtree_max_depth(0).is_err());
    assert_eq!(cfg, snapshot);
    assert!(cfg.set_overlap_quadtree_max_depth(usize::MAX).is_err());
    assert_eq!(cfg, snapshot);
    assert!(cfg.set_overlap_quadtree_coincident_sq(-1e-12).is_err());
    assert_eq!(cfg, snapshot);

    // Ensure jitter_tolerance shrink cannot violate min_speed <= 10.0 * jt.max(1.0).
    let mut cfg2 = ForceAtlas2Config::new().with_min_speed(15.0);
    assert!(cfg2.validate().is_err());
    cfg2.set_jitter_tolerance(2.0).unwrap();
    cfg2.validate().unwrap();
    assert!(cfg2.set_jitter_tolerance(0.5).is_err());

    let g = Graph::<()>::from_unweighted_edges(4, &[(0, 1), (1, 2), (2, 3)], false, false).unwrap();
    let mut layout = Layout2d::from_xy(vec![0.0, 0.1, 0.2, 0.3], vec![0.0; 4]).unwrap();
    let mut solver = ForceAtlas2Solver::<Layout2d<f64>>::new(&g, cfg.clone()).unwrap();
    assert_eq!(solver.config(), &cfg);
    assert_eq!(solver.run(&mut layout).unwrap(), SolverStatus::Completed);
    assert!(layout.is_all_finite());
}

#[test]
fn test_overlap_quadtree_deep_depth_zero_panic() {
    // Exceeds legacy [0u32; 128] fixed stack depth via exponential coordinate nesting.
    let mut qt = OverlapQuadtree::default();
    qt.set_max_depth(128).unwrap();
    qt.set_coincident_dist_sq(0.0).unwrap();
    qt.set_dprime_min(1e-6).unwrap();
    qt.set_repulsion_k(100.0).unwrap();

    let n = 80;
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    for i in 0..n {
        let v = (0.5_f64).powi(i as i32);
        xs.push(v);
        ys.push(v);
    }
    let masses = vec![1.0; n];
    let radii = vec![0.01; n];
    let mut fx = vec![0.0; n];
    let mut fy = vec![0.0; n];
    qt.build(&xs, &ys, &masses, &radii);
    qt.accumulate_repulsion(
        &xs,
        &ys,
        &masses,
        &radii,
        0.5,
        2.0,
        42,
        0,
        egraph_core::ForceBufferMut::Soa2d {
            x: &mut fx,
            y: &mut fy,
        },
    )
    .unwrap();
    assert!(fx.iter().all(|v| v.is_finite()));
    assert!(fy.iter().all(|v| v.is_finite()));
}

use egraph_core::{
    CoreError, EdgePolylines, Graph, IterativeSolver, Layout2d, Layout3d, LayoutNd, SolverStatus,
};

use super::*;

#[test]
fn test_fdeb_config_builders_and_validation() {
    let cfg = FdebConfig::new()
        .with_cycles(4)
        .with_s0(0.2)
        .with_steps_per_cycle(15)
        .with_s_step(0.6)
        .with_i_step(0.75)
        .with_spring_k(0.05)
        .with_minimum_edge_compatibility(0.4);
    assert_eq!(cfg.cycles, 4);
    assert_eq!(cfg.s0, 0.2);
    assert_eq!(cfg.steps_per_cycle, 15);
    assert_eq!(cfg.s_step, 0.6);
    assert_eq!(cfg.i_step, 0.75);
    assert_eq!(cfg.spring_k, 0.05);
    assert_eq!(cfg.minimum_edge_compatibility, 0.4);
    cfg.validate().unwrap();

    assert!(matches!(
        FdebConfig::new().with_cycles(30).validate(),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        FdebConfig::new()
            .with_minimum_edge_compatibility(1.2)
            .validate(),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        FdebConfig::new().with_s0(-0.1).validate(),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        FdebConfig::new().with_spring_k(f64::NAN).validate(),
        Err(CoreError::NonFiniteValue { .. })
    ));
}

#[test]
fn test_fdeb_config_r1_accessors_defaults_and_rollback() {
    let def = FdebConfig::default();
    assert_eq!(def.cycles(), 6);
    assert_eq!(def.s0().to_bits(), 0.1_f64.to_bits());
    assert_eq!(def.steps_per_cycle(), 90);
    assert_eq!(def.s_step().to_bits(), 0.5_f64.to_bits());
    assert_eq!(def.i_step().to_bits(), (2.0_f64 / 3.0).to_bits());
    assert_eq!(def.spring_k().to_bits(), 0.1_f64.to_bits());
    assert_eq!(
        def.minimum_edge_compatibility().to_bits(),
        0.6_f64.to_bits()
    );
    assert_eq!(def.min_edge_len().to_bits(), 1e-12_f64.to_bits());
    assert_eq!(def.min_seg_dist().to_bits(), 1e-12_f64.to_bits());
    assert_eq!(def.max_spring_alpha_kp().to_bits(), 0.45_f64.to_bits());
    def.validate().unwrap();

    let mut cfg = FdebConfig::new()
        .with_min_edge_len(1e-9)
        .with_min_seg_dist(1e-8)
        .with_max_spring_alpha_kp(0.25);
    assert_eq!(cfg.min_edge_len(), 1e-9);
    assert_eq!(cfg.min_seg_dist(), 1e-8);
    assert_eq!(cfg.max_spring_alpha_kp(), 0.25);
    cfg.validate().unwrap();

    // Valid setter chain updates and returns &mut Self.
    cfg.set_cycles(5)
        .unwrap()
        .set_s0(0.15)
        .unwrap()
        .set_steps_per_cycle(40)
        .unwrap()
        .set_s_step(0.4)
        .unwrap()
        .set_i_step(0.5)
        .unwrap()
        .set_spring_k(0.2)
        .unwrap()
        .set_minimum_edge_compatibility(0.7)
        .unwrap()
        .set_min_edge_len(1e-10)
        .unwrap()
        .set_min_seg_dist(1e-11)
        .unwrap()
        .set_max_spring_alpha_kp(0.35)
        .unwrap();

    let snapshot = cfg.clone();

    // Invalid setters must fail and leave cfg unchanged (save-and-rollback).
    assert!(cfg.set_cycles(30).is_err());
    assert_eq!(cfg, snapshot);
    assert!(cfg.set_s0(-1.0).is_err());
    assert_eq!(cfg, snapshot);
    assert!(cfg.set_s_step(f64::NAN).is_err());
    assert_eq!(cfg, snapshot);
    assert!(cfg.set_i_step(f64::INFINITY).is_err());
    assert_eq!(cfg, snapshot);
    assert!(cfg.set_spring_k(-0.1).is_err());
    assert_eq!(cfg, snapshot);
    assert!(cfg.set_minimum_edge_compatibility(1.5).is_err());
    assert_eq!(cfg, snapshot);
    assert!(cfg.set_min_edge_len(0.0).is_err());
    assert_eq!(cfg, snapshot);
    assert!(cfg.set_min_edge_len(f64::NAN).is_err());
    assert_eq!(cfg, snapshot);
    assert!(cfg.set_min_seg_dist(0.0).is_err());
    assert_eq!(cfg, snapshot);
    assert!(cfg.set_min_seg_dist(-1e-12).is_err());
    assert_eq!(cfg, snapshot);
    assert!(cfg.set_max_spring_alpha_kp(0.0).is_err());
    assert_eq!(cfg, snapshot);
    assert!(cfg.set_max_spring_alpha_kp(f64::INFINITY).is_err());
    assert_eq!(cfg, snapshot);

    // Confirm solver exposes .config() matching provided configuration.
    let g = Graph::<()>::from_unweighted_edges(4, &[(0, 1), (2, 3)], false, false).unwrap();
    let layout = Layout2d::from_xy(vec![0.0, 1.0, 0.0, 1.0], vec![0.0, 0.0, 0.1, 0.1]).unwrap();
    let poly = EdgePolylines::straight_line_from_graph(&g, &layout).unwrap();
    let solver = FdebSolver::new(&poly, cfg.clone()).unwrap();
    assert_eq!(solver.config(), &cfg);
}

#[test]
fn test_fdeb_short_edge_and_dense_bundle_stability_caps() {
    // 1. Short compatible edges where naive alpha * kp = 0.5 * 1.0 / (1 * 1e-3) = 500.0 >> 0.5.
    let g_short = Graph::<()>::from_unweighted_edges(4, &[(0, 1), (2, 3)], false, false).unwrap();
    let layout_short = Layout2d::from_xy(
        vec![0.0_f64, 1e-3, 0.0, 1e-3],
        vec![0.0_f64, 0.0, 2e-4, 2e-4],
    )
    .unwrap();
    let mut poly_short = EdgePolylines::straight_line_from_graph(&g_short, &layout_short).unwrap();
    let cfg_short = FdebConfig::new()
        .with_cycles(3)
        .with_s0(0.5)
        .with_steps_per_cycle(20)
        .with_spring_k(1.0)
        .with_minimum_edge_compatibility(0.5);
    let mut solver_short = FdebSolver::new(&poly_short, cfg_short).unwrap();
    solver_short.run(&mut poly_short).unwrap();
    for (&x, &y) in poly_short
        .points()
        .x()
        .iter()
        .zip(poly_short.points().y().iter())
    {
        assert!(x.is_finite() && y.is_finite());
        assert!(
            (-1e-3..=2e-3).contains(&x),
            "short edge x out of bounds: {x}"
        );
        assert!(
            (-1e-3..=2e-3).contains(&y),
            "short edge y out of bounds: {y}"
        );
    }

    // 2. Dense bundle of 50 parallel short edges: single-step displacement must not exceed
    // ep.length / (num_mid + 1).
    let num_edges = 50usize;
    let edges: Vec<(u32, u32)> = (0..num_edges)
        .map(|i| ((2 * i) as u32, (2 * i + 1) as u32))
        .collect();
    let g_dense = Graph::<()>::from_unweighted_edges(num_edges * 2, &edges, false, false).unwrap();
    let mut xs = Vec::with_capacity(num_edges * 2);
    let mut ys = Vec::with_capacity(num_edges * 2);
    for i in 0..num_edges {
        let y_off = (i as f64) * 1e-4;
        xs.push(0.0);
        ys.push(y_off);
        xs.push(1e-2);
        ys.push(y_off);
    }
    let layout_dense = Layout2d::from_xy(xs, ys).unwrap();
    let mut poly_dense = EdgePolylines::straight_line_from_graph(&g_dense, &layout_dense).unwrap();
    let cfg_dense = FdebConfig::new()
        .with_cycles(3)
        .with_s0(1.0)
        .with_steps_per_cycle(15)
        .with_spring_k(1.0)
        .with_minimum_edge_compatibility(0.5);
    let mut solver_dense = FdebSolver::new(&poly_dense, cfg_dense).unwrap();
    solver_dense.step(&mut poly_dense).unwrap();
    let pts_per_edge = (poly_dense.edge_offsets()[1] - poly_dense.edge_offsets()[0]) as usize;
    let max_disp = 1e-2 / ((pts_per_edge - 1) as f64);
    for e in 0..num_edges {
        let y_base = (e as f64) * 1e-4;
        let start = poly_dense.edge_offsets()[e] as usize;
        let mid_y = poly_dense.points().y()[start + 1];
        assert!(mid_y.is_finite());
        assert!(
            (mid_y - y_base).abs() <= max_disp + 1e-12,
            "dense bundle midpoint moved {} > max_disp {max_disp}",
            (mid_y - y_base).abs()
        );
    }
    solver_dense.run(&mut poly_dense).unwrap();
    for (&x, &y) in poly_dense
        .points()
        .x()
        .iter()
        .zip(poly_dense.points().y().iter())
    {
        assert!(x.is_finite() && y.is_finite());
        assert!((-1e-2..=2e-2).contains(&x));
        assert!((-1e-2..=2e-2).contains(&y));
    }
}

#[test]
fn test_fdeb_numerical_breakdown_transitions_to_failed_without_corrupting_target() {
    // 1. f32 overflow test: finite in f64 during init and step, overflows f32 on writeback.
    let pts32 = Layout2d::from_xy(
        vec![3.0e38_f32, 3.0e38_f32, 3.1e38_f32, 3.1e38_f32],
        vec![-3.0e38_f32, 3.0e38_f32, -3.0e38_f32, 3.0e38_f32],
    )
    .unwrap();
    let mut poly32 = EdgePolylines::from_parts(&[0, 2, 4], pts32).unwrap();
    let original32 = poly32.clone();
    let cfg32 = FdebConfig::new()
        .with_cycles(2)
        .with_s0(1.0e38)
        .with_steps_per_cycle(4)
        .with_minimum_edge_compatibility(0.0);
    let mut solver32 = FdebSolver::new(&poly32, cfg32).unwrap();
    let res32 = solver32.step(&mut poly32);
    assert!(matches!(res32, Err(CoreError::NumericalBreakdown(_))));
    assert_eq!(solver32.status(), SolverStatus::Failed);
    assert!(solver32.status().is_failed());
    assert!(solver32.is_finished());
    assert_eq!(solver32.iteration(), 0);
    assert_eq!(poly32, original32);
    assert_eq!(solver32.step(&mut poly32).unwrap(), SolverStatus::Failed);

    // 2. f64 velocity overflow test: four close parallel edges with s0 = 1e308 overflow
    // velocity accumulation cleanly to NumericalBreakdown and SolverStatus::Failed.
    let pts64 = Layout2d::from_xy(
        vec![0.0_f64, 10.0, 0.0, 10.0, 0.0, 10.0, 0.0, 10.0],
        vec![0.0_f64, 0.0, 0.01, 0.01, 0.02, 0.02, 0.03, 0.03],
    )
    .unwrap();
    let mut poly64 = EdgePolylines::from_parts(&[0, 2, 4, 6, 8], pts64).unwrap();
    let original64 = poly64.clone();
    let cfg64 = FdebConfig::new()
        .with_cycles(2)
        .with_s0(1.0e308)
        .with_steps_per_cycle(5)
        .with_minimum_edge_compatibility(0.0);
    let mut solver64 = FdebSolver::new(&poly64, cfg64).unwrap();
    let res64 = solver64.run(&mut poly64);
    assert!(matches!(res64, Err(CoreError::NumericalBreakdown(_))));
    assert_eq!(solver64.status(), SolverStatus::Failed);
    assert_eq!(poly64, original64);
    assert_eq!(solver64.step(&mut poly64).unwrap(), SolverStatus::Failed);

    // 3D Layout3d constructor & basic compatibility check.
    let pts3 = Layout3d::from_xyz(
        vec![0.0, 1.0, 0.0, 1.0],
        vec![0.0, 0.0, 0.1, 0.1],
        vec![0.0, 0.0, 0.1, 0.1],
    )
    .unwrap();
    let poly3 = EdgePolylines::from_parts(&[0, 2, 4], pts3).unwrap();
    let s3 = FdebSolver::new(&poly3, FdebConfig::new()).unwrap();
    assert_eq!(s3.dims(), 3);
    assert_eq!(s3.num_compatible_pairs(), 1);

    // LayoutNd constructor check.
    let pts4 = LayoutNd::from_flat(
        4,
        4,
        &[
            0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 1.0, 0.1, 0.0, 0.0,
        ],
    )
    .unwrap();
    let poly4 = EdgePolylines::from_parts(&[0, 2, 4], pts4).unwrap();
    let s4 = FdebSolver::new(&poly4, FdebConfig::new()).unwrap();
    assert_eq!(s4.dims(), 4);
    assert_eq!(s4.num_compatible_pairs(), 1);
}

#[test]
fn test_fdeb_t47_distance_softened_eliminates_period2_chattering_and_p_collapse() {
    // 1. T47.2 witness: two close parallel edges (D = 0.05 < alpha * C_e = 0.1) under
    // DistanceSoftened must converge smoothly without period-2 limit-cycle chattering.
    let pts = Layout2d::from_xy(
        vec![0.0_f64, 2.0, 0.0, 2.0],
        vec![-0.025, -0.025, 0.025, 0.025],
    )
    .unwrap();
    let mut poly_soft = EdgePolylines::from_parts(&[0, 2, 4], pts).unwrap();
    let cfg_soft = FdebConfig::new()
        .with_cycles(1)
        .with_s0(0.1)
        .with_steps_per_cycle(30)
        .with_spring_k(0.1)
        .with_minimum_edge_compatibility(0.0)
        .with_electrostatic_policy(FdebElectrostaticPolicy::DistanceSoftened);
    assert_eq!(
        cfg_soft.electrostatic_policy(),
        FdebElectrostaticPolicy::DistanceSoftened
    );
    let mut s_soft = FdebSolver::new(&poly_soft, cfg_soft).unwrap();
    let mut mids = Vec::new();
    for _ in 0..30 {
        s_soft.step(&mut poly_soft).unwrap();
        mids.push(poly_soft.points().y()[1]);
    }
    let last_osc = (mids[29] - mids[28]).abs();
    assert!(
        last_osc < 1e-6,
        "expected period-2 chattering eliminated under DistanceSoftened, last_osc={last_osc}"
    );

    // 2. T47.1 continuous spring + force scaling avoids O(P^-3) collapse across P=1..31.
    let mut y_mids = Vec::new();
    for sub in [0usize, 4] {
        let base_pts =
            Layout2d::from_xy(vec![0.0_f64, 10.0, 0.0, 10.0], vec![0.0_f64, 0.0, 0.3, 0.3])
                .unwrap();
        let mut poly = EdgePolylines::from_parts(&[0, 2, 4], base_pts)
            .unwrap()
            .with_subdivisions(sub)
            .unwrap();
        let cfg = FdebConfig::new()
            .with_cycles(1)
            .with_s0(0.05)
            .with_steps_per_cycle(150)
            .with_spring_k(0.5)
            .with_minimum_edge_compatibility(0.5)
            .with_electrostatic_policy(FdebElectrostaticPolicy::DistanceSoftened);
        let mut solver = FdebSolver::new(&poly, cfg).unwrap();
        solver.run(&mut poly).unwrap();
        let off = poly.edge_offsets();
        let mid0 = (off[0] as usize + off[1] as usize) / 2;
        y_mids.push(poly.points().y()[mid0]);
    }
    // Under O(P^-3) collapse, sub=4 (P=31) would drift wildly vs sub=0 (P=1); continuous
    // elasticity keeps both bounded near the equilibrium bundle.
    assert!((y_mids[0] - y_mids[1]).abs() < 0.15, "y_mids={y_mids:?}");
}

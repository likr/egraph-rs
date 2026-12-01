#![cfg(feature = "baselines")]

use egraph_core::{CoreError, Graph, IterativeSolver, Layout2d, LayoutGenerator, SolverStatus};
use egraph_layout_composite::{
    CompoundHierarchy, CompoundNodeBounds, FcoseConfig, FcoseConstraints, FcoseDraftGenerator,
    FcoseQuality, FcoseSolver,
};

#[test]
fn fcose_constraints_fail_fast_validation() {
    // Hierarchy: node 4 is parent of 0,1; node 5 is an EMPTY compound node; nodes 2,3 at root.
    let g = Graph::<()>::from_unweighted_edges(6, &[(0, 1), (1, 2), (2, 3)], false, false)
        .expect("graph");
    let parents = [Some(4), Some(4), None, None, None, None];
    let flags = [false, false, false, false, true, true];
    let h = CompoundHierarchy::with_compound_flags(&g, &parents, &flags).expect("h");

    // Reject compound node targets (non-empty 4 and empty 5).
    assert!(matches!(
        FcoseConstraints::new().add_fixed(4, 0.0, 0.0).validate(&h),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        FcoseConstraints::new().add_fixed(5, 0.0, 0.0).validate(&h),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        FcoseConstraints::<f64>::new()
            .add_horizontal_alignment(&[0, 5])
            .validate(&h),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        FcoseConstraints::new()
            .add_relative_horizontal(0, 4, 20.0)
            .validate(&h),
        Err(CoreError::InvalidInput(_))
    ));

    // Reject OOB, non-finite, non-positive gaps.
    assert!(matches!(
        FcoseConstraints::new().add_fixed(10, 0.0, 0.0).validate(&h),
        Err(CoreError::IndexOutOfBounds { .. })
    ));
    assert!(matches!(
        FcoseConstraints::new()
            .add_fixed(0, f64::NAN, 0.0)
            .validate(&h),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert!(matches!(
        FcoseConstraints::new()
            .add_relative_horizontal(0, 1, 0.0)
            .validate(&h),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        FcoseConstraints::new()
            .add_relative_vertical(0, 1, -5.0)
            .validate(&h),
        Err(CoreError::InvalidInput(_))
    ));

    // Conflicting fixed targets on same node & conflicting fixed coords in alignment.
    assert!(matches!(
        FcoseConstraints::new()
            .add_fixed(0, 1.0, 2.0)
            .add_fixed(0, 1.0, 3.0)
            .validate(&h),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        FcoseConstraints::new()
            .add_fixed(0, 0.0, 10.0)
            .add_fixed(1, 50.0, 20.0)
            .add_horizontal_alignment(&[0, 1])
            .validate(&h),
        Err(CoreError::InvalidInput(_))
    ));

    // Alignment-collapsed cycle in D^h: 0 < 1, 2 < 3, vertical_align(1, 2) & vertical_align(3, 0).
    assert!(matches!(
        FcoseConstraints::new()
            .add_relative_horizontal(0, 1, 20.0)
            .add_relative_horizontal(2, 3, 20.0)
            .add_vertical_alignment(&[1, 2])
            .add_vertical_alignment(&[3, 0])
            .validate(&h),
        Err(CoreError::InvalidInput(_))
    ));

    // Infeasible fixed-to-fixed DAG path: x[0]=0 -> x[1] >= 50 -> x[2] >= 100, but x[2]=80.
    assert!(matches!(
        FcoseConstraints::new()
            .add_fixed(0, 0.0, 0.0)
            .add_fixed(2, 80.0, 0.0)
            .add_relative_horizontal(0, 1, 50.0)
            .add_relative_horizontal(1, 2, 50.0)
            .validate(&h),
        Err(CoreError::InvalidInput(_))
    ));
}

#[test]
fn fcose_spectral_draft_scales_to_ideal_edge_length() {
    // Disconnected graph with a compound node + empty compound node to exercise delegation + bridging.
    let g = Graph::<()>::from_unweighted_edges(
        8,
        &[(0, 1), (1, 2), (2, 0), (3, 4), (4, 6)],
        false,
        false,
    )
    .expect("g");
    // 6 is compound parent of 0,1,2; 7 is empty compound node; 3,4,5 at root (5 isolated).
    let parents = [Some(6), Some(6), Some(6), None, None, None, None, None];
    let flags = [false, false, false, false, false, false, true, true];
    let h = CompoundHierarchy::with_compound_flags(&g, &parents, &flags).expect("h");
    let bounds = CompoundNodeBounds::uniform(8, 20.0, 20.0).unwrap();
    let cfg = FcoseConfig::<f64>::new()
        .with_ideal_edge_length(80.0)
        .with_seed(11);

    let mut generator =
        FcoseDraftGenerator::new(&g, h, bounds, FcoseConstraints::new(), cfg).expect("draft gen");
    let draft = generator.generate().expect("generate");
    assert_eq!(draft.len(), 8);
    assert!(draft.validate_finite().is_ok());

    // Real edges in G_simple correspond to (0,1), (1,2), (2,0), (3,4), (4,0/1/2 delegated).
    // Mean edge length should be near ideal_edge_length (80.0), not PivotMds unit scale (~1.0).
    let real_simple_edges = [(0usize, 1usize), (1, 2), (2, 0), (3, 4), (4, 0)];
    let mean_len: f64 = real_simple_edges
        .iter()
        .map(|&(u, v)| (draft.x()[v] - draft.x()[u]).hypot(draft.y()[v] - draft.y()[u]))
        .sum::<f64>()
        / (real_simple_edges.len() as f64);
    assert!(
        mean_len > 30.0 && mean_len < 200.0,
        "draft mean edge length {mean_len} should be scaled to ~80.0"
    );
}

#[test]
fn fcose_procrustes_tiers_and_per_step_constraints() {
    let g = Graph::<()>::from_unweighted_edges(
        6,
        &[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 5)],
        false,
        false,
    )
    .expect("cycle");
    let h = CompoundHierarchy::flat(&g);
    let b = CompoundNodeBounds::uniform(6, 20.0, 20.0).unwrap();

    // Tier 1 (|C^f| >= 2) + alignment + relative.
    let c1 = FcoseConstraints::new()
        .add_fixed(0, -100.0, 0.0)
        .add_fixed(3, 100.0, 0.0)
        .add_horizontal_alignment(&[0, 1, 2])
        .add_relative_horizontal(1, 2, 40.0)
        .add_relative_vertical(2, 4, 30.0);

    let mut solver1 = FcoseSolver::<f64>::new(
        &g,
        h.clone(),
        b.clone(),
        c1,
        FcoseConfig::new().with_seed(5),
    )
    .expect("solver1");
    let mut l1 = Layout2d::<f64>::zeros(6);

    for _ in 0..30 {
        let st = solver1.step(&mut l1).expect("step");
        assert!((l1.x()[0] - (-100.0)).abs() < 1e-9);
        assert!((l1.y()[0] - 0.0).abs() < 1e-9);
        assert!((l1.x()[3] - 100.0).abs() < 1e-9);
        assert!((l1.y()[3] - 0.0).abs() < 1e-9);
        assert!((l1.y()[1] - l1.y()[0]).abs() < 1e-9);
        assert!((l1.y()[2] - l1.y()[0]).abs() < 1e-9);
        assert!(l1.x()[2] - l1.x()[1] >= 40.0 - 1e-9);
        assert!(l1.y()[4] - l1.y()[2] >= 30.0 - 1e-9);
        if st.is_finished() {
            break;
        }
    }

    // Tier 2 (|C^f| == 1 && |C^a| > 0 && |C^r| > 0).
    let c2 = FcoseConstraints::new()
        .add_fixed(0, 10.0, 20.0)
        .add_vertical_alignment(&[1, 2])
        .add_relative_horizontal(0, 1, 50.0)
        .add_relative_vertical(1, 2, 35.0);
    let mut solver2 = FcoseSolver::<f64>::new(
        &g,
        h.clone(),
        b.clone(),
        c2,
        FcoseConfig::new().with_seed(3),
    )
    .expect("solver2");
    let mut l2 = Layout2d::<f64>::zeros(6);
    for _ in 0..20 {
        solver2.step(&mut l2).expect("step2");
        assert!((l2.x()[0] - 10.0).abs() < 1e-9);
        assert!((l2.y()[0] - 20.0).abs() < 1e-9);
        assert!((l2.x()[1] - l2.x()[2]).abs() < 1e-9);
        assert!(l2.x()[1] - l2.x()[0] >= 50.0 - 1e-9);
        assert!(l2.y()[2] - l2.y()[1] >= 35.0 - 1e-9);
    }

    // Tier 3 (|C^f| == 0 && |C^a| == 0 && |C^r| > 0) including WCC < |V(D)|/2 case.
    let c3 = FcoseConstraints::new()
        .add_relative_horizontal(0, 1, 45.0)
        .add_relative_horizontal(2, 3, 45.0)
        .add_relative_horizontal(4, 5, 45.0);
    let mut solver3 =
        FcoseSolver::<f64>::new(&g, h, b, c3, FcoseConfig::new().with_seed(4)).expect("solver3");
    let mut l3 = Layout2d::<f64>::zeros(6);
    for _ in 0..15 {
        solver3.step(&mut l3).expect("step3");
        assert!(l3.x()[1] - l3.x()[0] >= 45.0 - 1e-9);
        assert!(l3.x()[3] - l3.x()[2] >= 45.0 - 1e-9);
        assert!(l3.x()[5] - l3.x()[4] >= 45.0 - 1e-9);
    }
}

#[test]
fn fcose_incremental_projection_proof_quality_and_edge_cases() {
    let g =
        Graph::<()>::from_unweighted_edges(5, &[(0, 1), (1, 2), (2, 3)], false, false).expect("g");
    let parents = [Some(4), Some(4), None, None, None];
    let h = CompoundHierarchy::new(&g, &parents).expect("h");
    let b = CompoundNodeBounds::uniform(5, 20.0, 20.0)
        .unwrap()
        .with_padding(10.0);

    let constraints = FcoseConstraints::new()
        .add_fixed(0, 0.0, 0.0)
        .add_horizontal_alignment(&[0, 1])
        .add_relative_horizontal(1, 2, 60.0);

    // use_spectral_init == false projects onto caller target on first step.
    let cfg = FcoseConfig::from_quality(FcoseQuality::Proof)
        .with_use_spectral_init(false)
        .with_max_iterations(25);
    assert_eq!(cfg.max_iterations, 25);
    assert_eq!(
        FcoseConfig::<f64>::from_quality(FcoseQuality::Proof).max_iterations,
        4000
    );

    let mut solver = FcoseSolver::<f64>::new(&g, h.clone(), b.clone(), constraints.clone(), cfg)
        .expect("solver");
    // Caller layout starts violating all constraints.
    let mut layout = Layout2d::from_xy(
        vec![500.0, 400.0, -300.0, 10.0, 0.0],
        vec![99.0, -77.0, 10.0, 20.0, 0.0],
    )
    .unwrap();
    solver.step(&mut layout).expect("step 1");
    assert!((layout.x()[0] - 0.0).abs() < 1e-9);
    assert!((layout.y()[0] - 0.0).abs() < 1e-9);
    assert!((layout.y()[1] - 0.0).abs() < 1e-9);
    assert!(layout.x()[2] - layout.x()[1] >= 60.0 - 1e-9);
    // Compound containment holds even with fixed child 0.
    let rects = solver.compound_bounds();
    assert!(rects[4].min_x() <= rects[0].min_x() - 10.0 + 1e-9);
    assert!(rects[4].max_x() >= rects[1].max_x() + 10.0 - 1e-9);

    // max_iterations == 0 rejected fail-fast.
    assert!(matches!(
        FcoseSolver::<f64>::new(
            &g,
            h.clone(),
            b.clone(),
            constraints.clone(),
            FcoseConfig::new().with_max_iterations(0)
        ),
        Err(CoreError::InvalidInput(_))
    ));

    // run_steps(target, 0) pre-validation.
    let mut wrong_len = Layout2d::<f64>::zeros(2);
    assert!(matches!(
        solver.run_steps(&mut wrong_len, 0),
        Err(CoreError::DimensionMismatch { .. })
    ));

    // f32 N=0 / N=1
    let g0 = Graph::<()>::from_unweighted_edges(0, &[], false, false).unwrap();
    let mut s0 = FcoseSolver::<f32>::new(
        &g0,
        CompoundHierarchy::flat(&g0),
        CompoundNodeBounds::uniform(0, 10.0, 10.0).unwrap(),
        FcoseConstraints::new(),
        FcoseConfig::new(),
    )
    .unwrap();
    let mut l0 = Layout2d::<f32>::zeros(0);
    assert_eq!(s0.run(&mut l0).unwrap(), SolverStatus::Converged);

    let g1 = Graph::<()>::from_unweighted_edges(1, &[], false, false).unwrap();
    let mut s1 = FcoseSolver::<f32>::new(
        &g1,
        CompoundHierarchy::flat(&g1),
        CompoundNodeBounds::uniform(1, 10.0, 10.0).unwrap(),
        FcoseConstraints::new().add_fixed(0, 42.0, -7.0),
        FcoseConfig::new(),
    )
    .unwrap();
    let mut l1 = Layout2d::<f32>::zeros(1);
    assert_eq!(s1.run(&mut l1).unwrap(), SolverStatus::Converged);
    assert!((l1.x()[0] - 42.0).abs() < 1e-5);
    assert!((l1.y()[0] - (-7.0)).abs() < 1e-5);
}

#[test]
fn fcose_determinism_and_step_vs_run_parity() {
    let g = Graph::<()>::from_unweighted_edges(
        8,
        &[
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),
            (2, 4),
        ],
        false,
        false,
    )
    .expect("g");
    let h = CompoundHierarchy::flat(&g);
    let b = CompoundNodeBounds::uniform(8, 25.0, 25.0).unwrap();
    let c = FcoseConstraints::new()
        .add_fixed(0, 0.0, 0.0)
        .add_fixed(4, 150.0, 0.0)
        .add_horizontal_alignment(&[0, 2])
        .add_relative_horizontal(0, 1, 30.0)
        .add_relative_vertical(4, 5, 30.0);
    let cfg = FcoseConfig::new().with_seed(123).with_max_iterations(120);

    let mut s_run = FcoseSolver::new(&g, h.clone(), b.clone(), c.clone(), cfg.clone()).unwrap();
    let mut s_step = FcoseSolver::new(&g, h, b, c, cfg).unwrap();
    let mut l_run = Layout2d::<f64>::zeros(8);
    let mut l_step = Layout2d::<f64>::zeros(8);

    let st_run = s_run.run(&mut l_run).unwrap();
    s_step.run_steps(&mut l_step, 50).unwrap();
    let st_step = s_step.run(&mut l_step).unwrap();

    assert_eq!(st_run, st_step);
    assert_eq!(l_run, l_step);
    assert_eq!(s_run.compound_bounds(), s_step.compound_bounds());
}

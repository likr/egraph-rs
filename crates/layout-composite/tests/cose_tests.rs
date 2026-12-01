#![cfg(feature = "baselines")]

use egraph_core::{CoreError, Graph, IterativeSolver, Layout2d, SolverStatus};
use egraph_layout_composite::{
    CompoundHierarchy, CompoundNodeBounds, CoseConfig, CosePhase, CoseRepulsionBackend, CoseSolver,
    augment_graph_with_cluster_parents,
};

#[test]
fn compound_hierarchy_constructors_and_validation() {
    // 3-level hierarchy: 0 -> 1 -> {2, 3}, plus empty compound 4 at root, simple 5 at root.
    let g = Graph::<f64>::from_edges(6, &[(2, 3), (3, 5), (4, 5), (2, 2)], None, false, true)
        .expect("graph");
    let parents = [None, Some(0), Some(1), Some(1), None, None];
    let flags = [true, true, false, false, true, false];
    let h = CompoundHierarchy::with_compound_flags(&g, &parents, &flags).expect("valid hierarchy");

    assert_eq!(h.num_nodes(), 6);
    assert_eq!(h.depth(0), 0);
    assert_eq!(h.depth(1), 1);
    assert_eq!(h.depth(2), 2);
    assert_eq!(h.depth(4), 0);
    assert!(h.is_compound(0));
    assert!(h.is_compound(1));
    assert!(h.is_compound(4));
    assert!(!h.is_compound(2));
    assert_eq!(h.children(None), &[0, 4, 5]);
    assert_eq!(h.children(Some(1)), &[2, 3]);
    assert!(h.children(Some(4)).is_empty());

    // Sentinel constructor & flat constructor.
    let sentinels = [u32::MAX, 0, 1, 1, u32::MAX, u32::MAX];
    let h2 = CompoundHierarchy::from_sentinel_slice(&g, &sentinels).expect("sentinel hierarchy");
    assert!(!h2.is_compound(4));
    let flat = CompoundHierarchy::flat(&g);
    assert_eq!(flat.children(None), &[0, 1, 2, 3, 4, 5]);

    // Dimension mismatch.
    assert!(matches!(
        CompoundHierarchy::new(&g, &[None, None]),
        Err(CoreError::DimensionMismatch { .. })
    ));
    // OOB parent.
    assert!(matches!(
        CompoundHierarchy::new(&g, &[Some(99), None, None, None, None, None]),
        Err(CoreError::IndexOutOfBounds { .. })
    ));
    // Self-parent.
    assert!(matches!(
        CompoundHierarchy::new(&g, &[Some(0), None, None, None, None, None]),
        Err(CoreError::InvalidInput(_))
    ));
    // Parent cycle.
    assert!(matches!(
        CompoundHierarchy::new(&g, &[Some(1), Some(0), None, None, None, None]),
        Err(CoreError::InvalidInput(_))
    ));
    // Parent marked non-compound.
    assert!(matches!(
        CompoundHierarchy::with_compound_flags(
            &g,
            &[None, Some(0), None, None, None, None],
            &[false; 6]
        ),
        Err(CoreError::InvalidInput(_))
    ));
    // Ancestor-descendant edge (0 is grandparent of 2).
    let bad_g = Graph::<()>::from_unweighted_edges(6, &[(0, 2)], true, false).expect("bad graph");
    assert!(matches!(
        CompoundHierarchy::with_compound_flags(&bad_g, &parents, &flags),
        Err(CoreError::InvalidInput(_))
    ));
}

#[test]
fn augment_graph_with_cluster_parents_creates_root_compounds() {
    let g = Graph::<()>::from_unweighted_edges(4, &[(0, 1), (1, 2), (2, 3)], false, false)
        .expect("graph");
    let (aug, parents) = augment_graph_with_cluster_parents(&g, &[10, 10, 20, 20]).expect("aug");
    assert_eq!(aug.num_nodes(), 6);
    assert_eq!(aug.num_edges(), 3);
    assert_eq!(
        parents,
        vec![Some(4), Some(4), Some(5), Some(5), None, None]
    );

    let h = CompoundHierarchy::new(&aug, &parents).expect("hierarchy");
    assert!(h.is_compound(4));
    assert!(h.is_compound(5));
    assert_eq!(h.children(Some(4)), &[0, 1]);
    assert_eq!(h.children(Some(5)), &[2, 3]);

    assert!(matches!(
        augment_graph_with_cluster_parents(&g, &[0, 1]),
        Err(CoreError::DimensionMismatch { .. })
    ));
}

#[test]
fn cose_containment_padding_and_determinism_f32_f64() {
    // 2 compounds (nodes 4, 5) with 2 children each, plus inter-graph edge (1, 2).
    let g = Graph::<f64>::from_edges(6, &[(0, 1), (2, 3), (1, 2)], None, false, false).expect("g");
    let parents = [Some(4), Some(4), Some(5), Some(5), None, None];
    let hierarchy = CompoundHierarchy::new(&g, &parents).expect("h");
    let widths = [20.0, 30.0, 25.0, 15.0, 30.0, 30.0];
    let heights = [20.0, 15.0, 25.0, 30.0, 30.0, 30.0];
    let bounds = CompoundNodeBounds::from_dimensions(&widths, &heights)
        .expect("bounds")
        .with_padding(12.0);
    let cfg = CoseConfig::new()
        .with_seed(77)
        .with_max_iterations(300)
        .with_repulsion_backend(CoseRepulsionBackend::Grid);

    let mut s1 = CoseSolver::<f64>::new(&g, hierarchy.clone(), bounds.clone(), cfg.clone())
        .expect("solver1");
    let mut s2 =
        CoseSolver::<f64>::new(&g, hierarchy.clone(), bounds.clone(), cfg).expect("solver2");
    let mut l1 = Layout2d::<f64>::zeros(6);
    let mut l2 = Layout2d::<f64>::zeros(6);
    s1.run(&mut l1).expect("run1");
    s2.run(&mut l2).expect("run2");
    assert_eq!(l1, l2);
    assert_eq!(s1.compound_bounds(), s2.compound_bounds());

    // Verify strict containment + padding on compound rects.
    let rects = s1.compound_bounds();
    for &(parent, child) in &[(4usize, 0usize), (4, 1), (5, 2), (5, 3)] {
        let pr = &rects[parent];
        let cr = &rects[child];
        assert!(pr.min_x() <= cr.min_x() - 12.0 + 1e-9);
        assert!(pr.max_x() >= cr.max_x() + 12.0 - 1e-9);
        assert!(pr.min_y() <= cr.min_y() - 12.0 + 1e-9);
        assert!(pr.max_y() >= cr.max_y() + 12.0 - 1e-9);
    }

    // f32 support.
    let bounds_f32 = CompoundNodeBounds::<f32>::uniform(6, 20.0, 20.0)
        .expect("bounds f32")
        .with_padding(8.0);
    let cfg_f32 = CoseConfig::<f32>::new()
        .with_seed(77)
        .with_max_iterations(150);
    let mut s_f32 = CoseSolver::<f32>::new(&g, hierarchy, bounds_f32, cfg_f32).expect("solver f32");
    let mut l_f32 = Layout2d::<f32>::zeros(6);
    let status = s_f32.run(&mut l_f32).expect("run f32");
    assert!(status.is_finished());
    assert!(l_f32.validate_finite().is_ok());
}

#[test]
fn cose_overlapping_siblings_push_apart_without_sign_inversion() {
    // Two disconnected overlapping siblings in incremental mode must separate (distance grows).
    let g = Graph::<()>::from_unweighted_edges(2, &[], false, false).expect("g");
    let h = CompoundHierarchy::flat(&g);
    let bounds = CompoundNodeBounds::uniform(2, 40.0, 40.0).expect("bounds");
    let cfg = CoseConfig::new()
        .with_incremental(true)
        .with_max_iterations(20)
        .with_repulsion_backend(CoseRepulsionBackend::Exact);
    let mut solver = CoseSolver::<f64>::new(&g, h, bounds, cfg).expect("solver");
    assert_eq!(solver.phase(), CosePhase::Polish);

    // Overlapping boxes separated by only 2.0 (box sum half-width = 40.0).
    let mut layout = Layout2d::from_xy(vec![-1.0, 1.0], vec![0.0, 0.0]).expect("layout");
    solver.run(&mut layout).expect("run");
    assert!(layout.x()[0] < -1.0, "node 0 should move left");
    assert!(layout.x()[1] > 1.0, "node 1 should move right");
}

#[test]
fn cose_tree_peeling_early_termination_in_phase1_places_all_leaves() {
    // Cycle (0-1-2) with a 2-level degree-1 leaf chain (0-3-4).
    let g = Graph::<()>::from_unweighted_edges(
        5,
        &[(0, 1), (1, 2), (2, 0), (0, 3), (3, 4)],
        false,
        false,
    )
    .expect("g");
    let h = CompoundHierarchy::flat(&g);
    let bounds = CompoundNodeBounds::uniform(5, 20.0, 20.0).expect("bounds");
    // Tiny max_iterations forces completion while still in Phase 1 (Skeleton).
    let cfg = CoseConfig::new().with_seed(9).with_max_iterations(3);
    let mut solver = CoseSolver::<f64>::new(&g, h, bounds, cfg).expect("solver");
    assert_eq!(solver.phase(), CosePhase::Skeleton);

    let mut layout = Layout2d::<f64>::zeros(5);
    let status = solver.run(&mut layout).expect("run");
    assert_eq!(status, SolverStatus::Completed);
    assert_eq!(solver.phase(), CosePhase::Skeleton);
    assert!(layout.validate_finite().is_ok());

    // Leaf 3 must be near 0 (~ideal_edge_length = 50), and leaf 4 near 3 (~50).
    let d03 = (layout.x()[3] - layout.x()[0]).hypot(layout.y()[3] - layout.y()[0]);
    let d34 = (layout.x()[4] - layout.x()[3]).hypot(layout.y()[4] - layout.y()[3]);
    assert!((d03 - 50.0).abs() < 1e-6, "d03={d03}");
    assert!((d34 - 50.0).abs() < 1e-6, "d34={d34}");
}

#[test]
fn cose_tree_peeling_ascending_id_chain_bfs_layers_and_early_exit() {
    // Cycle (2-3-4) with ascending-ID degree-1 chain (2-1-0): leaf 0 -> parent 1 -> skeleton 2.
    let g = Graph::<()>::from_unweighted_edges(
        5,
        &[(2, 3), (3, 4), (4, 2), (2, 1), (1, 0)],
        false,
        false,
    )
    .expect("g");
    let h = CompoundHierarchy::flat(&g);
    let bounds = CompoundNodeBounds::uniform(5, 20.0, 20.0).expect("bounds");

    // 1. Early termination inside Phase 1 must place 1 around final skeleton anchor 2,
    // and outer leaf 0 around updated 1 (both at ideal_edge_length = 50.0).
    let cfg_early = CoseConfig::new().with_seed(13).with_max_iterations(3);
    let mut s_early = CoseSolver::<f64>::new(&g, h.clone(), bounds.clone(), cfg_early).unwrap();
    let mut l_early = Layout2d::<f64>::zeros(5);
    assert_eq!(s_early.run(&mut l_early).unwrap(), SolverStatus::Completed);
    assert_eq!(s_early.phase(), CosePhase::Skeleton);
    let d21 = (l_early.x()[1] - l_early.x()[2]).hypot(l_early.y()[1] - l_early.y()[2]);
    let d10 = (l_early.x()[0] - l_early.x()[1]).hypot(l_early.y()[0] - l_early.y()[1]);
    assert!((d21 - 50.0).abs() < 1e-6, "d21={d21}");
    assert!((d10 - 50.0).abs() < 1e-6, "d10={d10}");

    // 2. Full run must spend at least 2 distinct steps in TreeRegrowth (BFS layers: [1] then [0]).
    let cfg_full = CoseConfig::new().with_seed(13).with_max_iterations(200);
    let mut s_full = CoseSolver::<f64>::new(&g, h, bounds, cfg_full).unwrap();
    let mut l_full = Layout2d::<f64>::zeros(5);
    let mut regrowth_steps = 0usize;
    let mut saw_polish = false;
    while !s_full.status().is_finished() {
        s_full.step(&mut l_full).unwrap();
        if s_full.phase() == CosePhase::TreeRegrowth {
            regrowth_steps += 1;
        }
        if s_full.phase() == CosePhase::Polish {
            saw_polish = true;
        }
    }
    assert!(
        regrowth_steps >= 2,
        "expected >= 2 BFS TreeRegrowth steps, got {regrowth_steps}"
    );
    assert!(saw_polish);
    assert!(l_full.validate_finite().is_ok());

    // 3. Isolated 2-node root edge (0-1) must keep 1 in skeleton and peel only 0.
    let g2 = Graph::<()>::from_unweighted_edges(2, &[(0, 1)], false, false).unwrap();
    let mut s2_early = CoseSolver::<f64>::new(
        &g2,
        CompoundHierarchy::flat(&g2),
        CompoundNodeBounds::uniform(2, 10.0, 10.0).unwrap(),
        CoseConfig::new().with_seed(7).with_max_iterations(1),
    )
    .unwrap();
    let mut l2 = Layout2d::<f64>::zeros(2);
    s2_early.run(&mut l2).unwrap();
    assert_eq!(s2_early.phase(), CosePhase::Skeleton);
    let d01 = (l2.x()[0] - l2.x()[1]).hypot(l2.y()[0] - l2.y()[1]);
    assert!((d01 - 50.0).abs() < 1e-6, "isolated edge d01={d01}");

    let mut s2_full = CoseSolver::<f64>::new(
        &g2,
        CompoundHierarchy::flat(&g2),
        CompoundNodeBounds::uniform(2, 10.0, 10.0).unwrap(),
        CoseConfig::new().with_seed(7).with_max_iterations(200),
    )
    .unwrap();
    let mut l2_full = Layout2d::<f64>::zeros(2);
    assert!(s2_full.run(&mut l2_full).unwrap().is_finished());
    assert_eq!(s2_full.phase(), CosePhase::Polish);
    assert!(l2_full.validate_finite().is_ok());
}

#[test]
fn cose_exact_vs_grid_and_edge_cases() {
    // N = 0
    let g0 = Graph::<()>::from_unweighted_edges(0, &[], false, false).expect("g0");
    let mut s0 = CoseSolver::<f64>::new(
        &g0,
        CompoundHierarchy::flat(&g0),
        CompoundNodeBounds::uniform(0, 30.0, 30.0).unwrap(),
        CoseConfig::new(),
    )
    .expect("s0");
    let mut l0 = Layout2d::<f64>::zeros(0);
    assert_eq!(s0.run(&mut l0).unwrap(), SolverStatus::Converged);

    // N = 1 + zero-area node
    let g1 = Graph::<()>::from_unweighted_edges(1, &[], false, false).expect("g1");
    let mut s1 = CoseSolver::<f64>::new(
        &g1,
        CompoundHierarchy::flat(&g1),
        CompoundNodeBounds::uniform(1, 0.0, 0.0).unwrap(),
        CoseConfig::new(),
    )
    .expect("s1");
    let mut l1 = Layout2d::<f64>::zeros(1);
    assert_eq!(s1.run(&mut l1).unwrap(), SolverStatus::Converged);

    // max_iterations == 0 rejected fail-fast
    assert!(matches!(
        CoseSolver::<f64>::new(
            &g1,
            CompoundHierarchy::flat(&g1),
            CompoundNodeBounds::uniform(1, 10.0, 10.0).unwrap(),
            CoseConfig::new().with_max_iterations(0),
        ),
        Err(CoreError::InvalidInput(_))
    ));

    // run_steps(target, 0) pre-validation
    let g2 = Graph::<()>::from_unweighted_edges(2, &[(0, 1)], false, false).expect("g2");
    let mut s2 = CoseSolver::<f64>::new(
        &g2,
        CompoundHierarchy::flat(&g2),
        CompoundNodeBounds::uniform(2, 0.0, 0.0).unwrap(),
        CoseConfig::new().with_max_iterations(50),
    )
    .expect("s2");
    let mut wrong_len = Layout2d::<f64>::zeros(3);
    assert!(matches!(
        s2.run_steps(&mut wrong_len, 0),
        Err(CoreError::DimensionMismatch { .. })
    ));
    let mut nan_layout = Layout2d::from_xy(vec![f64::NAN, 0.0], vec![0.0, 0.0]).unwrap();
    assert!(matches!(
        s2.run_steps(&mut nan_layout, 0),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(s2.status(), SolverStatus::Initialized);

    // Exact vs Grid parity on incremental 50-node path graph (exercises spatial grid > 32 nodes).
    let edges: Vec<(u32, u32)> = (0..49).map(|i| (i, i + 1)).collect();
    let g50 = Graph::<()>::from_unweighted_edges(50, &edges, false, false).expect("g50");
    let h50 = CompoundHierarchy::flat(&g50);
    let b50 = CompoundNodeBounds::uniform(50, 10.0, 10.0).unwrap();
    let mut s_exact = CoseSolver::new(
        &g50,
        h50.clone(),
        b50.clone(),
        CoseConfig::new()
            .with_incremental(true)
            .with_max_iterations(60)
            .with_repulsion_backend(CoseRepulsionBackend::Exact),
    )
    .unwrap();
    let mut s_grid = CoseSolver::new(
        &g50,
        h50,
        b50,
        CoseConfig::new()
            .with_incremental(true)
            .with_max_iterations(60)
            .with_repulsion_backend(CoseRepulsionBackend::Grid),
    )
    .unwrap();
    let mut le = Layout2d::<f64>::init(50, 5, 300.0).unwrap();
    let mut lg = le.clone();
    // Single-step Exact vs Grid must match to floating-point summation rounding (~1e-10).
    s_exact.step(&mut le).unwrap();
    s_grid.step(&mut lg).unwrap();
    for i in 0..50 {
        let dx = (le.x()[i] - lg.x()[i]).abs();
        let dy = (le.y()[i] - lg.y()[i]).abs();
        assert!(dx < 1e-10, "step 1 dx[{i}] = {dx}");
        assert!(dy < 1e-10, "step 1 dy[{i}] = {dy}");
    }
    s_exact.run(&mut le).unwrap();
    s_grid.run(&mut lg).unwrap();
    assert!(le.validate_finite().is_ok());
    assert!(lg.validate_finite().is_ok());
    for i in 0..50 {
        let dx = (le.x()[i] - lg.x()[i]).abs();
        let dy = (le.y()[i] - lg.y()[i]).abs();
        assert!(dx < 1e-2, "run dx[{i}] = {dx}");
        assert!(dy < 1e-2, "run dy[{i}] = {dy}");
    }
}

#[test]
fn cose_full_three_phase_tree_regrowth_and_cart_propagation() {
    // 2-level compound (4 -> 5 -> {0, 1}) plus root cycle (2-3-6) and degree-1 tree (6-7-8).
    let g = Graph::<()>::from_unweighted_edges(
        9,
        &[(0, 1), (1, 2), (2, 3), (3, 6), (6, 2), (6, 7), (7, 8)],
        false,
        false,
    )
    .expect("g");
    let parents = [
        Some(5),
        Some(5),
        None,
        None,
        None,
        Some(4),
        None,
        None,
        None,
    ];
    let h = CompoundHierarchy::new(&g, &parents).expect("h");
    let bounds = CompoundNodeBounds::uniform(9, 20.0, 20.0)
        .unwrap()
        .with_padding(10.0);
    let cfg = CoseConfig::new()
        .with_seed(19)
        .with_max_iterations(400)
        .with_repulsion_backend(CoseRepulsionBackend::Grid);

    let mut solver = CoseSolver::<f64>::new(&g, h, bounds, cfg).expect("solver");
    assert_eq!(solver.phase(), CosePhase::Skeleton);
    let mut layout = Layout2d::<f64>::zeros(9);
    let mut saw_regrowth = false;
    let mut saw_polish = false;
    while !solver.status().is_finished() {
        solver.step(&mut layout).expect("step");
        if solver.phase() == CosePhase::TreeRegrowth {
            saw_regrowth = true;
        }
        if solver.phase() == CosePhase::Polish {
            saw_polish = true;
        }
    }
    assert!(saw_regrowth);
    assert!(saw_polish);
    assert!(layout.validate_finite().is_ok());

    // Verify 2-level nested containment: 4 contains 5 with padding, 5 contains 0 and 1 with padding.
    let rects = solver.compound_bounds();
    for &c in &[0usize, 1] {
        assert!(rects[5].min_x() <= rects[c].min_x() - 10.0 + 1e-9);
        assert!(rects[5].max_x() >= rects[c].max_x() + 10.0 - 1e-9);
    }
    assert!(rects[4].min_x() <= rects[5].min_x() - 10.0 + 1e-9);
    assert!(rects[4].max_x() >= rects[5].max_x() + 10.0 - 1e-9);
}

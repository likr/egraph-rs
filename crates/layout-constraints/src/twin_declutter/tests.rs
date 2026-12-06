use super::*;
use egraph_core::{CoreError, Layout2d, LayoutTransform};
use egraph_spatial_trees::StaticKdTree;

#[test]
fn test_twin_declutter_config_defaults_and_validation() {
    let cfg = TwinDeclutterConfig::default();
    assert!((cfg.eps_rel - 1e-6).abs() < 1e-15);
    assert!((cfg.r_frac - 0.35).abs() < 1e-15);
    assert!((cfg.r_cap_rel - 3e-3).abs() < 1e-15);
    assert!(
        (cfg.min_pair_rel - 5e-7).abs() < 1e-15,
        "min_pair_rel must be 5e-7"
    );
    assert_eq!(cfg.iterations, 4);
    cfg.validate().unwrap();

    assert!(matches!(
        TwinDeclutterConfig::new()
            .with_min_pair_rel(-1.0)
            .validate(),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        TwinDeclutterConfig::new().with_eps_rel(f64::NAN).validate(),
        Err(CoreError::NonFiniteValue { .. })
    ));
}

#[test]
fn test_twin_declutter_empty_singleton_and_early_convergence() {
    let cfg = TwinDeclutterConfig::default();

    let mut empty = Layout2d::<f64>::zeros(0);
    assert_eq!(declutter_twins_2d(&mut empty, &cfg).unwrap(), 0);

    let mut single = Layout2d::from_xy(vec![3.5_f64], vec![-2.0_f64]).unwrap();
    let mut transform = TwinDeclutterer::new(cfg.clone()).unwrap();
    transform.apply(&mut single).unwrap();
    assert_eq!(transform.last_pass_count(), 0);

    // Well-separated points: early convergence with 0 passes and zero displacement.
    let mut clean = Layout2d::from_xy(vec![0.0_f64, 1.0, 2.0], vec![0.0, 1.0, -1.0]).unwrap();
    let clean_orig = clean.clone();
    assert_eq!(declutter_twins_2d(&mut clean, &cfg).unwrap(), 0);
    assert_eq!(clean, clean_orig);
}

#[test]
fn test_twin_declutter_degenerate_zero_diag_f64_and_f32() {
    let cfg = TwinDeclutterConfig::default();

    let mut collapsed64 = Layout2d::from_xy(vec![5.0_f64; 6], vec![-3.0_f64; 6]).unwrap();
    let mut t64 = TwinDeclutterer::new(cfg.clone()).unwrap();
    t64.apply(&mut collapsed64).unwrap();
    assert_eq!(t64.last_pass_count(), 1);
    collapsed64.validate_finite().unwrap();

    // Verify all nodes are distinct and bounded within unit radius around (5, -3).
    for i in 0..6 {
        let dx = collapsed64.x()[i] - 5.0;
        let dy = collapsed64.y()[i] + 3.0;
        assert!(dx.hypot(dy) <= 1.0 + 1e-12);
        for j in (i + 1)..6 {
            let dist = (collapsed64.x()[i] - collapsed64.x()[j])
                .hypot(collapsed64.y()[i] - collapsed64.y()[j]);
            assert!(dist > 0.1);
        }
    }

    let mut collapsed32 = Layout2d::from_xy(vec![-0.0_f32; 4], vec![0.0_f32; 4]).unwrap();
    assert_eq!(declutter_twins_2d(&mut collapsed32, &cfg).unwrap(), 1);
    collapsed32.validate_finite().unwrap();
}

#[test]
fn test_twin_declutter_exact_and_near_twins_multi_cluster_f64_and_f32() {
    let cfg = TwinDeclutterConfig::default();

    // Two distinct twin clusters separated by distance 10.0, plus one singleton anchor.
    // Cluster A: 4 exact twins at (0.0, 0.0) and 1 near twin at (1e-7, 0.0).
    // Cluster B: 3 exact twins at (10.0, 0.0).
    // Singleton C: (0.0, 10.0).
    let xs = vec![0.0_f64, 0.0, 0.0, 0.0, 1e-7, 10.0, 10.0, 10.0, 0.0];
    let ys = vec![0.0_f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0];
    let mut layout = Layout2d::from_xy(xs, ys).unwrap();
    let mut transform = TwinDeclutterer::new(cfg.clone()).unwrap();
    transform.apply(&mut layout).unwrap();
    assert!(transform.last_pass_count() >= 1);
    assert!(transform.last_pass_count() <= cfg.iterations);

    // Every pair must now exceed near-collision threshold `1e-7 * diag`.
    let min_x = layout.x().iter().copied().fold(f64::INFINITY, f64::min);
    let max_x = layout.x().iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let min_y = layout.y().iter().copied().fold(f64::INFINITY, f64::min);
    let max_y = layout.y().iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let diag = (max_x - min_x).hypot(max_y - min_y);
    let tree = StaticKdTree::<2, f64>::from_layout(&layout).unwrap();
    for i in 0..layout.len() {
        let (_, d2) = tree.nearest_excluding_self(i).unwrap().unwrap();
        assert!(
            d2.sqrt() > 1e-7 * diag,
            "node {i} still has near-collision dist={} threshold={}",
            d2.sqrt(),
            1e-7 * diag
        );
    }

    // f32 precision check at non-zero coordinate offset.
    let xs32 = vec![100.0_f32, 100.0, 100.0, 110.0, 110.0, 100.0];
    let ys32 = vec![-50.0_f32, -50.0, -50.0, -50.0, -50.0, -40.0];
    let mut layout32 = Layout2d::from_xy(xs32, ys32).unwrap();
    let passes = declutter_twins_2d(&mut layout32, &cfg).unwrap();
    assert!(passes >= 1);
    layout32.validate_finite().unwrap();

    let fx: Vec<f64> = layout32.x().iter().map(|&v| v as f64).collect();
    let fy: Vec<f64> = layout32.y().iter().map(|&v| v as f64).collect();
    let diag32 = (fx.iter().copied().fold(f64::NEG_INFINITY, f64::max)
        - fx.iter().copied().fold(f64::INFINITY, f64::min))
    .hypot(
        fy.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            - fy.iter().copied().fold(f64::INFINITY, f64::min),
    );
    let pts32: Vec<[f64; 2]> = fx.iter().zip(fy.iter()).map(|(&x, &y)| [x, y]).collect();
    let tree32 = StaticKdTree::<2, f64>::build(&pts32).unwrap();
    for i in 0..layout32.len() {
        let (_, d2) = tree32.nearest_excluding_self(i).unwrap().unwrap();
        assert!(d2.sqrt() > 1e-7 * diag32);
    }
}

#[test]
fn test_twin_declutter_apply_matches_helper_and_respects_iterations() {
    let cfg = TwinDeclutterConfig::new().with_iterations(2);
    let mut l_apply = Layout2d::from_xy(vec![0.0_f64, 0.0, 5.0], vec![0.0, 0.0, 0.0]).unwrap();
    let mut l_helper = l_apply.clone();

    let mut t_apply = TwinDeclutterer::new(cfg.clone()).unwrap();
    t_apply.apply(&mut l_apply).unwrap();
    let passes = declutter_twins_2d(&mut l_helper, &cfg).unwrap();
    assert_eq!(t_apply.last_pass_count(), passes);
    assert_eq!(l_apply, l_helper);

    // Zero iterations validates finiteness without mutating target.
    let mut l_zero = Layout2d::from_xy(vec![0.0_f64, 0.0], vec![0.0, 0.0]).unwrap();
    let orig_zero = l_zero.clone();
    let mut t_zero = TwinDeclutterer::new(TwinDeclutterConfig::new().with_iterations(0)).unwrap();
    t_zero.apply(&mut l_zero).unwrap();
    assert_eq!(t_zero.last_pass_count(), 0);
    assert_eq!(l_zero, orig_zero);

    let mut bad = Layout2d::from_xy(vec![0.0_f64, f64::NAN], vec![0.0, 0.0]).unwrap();
    assert!(matches!(
        t_zero.apply(&mut bad),
        Err(CoreError::NonFiniteValue { .. })
    ));
}

#[test]
fn test_twin_declutter_large_finite_coordinates_preserve_finiteness() {
    let cfg = TwinDeclutterConfig::default();

    // Coincident nodes at `1e308`: degenerate fallback must divide before summing.
    let mut coincident = Layout2d::from_xy(vec![1e308_f64; 4], vec![1e308_f64; 4]).unwrap();
    let mut transform_c = TwinDeclutterer::new(cfg.clone()).unwrap();
    transform_c.apply(&mut coincident).unwrap();
    assert!(coincident.is_all_finite());

    // Multi-cluster twins spanning `[-1e308, +1e308]`: bbox/diag and centroid averaging stay finite.
    let mut multi = Layout2d::from_xy(
        vec![-1e308_f64, -1e308_f64, 1e308_f64, 1e308_f64, 0.0],
        vec![-1e308_f64, -1e308_f64, 1e308_f64, 1e308_f64, 0.0],
    )
    .unwrap();
    let mut transform_m = TwinDeclutterer::new(cfg.clone()).unwrap();
    transform_m.apply(&mut multi).unwrap();
    assert!(multi.is_all_finite());

    // f32 extreme coincident and multi-cluster coordinates stay finite as well.
    let mut coincident32 = Layout2d::from_xy(vec![3e38_f32; 3], vec![-3e38_f32; 3]).unwrap();
    assert_eq!(declutter_twins_2d(&mut coincident32, &cfg).unwrap(), 1);
    assert!(coincident32.is_all_finite());

    let mut multi32 = Layout2d::from_xy(
        vec![-3e38_f32, -3e38_f32, 3e38_f32, 3e38_f32],
        vec![0.0_f32, 0.0, 0.0, 0.0],
    )
    .unwrap();
    let _ = declutter_twins_2d(&mut multi32, &cfg).unwrap();
    assert!(multi32.is_all_finite());
}

#[test]
fn test_twin_declutter_cumulative_moved_count_across_passes_and_early_exit() {
    let cfg = TwinDeclutterConfig::default();

    // Clean layout: 0 passes, 0 moved.
    let mut clean = Layout2d::from_xy(vec![0.0_f64, 5.0, 10.0], vec![0.0, 5.0, 0.0]).unwrap();
    let mut t_clean = TwinDeclutterer::new(cfg.clone()).unwrap();
    t_clean.apply(&mut clean).unwrap();
    assert_eq!(t_clean.last_pass_count(), 0);
    assert_eq!(t_clean.last_moved_count(), 0);

    // Multi-pass early exit: pass 1 moves 8 twin vertices (5 + 3), pass 2 hits
    // `max_cluster_size < 2` and exits early without clobbering `last_moved_count()`.
    let mut two_clusters = Layout2d::from_xy(
        vec![0.0_f64, 0.0, 0.0, 0.0, 1e-7, 10.0, 10.0, 10.0, 0.0],
        vec![0.0_f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0],
    )
    .unwrap();
    let mut t_early = TwinDeclutterer::new(cfg.clone()).unwrap();
    t_early.apply(&mut two_clusters).unwrap();
    assert_eq!(t_early.last_pass_count(), 1);
    assert_eq!(t_early.last_moved_count(), 8);

    // Degenerate all-coincident layout: single spiral fanout moves all vertices.
    let mut coincident = Layout2d::from_xy(vec![2.0_f64; 7], vec![-1.0_f64; 7]).unwrap();
    let mut t_deg = TwinDeclutterer::new(cfg).unwrap();
    t_deg.apply(&mut coincident).unwrap();
    assert_eq!(t_deg.last_pass_count(), 1);
    assert_eq!(t_deg.last_moved_count(), 7);

    // Multi-pass accumulation when `r_cap_rel < eps_rel` keeps cluster members within `eps`.
    let multi_cfg = TwinDeclutterConfig::new()
        .with_eps_rel(1e-2)
        .with_r_cap_rel(1e-4)
        .with_iterations(3);
    let mut multi_pass =
        Layout2d::from_xy(vec![0.0_f64, 0.0, 0.0, 10.0], vec![0.0, 0.0, 0.0, 0.0]).unwrap();
    let mut t_multi = TwinDeclutterer::new(multi_cfg).unwrap();
    t_multi.apply(&mut multi_pass).unwrap();
    assert_eq!(t_multi.last_pass_count(), 3);
    assert_eq!(t_multi.last_moved_count(), 9);
}

#[test]
fn test_twin_declutter_twin_heavy_collapsed_cluster_fixture() {
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let mut edges: Vec<(usize, usize)> = Vec::new();

    // Hub 0 at (0, 0) with 16 collapsed twin leaves at (0, 0).
    let hub0 = 0usize;
    xs.push(0.0_f64);
    ys.push(0.0_f64);
    for i in 0..16 {
        let vid = xs.len();
        xs.push((i as f64) * 1e-9);
        ys.push(((i % 3) as f64) * 1e-9);
        edges.push((hub0, vid));
    }
    for i in 1..16 {
        edges.push((i, i + 1));
    }

    // Hub 1 at (10, 0) with 14 collapsed twin leaves around (10, 0).
    let hub1 = xs.len();
    xs.push(10.0_f64);
    ys.push(0.0_f64);
    for i in 0..14 {
        let vid = xs.len();
        xs.push(10.0 + (i as f64) * 1e-8);
        ys.push(((i % 2) as f64) * 1e-8);
        edges.push((hub1, vid));
    }

    // Hub 2 at (0, 10) with 10 exact twin leaves and bridge edges.
    let hub2 = xs.len();
    xs.push(0.0_f64);
    ys.push(10.0_f64);
    for _ in 0..10 {
        let vid = xs.len();
        xs.push(0.0);
        ys.push(10.0);
        edges.push((hub2, vid));
    }
    edges.push((hub0, hub1));
    edges.push((hub1, hub2));
    edges.push((hub2, hub0));

    let n = xs.len();
    let mut layout = Layout2d::from_xy(xs, ys).unwrap();
    let mut declutterer = TwinDeclutterer::new(TwinDeclutterConfig::default()).unwrap();
    declutterer.apply(&mut layout).unwrap();

    assert!(declutterer.last_pass_count() >= 1);
    assert_eq!(declutterer.last_moved_count(), n);

    let min_x = layout.x().iter().copied().fold(f64::INFINITY, f64::min);
    let max_x = layout.x().iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let min_y = layout.y().iter().copied().fold(f64::INFINITY, f64::min);
    let max_y = layout.y().iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let diag = (max_x - min_x).hypot(max_y - min_y);
    let tau = 1e-7 * diag;

    let tree = StaticKdTree::<2, f64>::from_layout(&layout).unwrap();
    let mut near_collisions = 0usize;
    for i in 0..n {
        let (_, d2) = tree.nearest_excluding_self(i).unwrap().unwrap();
        if d2.sqrt() <= tau {
            near_collisions += 1;
        }
    }
    let near_collision_ratio = (near_collisions as f64) / (n as f64);
    assert!(
        near_collision_ratio < 0.01,
        "expected near_collision_ratio < 0.01, got {near_collision_ratio}"
    );

    let zero_length_edges = edges
        .iter()
        .filter(|&&(u, v)| {
            (layout.x()[u] - layout.x()[v]).hypot(layout.y()[u] - layout.y()[v]) == 0.0
        })
        .count();
    assert_eq!(zero_length_edges, 0);
}

#[test]
fn test_twin_declutter_explicit_clearance_index_kdtree_vs_sorted_x_parity() {
    // Vertical collinear clusters plus off-axis clusters.
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for k in 0..20 {
        for _ in 0..3 {
            xs.push(0.0_f64);
            ys.push(k as f64);
        }
    }
    xs.extend([5.0, 5.0, -3.0, -3.0, 2.0]);
    ys.extend([1.0, 1.0, 4.0, 4.0, 8.0]);

    let mut l_kd = Layout2d::from_xy(xs.clone(), ys.clone()).unwrap();
    let mut l_sx = Layout2d::from_xy(xs, ys).unwrap();

    let cfg_kd = TwinDeclutterConfig::new().with_clearance_index(ClearanceIndexKind::KdTree);
    let cfg_sx = TwinDeclutterConfig::new().with_clearance_index(ClearanceIndexKind::SortedX);
    assert_eq!(cfg_kd.clearance_index(), ClearanceIndexKind::KdTree);
    assert_eq!(cfg_sx.clearance_index(), ClearanceIndexKind::SortedX);

    let p_kd = declutter_twins_2d(&mut l_kd, &cfg_kd).unwrap();
    let p_sx = declutter_twins_2d(&mut l_sx, &cfg_sx).unwrap();
    assert_eq!(p_kd, p_sx);
    for (a, b) in l_kd.x().iter().zip(l_sx.x().iter()) {
        assert!((a - b).abs() < 1e-13);
    }
    for (a, b) in l_kd.y().iter().zip(l_sx.y().iter()) {
        assert!((a - b).abs() < 1e-13);
    }
}

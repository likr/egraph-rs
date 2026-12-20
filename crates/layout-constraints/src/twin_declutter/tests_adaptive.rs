use std::f64::consts::{PI, TAU};

use egraph_core::{CoreError, Graph, Layout2d, LayoutTransform};

use super::adaptive::optimal_rigid_rotation;
use super::{
    ClearanceMarginPolicy, ClusterPlacementPolicy, TwinDeclutterConfig, TwinDeclutterer,
    declutter_twins_2d, declutter_twins_2d_with_graph,
};

fn count_knn_intrusions(layout: &Layout2d<f64>, clusters: &[std::ops::Range<usize>]) -> usize {
    let xs = layout.x();
    let ys = layout.y();
    let n = layout.len();
    let mut intr = 0usize;
    for cl in clusters {
        for u in cl.clone() {
            let mut max_in = 0.0_f64;
            for v in cl.clone() {
                if u != v {
                    max_in = max_in.max((xs[u] - xs[v]).hypot(ys[u] - ys[v]));
                }
            }
            let mut min_out = f64::INFINITY;
            for v in 0..n {
                if !cl.contains(&v) {
                    min_out = min_out.min((xs[u] - xs[v]).hypot(ys[u] - ys[v]));
                }
            }
            if max_in >= min_out {
                intr += 1;
            }
        }
    }
    intr
}

#[test]
fn adaptive_policy_validation_and_missing_graph_fail_fast() {
    assert!(matches!(
        TwinDeclutterConfig::new()
            .with_margin_policy(ClearanceMarginPolicy::AdaptiveKnnPreserving { safety_eps: 0.0 })
            .validate(),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        TwinDeclutterConfig::new()
            .with_margin_policy(ClearanceMarginPolicy::AdaptiveKnnPreserving { safety_eps: 0.5 })
            .validate(),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        TwinDeclutterConfig::new()
            .with_margin_policy(ClearanceMarginPolicy::AdaptiveKnnPreserving {
                safety_eps: f64::NAN
            })
            .validate(),
        Err(CoreError::NonFiniteValue { .. })
    ));

    let mut layout = Layout2d::from_xy(vec![0.0_f64, 0.0, 5.0], vec![0.0, 0.0, 0.0]).unwrap();
    for pol in [
        ClusterPlacementPolicy::VogelExternalAngleSorted,
        ClusterPlacementPolicy::RingExternalAngleSorted,
        ClusterPlacementPolicy::RingDirectExternalAngle,
    ] {
        let cfg = TwinDeclutterConfig::new().with_placement_policy(pol);
        let mut t = TwinDeclutterer::new(cfg).unwrap();
        assert!(matches!(
            t.apply(&mut layout),
            Err(CoreError::InvalidInput(_))
        ));
    }

    // Graph node-count mismatch must fail fast.
    let g_wrong = Graph::<()>::from_unweighted_edges(2, &[(0, 1)], false, false).unwrap();
    let cfg = TwinDeclutterConfig::new()
        .with_placement_policy(ClusterPlacementPolicy::RingExternalAngleSorted);
    let mut t = TwinDeclutterer::new(cfg).unwrap();
    assert!(matches!(
        t.apply_with_graph(&mut layout, &g_wrong),
        Err(CoreError::DimensionMismatch { .. })
    ));
}

#[test]
fn collinear_cluster_chain_has_zero_knn_intrusions_under_adaptive_policy() {
    // Three collinear k=50 twin clusters at x=0, 1, 2 (d=1.0), plus singleton at (0, 1).
    let k = 50usize;
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let mut clusters = Vec::new();
    for cx in [0.0_f64, 1.0, 2.0] {
        let s = xs.len();
        xs.extend(std::iter::repeat_n(cx, k));
        ys.extend(std::iter::repeat_n(0.0_f64, k));
        clusters.push(s..(s + k));
    }
    xs.push(0.0);
    ys.push(1.0);
    // Add a far bounding anchor so `r_cap_rel = 1.0` leaves `d_cl/4` and `d_1/3` binding.
    let mut layout_leg = Layout2d::from_xy(xs.clone(), ys.clone()).unwrap();
    let mut layout_adp = Layout2d::from_xy(xs, ys).unwrap();

    let cfg_leg = TwinDeclutterConfig::new()
        .with_r_cap_rel(1.0)
        .with_r_frac(0.35)
        .with_iterations(1);
    declutter_twins_2d(&mut layout_leg, &cfg_leg).unwrap();
    assert!(
        count_knn_intrusions(&layout_leg, &clusters) > 0,
        "legacy r_frac=0.35 must violate k-NN invariance on collinear k=50 clusters"
    );

    let cfg_adp = TwinDeclutterConfig::new()
        .with_r_cap_rel(1.0)
        .with_margin_policy(ClearanceMarginPolicy::AdaptiveKnnPreserving { safety_eps: 1e-3 })
        .with_iterations(1);
    let mut t_adp = TwinDeclutterer::new(cfg_adp).unwrap();
    t_adp.apply(&mut layout_adp).unwrap();
    assert_eq!(count_knn_intrusions(&layout_adp, &clusters), 0);
    assert_eq!(t_adp.last_min_pair_conflict_count(), 0);
}

#[test]
fn adaptive_policy_reports_min_pair_conflicts_without_silent_override() {
    // Two tight k=100 twin clusters separated by 1e-6 with far anchor at 1.0 (diag ~ 1.0).
    // rho_star ~ 0.999 * 1e-6 / 4 = 2.4975e-7, while r_need = 5e-7 * 1.0 * 10 / 1.5 = 3.33e-6.
    let k = 100usize;
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for cx in [0.0_f64, 1e-6_f64] {
        xs.extend(std::iter::repeat_n(cx, k));
        ys.extend(std::iter::repeat_n(0.0_f64, k));
    }
    xs.push(1.0);
    ys.push(0.0);

    let mut layout = Layout2d::from_xy(xs, ys).unwrap();
    let cfg = TwinDeclutterConfig::new()
        .with_eps_rel(1e-7)
        .with_margin_policy(ClearanceMarginPolicy::AdaptiveKnnPreserving { safety_eps: 1e-3 })
        .with_iterations(1);
    let mut t = TwinDeclutterer::new(cfg).unwrap();
    t.apply(&mut layout).unwrap();
    assert_eq!(t.last_min_pair_conflict_count(), 2);

    // Confirm radius was NOT silently overridden with r_need: all cluster-0 nodes stay <= 2.6e-7 from 0.
    for i in 0..k {
        let r = layout.x()[i].hypot(layout.y()[i]);
        assert!(r <= 2.6e-7, "radius was silently inflated to {r}");
    }
}

#[test]
fn closed_form_rigid_rotation_matches_grid_search_optimum() {
    let slots = [(0.1, 0.4), (1.3, 0.7), (2.8, 0.9), (4.6, 1.0)];
    let order = [(0.2, 0, 0), (1.8, 1, 1), (3.1, 2, 2), (5.0, 3, 3)];
    let norms = [1.5, 3.2, 0.8, 2.7];
    let rot = optimal_rigid_rotation(&slots, &order, &norms);
    let eval = |phi0: f64| -> f64 {
        slots
            .iter()
            .zip(order.iter())
            .map(|(&(sa, sr), &(th, li, _))| sr * norms[li] * (phi0 + sa - th).cos())
            .sum()
    };
    let best_closed = eval(rot);
    for g in 0..3600 {
        let phi0 = TAU * (g as f64) / 3600.0;
        assert!(best_closed + 1e-12 >= eval(phi0));
    }
}

#[test]
fn external_angle_policies_exact_twin_invariance_and_direct_ring_guards() {
    // Cluster {0, 1, 2, 3} at (0, 0) connected to distinct anchors at angles 0, pi/2, pi, 3*pi/2.
    let anchors = [(10.0_f64, 0.0), (0.0, 10.0), (-10.0, 0.0), (0.0, -10.0)];
    let mut xs = vec![0.0_f64; 4];
    let mut ys = vec![0.0_f64; 4];
    let mut edges = Vec::new();
    for (i, &(ax, ay)) in anchors.iter().enumerate() {
        xs.push(ax);
        ys.push(ay);
        edges.push((i as u32, (4 + i) as u32));
    }
    let g_distinct = Graph::<()>::from_unweighted_edges(8, &edges, false, false).unwrap();

    // Direct ring succeeds cleanly with well-separated angles and places on exact rays.
    let cfg_dir = TwinDeclutterConfig::new()
        .with_r_cap_rel(0.01)
        .with_margin_policy(ClearanceMarginPolicy::AdaptiveKnnPreserving { safety_eps: 1e-3 })
        .with_placement_policy(ClusterPlacementPolicy::RingDirectExternalAngle)
        .with_iterations(1);
    let mut l_dir = Layout2d::from_xy(xs.clone(), ys.clone()).unwrap();
    declutter_twins_2d_with_graph(&mut l_dir, &g_distinct, &cfg_dir).unwrap();
    for i in 0..4 {
        let ang = l_dir.y()[i].atan2(l_dir.x()[i]).rem_euclid(TAU);
        let expected = (i as f64) * (PI * 0.5);
        let diff = (ang - expected).abs().min(TAU - (ang - expected).abs());
        assert!(diff < 1e-12, "member {i} angle {ang} != {expected}");
    }

    // RingDirectExternalAngle must fail fast on exact twins (zero angular gap).
    let exact_edges: Vec<(u32, u32)> = (0..4u32).map(|i| (i, 4)).collect();
    let g_exact = Graph::<()>::from_unweighted_edges(5, &exact_edges, false, false).unwrap();
    let mut l_exact_dir = Layout2d::from_xy(
        vec![0.0, 0.0, 0.0, 0.0, 10.0],
        vec![0.0, 0.0, 0.0, 0.0, 0.0],
    )
    .unwrap();
    assert!(matches!(
        declutter_twins_2d_with_graph(&mut l_exact_dir, &g_exact, &cfg_dir),
        Err(CoreError::NumericalBreakdown { .. })
    ));

    // Exact-twin invariance: VogelExternalAngleSorted & RingExternalAngleSorted place deterministically
    // and match vertex-ID ordering identically regardless of anchor angle.
    for pol in [
        ClusterPlacementPolicy::VogelExternalAngleSorted,
        ClusterPlacementPolicy::RingExternalAngleSorted,
    ] {
        let cfg = TwinDeclutterConfig::new()
            .with_margin_policy(ClearanceMarginPolicy::AdaptiveKnnPreserving { safety_eps: 1e-3 })
            .with_placement_policy(pol)
            .with_iterations(1);
        let mut l1 = Layout2d::from_xy(
            vec![0.0_f64, 0.0, 0.0, 0.0, 10.0],
            vec![0.0_f64, 0.0, 0.0, 0.0, 0.0],
        )
        .unwrap();
        let mut l2 = Layout2d::from_xy(
            vec![0.0_f64, 0.0, 0.0, 0.0, 0.0],
            vec![0.0_f64, 0.0, 0.0, 0.0, 10.0],
        )
        .unwrap();
        declutter_twins_2d_with_graph(&mut l1, &g_exact, &cfg).unwrap();
        declutter_twins_2d_with_graph(&mut l2, &g_exact, &cfg).unwrap();
        for i in 0..4 {
            assert_eq!(l1.x()[i].to_bits(), l2.x()[i].to_bits());
            assert_eq!(l1.y()[i].to_bits(), l2.y()[i].to_bits());
        }
    }

    // RingDirectExternalAngle must fail fast when min chord < min_pair_rel * diag.
    let cfg_tight = TwinDeclutterConfig::new()
        .with_min_pair_rel(1e-2)
        .with_r_cap_rel(1e-3)
        .with_placement_policy(ClusterPlacementPolicy::RingDirectExternalAngle)
        .with_iterations(1);
    let mut l_tight = Layout2d::from_xy(xs, ys).unwrap();
    assert!(matches!(
        declutter_twins_2d_with_graph(&mut l_tight, &g_distinct, &cfg_tight),
        Err(CoreError::NumericalBreakdown { .. })
    ));
}

#[test]
fn default_config_bit_exact_with_apply_with_graph() {
    let g = Graph::<()>::from_unweighted_edges(4, &[(0, 2), (1, 2), (2, 3)], false, false).unwrap();
    let cfg = TwinDeclutterConfig::default();
    let mut l1 =
        Layout2d::from_xy(vec![0.0_f64, 0.0, 5.0, 10.0], vec![0.0, 0.0, 0.0, 0.0]).unwrap();
    let mut l2 = l1.clone();
    declutter_twins_2d(&mut l1, &cfg).unwrap();
    declutter_twins_2d_with_graph(&mut l2, &g, &cfg).unwrap();
    for i in 0..4 {
        assert_eq!(l1.x()[i].to_bits(), l2.x()[i].to_bits());
        assert_eq!(l1.y()[i].to_bits(), l2.y()[i].to_bits());
    }
}

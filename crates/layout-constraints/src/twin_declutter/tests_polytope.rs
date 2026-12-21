use std::f64::consts::TAU;

use egraph_core::{CoreError, Graph, Layout2d, LayoutTransform};

use super::{
    ClearanceMarginPolicy, ClusterPlacementPolicy, DEFAULT_HYBRID_RING_MAX_SIZE,
    TwinDeclutterConfig, TwinDeclutterer, declutter_twins_2d, declutter_twins_2d_with_graph,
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
fn asymmetric_polytope_and_hybrid_validation_fail_fast() {
    assert_eq!(DEFAULT_HYBRID_RING_MAX_SIZE, 13);
    for bad in [0.0, -1e-3, 0.5, 1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            TwinDeclutterConfig::new()
                .with_margin_policy(ClearanceMarginPolicy::AsymmetricPolytope {
                    safety_eps: bad,
                    geometry_tight: true,
                })
                .validate(),
            Err(CoreError::InvalidInput(_)) | Err(CoreError::NonFiniteValue { .. })
        ));
    }
    for bad_m in [0usize, 1] {
        assert!(matches!(
            TwinDeclutterConfig::new()
                .with_placement_policy(ClusterPlacementPolicy::HybridRingVogelExternalAngle {
                    ring_max_size: bad_m,
                })
                .validate(),
            Err(CoreError::InvalidInput(_))
        ));
    }

    let mut layout = Layout2d::from_xy(vec![0.0_f64, 0.0, 5.0], vec![0.0, 0.0, 0.0]).unwrap();
    let cfg = TwinDeclutterConfig::new().with_placement_policy(
        ClusterPlacementPolicy::HybridRingVogelExternalAngle {
            ring_max_size: DEFAULT_HYBRID_RING_MAX_SIZE,
        },
    );
    let mut t = TwinDeclutterer::new(cfg).unwrap();
    assert!(matches!(
        t.apply(&mut layout),
        Err(CoreError::InvalidInput(_))
    ));
}

#[test]
fn hybrid_ring_vogel_switches_exactly_at_threshold_13_vs_14() {
    for (m, expect_ring) in [(13usize, true), (14usize, false)] {
        let mut xs = vec![0.0_f64; m];
        let mut ys = vec![0.0_f64; m];
        let mut edges = Vec::with_capacity(m);
        for i in 0..m {
            let ang = TAU * (i as f64) / (m as f64);
            xs.push(10.0 * ang.cos());
            ys.push(10.0 * ang.sin());
            edges.push((i as u32, (m + i) as u32));
        }
        let g = Graph::<()>::from_unweighted_edges(2 * m, &edges, false, false).unwrap();

        let cfg_hyb = TwinDeclutterConfig::new()
            .with_margin_policy(ClearanceMarginPolicy::AsymmetricPolytope {
                safety_eps: 1e-3,
                geometry_tight: true,
            })
            .with_placement_policy(ClusterPlacementPolicy::HybridRingVogelExternalAngle {
                ring_max_size: DEFAULT_HYBRID_RING_MAX_SIZE,
            })
            .with_iterations(1);
        let ref_pol = if expect_ring {
            ClusterPlacementPolicy::RingExternalAngleSorted
        } else {
            ClusterPlacementPolicy::VogelExternalAngleSorted
        };
        let cfg_ref = cfg_hyb.clone().with_placement_policy(ref_pol);

        let mut l_hyb = Layout2d::from_xy(xs.clone(), ys.clone()).unwrap();
        let mut l_ref = Layout2d::from_xy(xs, ys).unwrap();
        declutter_twins_2d_with_graph(&mut l_hyb, &g, &cfg_hyb).unwrap();
        declutter_twins_2d_with_graph(&mut l_ref, &g, &cfg_ref).unwrap();

        for i in 0..(2 * m) {
            assert_eq!(l_hyb.x()[i].to_bits(), l_ref.x()[i].to_bits());
            assert_eq!(l_hyb.y()[i].to_bits(), l_ref.y()[i].to_bits());
        }
    }
}

#[test]
fn asymmetric_polytope_expands_past_d_over_4_with_zero_knn_intrusions() {
    // Cluster A (m=16) at x=0 and small cluster B (m=2) at x=1.0, with an anchor at x=1.15
    // pinning B's `ub_1 = factor * 0.15 / kappa_B` strictly below d/4 = 0.25, while A's anchor
    // is far away at x=-20.0. Under full-radius `rho_bar = min(r_cap, ub_1)`, A expands past d/4.
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    xs.extend(std::iter::repeat_n(0.0_f64, 16));
    ys.extend(std::iter::repeat_n(0.0_f64, 16));
    let cl_a = 0..16;
    xs.extend(std::iter::repeat_n(1.0_f64, 2));
    ys.extend(std::iter::repeat_n(0.0_f64, 2));
    let cl_b = 16..18;
    xs.push(1.15);
    ys.push(0.0);
    xs.push(-20.0);
    ys.push(0.0);

    // First verify the unconstrained case (`edges.is_empty()`): tiny `r_cap_rel` ensures no pair
    // can violate the polytope on `[0, rho_bar]`, so A attains `r_cap` directly.
    let cfg_uncon = TwinDeclutterConfig::new()
        .with_r_cap_rel(0.01)
        .with_min_pair_rel(5e-7)
        .with_margin_policy(ClearanceMarginPolicy::AsymmetricPolytope {
            safety_eps: 1e-3,
            geometry_tight: false,
        })
        .with_iterations(1);
    let mut l_uncon = Layout2d::from_xy(xs.clone(), ys.clone()).unwrap();
    declutter_twins_2d(&mut l_uncon, &cfg_uncon).unwrap();
    assert_eq!(
        count_knn_intrusions(&l_uncon, &[cl_a.clone(), cl_b.clone()]),
        0
    );
    let max_ra_uncon = cl_a
        .clone()
        .map(|i| l_uncon.x()[i].hypot(l_uncon.y()[i]))
        .fold(0.0_f64, f64::max);
    let expected_uncon = 0.01 * 21.15 * 0.98;
    assert!(
        max_ra_uncon > expected_uncon,
        "expected unconstrained A to hit rho_bar > {expected_uncon}, got {max_ra_uncon}"
    );

    // Active constrained case: B is pinned by its near anchor (`ub_1 < d/4`), so symmetric R6-A
    // limits A to `d_cl / 4`, whereas AsymmetricPolytope expands A strictly past d/4 = 0.25.
    let cfg_r6a = TwinDeclutterConfig::new()
        .with_r_cap_rel(1.0)
        .with_min_pair_rel(5e-7)
        .with_margin_policy(ClearanceMarginPolicy::AdaptiveKnnPreserving { safety_eps: 1e-3 })
        .with_iterations(1);
    let mut l_r6a = Layout2d::from_xy(xs.clone(), ys.clone()).unwrap();
    declutter_twins_2d(&mut l_r6a, &cfg_r6a).unwrap();
    let max_ra_r6a = cl_a
        .clone()
        .map(|i| l_r6a.x()[i].hypot(l_r6a.y()[i]))
        .fold(0.0_f64, f64::max);

    for tight in [false, true] {
        let cfg_poly =
            cfg_r6a
                .clone()
                .with_margin_policy(ClearanceMarginPolicy::AsymmetricPolytope {
                    safety_eps: 1e-3,
                    geometry_tight: tight,
                });
        let mut l_poly = Layout2d::from_xy(xs.clone(), ys.clone()).unwrap();
        declutter_twins_2d(&mut l_poly, &cfg_poly).unwrap();
        assert_eq!(
            count_knn_intrusions(&l_poly, &[cl_a.clone(), cl_b.clone()]),
            0
        );
        let max_ra = cl_a
            .clone()
            .map(|i| l_poly.x()[i].hypot(l_poly.y()[i]))
            .fold(0.0_f64, f64::max);
        assert!(
            max_ra > 0.28 && max_ra > max_ra_r6a * 1.15,
            "tight={tight}: expected A to expand past d/4, got max_ra={max_ra}, r6a={max_ra_r6a}"
        );
    }

    // Two m=2 Vogel clusters separated by d=1.0: tight Vogel kappa ~ 2.1461 beats disk kappa=3.0.
    let mut vx = vec![0.0_f64, 0.0, 1.0, 1.0, 20.0];
    let mut vy = vec![0.0_f64, 0.0, 0.0, 0.0, 0.0];
    let cfg_disk = TwinDeclutterConfig::new()
        .with_r_cap_rel(1.0)
        .with_min_pair_rel(0.1)
        .with_margin_policy(ClearanceMarginPolicy::AsymmetricPolytope {
            safety_eps: 1e-3,
            geometry_tight: false,
        })
        .with_iterations(1);
    let cfg_tight =
        cfg_disk
            .clone()
            .with_margin_policy(ClearanceMarginPolicy::AsymmetricPolytope {
                safety_eps: 1e-3,
                geometry_tight: true,
            });
    let mut l_disk = Layout2d::from_xy(vx.clone(), vy.clone()).unwrap();
    let mut l_tight = Layout2d::from_xy(vx.split_off(0), vy.split_off(0)).unwrap();
    declutter_twins_2d(&mut l_disk, &cfg_disk).unwrap();
    declutter_twins_2d(&mut l_tight, &cfg_tight).unwrap();
    assert_eq!(count_knn_intrusions(&l_tight, &[0..2, 2..4]), 0);
    let r_disk = (0..2)
        .map(|i| l_disk.x()[i].hypot(l_disk.y()[i]))
        .fold(0.0_f64, f64::max);
    let r_tight = (0..2)
        .map(|i| l_tight.x()[i].hypot(l_tight.y()[i]))
        .fold(0.0_f64, f64::max);
    assert!(
        r_tight > r_disk * 1.25,
        "expected tight m=2 Vogel radius > 1.25x disk: tight={r_tight}, disk={r_disk}"
    );
}

#[test]
fn asymmetric_polytope_mixed_sizes_and_large_vogel_guarantee_zero_intrusions() {
    // Heterogeneous cluster sizes including m=2,3,7,13,14,24 and m=300 (> 256 cache bound).
    let sizes = [2usize, 3, 7, 13, 14, 24, 300, 4, 8, 12];
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let mut clusters = Vec::new();
    let mut edges = Vec::new();
    for (ci, &m) in sizes.iter().enumerate() {
        let cx = ((ci % 5) as f64) * 1.1;
        let cy = ((ci / 5) as f64) * 1.15;
        let s = xs.len();
        xs.extend(std::iter::repeat_n(cx, m));
        ys.extend(std::iter::repeat_n(cy, m));
        clusters.push(s..(s + m));
    }
    // Add scattered singletons and one external anchor per cluster member.
    let anchor_start = xs.len();
    for (ci, cl) in clusters.iter().enumerate() {
        let cx = ((ci % 5) as f64) * 1.1;
        let cy = ((ci / 5) as f64) * 1.15;
        let m = cl.len();
        for (k, u) in cl.clone().enumerate() {
            let ang = TAU * (k as f64) / (m as f64);
            let ax = cx + 0.52 * ang.cos();
            let ay = cy + 0.52 * ang.sin();
            let aid = xs.len() as u32;
            xs.push(ax);
            ys.push(ay);
            edges.push((u as u32, aid));
        }
    }
    let _ = anchor_start;
    let g = Graph::<()>::from_unweighted_edges(xs.len(), &edges, false, false).unwrap();

    for tight in [false, true] {
        let cfg = TwinDeclutterConfig::new()
            .with_eps_rel(1e-7)
            .with_r_cap_rel(0.1)
            .with_min_pair_rel(0.01)
            .with_margin_policy(ClearanceMarginPolicy::AsymmetricPolytope {
                safety_eps: 1e-3,
                geometry_tight: tight,
            })
            .with_placement_policy(ClusterPlacementPolicy::HybridRingVogelExternalAngle {
                ring_max_size: DEFAULT_HYBRID_RING_MAX_SIZE,
            })
            .with_iterations(1);
        let mut layout = Layout2d::from_xy(xs.clone(), ys.clone()).unwrap();
        let mut decl = TwinDeclutterer::new(cfg).unwrap();
        decl.apply_with_graph(&mut layout, &g).unwrap();
        assert_eq!(
            count_knn_intrusions(&layout, &clusters),
            0,
            "tight={tight} produced k-NN intrusions"
        );
    }

    // RingDirectExternalAngle with geometry_tight=true keeps `(beta, kappa) = (1.0, 3.0)` and
    // fails fast with NumericalBreakdown when a non-uniform m=3 ring cannot meet `min_pair_rel`.
    let anchors = [(10.0_f64, 0.0), (9.0, 4.0), (-10.0, 0.0)];
    let mut dx = vec![0.0_f64; 3];
    let mut dy = vec![0.0_f64; 3];
    let mut dedges = Vec::new();
    for (i, &(ax, ay)) in anchors.iter().enumerate() {
        dx.push(ax);
        dy.push(ay);
        dedges.push((i as u32, (3 + i) as u32));
    }
    let dg = Graph::<()>::from_unweighted_edges(dx.len(), &dedges, false, false).unwrap();
    let cfg_dir = TwinDeclutterConfig::new()
        .with_r_cap_rel(0.002)
        .with_min_pair_rel(0.002)
        .with_margin_policy(ClearanceMarginPolicy::AsymmetricPolytope {
            safety_eps: 1e-3,
            geometry_tight: true,
        })
        .with_placement_policy(ClusterPlacementPolicy::RingDirectExternalAngle)
        .with_iterations(1);
    let mut ld = Layout2d::from_xy(dx, dy).unwrap();
    assert!(matches!(
        declutter_twins_2d_with_graph(&mut ld, &dg, &cfg_dir),
        Err(CoreError::NumericalBreakdown { .. })
    ));
}

#[test]
fn asymmetric_polytope_expands_to_r_cap_beyond_tiny_min_pair_rel() {
    // Regression test: `rho_bar` must be capped by `min(r_cap, ub_1)`, not `r_need`.
    // At production defaults (`min_pair_rel = 5e-7`, `r_cap_rel = 3e-3`), a well-separated
    // twin cluster must expand to `~r_cap`, far past `r_need`, while keeping `kNN_intr = 0`.
    let xs = vec![0.0_f64, 0.0, 100.0, 0.0, 50.0];
    let ys = vec![0.0_f64, 0.0, 0.0, 100.0, 50.0];
    let g = Graph::<()>::from_unweighted_edges(5, &[(0, 2), (1, 3)], false, false).unwrap();
    let diag = (100.0_f64).hypot(100.0);
    let cfg = TwinDeclutterConfig::new()
        .with_r_cap_rel(3e-3)
        .with_min_pair_rel(5e-7)
        .with_margin_policy(ClearanceMarginPolicy::AsymmetricPolytope {
            safety_eps: 1e-3,
            geometry_tight: true,
        })
        .with_placement_policy(ClusterPlacementPolicy::HybridRingVogelExternalAngle {
            ring_max_size: DEFAULT_HYBRID_RING_MAX_SIZE,
        })
        .with_iterations(1);
    let mut layout = Layout2d::from_xy(xs, ys).unwrap();
    declutter_twins_2d_with_graph(&mut layout, &g, &cfg).unwrap();
    assert_eq!(
        count_knn_intrusions(&layout, std::slice::from_ref(&(0..2))),
        0
    );
    let dist = (layout.x()[0] - layout.x()[1]).hypot(layout.y()[0] - layout.y()[1]);
    let expected_min = 0.9 * (3e-3 * diag) * 2.0;
    assert!(
        dist > expected_min,
        "expected full-radius expansion > {expected_min}, got {dist} (diag={diag})"
    );
}

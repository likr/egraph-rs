use egraph_core::{
    CoreError, DeterministicRng, Graph, IterativeSolver, Layout2d, Layout3d, ManifoldKind,
    ManifoldLayout2d,
};

use super::{
    GeodesicGradient, StressMajorizationConfig, StressMajorizationSolver,
    StressSparsificationPolicy,
};

fn path_graph(n: usize) -> Graph<f64> {
    let edges: Vec<(u32, u32)> = (0..(n.saturating_sub(1)))
        .map(|i| (i as u32, (i + 1) as u32))
        .collect();
    Graph::from_edges(n, &edges, None, false, false).unwrap()
}

fn grid_graph(rows: usize, cols: usize) -> Graph<f64> {
    let n = rows * cols;
    let mut edges = Vec::new();
    for r in 0..rows {
        for c in 0..cols {
            let u = (r * cols + c) as u32;
            if c + 1 < cols {
                edges.push((u, u + 1));
            }
            if r + 1 < rows {
                edges.push((u, u + cols as u32));
            }
        }
    }
    Graph::from_edges(n, &edges, None, false, false).unwrap()
}

fn count_active_pairs(n: usize, weights: &[f64], dists: &[f64], min_dist: f64) -> usize {
    let mut count = 0usize;
    for i in 0..n {
        let row = i * n;
        for j in (i + 1)..n {
            if weights[row + j] > 0.0 && dists[row + j] >= min_dist {
                count += 1;
            }
        }
    }
    count
}

fn full_all_pairs_stress(n: usize, dists: &[f64], layout: &Layout2d<f64>) -> f64 {
    let xs = layout.x();
    let ys = layout.y();
    let mut total = 0.0_f64;
    for i in 0..n {
        let row = i * n;
        for j in (i + 1)..n {
            let d_target = dists[row + j];
            if !d_target.is_finite() || d_target <= 0.0 {
                continue;
            }
            let w = 1.0 / (d_target * d_target);
            let norm = (xs[i] - xs[j]).hypot(ys[i] - ys[j]);
            let diff = norm - d_target;
            total += w * diff * diff;
        }
    }
    total
}

fn seeded_2d_layout(n: usize, scale: f64, seed: u64) -> Layout2d<f64> {
    let mut rng = DeterministicRng::from_seed_u64(seed);
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        x.push((rng.next_f64() * 2.0 - 1.0) * scale);
        y.push((rng.next_f64() * 2.0 - 1.0) * scale);
    }
    Layout2d::from_xy(x, y).unwrap()
}

#[test]
fn test_sparsification_none_matches_v6_bit_for_bit() {
    let g = grid_graph(4, 4);
    let default_cfg = StressMajorizationConfig::default();
    let explicit_none_cfg = StressMajorizationConfig::new()
        .with_sparsification(StressSparsificationPolicy::None)
        .with_max_iterations(40);
    let mut base_cfg = default_cfg.clone();
    base_cfg.set_max_iterations(40).unwrap();

    assert_eq!(
        default_cfg.sparsification(),
        StressSparsificationPolicy::None
    );
    assert_eq!(base_cfg, explicit_none_cfg);

    let mut s_base = StressMajorizationSolver::<Layout2d<f64>>::from_graph(&g, base_cfg).unwrap();
    let mut s_none =
        StressMajorizationSolver::<Layout2d<f64>>::from_graph(&g, explicit_none_cfg).unwrap();

    assert_eq!(s_base.weights().len(), s_none.weights().len());
    for (a, b) in s_base.weights().iter().zip(s_none.weights().iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    for (a, b) in s_base.distances().iter().zip(s_none.distances().iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    let mut l_base = seeded_2d_layout(16, 1.5, 19);
    let mut l_none = l_base.clone();
    s_base.run(&mut l_base).unwrap();
    s_none.run(&mut l_none).unwrap();

    for i in 0..16 {
        assert_eq!(l_base.x()[i].to_bits(), l_none.x()[i].to_bits());
        assert_eq!(l_base.y()[i].to_bits(), l_none.y()[i].to_bits());
    }

    // Verify 3D bit-exact parity as well.
    let cfg_3d = StressMajorizationConfig::new()
        .with_sparsification(StressSparsificationPolicy::None)
        .with_max_iterations(20);
    let mut s3_a =
        StressMajorizationSolver::<Layout3d<f64>>::from_graph(&g, cfg_3d.clone()).unwrap();
    let mut s3_b = StressMajorizationSolver::<Layout3d<f64>>::from_graph(
        &g,
        StressMajorizationConfig::default().with_max_iterations(20),
    )
    .unwrap();
    let mut l3_a = Layout3d::<f64>::init(16, 7, 1.0).unwrap();
    let mut l3_b = l3_a.clone();
    s3_a.run(&mut l3_a).unwrap();
    s3_b.run(&mut l3_b).unwrap();
    for i in 0..16 {
        assert_eq!(l3_a.x()[i].to_bits(), l3_b.x()[i].to_bits());
        assert_eq!(l3_a.y()[i].to_bits(), l3_b.y()[i].to_bits());
        assert_eq!(l3_a.z()[i].to_bits(), l3_b.z()[i].to_bits());
    }
}

#[test]
fn test_sparsification_validation_and_rollback() {
    let mut cfg = StressMajorizationConfig::new().with_sparsification(
        StressSparsificationPolicy::DualLeverage {
            epsilon: 0.5,
            seed: 42,
        },
    );
    cfg.validate().unwrap();
    let snapshot = cfg.clone();

    let invalid_epsilons = [0.0, -0.25, 1.0, 1.5];
    for eps in invalid_epsilons {
        for policy in [
            StressSparsificationPolicy::PureResistance {
                epsilon: eps,
                seed: 1,
            },
            StressSparsificationPolicy::DualLeverage {
                epsilon: eps,
                seed: 1,
            },
        ] {
            assert!(matches!(
                cfg.set_sparsification(policy),
                Err(CoreError::InvalidInput(_))
            ));
            assert_eq!(cfg, snapshot);
        }
    }

    let non_finite_epsilons = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
    for eps in non_finite_epsilons {
        for policy in [
            StressSparsificationPolicy::PureResistance {
                epsilon: eps,
                seed: 1,
            },
            StressSparsificationPolicy::DualLeverage {
                epsilon: eps,
                seed: 1,
            },
        ] {
            assert!(matches!(
                cfg.set_sparsification(policy),
                Err(CoreError::NonFiniteValue { .. })
            ));
            assert_eq!(cfg, snapshot);
        }
    }

    let g = path_graph(8);
    let bad_cfg = StressMajorizationConfig::new().with_sparsification(
        StressSparsificationPolicy::DualLeverage {
            epsilon: 1.0,
            seed: 42,
        },
    );
    assert!(matches!(
        StressMajorizationSolver::<Layout2d<f64>>::from_graph(&g, bad_cfg),
        Err(CoreError::InvalidInput(_))
    ));
}

#[test]
fn test_sparsification_seed_reproducibility_and_distinctness() {
    let n = 48;
    let g = path_graph(n);
    for make_policy in [
        |seed| StressSparsificationPolicy::PureResistance {
            epsilon: 0.75,
            seed,
        },
        |seed| StressSparsificationPolicy::DualLeverage {
            epsilon: 0.75,
            seed,
        },
    ] {
        let cfg_a = StressMajorizationConfig::new()
            .with_sparsification(make_policy(42))
            .with_max_iterations(40);
        let cfg_b = StressMajorizationConfig::new()
            .with_sparsification(make_policy(42))
            .with_max_iterations(40);
        let cfg_c = StressMajorizationConfig::new()
            .with_sparsification(make_policy(43))
            .with_max_iterations(40);

        let mut sa = StressMajorizationSolver::<Layout2d<f64>>::from_graph(&g, cfg_a).unwrap();
        let mut sb = StressMajorizationSolver::<Layout2d<f64>>::from_graph(&g, cfg_b).unwrap();
        let sc = StressMajorizationSolver::<Layout2d<f64>>::from_graph(&g, cfg_c).unwrap();

        for (wa, wb) in sa.weights().iter().zip(sb.weights().iter()) {
            assert_eq!(wa.to_bits(), wb.to_bits());
        }
        assert!(
            sa.weights()
                .iter()
                .zip(sc.weights().iter())
                .any(|(wa, wc)| wa.to_bits() != wc.to_bits()),
            "distinct seeds must produce distinct sparsified weights"
        );

        let mut la = seeded_2d_layout(n, 1.0, 99);
        let mut lb = la.clone();
        sa.run(&mut la).unwrap();
        sb.run(&mut lb).unwrap();
        for i in 0..n {
            assert_eq!(la.x()[i].to_bits(), lb.x()[i].to_bits());
            assert_eq!(la.y()[i].to_bits(), lb.y()[i].to_bits());
        }
    }
}

#[test]
fn test_t119_pure_resistance_vs_dual_leverage_on_long_path() {
    // T119(a)-(b): On P_N, PureResistance concentrates leverage on short-range edges and drops
    // long-range pairs by Theta(N / (ln N)^2), degrading global chain geometry and full stress
    // compared to DualLeverage at the same expected pair budget.
    let n = 96;
    let g = path_graph(n);
    let exact_solver = StressMajorizationSolver::<Layout2d<f64>>::from_graph(
        &g,
        StressMajorizationConfig::new().with_max_iterations(120),
    )
    .unwrap();
    let dists_exact = exact_solver.distances();

    let mut exact_layout = seeded_2d_layout(n, 1.0, 123);
    let mut exact_run = exact_solver.clone();
    exact_run.run(&mut exact_layout).unwrap();
    let exact_end_dist = (exact_layout.x()[0] - exact_layout.x()[n - 1])
        .hypot(exact_layout.y()[0] - exact_layout.y()[n - 1]);
    assert!(exact_end_dist > (n as f64) * 0.90);

    let total_pairs = n * (n - 1) / 2;
    let mut pure_far_sum = 0usize;
    let mut dual_far_sum = 0usize;
    let mut pure_stress_sum = 0.0_f64;
    let mut dual_stress_sum = 0.0_f64;
    let mut pure_end_sum = 0.0_f64;
    let mut dual_end_sum = 0.0_f64;

    let seeds = [10_u64, 20, 30, 42, 77];
    for &seed in &seeds {
        let cfg_pure = StressMajorizationConfig::new()
            .with_sparsification(StressSparsificationPolicy::PureResistance {
                epsilon: 0.85,
                seed,
            })
            .with_max_iterations(120);
        let cfg_dual = StressMajorizationConfig::new()
            .with_sparsification(StressSparsificationPolicy::DualLeverage {
                epsilon: 0.85,
                seed,
            })
            .with_max_iterations(120);

        let mut s_pure =
            StressMajorizationSolver::<Layout2d<f64>>::from_graph(&g, cfg_pure).unwrap();
        let mut s_dual =
            StressMajorizationSolver::<Layout2d<f64>>::from_graph(&g, cfg_dual).unwrap();

        let kept_pure = count_active_pairs(n, s_pure.weights(), dists_exact, 1.0);
        let kept_dual = count_active_pairs(n, s_dual.weights(), dists_exact, 1.0);
        assert!(kept_pure < total_pairs / 4);
        assert!(kept_dual < total_pairs / 4);

        let far_pure = count_active_pairs(n, s_pure.weights(), dists_exact, (n / 2) as f64);
        let far_dual = count_active_pairs(n, s_dual.weights(), dists_exact, (n / 2) as f64);
        pure_far_sum += far_pure;
        dual_far_sum += far_dual;
        assert!(
            far_dual > far_pure,
            "seed {seed}: DualLeverage should retain more far pairs than PureResistance ({far_dual} vs {far_pure})"
        );

        let mut l_pure = seeded_2d_layout(n, 1.0, seed);
        let mut l_dual = l_pure.clone();
        s_pure.run(&mut l_pure).unwrap();
        s_dual.run(&mut l_dual).unwrap();
        assert!(l_pure.is_all_finite());
        assert!(l_dual.is_all_finite());

        pure_stress_sum += full_all_pairs_stress(n, dists_exact, &l_pure);
        dual_stress_sum += full_all_pairs_stress(n, dists_exact, &l_dual);
        pure_end_sum +=
            (l_pure.x()[0] - l_pure.x()[n - 1]).hypot(l_pure.y()[0] - l_pure.y()[n - 1]);
        dual_end_sum +=
            (l_dual.x()[0] - l_dual.x()[n - 1]).hypot(l_dual.y()[0] - l_dual.y()[n - 1]);
    }

    assert!(
        dual_far_sum >= pure_far_sum * 2,
        "DualLeverage far pairs ({dual_far_sum}) should exceed 2x PureResistance ({pure_far_sum})"
    );
    assert!(
        dual_end_sum > pure_end_sum,
        "DualLeverage mean chain span ({dual_end_sum}) should exceed PureResistance ({pure_end_sum})"
    );
    assert!(
        dual_stress_sum < pure_stress_sum,
        "DualLeverage mean full stress ({dual_stress_sum}) should be lower than PureResistance ({pure_stress_sum})"
    );
}

#[test]
fn test_sparsification_edge_cases_and_riemannian_manifold() {
    let policy = StressSparsificationPolicy::DualLeverage {
        epsilon: 0.7,
        seed: 7,
    };
    let cfg = StressMajorizationConfig::new()
        .with_sparsification(policy)
        .with_max_iterations(25);

    // n = 0, 1, 2 edge cases remain safe no-ops.
    for n in [0usize, 1, 2] {
        let g = path_graph(n);
        let mut solver =
            StressMajorizationSolver::<Layout2d<f64>>::from_graph(&g, cfg.clone()).unwrap();
        let mut layout = seeded_2d_layout(n, 1.0, 11);
        assert!(solver.run(&mut layout).unwrap().is_finished());
        assert!(layout.is_all_finite());
    }

    // Disconnected graph with an isolated node works cleanly.
    let mut disc_edges = Vec::new();
    for i in 0..19_u32 {
        disc_edges.push((i, i + 1));
    }
    for i in 20..39_u32 {
        disc_edges.push((i, i + 1));
    }
    let g_disc = Graph::<()>::from_unweighted_edges(41, &disc_edges, false, false).unwrap();
    let mut s_disc =
        StressMajorizationSolver::<Layout2d<f64>>::from_unweighted_graph(&g_disc, cfg.clone())
            .unwrap();
    let mut l_disc = seeded_2d_layout(41, 1.0, 55);
    let iso_x = l_disc.x()[40];
    let iso_y = l_disc.y()[40];
    assert!(s_disc.run(&mut l_disc).unwrap().is_finished());
    assert!(l_disc.is_all_finite());
    assert_eq!(l_disc.x()[40], iso_x);
    assert_eq!(l_disc.y()[40], iso_y);

    // GeodesicGradient on ManifoldLayout2d also consumes sparsified weights cleanly.
    let g_grid = grid_graph(6, 6);
    let mut s_riem =
        StressMajorizationSolver::<ManifoldLayout2d<f64>, GeodesicGradient>::from_graph(
            &g_grid, cfg,
        )
        .unwrap();
    let mut l_riem =
        ManifoldLayout2d::<f64>::init(ManifoldKind::HyperbolicPoincare, 36, 13, 0.4).unwrap();
    let before = s_riem.compute_stress(&l_riem).unwrap();
    assert!(s_riem.run(&mut l_riem).unwrap().is_finished());
    assert!(l_riem.validate_finite().is_ok());
    assert!(s_riem.compute_stress(&l_riem).unwrap() <= before);
}

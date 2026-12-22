use egraph_core::{Graph, IterativeSolver, Layout2d, LayoutNd};

use crate::test_support::barbell_graph;
use crate::{
    DrGraphConfig, DrGraphSolver, GraphCneConfig, GraphCneObjective, GraphCneSolver,
    LargeVisConfig, LargeVisSolver,
};

#[test]
fn test_graph_cne_symmetric_negative_fixes_collapse_and_centroid_drift() {
    let n = 10usize;
    let mut edges = Vec::new();
    for i in 0..n as u32 {
        for j in (i + 1)..n as u32 {
            edges.push((i, j));
        }
    }
    let k10 = Graph::<f64>::from_edges(n, &edges, None, false, false).unwrap();

    let regular_simplex = |r_init: f64| -> LayoutNd<f64> {
        let scale = r_init / std::f64::consts::SQRT_2;
        let inv_n = 1.0 / (n as f64);
        let mut coords = vec![0.0_f64; n * n];
        for i in 0..n {
            for d in 0..n {
                let e = if i == d { 1.0 } else { 0.0 };
                coords[i * n + d] = scale * (e - inv_n);
            }
        }
        LayoutNd::from_flat(n, n, &coords).unwrap()
    };
    let mean_pair_dist = |layout: &LayoutNd<f64>| -> f64 {
        let coords = layout.coords();
        let mut sum = 0.0;
        let mut cnt = 0usize;
        for i in 0..n {
            for j in (i + 1)..n {
                let mut d2 = 0.0;
                for d in 0..n {
                    let diff = coords[i * n + d] - coords[j * n + d];
                    d2 += diff * diff;
                }
                sum += d2.sqrt();
                cnt += 1;
            }
        }
        sum / (cnt as f64)
    };
    let centroid_norm = |layout: &LayoutNd<f64>| -> f64 {
        let coords = layout.coords();
        let mut sum_sq = 0.0;
        for d in 0..n {
            let mut mean_d = 0.0;
            for i in 0..n {
                mean_d += coords[i * n + d];
            }
            mean_d /= n as f64;
            sum_sq += mean_d * mean_d;
        }
        sum_sq.sqrt()
    };

    // 1. InfoNce with symmetric two-sided negatives on regular simplex: zero centroid drift and
    // scale-neutral equilibrium (no 2:1 collapse).
    let infonce_cfg = GraphCneConfig::new()
        .with_objective(GraphCneObjective::InfoNce)
        .with_negative_samples(5)
        .with_iterations(120)
        .with_initial_lr(0.02)
        .with_min_lr(0.02)
        .with_repulsion_weight(1.0)
        .with_seed(42);
    let mut l_infonce = regular_simplex(1.2);
    GraphCneSolver::<LayoutNd<f64>>::new(&k10, infonce_cfg)
        .unwrap()
        .run(&mut l_infonce)
        .unwrap();
    assert!(
        centroid_norm(&l_infonce) < 1e-12,
        "expected zero centroid drift under symmetric InfoNce, got {}",
        centroid_norm(&l_infonce)
    );
    let r_infonce = mean_pair_dist(&l_infonce);
    assert!(
        (r_infonce - 1.2).abs() < 0.15,
        "expected symmetric InfoNce to be scale-neutral near 1.2, got {r_infonce}"
    );

    // 2. NegTSne: rho <= (1 - N^{-m})^{-1} collapses, while rho > (1 - N^{-m})^{-1} stabilizes at sqrt(rho*(1-N^-m)-1).
    let rho_crit = GraphCneConfig::min_neg_tsne_repulsion_weight(n, 5);
    assert!((rho_crit - 1.0 / (1.0 - 10.0_f64.powi(-5))).abs() < 1e-12);

    let neg_collapse_cfg = GraphCneConfig::new()
        .with_objective(GraphCneObjective::NegTSne)
        .with_negative_samples(5)
        .with_iterations(400)
        .with_initial_lr(0.1)
        .with_min_lr(0.1)
        .with_repulsion_weight(1.0)
        .with_seed(42);
    let mut l_col = regular_simplex(0.5);
    GraphCneSolver::<LayoutNd<f64>>::new(&k10, neg_collapse_cfg)
        .unwrap()
        .run(&mut l_col)
        .unwrap();
    assert!(
        mean_pair_dist(&l_col) < 0.15,
        "expected NegTSne rho <= rho_crit to collapse from 0.5 toward 0, got {}",
        mean_pair_dist(&l_col)
    );

    let neg_stable_cfg = GraphCneConfig::neg_tsne()
        .with_negative_samples(5)
        .with_iterations(200)
        .with_initial_lr(0.02)
        .with_min_lr(0.02)
        .with_seed(42);
    let mut l_stable = regular_simplex(1.0);
    GraphCneSolver::<LayoutNd<f64>>::new(&k10, neg_stable_cfg)
        .unwrap()
        .run(&mut l_stable)
        .unwrap();
    assert!(centroid_norm(&l_stable) < 1e-12);
    let r_stable = mean_pair_dist(&l_stable);
    let r_eq_sym = (2.0 * (1.0 - 10.0_f64.powi(-5)) - 1.0).sqrt();
    assert!(
        (r_stable - r_eq_sym).abs() < 0.15,
        "expected NegTSne rho=2.0 equilibrium near {r_eq_sym}, got {r_stable}"
    );
}

#[test]
fn test_graph_cne_infonce_jensen_o1_over_m_bias() {
    // Heterogeneous negative kernel distribution w_uk in {0.1, 0.9} with mean 0.5, var 0.16.
    // Exact expectation over K ~ Binomial(m, 0.5) isolates the O(1/m) Jensen gap and O(1/m^2) remainder.
    let w_uv = 0.5_f64;
    let rho = 1.0_f64;
    let w_bar = 0.5_f64;
    let var_w = 0.16_f64;

    let mut prev_rem = f64::INFINITY;
    for m in [10usize, 40, 160] {
        let mut probs = vec![1.0_f64];
        for _ in 0..m {
            let mut next = vec![0.0_f64; probs.len() + 1];
            for (k, &p) in probs.iter().enumerate() {
                next[k] += 0.5 * p;
                next[k + 1] += 0.5 * p;
            }
            probs = next;
        }
        let mut exact_e_log = 0.0_f64;
        for (k, &p) in probs.iter().enumerate() {
            let s = w_uv + rho * (0.1 * ((m - k) as f64) + 0.9 * (k as f64));
            exact_e_log += p * s.ln();
        }
        let mu_s = w_uv + rho * (m as f64) * w_bar;
        let jensen_corr = (rho * rho * (m as f64) * var_w) / (2.0 * mu_s * mu_s);
        let pred_e_log = mu_s.ln() - jensen_corr;
        let rem = (exact_e_log - pred_e_log).abs();
        assert!(
            rem < 3.0e-3,
            "m={m}: exact={exact_e_log}, pred={pred_e_log}, rem={rem}"
        );
        if m > 10 {
            assert!(
                rem < prev_rem * 0.1,
                "expected ~O(1/m^2) remainder decay: {rem} vs {prev_rem}"
            );
        }
        prev_rem = rem;
    }
}

#[test]
fn test_largevis_and_drgraph_equilibria_and_coarse_inter_cluster() {
    let n = 10usize;
    let mut edges = Vec::new();
    for i in 0..n as u32 {
        for j in (i + 1)..n as u32 {
            edges.push((i, j));
        }
    }
    let k10 = Graph::<f64>::from_edges(n, &edges, None, false, false).unwrap();

    let regular_simplex = |r_init: f64| -> LayoutNd<f64> {
        let scale = r_init / std::f64::consts::SQRT_2;
        let inv_n = 1.0 / (n as f64);
        let mut coords = vec![0.0_f64; n * n];
        for i in 0..n {
            for d in 0..n {
                let e = if i == d { 1.0 } else { 0.0 };
                coords[i * n + d] = scale * (e - inv_n);
            }
        }
        LayoutNd::from_flat(n, n, &coords).unwrap()
    };
    let mean_pair_dist = |layout: &LayoutNd<f64>| -> f64 {
        let coords = layout.coords();
        let mut sum = 0.0;
        let mut cnt = 0usize;
        for i in 0..n {
            for j in (i + 1)..n {
                let mut d2 = 0.0;
                for d in 0..n {
                    let diff = coords[i * n + d] - coords[j * n + d];
                    d2 += diff * diff;
                }
                sum += d2.sqrt();
                cnt += 1;
            }
        }
        sum / (cnt as f64)
    };

    // 1. LargeVis on regular simplex K_10: 1-sided C11 equilibrium sqrt(4.5 * 7 / 2) = 3.9686 vs 2-sided 5.6125.
    let lv_cfg = LargeVisConfig::default()
        .with_iterations(400)
        .with_initial_lr(0.005)
        .with_min_lr(0.005)
        .with_seed(42);
    let mut l_lv1 = regular_simplex(4.0);
    let mut lv1 = LargeVisSolver::<LayoutNd<f64>>::new(&k10, lv_cfg.clone()).unwrap();
    assert!(!lv1.symmetric_negative());
    lv1.run(&mut l_lv1).unwrap();
    let r_lv1 = mean_pair_dist(&l_lv1);
    assert!(
        (r_lv1 - 3.9686).abs() < 0.25,
        "expected LargeVis 1-sided K_10 equilibrium ~3.9686, got {r_lv1}"
    );

    let mut l_lv2 = regular_simplex(5.5);
    let mut lv2 = LargeVisSolver::<LayoutNd<f64>>::new(&k10, lv_cfg).unwrap();
    lv2.set_symmetric_negative(true);
    assert!(lv2.symmetric_negative());
    lv2.run(&mut l_lv2).unwrap();
    let r_lv2 = mean_pair_dist(&l_lv2);
    assert!(
        (r_lv2 - 5.6125).abs() < 0.35 && r_lv2 > r_lv1 + 1.0,
        "expected LargeVis 2-sided K_10 equilibrium ~5.6125, got {r_lv2}"
    );

    // 2. DRGraph fine on regular simplex K_10: 1-sided C11 equilibrium (4.5 * 0.1 / 2)^(1/4) = 0.6887 vs 2-sided 0.8190.
    let dr_fine_cfg = DrGraphConfig::default()
        .with_k_order(1)
        .with_b(2.0)
        .with_gamma_fine(0.1)
        .with_gamma_coarse(0.1)
        .with_iterations(400)
        .with_initial_lr(0.005)
        .with_min_lr(0.005)
        .with_seed(42);
    let mut l_dr1 = regular_simplex(0.7);
    let mut dr1 = DrGraphSolver::<LayoutNd<f64>>::new(&k10, dr_fine_cfg.clone()).unwrap();
    assert!(!dr1.symmetric_negative());
    dr1.run(&mut l_dr1).unwrap();
    let r_dr1 = mean_pair_dist(&l_dr1);
    assert!(
        (r_dr1 - 0.6887).abs() < 0.08,
        "expected DRGraph 1-sided K_10 equilibrium ~0.6887, got {r_dr1}"
    );

    let mut l_dr2 = regular_simplex(0.8);
    let mut dr2 = DrGraphSolver::<LayoutNd<f64>>::new(&k10, dr_fine_cfg).unwrap();
    dr2.set_symmetric_negative(true);
    assert!(dr2.symmetric_negative());
    dr2.run(&mut l_dr2).unwrap();
    let r_dr2 = mean_pair_dist(&l_dr2);
    assert!(
        (r_dr2 - 0.8190).abs() < 0.08 && r_dr2 > r_dr1 + 0.05,
        "expected DRGraph 2-sided K_10 equilibrium ~0.8190, got {r_dr2}"
    );

    // 3. DRGraph multilevel coarse level uses inter-cluster uc != vc sampling without 10x explosion.
    let bb = barbell_graph(12);
    let dr_bb_cfg = DrGraphConfig::default()
        .with_k_order(1)
        .with_b(2.0)
        .with_gamma_coarse(0.01)
        .with_gamma_fine(0.1)
        .with_coarsen_stop_ratio(0.85)
        .with_iterations(200)
        .with_seed(42);
    let mut dr_bb = DrGraphSolver::<Layout2d<f64>>::new(&bb, dr_bb_cfg).unwrap();
    assert!(dr_bb.num_levels() >= 2);
    let mut l_bb = Layout2d::<f64>::zeros(bb.num_nodes());
    dr_bb.run(&mut l_bb).unwrap();
    assert!(l_bb.is_all_finite());
    let c0x = l_bb.x()[..12].iter().sum::<f64>() / 12.0;
    let c0y = l_bb.y()[..12].iter().sum::<f64>() / 12.0;
    let c1x = l_bb.x()[12..].iter().sum::<f64>() / 12.0;
    let c1y = l_bb.y()[12..].iter().sum::<f64>() / 12.0;
    let sep = (c0x - c1x).hypot(c0y - c1y);
    assert!(
        sep > 0.3,
        "expected multilevel DRGraph barbell separation, got {sep}"
    );
}

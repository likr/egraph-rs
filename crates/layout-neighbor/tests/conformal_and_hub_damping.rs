use std::collections::VecDeque;

use egraph_core::{
    CoreError, CoreResult, Graph, IterativeSolver, Layout2d, Layout3d, LayoutNd, SolverStatus,
};
use egraph_layout_neighbor::{
    BarnesHut, Exact, FitFft, IbUmapConfig, IbUmapHubDamping, IbUmapSolver, LinearFft,
    MetricAnchorWeighting, TsNetBackend2d, TsNetConfig, TsNetSolver, TsNetStage,
    UnifiedMetricAnchor, compute_median_row_sum_hub_eta, extract_1hop_tether_weights,
    median_positive_row_sum,
};
use egraph_neighborhood::graph_12hop_row_normalized_probabilities;

fn make_grid(rows: usize, cols: usize) -> Graph<()> {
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
    Graph::<()>::from_unweighted_edges(n, &edges, false, false).unwrap()
}

fn make_hub_and_grid() -> Graph<()> {
    let n = 17;
    let mut edges = Vec::new();
    for r in 0..4usize {
        for c in 0..4usize {
            let u = (r * 4 + c) as u32;
            if c + 1 < 4 {
                edges.push((u, u + 1));
            }
            if r + 1 < 4 {
                edges.push((u, u + 4));
            }
            edges.push((16, u));
        }
    }
    Graph::<()>::from_unweighted_edges(n, &edges, false, false).unwrap()
}

fn bfs_u32(g: &Graph<()>, src: usize) -> Vec<u32> {
    let n = g.num_nodes();
    let mut dist = vec![u32::MAX; n];
    let mut q = VecDeque::new();
    dist[src] = 0;
    q.push_back(src);
    while let Some(u) = q.pop_front() {
        let nd = dist[u] + 1;
        for &v in g.neighbors(u) {
            let vi = v as usize;
            if dist[vi] == u32::MAX {
                dist[vi] = nd;
                q.push_back(vi);
            }
        }
    }
    dist
}

fn grid_init_2d(rows: usize, cols: usize) -> Layout2d<f64> {
    let n = rows * cols;
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for r in 0..rows {
        for c in 0..cols {
            x.push(c as f64 - 0.5 * (cols as f64 - 1.0));
            y.push(r as f64 - 0.5 * (rows as f64 - 1.0));
        }
    }
    Layout2d::from_xy(x, y).unwrap()
}

#[test]
fn ib_umap_hub_damping_policies_and_validation() {
    let g = make_hub_and_grid();
    let n = g.num_nodes();
    let probs = graph_12hop_row_normalized_probabilities(&g, 0.25, Some(16), 42).unwrap();

    assert_eq!(median_positive_row_sum(&[]), 1.0);
    assert_eq!(median_positive_row_sum(&[0.0, f64::NAN, -1.0]), 1.0);
    let helper_eta = compute_median_row_sum_hub_eta(&[2.0, 2.0, 2.0, 20.0]);
    assert!((helper_eta[0] - 1.0).abs() < 1e-12);
    assert!((helper_eta[3] - 0.1).abs() < 1e-12);

    let cfg_med = IbUmapConfig::new()
        .with_iterations(3)
        .with_hub_damping_mode(IbUmapHubDamping::MedianRowSum)
        .with_normalize_attraction_by_median_row_sum(true);
    let mut s_med = IbUmapSolver::<Layout2d<f64>, Exact>::from_fuzzy_set_ref_with_backend(
        &probs,
        None,
        cfg_med,
        Exact::default(),
    )
    .unwrap();
    assert!(s_med.inv_median_row_sum() > 0.0 && s_med.inv_median_row_sum() <= 1.0);
    assert!(s_med.hub_eta()[0] >= s_med.hub_eta()[16]);
    let mut l_med = Layout2d::<f64>::init(n, 7, 2.0).unwrap();
    s_med.run(&mut l_med).unwrap();
    assert!(l_med.is_all_finite());

    let degs: Vec<u32> = (0..n).map(|u| g.degree(u) as u32).collect();
    let cfg_pow = IbUmapConfig::new()
        .with_iterations(2)
        .with_hub_damping_mode(IbUmapHubDamping::InverseDegreePower { exponent: 0.5 });
    let s_pow = IbUmapSolver::<Layout2d<f64>, Exact>::from_fuzzy_set_ref_with_backend(
        &probs,
        Some(&degs),
        cfg_pow,
        Exact::default(),
    )
    .unwrap();
    assert!((s_pow.hub_eta()[16] - (16.0_f64).powf(-0.5)).abs() < 1e-12);

    let explicit: Vec<f64> = (0..n).map(|i| 0.25 + 0.02 * (i as f64)).collect();
    let cfg_exp = IbUmapConfig::new()
        .with_iterations(2)
        .with_hub_eta(explicit.clone());
    let s_exp = IbUmapSolver::<Layout2d<f64>, Exact>::from_fuzzy_set_ref_with_backend(
        &probs,
        None,
        cfg_exp,
        Exact::default(),
    )
    .unwrap();
    assert_eq!(s_exp.hub_eta(), explicit.as_slice());

    let mut cfg_legacy = IbUmapConfig::new().with_iterations(2);
    cfg_legacy.hub_damping = false;
    let s_legacy = IbUmapSolver::<Layout2d<f64>, Exact>::from_fuzzy_set_ref_with_backend(
        &probs,
        None,
        cfg_legacy,
        Exact::default(),
    )
    .unwrap();
    assert!(s_legacy.hub_eta().iter().all(|&e| (e - 1.0).abs() < 1e-15));

    let mut cfg_conflict =
        IbUmapConfig::new().with_hub_damping_mode(IbUmapHubDamping::MedianRowSum);
    cfg_conflict.hub_damping = false;
    assert!(matches!(
        cfg_conflict.validate(),
        Err(CoreError::InvalidInput(_))
    ));

    let bad_len = IbUmapConfig::new().with_hub_eta(vec![1.0; n - 1]);
    assert!(matches!(
        IbUmapSolver::<Layout2d<f64>, Exact>::from_fuzzy_set_ref_with_backend(
            &probs,
            None,
            bad_len,
            Exact::default()
        ),
        Err(CoreError::DimensionMismatch { .. })
    ));
    let bad_neg = IbUmapConfig::new().with_hub_eta(vec![-0.1; n]);
    assert!(matches!(
        bad_neg.validate(),
        Err(CoreError::InvalidInput(_))
    ));
    let bad_exp = IbUmapConfig::new()
        .with_hub_damping_mode(IbUmapHubDamping::InverseDegreePower { exponent: -1.0 });
    assert!(matches!(
        bad_exp.validate(),
        Err(CoreError::InvalidInput(_))
    ));
}

#[test]
fn conformal_tsnet_tether_metric_anchor_kernels_and_fail_fast_guards() -> CoreResult<()> {
    let g = make_grid(12, 3);
    let n = g.num_nodes();
    let probs = graph_12hop_row_normalized_probabilities(&g, 0.25, Some(16), 42)?;

    let tw0 = extract_1hop_tether_weights(&g, &probs, 0.0)?;
    let tw2 = extract_1hop_tether_weights(&g, &probs, 2.0)?;
    assert_eq!(tw0.len(), probs.indices().len());
    assert!(tw0.iter().all(|&w| w == 0.0 || w == 1.0));
    assert!(tw0.contains(&1.0));
    assert!(tw0.contains(&0.0));
    assert!(tw2.iter().any(|&w| (w - 0.25).abs() < 1e-6));
    assert!(tw2.iter().any(|&w| (w - (4.0 / 9.0)).abs() < 1e-6));

    let dir_g = Graph::<()>::from_unweighted_edges(3, &[(0, 1), (1, 2)], true, false)?;
    let dir_p = graph_12hop_row_normalized_probabilities(&dir_g, 0.25, None, 1)?;
    let dir_tw = extract_1hop_tether_weights(&dir_g, &dir_p, 0.0)?;
    let dir_tw2 = extract_1hop_tether_weights(&dir_g, &dir_p, 2.0)?;
    assert_eq!(dir_tw.iter().filter(|&&w| w == 1.0).count(), 4);
    assert_eq!(
        dir_tw2.iter().filter(|&&w| (w - 1.0).abs() < 1e-6).count(),
        4
    );

    let pivots = [0u32, 2, 18, 33, 35];
    let mut dists_u32 = Vec::with_capacity(pivots.len() * n);
    for &p in &pivots {
        dists_u32.extend(bfs_u32(&g, p as usize));
    }
    let dists_f64: Vec<f64> = dists_u32
        .iter()
        .map(|&d| {
            if d == u32::MAX {
                f64::INFINITY
            } else {
                d as f64
            }
        })
        .collect();
    let weighting = MetricAnchorWeighting::LongRangeGated {
        d_gate: 2.0,
        power: 1.5,
    };
    let a_u32 = UnifiedMetricAnchor::from_hop_pivots(n, &pivots, &dists_u32, 5, weighting, 0.05)?;
    let a_f64 = UnifiedMetricAnchor::from_f64_pivots(n, &pivots, &dists_f64, 5, weighting, 0.05)?;
    assert_eq!(a_u32.pivot_distances(), a_f64.pivot_distances());
    assert_eq!(a_u32.weights(), a_f64.weights());
    assert!(a_u32.active_fraction() > 0.0 && a_u32.active_fraction() < 1.0);

    let emb: Vec<f64> = (0..n)
        .flat_map(|i| [(i / 3) as f64, (i % 3) as f64])
        .collect();
    let a_emb = UnifiedMetricAnchor::from_embedding_pivots(n, 2, &emb, &pivots, 5, 0.1, 2.0, 0.05)?;
    assert_eq!(a_emb.num_nodes(), n);
    assert_eq!(a_emb.pivots(), &pivots);

    let cfg_screened =
        TsNetConfig::conformal_screened_preset(n, 0.35, 0.15, 0.4).with_stages(vec![
            TsNetStage::new()
                .with_iterations(15)
                .with_exaggeration(2.0)
                .with_lambda_c(0.0)
                .with_lambda_metric(0.4)
                .with_coercive_1hop(0.15),
            TsNetStage::new()
                .with_iterations(15)
                .with_exaggeration(1.0)
                .with_lambda_c(0.0)
                .with_lambda_metric(0.3)
                .with_spring_1hop(0.05)
                .with_spring_deadzone(1.0),
        ]);
    let mut s_fft =
        TsNetSolver::<Layout2d<f64>, FitFft>::from_probabilities_with_conformal_and_backend(
            probs.clone(),
            Some(tw2.clone()),
            Some(a_u32.clone()),
            cfg_screened,
            FitFft::default(),
        )?;
    assert_eq!(s_fft.edge_tether().unwrap().len(), tw2.len());
    assert_eq!(s_fft.metric_anchor().unwrap().num_nodes(), n);
    let mut l_grid = grid_init_2d(12, 3);
    assert_eq!(s_fft.run(&mut l_grid)?, SolverStatus::Completed);
    assert!(l_grid.is_all_finite());
    let span_x = l_grid.x().iter().copied().fold(f64::NEG_INFINITY, f64::max)
        - l_grid.x().iter().copied().fold(f64::INFINITY, f64::min);
    let span_y = l_grid.y().iter().copied().fold(f64::NEG_INFINITY, f64::max)
        - l_grid.y().iter().copied().fold(f64::INFINITY, f64::min);
    let aspect = span_x.max(span_y) / span_x.min(span_y).max(1e-9);
    assert!(
        aspect > 2.0,
        "expected elongated aspect > 2.0, got {aspect}"
    );

    let cfg_gamma = TsNetConfig::conformal_gamma_preset(n, 1.5, 0.1, 0.2)
        .with_jacobi_precondition(false)
        .with_stage3_decay_tether_to_zero(true)
        .with_stages(vec![
            TsNetStage::new()
                .with_iterations(4)
                .with_lambda_metric(0.2)
                .with_coercive_1hop(0.1),
        ]);
    let mut s_lin = TsNetSolver::<Layout2d<f64>, LinearFft>::from_probabilities_with_conformal(
        probs.clone(),
        Some(tw2.clone()),
        Some(a_u32.clone()),
        cfg_gamma.clone(),
    )?;
    let mut l2 = grid_init_2d(12, 3);
    s_lin.run(&mut l2)?;
    assert!(l2.is_all_finite());

    let mut s_3d =
        TsNetSolver::<Layout3d<f64>, Exact>::from_probabilities_with_conformal_and_backend(
            probs.clone(),
            Some(tw2.clone()),
            Some(a_u32.clone()),
            cfg_gamma.clone(),
            Exact::default(),
        )?;
    let mut l3 = Layout3d::<f64>::init(n, 5, 2.0)?;
    s_3d.run(&mut l3)?;
    assert!(l3.is_all_finite());

    let mut s_nd =
        TsNetSolver::<LayoutNd<f64>, Exact>::from_probabilities_with_conformal_and_backend(
            probs.clone(),
            Some(tw2.clone()),
            Some(a_u32.clone()),
            cfg_gamma.clone(),
            Exact::default(),
        )?;
    let mut lnd = LayoutNd::<f64>::init(n, 4, 5, 2.0)?;
    let before_nd = lnd.coords().to_vec();
    s_nd.run(&mut lnd)?;
    assert!(lnd.coords().iter().all(|v| v.is_finite()));
    assert_ne!(lnd.coords(), before_nd.as_slice());

    // Zero-fallback fail-fast guards.
    assert!(matches!(
        TsNetSolver::<Layout2d<f64>, BarnesHut>::from_probabilities_with_conformal_and_backend(
            probs.clone(),
            Some(tw2.clone()),
            Some(a_u32.clone()),
            cfg_gamma.clone(),
            BarnesHut::default(),
        ),
        Err(CoreError::UnsupportedOperation(_))
    ));
    assert!(matches!(
        TsNetSolver::<Layout2d<f64>, TsNetBackend2d>::from_probabilities_with_conformal_and_backend(
            probs.clone(),
            Some(tw2.clone()),
            Some(a_u32.clone()),
            cfg_gamma.clone(),
            TsNetBackend2d::BarnesHut(BarnesHut::default()),
        ),
        Err(CoreError::UnsupportedOperation(_))
    ));
    assert!(matches!(
        TsNetSolver::<Layout2d<f64>, Exact>::from_probabilities_with_conformal_and_backend(
            probs.clone(),
            None,
            Some(a_u32),
            cfg_gamma.clone(),
            Exact::default(),
        ),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        TsNetSolver::<Layout2d<f64>, Exact>::from_probabilities_with_conformal_and_backend(
            probs,
            Some(tw2),
            None,
            cfg_gamma,
            Exact::default(),
        ),
        Err(CoreError::InvalidInput(_))
    ));
    Ok(())
}

#[test]
fn unified_metric_anchor_extreme_scales_and_pivot_bounds() -> CoreResult<()> {
    // 1. Large finite f64 distances (d = 1e20) where raw 1 / d^2 = 1e-40 underflows f32:
    // f64 max-scaled normalization must preserve exact positive normalized f32 weights summing to ~1.
    let n = 4;
    let pivots = [0u32, 3u32];
    let huge_d = 1e20_f64;
    let dists_huge = [
        0.0,
        huge_d,
        2.0 * huge_d,
        3.0 * huge_d,
        3.0 * huge_d,
        2.0 * huge_d,
        huge_d,
        0.0,
    ];
    let anchor_huge = UnifiedMetricAnchor::from_f64_pivots(
        n,
        &pivots,
        &dists_huge,
        2,
        MetricAnchorWeighting::BalancedInvD2,
        0.05,
    )?;
    assert!(anchor_huge.weights().iter().all(|w| w.is_finite()));
    let w_sum: f64 = anchor_huge.weights().iter().map(|&w| f64::from(w)).sum();
    assert!(
        (w_sum - 1.0).abs() < 1e-5,
        "expected normalized weights summing to ~1.0 at d=1e20, got {w_sum}"
    );
    assert!(
        anchor_huge.weights().iter().filter(|&&w| w > 0.0).count() == 6,
        "all 6 non-zero distances should remain strictly positive after f64 normalization"
    );

    // 2. Small min_dist with steep power (1e-4^-10 = 1e40 overflows f32 before normalization):
    // f64 max-scaled normalization must avoid Inf/NaN and produce valid normalized f32 weights.
    let emb = [0.0, 0.0, 1e-4, 0.0, 2e-4, 0.0, 3e-4, 0.0];
    let anchor_steep =
        UnifiedMetricAnchor::from_embedding_pivots(n, 2, &emb, &pivots, 2, 1e-4, 10.0, 0.05)?;
    assert!(anchor_steep.weights().iter().all(|w| w.is_finite()));
    let w_steep_sum: f64 = anchor_steep.weights().iter().map(|&w| f64::from(w)).sum();
    assert!(
        (w_steep_sum - 1.0).abs() < 1e-5,
        "expected normalized weights summing to ~1.0 for steep power, got {w_steep_sum}"
    );

    // 3. Distances overflowing f32 (d = 1e40) must fail fast with NumericalBreakdown.
    let overflow_dists = [0.0, 1e40, 1e40, 1e40, 1e40, 1e40, 1e40, 0.0];
    assert!(matches!(
        UnifiedMetricAnchor::from_f64_pivots(
            n,
            &pivots,
            &overflow_dists,
            2,
            MetricAnchorWeighting::BalancedInvD2,
            0.05,
        ),
        Err(CoreError::NumericalBreakdown(_))
    ));

    // 4. Out-of-bounds trailing pivot must fail fast even when num_anchor_pivots < pivots.len().
    let bad_pivots = [0u32, 99u32];
    let ok_u32 = [0u32, 1, 2, 3, 3, 2, 1, 0];
    assert!(matches!(
        UnifiedMetricAnchor::from_hop_pivots(
            n,
            &bad_pivots,
            &ok_u32,
            1,
            MetricAnchorWeighting::BalancedInvD2,
            0.05,
        ),
        Err(CoreError::IndexOutOfBounds {
            index: 99,
            len: 4,
            ..
        })
    ));
    assert!(matches!(
        UnifiedMetricAnchor::from_embedding_pivots(n, 2, &emb, &bad_pivots, 1, 0.1, 2.0, 0.05),
        Err(CoreError::IndexOutOfBounds {
            index: 99,
            len: 4,
            ..
        })
    ));
    Ok(())
}

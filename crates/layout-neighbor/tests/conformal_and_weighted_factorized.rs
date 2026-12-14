use std::collections::VecDeque;

use egraph_core::{
    CoreError, CoreResult, Graph, IterativeSolver, Layout2d, ManifoldKind, ManifoldLayout2d,
    SolverStatus,
};
use egraph_layout_neighbor::{
    BasicTsNetKernels, Exact, LinearFft, MetricAnchorWeighting, RowNormalized12HopConfig,
    TsNetAffinityIr, TsNetAttractionGraph, TsNetAttractionParams, TsNetConfig, TsNetKernelInit,
    TsNetSolver, TsNetStage, TsNetStepKernels, UnifiedMetricAnchor,
};
use egraph_neighborhood::{Hop2Budget, TwoHopWeightingMode};

fn make_torus_grid(rows: usize, cols: usize) -> Graph<()> {
    let n = rows * cols;
    let mut edges = Vec::with_capacity(n * 2);
    for r in 0..rows {
        for c in 0..cols {
            let u = (r * cols + c) as u32;
            let right = (r * cols + (c + 1) % cols) as u32;
            let down = (((r + 1) % rows) * cols + c) as u32;
            edges.push((u, right));
            edges.push((u, down));
        }
    }
    Graph::<()>::from_unweighted_edges(n, &edges, false, true).unwrap()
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

fn build_anchor(g: &Graph<()>) -> CoreResult<UnifiedMetricAnchor> {
    let n = g.num_nodes();
    let pivots = [0u32, (n / 4) as u32, (n / 2) as u32, ((3 * n) / 4) as u32];
    let mut piv_dists = Vec::with_capacity(pivots.len() * n);
    for &p in &pivots {
        piv_dists.extend(bfs_u32(g, p as usize));
    }
    UnifiedMetricAnchor::from_hop_pivots(
        n,
        &pivots,
        &piv_dists,
        4,
        MetricAnchorWeighting::RelativeLongRangeGated {
            median_frac: 0.4,
            power: 1.5,
        },
        0.05,
    )
}

#[test]
fn conformal_factorized_constructors_match_csr_and_fail_fast_on_tethers() -> CoreResult<()> {
    let g = make_torus_grid(5, 5);
    let n = g.num_nodes();
    let anchor = build_anchor(&g)?;
    let cfg = TsNetConfig::rn_tsnet(n)
        .with_alpha_update_interval(2)
        .with_stages(vec![
            TsNetStage::new()
                .with_iterations(4)
                .with_exaggeration(2.0)
                .with_lambda_c(0.1)
                .with_lambda_metric(0.25),
            TsNetStage::new()
                .with_iterations(4)
                .with_lambda_c(0.0)
                .with_lambda_r(0.5)
                .with_lambda_metric(0.15),
        ]);

    let s_fac = TsNetSolver::<Layout2d<f64>, Exact>::from_graph_row_normalized_with_conformal(
        &g,
        0.5,
        Some(16),
        anchor.clone(),
        cfg.clone(),
    )?;
    assert!(matches!(
        s_fac.affinity_ir(),
        TsNetAffinityIr::UndirectedFactorized12Hop { .. }
    ));
    assert!(s_fac.probabilities_csr().is_none());
    assert!(s_fac.metric_anchor().is_some());

    let probs = s_fac.to_sparse_probabilities()?;
    let mut s_csr =
        TsNetSolver::<Layout2d<f64>, Exact>::from_probabilities_with_conformal_and_backend(
            probs.clone(),
            None,
            Some(anchor.clone()),
            cfg.clone(),
            Exact::default(),
        )?;
    let mut s_fac = s_fac;
    let mut l_fac = Layout2d::<f64>::init(n, 7, 1.5)?;
    let mut l_csr = l_fac.clone();
    assert_eq!(s_fac.run(&mut l_fac)?, SolverStatus::Completed);
    assert_eq!(s_csr.run(&mut l_csr)?, SolverStatus::Completed);
    for i in 0..n {
        assert!((l_fac.x()[i] - l_csr.x()[i]).abs() <= 1e-12);
        assert!((l_fac.y()[i] - l_csr.y()[i]).abs() <= 1e-12);
    }

    // Exercise _with_config_conformal + _and_backend_and_kernels on ManifoldLayout2d.
    let rn_cfg = RowNormalized12HopConfig::new()
        .with_w2(0.5)
        .with_max_2hop_per_node(Some(16))
        .with_hop2_budget(Hop2Budget::Uncapped)
        .with_seed(42);
    let mut sm_fac = TsNetSolver::<ManifoldLayout2d<f64>, Exact, BasicTsNetKernels>::
        from_graph_row_normalized_with_config_conformal_and_backend_and_kernels(
            &g,
            &rn_cfg,
            cfg.clone(),
            anchor.clone(),
            Exact::default(),
            BasicTsNetKernels::new(),
        )?;
    let mut sm_csr =
        TsNetSolver::<ManifoldLayout2d<f64>, Exact>::from_probabilities_with_conformal(
            probs,
            None,
            Some(anchor.clone()),
            cfg.clone(),
        )?;
    let mut lm_fac = ManifoldLayout2d::<f64>::init(ManifoldKind::HyperbolicPoincare, n, 9, 0.3)?;
    let mut lm_csr = lm_fac.clone();
    assert_eq!(sm_fac.run(&mut lm_fac)?, SolverStatus::Completed);
    assert_eq!(sm_csr.run(&mut lm_csr)?, SolverStatus::Completed);
    for i in 0..n {
        assert!((lm_fac.x()[i] - lm_csr.x()[i]).abs() <= 1e-12);
        assert!((lm_fac.y()[i] - lm_csr.y()[i]).abs() <= 1e-12);
    }

    // Fail-fast guards: 1-hop slack tethers on factorized conformal & mismatched metric anchor.
    let cfg_tether = cfg.clone().with_stages(vec![
        TsNetStage::new().with_iterations(4).with_coercive_1hop(0.2),
    ]);
    assert!(matches!(
        TsNetSolver::<Layout2d<f64>, Exact>::from_graph_row_normalized_with_conformal(
            &g,
            0.5,
            Some(16),
            anchor.clone(),
            cfg_tether,
        ),
        Err(CoreError::InvalidInput(_))
    ));
    let bad_anchor = build_anchor(&make_torus_grid(3, 3))?;
    assert!(matches!(
        TsNetSolver::<Layout2d<f64>, Exact>::from_graph_row_normalized_with_config_conformal(
            &g, &rn_cfg, cfg, bad_anchor,
        ),
        Err(CoreError::DimensionMismatch { .. })
    ));
    Ok(())
}

#[test]
fn empirical_random_walk_factorized_matches_csr_across_small_and_tiled_sizes() -> CoreResult<()> {
    for (rows, cols, use_linear_fft) in [
        (4usize, 5usize, false),
        (16usize, 16usize, false),
        (64usize, 66usize, true),
    ] {
        let g = make_torus_grid(rows, cols);
        let n = g.num_nodes();
        let rn_cfg = RowNormalized12HopConfig::new()
            .with_w2(0.5)
            .with_max_2hop_per_node(Some(24))
            .with_twohop_weighting(TwoHopWeightingMode::EmpiricalRandomWalk)
            .with_seed(99);
        let cfg = TsNetConfig::rn_tsnet(n).with_stages(vec![
            TsNetStage::new()
                .with_iterations(10)
                .with_exaggeration(3.0)
                .with_lambda_c(0.1),
            TsNetStage::new()
                .with_iterations(10)
                .with_lambda_c(0.0)
                .with_lambda_r(0.6),
        ]);

        if use_linear_fft {
            // Exercise n >= 4096 run_steps(20): VTile + node permutation must cleanly stay disabled
            // for EmpiricalRandomWalk while matching CSR bit-for-bit / within 1e-12.
            let mut s_fac =
                TsNetSolver::<Layout2d<f64>, LinearFft>::from_graph_row_normalized_with_config(
                    &g,
                    &rn_cfg,
                    cfg.clone(),
                )?;
            let probs = s_fac.to_sparse_probabilities()?;
            let mut s_csr =
                TsNetSolver::<Layout2d<f64>, LinearFft>::from_probabilities(probs, cfg)?;
            let mut l_fac = Layout2d::<f64>::init(n, 7, 1.0)?;
            let mut l_csr = l_fac.clone();
            assert_eq!(s_fac.run(&mut l_fac)?, SolverStatus::Completed);
            assert_eq!(s_csr.run(&mut l_csr)?, SolverStatus::Completed);
            for i in 0..n {
                assert!((l_fac.x()[i] - l_csr.x()[i]).abs() <= 1e-12);
                assert!((l_fac.y()[i] - l_csr.y()[i]).abs() <= 1e-12);
            }
        } else {
            let mut s_fac =
                TsNetSolver::<Layout2d<f64>, Exact>::from_graph_row_normalized_with_config(
                    &g,
                    &rn_cfg,
                    cfg.clone(),
                )?;
            let probs = s_fac.to_sparse_probabilities()?;
            let mut s_csr = TsNetSolver::<Layout2d<f64>, Exact>::from_probabilities(probs, cfg)?;
            let mut l_fac = Layout2d::<f64>::init(n, 7, 1.0)?;
            let mut l_csr = l_fac.clone();
            assert_eq!(s_fac.run(&mut l_fac)?, SolverStatus::Completed);
            assert_eq!(s_csr.run(&mut l_csr)?, SolverStatus::Completed);
            for i in 0..n {
                assert!((l_fac.x()[i] - l_csr.x()[i]).abs() <= 1e-12);
                assert!((l_fac.y()[i] - l_csr.y()[i]).abs() <= 1e-12);
            }
        }
    }

    // Fail-fast guard when weights_2hop length mismatches u2 length.
    let mut bad_w = [1.0_f32; 2];
    let _ = &mut bad_w;
    let u1 = [0_u32, 1];
    let v1 = [1_u32, 2];
    let u2 = [0_u32];
    let v2 = [2_u32];
    let r = [0.25_f64; 3];
    let graph = TsNetAttractionGraph::UndirectedFactorized12Hop {
        num_nodes: 3,
        u1: &u1,
        v1: &v1,
        u2: &u2,
        v2: &v2,
        w2: 0.5,
        row_scale: &r,
        row_scale_2hop: &r,
        deg_scale: &[],
        weights_2hop: &bad_w,
    };
    let params = TsNetAttractionParams::new(graph, None, 1.0, 1.0, 0.0, 0.0, 0.0);
    let kernels = BasicTsNetKernels::new();
    let mut st = <BasicTsNetKernels as TsNetStepKernels<Layout2d<f64>>>::init_state(
        &kernels,
        3,
        &TsNetKernelInit::for_layout::<Layout2d<f64>>(3, 2),
    )?;
    let l = Layout2d::<f64>::init(3, 1, 1.0)?;
    let mut ax = [0.0_f64; 3];
    let mut ay = [0.0_f64; 3];
    assert!(matches!(
        kernels.compute_attraction(
            &mut st,
            &l,
            &params,
            egraph_core::ForceBufferMut::Soa2d {
                x: &mut ax,
                y: &mut ay,
            },
        ),
        Err(CoreError::DimensionMismatch { .. })
    ));

    Ok(())
}

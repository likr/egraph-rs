#![cfg(all(feature = "layout", feature = "linalg", feature = "neighborhood"))]

use egraph::core::{
    Graph, IterativeSolver, Layout2d, LayoutGenerator, LayoutTransform, SolverStatus,
};
use egraph::layout::neighbor::Exact;
use egraph::layout::{
    MetricAnchorWeighting, TsNetAffinityIr, TsNetBackend2d, TsNetSolver, TsNetStage,
    UnifiedMetricAnchor,
};
use egraph::linalg::{
    BfsWorkspace, LayoutNormalization, LayoutNormalizer, PivotMds, PivotMdsConfig,
    select_maxmin_sp_pivots,
};
use egraph::neighborhood::{
    Hop2Budget, RowNormalized12HopConfig, TwoHopWeightingMode,
    build_row_normalized_12hop_probabilities,
};
use egraph::pipeline::{
    AffinityStage, InitialLayoutStage, MetricAnchorStage, TsNetPipelineSpec, build_tsnet_pipeline,
};

fn make_grid_graph(rows: usize, cols: usize) -> Graph<()> {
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
    Graph::from_unweighted_edges(rows * cols, &edges, false, false).unwrap()
}

#[test]
fn non_csr_conformal_tsnet_pipeline_matches_conformal_csr() {
    let g = make_grid_graph(6, 6);
    let n = g.num_nodes();

    let rn_cfg = RowNormalized12HopConfig::new()
        .with_w2(0.5)
        .with_max_2hop_per_node(Some(256))
        .with_hop2_budget(Hop2Budget::Capped { alpha: 0.75 })
        .with_twohop_weighting(TwoHopWeightingMode::EmpiricalRandomWalk)
        .with_seed(42);

    let mut spec = TsNetPipelineSpec::conformal_gamma(n, 1.5, 0.0, 0.25)
        .with_init(InitialLayoutStage::PivotMds {
            config: PivotMdsConfig::default(),
            degree_penalty_exponent: 0.0,
        })
        .with_init_norm(LayoutNormalization::RobustQuantile {
            quantile: 0.95,
            target_std: 1.0,
        })
        .with_affinity(AffinityStage::RowNormalized12Hop {
            config: rn_cfg.clone(),
        })
        .with_metric_anchor(Some(MetricAnchorStage::HopPivots {
            num_pivots: 12,
            num_anchor_pivots: 8,
            weighting: MetricAnchorWeighting::BalancedInvD2,
            min_dist_clamp: 0.05,
            seed: 42,
            edge_tether_degree_exp: 0.0,
        }))
        .with_backend(TsNetBackend2d::Exact(Exact::new()));

    // Include an inactive stage (`iterations == 0`) with non-zero tether weights to confirm
    // `has_active_tether` ignores inactive stages and keeps the factorized path.
    spec.solver = spec.solver.with_stages(vec![
        TsNetStage::new()
            .with_iterations(0)
            .with_coercive_1hop(0.5)
            .with_spring_1hop(0.5),
        TsNetStage::new()
            .with_iterations(12)
            .with_exaggeration(2.0)
            .with_lambda_metric(0.25)
            .with_coercive_1hop(0.0)
            .with_spring_1hop(0.0),
        TsNetStage::new()
            .with_iterations(12)
            .with_exaggeration(1.0)
            .with_lambda_metric(0.25)
            .with_coercive_1hop(0.0)
            .with_spring_1hop(0.0),
    ]);

    let run = build_tsnet_pipeline::<f64, ()>(&g, &spec).unwrap();
    assert!(
        run.solver().probabilities_csr().is_none(),
        "expected non-CSR factorized path when dog_reweight is None and no 1-hop tether is active"
    );
    assert!(matches!(
        run.solver().affinity_ir(),
        TsNetAffinityIr::UndirectedFactorized12Hop { .. }
    ));

    let init_layout = run.layout().clone();
    let l_factorized = run.finish(&g).unwrap();
    assert!(l_factorized.is_all_finite());

    // Reference conformal CSR construction with identical initial layout, anchor, and config.
    let probs = build_row_normalized_12hop_probabilities(&g, &rn_cfg).unwrap();
    let pivots = select_maxmin_sp_pivots(&g, 12, 42, 1).unwrap();
    let mut ws = BfsWorkspace::new(n);
    let mut row = vec![0.0_f64; n];
    let mut dists = Vec::with_capacity(pivots.len() * n);
    for &p in &pivots {
        ws.bfs_from(&g, p as usize, &mut row).unwrap();
        dists.extend_from_slice(&row);
    }
    let anchor = UnifiedMetricAnchor::from_f64_pivots(
        n,
        &pivots,
        &dists,
        8,
        MetricAnchorWeighting::BalancedInvD2,
        0.05,
    )
    .unwrap();
    let mut csr_solver =
        TsNetSolver::<Layout2d<f64>, TsNetBackend2d>::from_probabilities_with_conformal_and_backend(
            probs,
            None,
            Some(anchor),
            spec.solver.clone(),
            spec.backend.clone(),
        )
        .unwrap();
    assert!(csr_solver.probabilities_csr().is_some());

    let mut l_csr = init_layout;
    assert_eq!(csr_solver.run(&mut l_csr).unwrap(), SolverStatus::Completed);

    let max_dx = l_factorized
        .x()
        .iter()
        .zip(l_csr.x().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let max_dy = l_factorized
        .y()
        .iter()
        .zip(l_csr.y().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_dx < 1e-10 && max_dy < 1e-10,
        "factorized conformal pipeline diverged from conformal CSR: max_dx={max_dx}, max_dy={max_dy}"
    );

    // Also verify active 1-hop tether forces the materialized CSR path.
    let mut spec_tether = spec;
    spec_tether.solver = spec_tether.solver.with_stages(vec![
        TsNetStage::new()
            .with_iterations(4)
            .with_exaggeration(1.5)
            .with_lambda_metric(0.25)
            .with_coercive_1hop(0.1),
    ]);
    let run_tether = build_tsnet_pipeline::<f64, ()>(&g, &spec_tether).unwrap();
    assert!(run_tether.solver().probabilities_csr().is_some());
    let l_tether_init = run_tether.layout().clone();
    let l_tether = run_tether.finish(&g).unwrap();
    assert!(l_tether.is_all_finite());

    // Sanity check identical PivotMDS + normalizer path.
    let mut l_check = PivotMds::<Layout2d<f64>, ()>::new(&g).generate().unwrap();
    LayoutNormalizer::<Layout2d<f64>>::new(
        LayoutNormalization::RobustQuantile {
            quantile: 0.95,
            target_std: 1.0,
        },
        spec_tether.solver.seed,
    )
    .unwrap()
    .apply(&mut l_check)
    .unwrap();
    assert_eq!(l_check.x(), l_tether_init.x());
}

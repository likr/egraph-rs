#![cfg(feature = "layout")]

use egraph::core::{CoreError, Graph, Layout2d, SolverStatus};
use egraph::layout::neighbor::Exact;
use egraph::layout::{
    MetricAnchorWeighting, SpatialRefinerConfig, TsNetBackend2d, TsNetStage, TwinDeclutterConfig,
};
use egraph::linalg::{LayoutNormalization, LayoutNormalizer, PivotMds};
use egraph::neighborhood::{
    ChebyshevDogReweightConfig, Hop2Budget, OneHopWeightingMode, RowNormalized12HopConfig,
    RowNormalized123HopConfig, TwoHopScoringMode,
};
use egraph::pipeline::{
    AffinityStage, InitialLayoutStage, LayoutPipeline, MetricAnchorStage, PostTransformStage,
    TsNetPipelineSpec, build_tsnet_pipeline, run_tsnet_pipeline,
};

fn grid_graph(rows: usize, cols: usize) -> Graph<()> {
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
fn pluggable_tsnet_pipeline_composes_all_stages_and_recipes() {
    let g = grid_graph(5, 5);
    let n = g.num_nodes();

    // 1. Balanced recipe + TwinDeclutter + SpatialIntruderRefine + cooperative stepping
    let mut spec = TsNetPipelineSpec::rn_tsnet_balanced(n)
        .with_init(InitialLayoutStage::PivotMds {
            config: egraph::linalg::PivotMdsConfig::default(),
            degree_penalty_exponent: 0.5,
        })
        .with_init_norm(LayoutNormalization::PerAxisRobustQuantile {
            quantile: 0.95,
            target_std: 1.0,
        })
        .with_backend(TsNetBackend2d::Exact(Exact::new()))
        .push_post_transform(PostTransformStage::SpatialIntruderRefine(
            SpatialRefinerConfig::new().with_iterations(1),
        ))
        .push_post_transform(PostTransformStage::TwinDeclutter(
            TwinDeclutterConfig::default(),
        ));
    assert_eq!(spec.solver.stages.len(), 4);
    assert_eq!(
        spec.affinity,
        AffinityStage::RowNormalized12Hop {
            config: RowNormalized12HopConfig::new()
                .with_w2(0.5)
                .with_max_2hop_per_node(Some(256))
                .with_hop2_budget(Hop2Budget::Capped { alpha: 0.75 }),
        }
    );
    let drng_spec = TsNetPipelineSpec::rn_tsnet_drng(n);
    assert_eq!(drng_spec.solver.stages.len(), 3);
    assert_eq!(
        drng_spec.affinity,
        AffinityStage::RowNormalized12Hop {
            config: RowNormalized12HopConfig::new()
                .with_w2(0.5)
                .with_max_2hop_per_node(Some(256))
                .with_hop2_budget(Hop2Budget::Capped { alpha: 0.50 }),
        }
    );
    spec.solver = spec.solver.with_stages(vec![
        TsNetStage::new()
            .with_iterations(4)
            .with_exaggeration(4.0)
            .with_w2(Some(0.5))
            .with_hop2_budget(Some(Hop2Budget::Capped { alpha: 0.75 })),
        TsNetStage::new()
            .with_iterations(4)
            .with_exaggeration(1.0)
            .with_w2(Some(0.5))
            .with_hop2_budget(Some(Hop2Budget::Capped { alpha: 0.60 })),
    ]);

    let mut run = build_tsnet_pipeline::<f64, ()>(&g, &spec).unwrap();
    assert_eq!(run.run_steps(3).unwrap(), SolverStatus::Running);
    let l_coop = run.finish(&g).unwrap();
    let l_sync = run_tsnet_pipeline::<f64, ()>(&g, &spec).unwrap();
    assert!(l_coop.is_all_finite());
    assert_eq!(l_coop.x(), l_sync.x());
    assert_eq!(l_coop.y(), l_sync.y());

    // 2. Scored 1+2-hop (AdamicAdar + EndpointSymNorm) + Chebyshev DoG reweighting + Conformal anchor
    let mut conf = TsNetPipelineSpec::conformal_gamma(n, 1.5, 0.1, 0.2)
        .with_metric_anchor(Some(MetricAnchorStage::HopPivots {
            num_pivots: 12,
            num_anchor_pivots: 8,
            weighting: MetricAnchorWeighting::BalancedInvD2,
            min_dist_clamp: 0.05,
            seed: 42,
            edge_tether_degree_exp: 0.0,
        }))
        .with_affinity(AffinityStage::RowNormalized12Hop {
            config: RowNormalized12HopConfig::new()
                .with_w2(0.5)
                .with_onehop_weighting(OneHopWeightingMode::EndpointSymNorm { exp: 0.5 })
                .with_twohop_scoring(TwoHopScoringMode::AdamicAdar)
                .with_hop2_budget(Hop2Budget::Capped { alpha: 0.75 }),
        })
        .with_dog_reweight(Some(
            ChebyshevDogReweightConfig::new().with_reweight_beta(0.3),
        ))
        .with_backend(TsNetBackend2d::Exact(Exact::new()));
    conf.solver = conf
        .solver
        .with_continuous_exag_cosine(true)
        .with_stage3_decay_tether_to_zero(true)
        .with_stages(vec![
            TsNetStage::new()
                .with_iterations(5)
                .with_exaggeration(2.0)
                .with_lambda_metric(0.2)
                .with_coercive_1hop(0.1),
        ]);
    let l_conf = run_tsnet_pipeline::<f64, ()>(&g, &conf).unwrap();
    assert!(l_conf.is_all_finite());

    // 3. 1+2+3-hop affinity stage
    let mut spec123 = TsNetPipelineSpec::rn_tsnet(n)
        .with_affinity(AffinityStage::RowNormalized123Hop {
            config: RowNormalized123HopConfig::new().with_max_3hop_per_node(8),
        })
        .with_backend(TsNetBackend2d::Exact(Exact::new()));
    spec123.solver = spec123
        .solver
        .with_stages(vec![TsNetStage::new().with_iterations(4)]);
    let l_123 = run_tsnet_pipeline::<f64, ()>(&g, &spec123).unwrap();
    assert!(l_123.is_all_finite());

    // 4. Generic zero-cost LayoutPipeline composer
    let solver = egraph::layout::TsNetSolver::<Layout2d<f64>, Exact>::rn_tsnet_with_backend(
        &g,
        egraph::layout::TsNetConfig::rn_tsnet(n)
            .with_stages(vec![TsNetStage::new().with_iterations(4)]),
        Exact::new(),
    )
    .unwrap();
    let pipe = LayoutPipeline::new(
        PivotMds::<Layout2d<f64>, ()>::new(&g),
        LayoutNormalizer::<Layout2d<f64>>::new(
            LayoutNormalization::IsotropicStd { target_std: 1.0 },
            42,
        )
        .unwrap(),
        solver,
    )
    .push_post_transform(
        egraph::layout::TwinDeclutterer::<f64>::new(TwinDeclutterConfig::default()).unwrap(),
    );
    let (l_generic, status) = pipe.run().unwrap();
    assert_eq!(status, SolverStatus::Completed);
    assert!(l_generic.is_all_finite());
}

#[test]
fn pluggable_pipeline_fails_fast_on_invalid_stages() {
    let g = grid_graph(3, 3);
    let n = g.num_nodes();

    let bad_init = TsNetPipelineSpec::rn_tsnet(n).with_init(InitialLayoutStage::Random {
        seed: 1,
        scale: -1.0,
    });
    assert!(matches!(
        run_tsnet_pipeline::<f64, ()>(&g, &bad_init),
        Err(CoreError::InvalidInput(_))
    ));

    let bad_bfs =
        TsNetPipelineSpec::rn_tsnet(n).with_affinity(AffinityStage::PartialBfsPerplexity {
            k: 0,
            uniform_perplexity: 10.0,
        });
    assert!(matches!(
        run_tsnet_pipeline::<f64, ()>(&g, &bad_bfs),
        Err(CoreError::InvalidInput(_))
    ));

    // MetricAnchorStage fails fast without silent clamping when num_pivots > n or bounds are invalid.
    for (num_pivots, num_anchor_pivots) in [(n + 1, 2), (0, 1), (4, 5), (4, 0)] {
        let bad_anchor =
            TsNetPipelineSpec::rn_tsnet(n).with_metric_anchor(Some(MetricAnchorStage::HopPivots {
                num_pivots,
                num_anchor_pivots,
                weighting: MetricAnchorWeighting::BalancedInvD2,
                min_dist_clamp: 0.05,
                seed: 42,
                edge_tether_degree_exp: 0.0,
            }));
        assert!(
            matches!(
                build_tsnet_pipeline::<f64, ()>(&g, &bad_anchor),
                Err(CoreError::InvalidInput(_))
            ),
            "expected InvalidInput for num_pivots={num_pivots}, num_anchor_pivots={num_anchor_pivots}"
        );
    }
}

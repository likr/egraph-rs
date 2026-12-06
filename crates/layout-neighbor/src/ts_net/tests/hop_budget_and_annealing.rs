use egraph_core::{
    CoreError, Graph, IterativeSolver, Layout2d, Layout3d, LayoutNd, ManifoldKind,
    ManifoldLayout2d, SolverStatus,
};
use egraph_neighborhood::{
    Hop2Budget, OneHopWeightingMode, RowNormalized12HopConfig, SparseProbabilities,
    TwoHopSamplingMode, TwoHopScoringMode, build_pure_2hop_knn,
};

use crate::backends::{Exact, FitFft};

use super::super::{TsNetConfig, TsNetSolver, TsNetStage, l_tsnet_knn_params};
use super::adaptive_gains_and_hooks::CustomRiemannian2d;
use super::seeded_layout;

fn make_hub_mesh_graph(n: usize) -> Graph<()> {
    let mut edges = Vec::new();
    for i in 0..n {
        for off in [1usize, 2, 5] {
            edges.push((i as u32, ((i + off) % n) as u32));
        }
    }
    for v in 1..n.min(40) {
        edges.push((0, v as u32));
    }
    for v in 41..n.min(80) {
        edges.push((40, v as u32));
    }
    Graph::<()>::from_unweighted_edges(n, &edges, false, true).unwrap()
}

fn max_rel_err_2d_f64(a: &Layout2d<f64>, b: &Layout2d<f64>) -> f64 {
    let mut max_rel = 0.0_f64;
    for i in 0..a.len() {
        let dx = (a.x()[i] - b.x()[i]).abs();
        let dy = (a.y()[i] - b.y()[i]).abs();
        let rx = dx / a.x()[i].abs().max(b.x()[i].abs()).max(1.0);
        let ry = dy / a.y()[i].abs().max(b.y()[i].abs()).max(1.0);
        max_rel = max_rel.max(rx).max(ry);
    }
    max_rel
}

#[test]
fn test_tiled_and_scalar_hop_budget_match_explicit_stage_csr_f64_and_f32() {
    let n = 256usize;
    let mut edges = Vec::new();
    for i in 0..n {
        for off in 1..=6usize {
            edges.push((i as u32, ((i + off) % n) as u32));
        }
    }
    for v in 1..120usize {
        edges.push((0, v as u32));
    }
    let g = Graph::<()>::from_unweighted_edges(n, &edges, false, true).unwrap();

    for &(base_budget, s0_budget, s2_budget) in &[
        (
            Hop2Budget::Capped { alpha: 0.35 },
            Hop2Budget::Capped { alpha: 0.40 },
            Hop2Budget::Capped { alpha: 0.15 },
        ),
        (
            Hop2Budget::Pure { alpha: 0.35 },
            Hop2Budget::Pure { alpha: 0.40 },
            Hop2Budget::Pure { alpha: 0.15 },
        ),
    ] {
        let stages = vec![
            TsNetStage::new()
                .with_iterations(2)
                .with_exaggeration(4.0)
                .with_lambda_c(0.1)
                .with_coarse_2hop(true)
                .with_hop2_budget(Some(s0_budget)),
            TsNetStage::new()
                .with_iterations(2)
                .with_exaggeration(1.0)
                .with_lambda_c(0.01)
                .with_coarse_2hop(false),
            TsNetStage::new()
                .with_iterations(2)
                .with_exaggeration(1.0)
                .with_lambda_c(0.0)
                .with_w2(Some(0.05))
                .with_hop2_budget(Some(s2_budget)),
            TsNetStage::new()
                .with_iterations(2)
                .with_exaggeration(1.0)
                .with_lambda_c(0.0)
                .with_w2(Some(0.0)),
        ];

        for &beta in &[0.0, 0.35] {
            let cfg = TsNetConfig::rn_tsnet(n)
                .with_coarse_max_2hop_per_node(Some(8))
                .with_stages(stages.clone());
            let mut s_fac =
                TsNetSolver::<Layout2d<f64>, Exact>::from_graph_row_normalized_with_hop_budget_with_backend(
                    &g,
                    0.5,
                    Some(64),
                    beta,
                    TwoHopSamplingMode::TwoStepRandomWalk,
                    None,
                    base_budget,
                    cfg.clone(),
                    Exact::new(),
                )
                .unwrap();
            assert!(
                s_fac.num_undirected_edges() >= 4096,
                "expected >= 4096 pairs for tiled path"
            );

            let init = seeded_layout::<f64>(n, 1.0, 77);
            let mut l_fac = init.clone();
            let mut l_csr = init;

            for (stage_idx, stage) in stages.iter().enumerate() {
                let probs = s_fac.to_stage_sparse_probabilities(stage_idx).unwrap();
                let mut csr_stage = stage.clone();
                csr_stage.w2 = None;
                csr_stage.hop2_budget = None;
                csr_stage.use_coarse_2hop = false;
                let csr_cfg = cfg
                    .clone()
                    .with_coarse_max_2hop_per_node(None)
                    .with_stages(vec![csr_stage]);
                let mut s_csr =
                    TsNetSolver::<Layout2d<f64>, Exact>::from_probabilities_with_backend(
                        probs,
                        csr_cfg,
                        Exact::new(),
                    )
                    .unwrap();

                let mut l_fac_stage = l_csr.clone();
                let mut s_fac_stage =
                    TsNetSolver::<Layout2d<f64>, Exact>::from_graph_row_normalized_with_hop_budget_with_backend(
                        &g,
                        0.5,
                        Some(64),
                        beta,
                        TwoHopSamplingMode::TwoStepRandomWalk,
                        None,
                        base_budget,
                        TsNetConfig::rn_tsnet(n)
                            .with_coarse_max_2hop_per_node(Some(8))
                            .with_stages(vec![stage.clone()]),
                        Exact::new(),
                    )
                    .unwrap();
                s_fac_stage.run(&mut l_fac_stage).unwrap();
                s_csr.run(&mut l_csr).unwrap();

                let rel_err = max_rel_err_2d_f64(&l_fac_stage, &l_csr);
                assert!(
                    rel_err < 1e-11,
                    "budget={base_budget:?} beta={beta} stage={stage_idx} rel_err={rel_err}"
                );
            }
            assert_eq!(s_fac.run(&mut l_fac).unwrap(), SolverStatus::Completed);
            assert!(l_fac.is_all_finite());
        }
    }

    // f32 two-pass tiled hop-budget parity between run() and step().
    let f32_cfg = TsNetConfig::rn_tsnet(n).with_stages(vec![
        TsNetStage::new()
            .with_iterations(4)
            .with_exaggeration(4.0)
            .with_lambda_c(0.1),
        TsNetStage::new()
            .with_iterations(4)
            .with_exaggeration(1.0)
            .with_w2(Some(0.1))
            .with_hop2_budget(Some(Hop2Budget::Pure { alpha: 0.2 })),
    ]);
    let mut s32 =
        TsNetSolver::<Layout2d<f32>, Exact>::from_graph_row_normalized_with_hop_budget_with_backend(
            &g,
            0.5,
            Some(64),
            0.0,
            TwoHopSamplingMode::TwoStepRandomWalk,
            None,
            Hop2Budget::Pure { alpha: 0.4 },
            f32_cfg.clone(),
            Exact::new(),
        )
        .unwrap();
    let mut l32 = seeded_layout::<f32>(n, 1.0, 77);
    assert_eq!(s32.run(&mut l32).unwrap(), SolverStatus::Completed);
    assert!(l32.is_all_finite());

    let mut s32_step =
        TsNetSolver::<Layout2d<f32>, Exact>::from_graph_row_normalized_with_hop_budget_with_backend(
            &g,
            0.5,
            Some(64),
            0.0,
            TwoHopSamplingMode::TwoStepRandomWalk,
            None,
            Hop2Budget::Pure { alpha: 0.4 },
            f32_cfg,
            Exact::new(),
        )
        .unwrap();
    let mut l32_step = seeded_layout::<f32>(n, 1.0, 77);
    for _ in 0..8 {
        s32_step.step(&mut l32_step).unwrap();
    }
    for i in 0..n {
        assert!((l32.x()[i] - l32_step.x()[i]).abs() < 1e-6);
        assert!((l32.y()[i] - l32_step.y()[i]).abs() < 1e-6);
    }
}

#[test]
fn test_multispaces_3d_nd_manifold_riemannian_match_stage_csr() {
    let g = make_hub_mesh_graph(24);
    let n = g.num_nodes();
    let stage = TsNetStage::new()
        .with_iterations(3)
        .with_exaggeration(2.0)
        .with_lambda_c(0.05)
        .with_w2(Some(0.25))
        .with_hop2_budget(Some(Hop2Budget::Pure { alpha: 0.3 }));
    let cfg_fac = TsNetConfig::rn_tsnet(n).with_stages(vec![stage.clone()]);
    let mut csr_stage = stage;
    csr_stage.w2 = None;
    csr_stage.hop2_budget = None;
    let cfg_csr = TsNetConfig::rn_tsnet(n).with_stages(vec![csr_stage]);
    let base_budget = Hop2Budget::Pure { alpha: 0.4 };

    let mut s3_fac =
        TsNetSolver::<Layout3d<f64>, Exact>::from_graph_row_normalized_with_hop_budget_with_backend(
            &g,
            0.5,
            Some(32),
            0.2,
            TwoHopSamplingMode::TwoStepRandomWalk,
            None,
            base_budget,
            cfg_fac.clone(),
            Exact::new(),
        )
        .unwrap();
    let probs = s3_fac.to_stage_sparse_probabilities(0).unwrap();
    let mut s3_csr = TsNetSolver::<Layout3d<f64>, Exact>::from_probabilities_with_backend(
        probs.clone(),
        cfg_csr.clone(),
        Exact::new(),
    )
    .unwrap();
    let mut l3_fac = Layout3d::<f64>::init(n, 19, 0.5).unwrap();
    let mut l3_csr = l3_fac.clone();
    s3_fac.run(&mut l3_fac).unwrap();
    s3_csr.run(&mut l3_csr).unwrap();
    for i in 0..n {
        assert!((l3_fac.x()[i] - l3_csr.x()[i]).abs() < 1e-12);
        assert!((l3_fac.y()[i] - l3_csr.y()[i]).abs() < 1e-12);
        assert!((l3_fac.z()[i] - l3_csr.z()[i]).abs() < 1e-12);
    }

    let mut snd_fac =
        TsNetSolver::<LayoutNd<f64>, Exact>::from_graph_row_normalized_with_hop_budget_with_backend(
            &g,
            0.5,
            Some(32),
            0.2,
            TwoHopSamplingMode::TwoStepRandomWalk,
            None,
            base_budget,
            cfg_fac.clone(),
            Exact::new(),
        )
        .unwrap();
    let mut snd_csr = TsNetSolver::<LayoutNd<f64>, Exact>::from_probabilities_with_backend(
        probs.clone(),
        cfg_csr.clone(),
        Exact::new(),
    )
    .unwrap();
    let mut lnd_fac = LayoutNd::<f64>::init(n, 4, 19, 0.5).unwrap();
    let mut lnd_csr = lnd_fac.clone();
    snd_fac.run(&mut lnd_fac).unwrap();
    snd_csr.run(&mut lnd_csr).unwrap();
    for (&a, &b) in lnd_fac.coords().iter().zip(lnd_csr.coords().iter()) {
        assert!((a - b).abs() < 1e-12);
    }

    let mut sm_fac = TsNetSolver::<ManifoldLayout2d<f64>, Exact>::from_graph_row_normalized_with_hop_budget_with_backend(
        &g,
        0.5,
        Some(32),
        0.2,
        TwoHopSamplingMode::TwoStepRandomWalk,
        None,
        base_budget,
        cfg_fac.clone(),
        Exact::new(),
    )
    .unwrap();
    let mut sm_csr = TsNetSolver::<ManifoldLayout2d<f64>, Exact>::from_probabilities_with_backend(
        probs.clone(),
        cfg_csr.clone(),
        Exact::new(),
    )
    .unwrap();
    let mut lm_fac =
        ManifoldLayout2d::<f64>::init(ManifoldKind::HyperbolicPoincare, n, 19, 0.3).unwrap();
    let mut lm_csr = lm_fac.clone();
    sm_fac.run(&mut lm_fac).unwrap();
    sm_csr.run(&mut lm_csr).unwrap();
    for (&a, &b) in lm_fac.x().iter().zip(lm_csr.x().iter()) {
        assert!((a - b).abs() < 1e-12);
    }
    for (&a, &b) in lm_fac.y().iter().zip(lm_csr.y().iter()) {
        assert!((a - b).abs() < 1e-12);
    }

    let mut sr_fac =
        TsNetSolver::<CustomRiemannian2d, Exact>::from_graph_row_normalized_with_hop_budget_with_backend(
            &g,
            0.5,
            Some(32),
            0.2,
            TwoHopSamplingMode::TwoStepRandomWalk,
            None,
            base_budget,
            cfg_fac,
            Exact::new(),
        )
        .unwrap();
    let mut sr_csr = TsNetSolver::<CustomRiemannian2d, Exact>::from_probabilities_with_backend(
        probs,
        cfg_csr,
        Exact::new(),
    )
    .unwrap();
    let mut lr_fac = CustomRiemannian2d::new(n, 0.5);
    let mut lr_csr = lr_fac.clone();
    sr_fac.run(&mut lr_fac).unwrap();
    sr_csr.run(&mut lr_csr).unwrap();
    for (&a, &b) in lr_fac.coords().iter().zip(lr_csr.coords().iter()) {
        assert!((a - b).abs() < 1e-12);
    }
}

#[test]
fn test_large_n_permuted_multistage_annealing_step_vs_run_steps_vs_run_parity() {
    let n = 4200usize;
    let g = make_hub_mesh_graph(n);

    for &(base_b, s0_b, s1_b, s2_b, s3_b) in &[
        (
            Hop2Budget::Capped { alpha: 0.40 },
            Hop2Budget::Capped { alpha: 0.40 },
            Hop2Budget::Capped { alpha: 0.35 },
            Hop2Budget::Capped { alpha: 0.15 },
            Hop2Budget::Capped { alpha: 0.05 },
        ),
        (
            Hop2Budget::Pure { alpha: 0.40 },
            Hop2Budget::Pure { alpha: 0.40 },
            Hop2Budget::Pure { alpha: 0.35 },
            Hop2Budget::Pure { alpha: 0.15 },
            Hop2Budget::Pure { alpha: 0.05 },
        ),
    ] {
        let stages = vec![
            TsNetStage::new()
                .with_iterations(4)
                .with_exaggeration(4.0)
                .with_lambda_c(0.1)
                .with_coarse_2hop(true)
                .with_hop2_budget(Some(s0_b)),
            TsNetStage::new()
                .with_iterations(5)
                .with_exaggeration(1.0)
                .with_lambda_c(0.01)
                .with_coarse_2hop(false)
                .with_hop2_budget(Some(s1_b)),
            TsNetStage::new()
                .with_iterations(5)
                .with_exaggeration(1.0)
                .with_lambda_c(0.0)
                .with_w2(Some(0.15))
                .with_hop2_budget(Some(s2_b)),
            TsNetStage::new()
                .with_iterations(6)
                .with_exaggeration(1.0)
                .with_lambda_c(0.0)
                .with_w2(Some(0.05))
                .with_hop2_budget(Some(s3_b)),
        ];
        let cfg = TsNetConfig::rn_tsnet(n)
            .with_coarse_max_2hop_per_node(Some(8))
            .with_stages(stages);

        let build_f64 = || {
            TsNetSolver::<Layout2d<f64>, FitFft>::from_graph_row_normalized_with_hop_budget_with_backend(
                &g,
                0.5,
                Some(32),
                0.0,
                TwoHopSamplingMode::TwoStepRandomWalk,
                None,
                base_b,
                cfg.clone(),
                FitFft::new(),
            )
            .unwrap()
        };
        let mut s_step = build_f64();
        let mut s_batch = build_f64();
        let mut s_run = build_f64();

        let init64 = seeded_layout::<f64>(n, 1.0, 42);
        let mut l_step = init64.clone();
        let mut l_batch = init64.clone();
        let mut l_run = init64;

        for _ in 0..20 {
            s_step.step(&mut l_step).unwrap();
        }
        assert_eq!(s_step.status(), SolverStatus::Completed);
        assert_eq!(
            s_batch.run_steps(&mut l_batch, 20).unwrap(),
            SolverStatus::Completed
        );
        assert_eq!(s_run.run(&mut l_run).unwrap(), SolverStatus::Completed);

        for i in 0..n {
            assert!((l_step.x()[i] - l_batch.x()[i]).abs() <= 1e-12);
            assert!((l_step.y()[i] - l_batch.y()[i]).abs() <= 1e-12);
            assert!((l_step.x()[i] - l_run.x()[i]).abs() <= 1e-12);
            assert!((l_step.y()[i] - l_run.y()[i]).abs() <= 1e-12);
        }

        let build_f32 = || {
            TsNetSolver::<Layout2d<f32>, FitFft>::from_graph_row_normalized_with_hop_budget_with_backend(
                &g,
                0.5,
                Some(32),
                0.0,
                TwoHopSamplingMode::TwoStepRandomWalk,
                None,
                base_b,
                cfg.clone(),
                FitFft::new(),
            )
            .unwrap()
        };
        let mut s32_step = build_f32();
        let mut s32_batch = build_f32();
        let init32 = seeded_layout::<f32>(n, 1.0, 42);
        let mut l32_step = init32.clone();
        let mut l32_batch = init32;

        for _ in 0..20 {
            s32_step.step(&mut l32_step).unwrap();
        }
        assert_eq!(
            s32_batch.run_steps(&mut l32_batch, 20).unwrap(),
            SolverStatus::Completed
        );
        let mut max_d32 = 0.0_f32;
        for i in 0..n {
            max_d32 = max_d32
                .max((l32_step.x()[i] - l32_batch.x()[i]).abs())
                .max((l32_step.y()[i] - l32_batch.y()[i]).abs());
        }
        assert!(max_d32 <= 1e-4, "f32 step vs run_steps max_d32={max_d32}");
    }
}

#[test]
fn test_stage_override_presets_and_continuous_cosine_exag_guards() {
    let g = make_hub_mesh_graph(12);
    let n = g.num_nodes();
    let (knn, _, _) = build_pure_2hop_knn(&g).unwrap();
    let probs = SparseProbabilities::empty(n);
    let (k, perp) = l_tsnet_knn_params(n).unwrap();

    assert!(matches!(
        TsNetStage::new().with_w2(Some(-0.1)).validate(),
        Err(CoreError::InvalidInput(_))
    ));
    for bad_w2 in [f64::NAN, f64::INFINITY] {
        assert!(matches!(
            TsNetStage::new().with_w2(Some(bad_w2)).validate(),
            Err(CoreError::NonFiniteValue { .. })
        ));
    }
    for bad_b in [
        Hop2Budget::Capped { alpha: -0.01 },
        Hop2Budget::Capped { alpha: 1.0 },
        Hop2Budget::Pure { alpha: f64::NAN },
    ] {
        assert!(matches!(
            TsNetStage::new().with_hop2_budget(Some(bad_b)).validate(),
            Err(CoreError::InvalidInput(_)) | Err(CoreError::NonFiniteValue { .. })
        ));
    }

    let cfg_w2 = TsNetConfig::rn_tsnet(n).with_stages(vec![TsNetStage::new().with_w2(Some(0.1))]);
    let cfg_hb = TsNetConfig::rn_tsnet(n).with_stages(vec![
        TsNetStage::new().with_hop2_budget(Some(Hop2Budget::Capped { alpha: 0.2 })),
    ]);

    for bad_cfg in [&cfg_w2, &cfg_hb] {
        assert!(
            TsNetSolver::<Layout2d<f64>>::from_probabilities(probs.clone(), bad_cfg.clone())
                .is_err()
        );
        assert!(TsNetSolver::<Layout2d<f64>>::from_knn(&knn, None, 10.0, bad_cfg.clone()).is_err());
        assert!(TsNetSolver::<Layout2d<f64>>::from_graph_pure_2hop(&g, bad_cfg.clone()).is_err());
        assert!(
            TsNetSolver::<Layout2d<f64>>::from_graph_partial_bfs(&g, 4, 4.0, bad_cfg.clone())
                .is_err()
        );
        assert!(TsNetSolver::<Layout2d<f64>>::l_tsnet(&g, k, perp, bad_cfg.clone()).is_err());
        assert!(
            TsNetSolver::<Layout2d<f64>>::from_graph_row_normalized(
                &g,
                0.0,
                Some(32),
                bad_cfg.clone()
            )
            .is_err()
        );
        assert!(
            TsNetSolver::<Layout2d<f64>>::from_graph_row_normalized(
                &g,
                0.5,
                Some(0),
                bad_cfg.clone()
            )
            .is_err()
        );
    }

    // Overriding w2=0.0 or Capped(0.0) when 2-hop was skipped is valid.
    let cfg_zero = TsNetConfig::rn_tsnet(n).with_stages(vec![
        TsNetStage::new()
            .with_iterations(2)
            .with_w2(Some(0.0))
            .with_hop2_budget(Some(Hop2Budget::Capped { alpha: 0.0 })),
    ]);
    assert!(
        TsNetSolver::<Layout2d<f64>>::from_graph_row_normalized(&g, 0.0, Some(32), cfg_zero)
            .is_ok()
    );

    // Presets rn_tsnet_balanced (4-stage c12_cap_a075_b060_s075), rn_tsnet_drng (3-stage c1_cap_a050),
    // and from_graph_row_normalized_with_config.
    let bal_cfg = TsNetConfig::rn_tsnet_balanced(n);
    assert_eq!(bal_cfg.stages().len(), 4);
    assert_eq!(
        bal_cfg
            .stages()
            .iter()
            .map(|s| s.iterations)
            .collect::<Vec<_>>(),
        vec![250, 250, 425, 75]
    );
    assert_eq!(
        bal_cfg
            .stages()
            .iter()
            .map(|s| s.exaggeration)
            .collect::<Vec<_>>(),
        vec![4.0, 1.0, 1.0, 1.0]
    );
    assert_eq!(
        bal_cfg
            .stages()
            .iter()
            .map(|s| s.lambda_c)
            .collect::<Vec<_>>(),
        vec![0.1, 0.01, 0.0, 0.0]
    );
    assert!(
        bal_cfg
            .stages()
            .iter()
            .all(|s| s.w2 == Some(0.50) && s.lambda_r == 0.0)
    );
    assert_eq!(
        bal_cfg
            .stages()
            .iter()
            .map(|s| s.hop2_budget)
            .collect::<Vec<_>>(),
        vec![
            Some(Hop2Budget::Capped { alpha: 0.75 }),
            Some(Hop2Budget::Capped { alpha: 0.75 }),
            Some(Hop2Budget::Capped { alpha: 0.75 }),
            Some(Hop2Budget::Capped { alpha: 0.60 }),
        ]
    );
    assert_eq!(bal_cfg.lr_warmup_steps(), 25);
    assert_eq!(bal_cfg.max_step_norm(), Some(2.0));
    assert_eq!(
        bal_cfg.entropy_kernel(),
        egraph_spatial_fft::EntropyKernel::InverseDistanceLinear
    );

    let drng_cfg = TsNetConfig::rn_tsnet_drng(n);
    assert_eq!(drng_cfg.stages().len(), 3);
    assert_eq!(
        drng_cfg
            .stages()
            .iter()
            .map(|s| s.iterations)
            .collect::<Vec<_>>(),
        vec![250, 250, 500]
    );
    assert_eq!(
        drng_cfg
            .stages()
            .iter()
            .map(|s| s.exaggeration)
            .collect::<Vec<_>>(),
        vec![4.0, 1.0, 1.0]
    );
    assert_eq!(
        drng_cfg
            .stages()
            .iter()
            .map(|s| s.lambda_c)
            .collect::<Vec<_>>(),
        vec![0.1, 0.01, 0.0]
    );
    assert!(drng_cfg.stages().iter().all(|s| {
        s.w2 == Some(0.50)
            && s.lambda_r == 0.0
            && s.hop2_budget == Some(Hop2Budget::Capped { alpha: 0.50 })
    }));
    assert_eq!(drng_cfg.lr_warmup_steps(), 25);
    assert_eq!(drng_cfg.max_step_norm(), Some(2.0));
    assert_eq!(
        drng_cfg.entropy_kernel(),
        egraph_spatial_fft::EntropyKernel::InverseDistanceLinear
    );

    let s_bal_def = TsNetSolver::<Layout2d<f64>, Exact>::rn_tsnet_balanced_with_backend(
        &g,
        bal_cfg,
        Exact::new(),
    )
    .unwrap();
    assert_eq!(s_bal_def.total_iterations(), Some(1000));
    let s_drng_def =
        TsNetSolver::<Layout2d<f64>, Exact>::rn_tsnet_drng_with_backend(&g, drng_cfg, Exact::new())
            .unwrap();
    assert_eq!(s_drng_def.total_iterations(), Some(1000));

    let mut s_bal = TsNetSolver::<Layout2d<f64>, Exact>::rn_tsnet_balanced_with_backend(
        &g,
        TsNetConfig::rn_tsnet_balanced(n).with_stages(vec![
            TsNetStage::new()
                .with_iterations(2)
                .with_exaggeration(4.0)
                .with_w2(Some(0.50))
                .with_hop2_budget(Some(Hop2Budget::Capped { alpha: 0.75 })),
            TsNetStage::new()
                .with_iterations(2)
                .with_exaggeration(1.0)
                .with_w2(Some(0.50))
                .with_hop2_budget(Some(Hop2Budget::Capped { alpha: 0.75 })),
            TsNetStage::new()
                .with_iterations(2)
                .with_exaggeration(1.0)
                .with_w2(Some(0.50))
                .with_hop2_budget(Some(Hop2Budget::Capped { alpha: 0.75 })),
            TsNetStage::new()
                .with_iterations(2)
                .with_exaggeration(1.0)
                .with_w2(Some(0.50))
                .with_hop2_budget(Some(Hop2Budget::Capped { alpha: 0.60 })),
        ]),
        Exact::new(),
    )
    .unwrap();
    let mut s_drng = TsNetSolver::<Layout2d<f64>, Exact>::rn_tsnet_drng_with_backend(
        &g,
        TsNetConfig::rn_tsnet_drng(n).with_stages(vec![
            TsNetStage::new()
                .with_iterations(2)
                .with_exaggeration(4.0)
                .with_w2(Some(0.50))
                .with_hop2_budget(Some(Hop2Budget::Capped { alpha: 0.50 })),
            TsNetStage::new()
                .with_iterations(2)
                .with_exaggeration(1.0)
                .with_w2(Some(0.50))
                .with_hop2_budget(Some(Hop2Budget::Capped { alpha: 0.50 })),
            TsNetStage::new()
                .with_iterations(2)
                .with_exaggeration(1.0)
                .with_w2(Some(0.50))
                .with_hop2_budget(Some(Hop2Budget::Capped { alpha: 0.50 })),
        ]),
        Exact::new(),
    )
    .unwrap();
    let mut l_bal = seeded_layout::<f64>(n, 0.5, 11);
    let mut l_drng = l_bal.clone();
    assert_eq!(s_bal.run(&mut l_bal).unwrap(), SolverStatus::Completed);
    assert_eq!(s_drng.run(&mut l_drng).unwrap(), SolverStatus::Completed);
    assert!(l_bal.is_all_finite() && l_drng.is_all_finite());

    // Scored 1+2-hop config via from_graph_row_normalized_with_config (AdamicAdar + Jaccard + continuous cosine exag).
    let aff_cfg = RowNormalized12HopConfig::new()
        .with_w2(0.5)
        .with_onehop_weighting(OneHopWeightingMode::EndpointSymNorm { exp: 0.5 })
        .with_twohop_scoring(TwoHopScoringMode::AdamicAdar)
        .with_hop2_budget(Hop2Budget::Capped { alpha: 0.3 });
    let cfg_cos = TsNetConfig::rn_tsnet(n)
        .with_continuous_exag_cosine(true)
        .with_stages(vec![
            TsNetStage::new().with_iterations(4).with_exaggeration(4.0),
            TsNetStage::new().with_iterations(4).with_exaggeration(1.0),
        ]);
    let cfg_step_exag = cfg_cos.clone().with_continuous_exag_cosine(false);
    let mut s_cos =
        TsNetSolver::<Layout2d<f64>, Exact>::from_graph_row_normalized_with_config_and_backend(
            &g,
            &aff_cfg,
            cfg_cos,
            Exact::new(),
        )
        .unwrap();
    let mut s_plain =
        TsNetSolver::<Layout2d<f64>, Exact>::from_graph_row_normalized_with_config_and_backend(
            &g,
            &aff_cfg,
            cfg_step_exag,
            Exact::new(),
        )
        .unwrap();
    let mut l_cos = seeded_layout::<f64>(n, 0.5, 29);
    let mut l_plain = l_cos.clone();
    s_cos.run(&mut l_cos).unwrap();
    s_plain.run(&mut l_plain).unwrap();
    assert!(l_cos.is_all_finite());
    assert!(max_rel_err_2d_f64(&l_cos, &l_plain) > 1e-6);
}

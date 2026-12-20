use egraph_core::{ForceBufferMut, Graph, IterativeSolver, Layout2d, Layout3d};
use egraph_neighborhood::{
    Hop2Budget, RowNormalized12HopAffinities, RowNormalized12HopConfig, TwoHopWeightingMode,
};

use super::super::edge_shard::{
    TwoHopShardOrdering, TwoHopShardPolicy, TwoHopShardStageScope, validate_shard_descriptor,
};
use super::super::repulsion::{TsNetAttractionGraph, TsNetAttractionParams, TsNetKernelInit};
use crate::Exact;

use super::super::{BasicTsNetKernels, TsNetConfig, TsNetSolver, TsNetStepKernels};
use super::{make_grid_graph, make_stages, seeded_layout};

#[test]
fn twohop_shard_policy_fail_fast_validation_and_setters() {
    assert_eq!(
        TsNetConfig::default().twohop_shard_policy(),
        TwoHopShardPolicy::AllEdges
    );
    TwoHopShardPolicy::AllEdges.validate().unwrap();
    TwoHopShardPolicy::unbiased_cyclic(1).validate().unwrap();
    TwoHopShardPolicy::unbiased_cyclic(4).validate().unwrap();

    for bad in [
        TwoHopShardPolicy::UnbiasedCyclic {
            num_shards: 0,
            step_stride: 1,
            phase_offset: 0,
            stage_scope: TwoHopShardStageScope::AfterFirstStage,
            ordering: TwoHopShardOrdering::PerSourceHashedCyclic,
        },
        TwoHopShardPolicy::UnbiasedCyclic {
            num_shards: 4,
            step_stride: 0,
            phase_offset: 0,
            stage_scope: TwoHopShardStageScope::AfterFirstStage,
            ordering: TwoHopShardOrdering::PerSourceHashedCyclic,
        },
        TwoHopShardPolicy::UnbiasedCyclic {
            num_shards: 4,
            step_stride: 1,
            phase_offset: 4,
            stage_scope: TwoHopShardStageScope::AfterFirstStage,
            ordering: TwoHopShardOrdering::PerSourceHashedCyclic,
        },
        TwoHopShardPolicy::UnbiasedCyclic {
            num_shards: 4,
            step_stride: 2,
            phase_offset: 0,
            stage_scope: TwoHopShardStageScope::AfterFirstStage,
            ordering: TwoHopShardOrdering::PerSourceHashedCyclic,
        },
        TwoHopShardPolicy::UnbiasedCyclic {
            num_shards: 9,
            step_stride: 6,
            phase_offset: 1,
            stage_scope: TwoHopShardStageScope::AllStages,
            ordering: TwoHopShardOrdering::PerSourceHashedCyclic,
        },
    ] {
        assert!(bad.validate().is_err(), "expected error for {bad:?}");
        let mut cfg = TsNetConfig::default();
        assert!(cfg.set_twohop_shard_policy(bad).is_err());
        assert_eq!(cfg.twohop_shard_policy(), TwoHopShardPolicy::AllEdges);
    }

    assert!(validate_shard_descriptor((0, TwoHopShardOrdering::PerSourceHashedCyclic, 0)).is_err());
    assert!(validate_shard_descriptor((4, TwoHopShardOrdering::PerSourceHashedCyclic, 4)).is_err());
    assert!(validate_shard_descriptor((4, TwoHopShardOrdering::PerSourceHashedCyclic, 3)).is_ok());

    // Reject on unsupported solver types and affinity options.
    let g = make_grid_graph(4, 4);
    let shard_cfg = TsNetConfig::rn_tsnet(g.num_nodes())
        .with_twohop_shard_policy(TwoHopShardPolicy::unbiased_cyclic(4));
    assert!(TsNetSolver::<Layout2d<f64>, Exact>::pure_2hop(&g, shard_cfg.clone()).is_err());
    assert!(
        TsNetSolver::<Layout3d<f64>, Exact>::from_graph_row_normalized(
            &g,
            0.5,
            Some(64),
            shard_cfg.clone(),
        )
        .is_err()
    );
    assert!(
        TsNetSolver::<Layout2d<f64>, Exact>::from_graph_row_normalized_with_degree_decay(
            &g,
            0.5,
            Some(64),
            0.25,
            shard_cfg.clone(),
        )
        .is_err()
    );
    let weighted_rn = RowNormalized12HopConfig::new()
        .with_w2(0.5)
        .with_twohop_weighting(TwoHopWeightingMode::EmpiricalRandomWalk);
    assert!(
        TsNetSolver::<Layout2d<f64>, Exact>::from_graph_row_normalized_with_config(
            &g,
            &weighted_rn,
            shard_cfg,
        )
        .is_err()
    );
}

#[test]
fn active_shard_schedule_visits_every_shard_and_respects_stage_scope() {
    assert_eq!(TwoHopShardPolicy::AllEdges.active_shard(0, 0), None);
    assert_eq!(TwoHopShardPolicy::AllEdges.active_shard(2, 5), None);

    let after = TwoHopShardPolicy::UnbiasedCyclic {
        num_shards: 4,
        step_stride: 3,
        phase_offset: 2,
        stage_scope: TwoHopShardStageScope::AfterFirstStage,
        ordering: TwoHopShardOrdering::PerSourceHashedCyclic,
    };
    assert_eq!(after.active_shard(0, 0), None);
    assert_eq!(after.active_shard(0, 3), None);
    let seq: Vec<usize> = (0..4)
        .map(|it| after.active_shard(1, it).unwrap().2)
        .collect();
    assert_eq!(seq, vec![2, 1, 0, 3]);
    assert!(after.active_shard(2, usize::MAX - 2).is_some());

    let all = TwoHopShardPolicy::UnbiasedCyclic {
        num_shards: 4,
        step_stride: 1,
        phase_offset: 0,
        stage_scope: TwoHopShardStageScope::AllStages,
        ordering: TwoHopShardOrdering::PerSourceHashedCyclic,
    };
    let s0: Vec<usize> = (0..4)
        .map(|it| all.active_shard(0, it).unwrap().2)
        .collect();
    assert_eq!(s0, vec![0, 1, 2, 3]);
}

#[test]
fn unbiased_cyclic_shard_sum_and_newton_third_law_parity() {
    let g = make_grid_graph(28, 28); // n = 784 >= 128 and u1 + u2 >= 4096 (exercises tiled path)
    let n = g.num_nodes();
    let aff = RowNormalized12HopAffinities::from_graph_with_config(
        &g,
        &RowNormalized12HopConfig::new()
            .with_w2(0.5)
            .with_max_2hop_per_node(Some(64))
            .with_coarse_max_2hop_per_node(Some(12))
            .with_seed(42),
    )
    .unwrap();
    assert!(aff.u1().len() + aff.u2().len() >= 4096);
    let layout_f64 = seeded_layout::<f64>(n, 3.0, 99);
    let layout_f32 = seeded_layout::<f32>(n, 3.0, 99);

    let kernels = BasicTsNetKernels::new();
    let mut kstate_f64 = <BasicTsNetKernels as TsNetStepKernels<Layout2d<f64>>>::init_state(
        &kernels,
        n,
        &TsNetKernelInit::for_layout::<Layout2d<f64>>(n, 2),
    )
    .unwrap();
    let mut kstate_f32 = <BasicTsNetKernels as TsNetStepKernels<Layout2d<f32>>>::init_state(
        &kernels,
        n,
        &TsNetKernelInit::for_layout::<Layout2d<f32>>(n, 2),
    )
    .unwrap();

    for (budget, tol_f64, tol_f32) in [
        (Hop2Budget::Uncapped, 1e-12, 2e-5),
        (Hop2Budget::Capped { alpha: 0.75 }, 1e-12, 2e-5),
    ] {
        let mut r1 = vec![0.0_f64; n];
        let mut r2 = vec![0.0_f64; n];
        aff.compute_stage_row_scales(0.5, budget, false, &mut r1, &mut r2)
            .unwrap();
        let graph = TsNetAttractionGraph::UndirectedFactorized12Hop {
            num_nodes: n,
            u1: aff.u1(),
            v1: aff.v1(),
            u2: aff.u2(),
            v2: aff.v2(),
            w2: 0.5,
            row_scale: &r1,
            row_scale_2hop: &r2,
            deg_scale: &[],
            weights_2hop: &[],
        };

        let mut full_x = vec![0.0_f64; n];
        let mut full_y = vec![0.0_f64; n];
        let mut p_full = TsNetAttractionParams::new(graph, None, 1.5, 1.0, 0.0, 0.0, 0.0);
        p_full.hop2_budget = budget;
        p_full.affinity_epoch = 1;
        kernels
            .compute_attraction(
                &mut kstate_f64,
                &layout_f64,
                &p_full,
                ForceBufferMut::Soa2d {
                    x: &mut full_x,
                    y: &mut full_y,
                },
            )
            .unwrap();

        // Check K = 1, 2, 4, 7 including switching shard counts on identical u2_len.
        for k in [1usize, 2, 4, 7] {
            let mut sum_x = vec![0.0_f64; n];
            let mut sum_y = vec![0.0_f64; n];
            let mut sx = vec![0.0_f64; n];
            let mut sy = vec![0.0_f64; n];
            for s in 0..k {
                let mut p_s = p_full.clone();
                p_s.twohop_shard = Some((k, TwoHopShardOrdering::PerSourceHashedCyclic, s));
                kernels
                    .compute_attraction(
                        &mut kstate_f64,
                        &layout_f64,
                        &p_s,
                        ForceBufferMut::Soa2d {
                            x: &mut sx,
                            y: &mut sy,
                        },
                    )
                    .unwrap();
                let net_x: f64 = sx.iter().sum();
                let net_y: f64 = sy.iter().sum();
                assert!(
                    net_x.abs() <= 1e-12 && net_y.abs() <= 1e-12,
                    "Newton 3rd law violated for k={k} s={s}: net=({net_x}, {net_y})"
                );
                for i in 0..n {
                    sum_x[i] += sx[i];
                    sum_y[i] += sy[i];
                }
            }
            let inv_k = 1.0 / (k as f64);
            for i in 0..n {
                let ex = (sum_x[i] * inv_k - full_x[i]).abs();
                let ey = (sum_y[i] * inv_k - full_y[i]).abs();
                assert!(
                    ex <= tol_f64 * full_x[i].abs().max(1.0)
                        && ey <= tol_f64 * full_y[i].abs().max(1.0),
                    "f64 cycle parity failed for budget={budget:?} k={k} i={i}: ({ex}, {ey})"
                );
            }
        }

        // Verify f32 parity for K = 4 as well.
        let mut full_x32 = vec![0.0_f64; n];
        let mut full_y32 = vec![0.0_f64; n];
        kernels
            .compute_attraction(
                &mut kstate_f32,
                &layout_f32,
                &p_full,
                ForceBufferMut::Soa2d {
                    x: &mut full_x32,
                    y: &mut full_y32,
                },
            )
            .unwrap();
        let mut sum_x32 = vec![0.0_f64; n];
        let mut sum_y32 = vec![0.0_f64; n];
        let mut sx32 = vec![0.0_f64; n];
        let mut sy32 = vec![0.0_f64; n];
        for s in 0..4usize {
            let mut p_s = p_full.clone();
            p_s.twohop_shard = Some((4, TwoHopShardOrdering::PerSourceHashedCyclic, s));
            kernels
                .compute_attraction(
                    &mut kstate_f32,
                    &layout_f32,
                    &p_s,
                    ForceBufferMut::Soa2d {
                        x: &mut sx32,
                        y: &mut sy32,
                    },
                )
                .unwrap();
            for i in 0..n {
                sum_x32[i] += sx32[i];
                sum_y32[i] += sy32[i];
            }
        }
        for i in 0..n {
            let ex = (sum_x32[i] * 0.25 - full_x32[i]).abs();
            let ey = (sum_y32[i] * 0.25 - full_y32[i]).abs();
            assert!(
                ex <= tol_f32 * full_x32[i].abs().max(1.0)
                    && ey <= tol_f32 * full_y32[i].abs().max(1.0),
                "f32 cycle parity failed for budget={budget:?} i={i}: ({ex}, {ey})"
            );
        }

        // Verify 1-hop edges always remain active (w2 == 0.0 matches AllEdges identically).
        let mut r1_only = vec![0.0_f64; n];
        let mut r2_zero = vec![0.0_f64; n];
        aff.compute_stage_row_scales(0.0, budget, false, &mut r1_only, &mut r2_zero)
            .unwrap();
        let g_1hop = TsNetAttractionGraph::UndirectedFactorized12Hop {
            num_nodes: n,
            u1: aff.u1(),
            v1: aff.v1(),
            u2: aff.u2(),
            v2: aff.v2(),
            w2: 0.0,
            row_scale: &r1_only,
            row_scale_2hop: &r2_zero,
            deg_scale: &[],
            weights_2hop: &[],
        };
        let mut p1_all = TsNetAttractionParams::new(g_1hop, None, 1.5, 1.0, 0.0, 0.0, 0.0);
        p1_all.hop2_budget = budget;
        p1_all.affinity_epoch = 2;
        let mut base1_x = vec![0.0_f64; n];
        let mut base1_y = vec![0.0_f64; n];
        kernels
            .compute_attraction(
                &mut kstate_f64,
                &layout_f64,
                &p1_all,
                ForceBufferMut::Soa2d {
                    x: &mut base1_x,
                    y: &mut base1_y,
                },
            )
            .unwrap();
        let mut p1_sh = p1_all.clone();
        p1_sh.twohop_shard = Some((4, TwoHopShardOrdering::PerSourceHashedCyclic, 2));
        let mut sh1_x = vec![0.0_f64; n];
        let mut sh1_y = vec![0.0_f64; n];
        kernels
            .compute_attraction(
                &mut kstate_f64,
                &layout_f64,
                &p1_sh,
                ForceBufferMut::Soa2d {
                    x: &mut sh1_x,
                    y: &mut sh1_y,
                },
            )
            .unwrap();
        assert_eq!(sh1_x, base1_x);
        assert_eq!(sh1_y, base1_y);

        // Verify coarse -> fine u2_len rebuild and empty u2 handling.
        let split = aff.coarse_2hop_len().unwrap();
        let g_coarse = TsNetAttractionGraph::UndirectedFactorized12Hop {
            num_nodes: n,
            u1: aff.u1(),
            v1: aff.v1(),
            u2: &aff.u2()[..split],
            v2: &aff.v2()[..split],
            w2: 0.5,
            row_scale: &r1,
            row_scale_2hop: &r2,
            deg_scale: &[],
            weights_2hop: &[],
        };
        let mut p_coarse = TsNetAttractionParams::new(g_coarse, None, 1.0, 1.0, 0.0, 0.0, 0.0);
        p_coarse.hop2_budget = budget;
        p_coarse.affinity_epoch = 3;
        p_coarse.twohop_shard = Some((4, TwoHopShardOrdering::PerSourceHashedCyclic, 0));
        let mut cx = vec![0.0_f64; n];
        let mut cy = vec![0.0_f64; n];
        kernels
            .compute_attraction(
                &mut kstate_f64,
                &layout_f64,
                &p_coarse,
                ForceBufferMut::Soa2d {
                    x: &mut cx,
                    y: &mut cy,
                },
            )
            .unwrap();
        let g_empty = TsNetAttractionGraph::UndirectedFactorized12Hop {
            num_nodes: n,
            u1: aff.u1(),
            v1: aff.v1(),
            u2: &[],
            v2: &[],
            w2: 0.5,
            row_scale: &r1_only,
            row_scale_2hop: &r2_zero,
            deg_scale: &[],
            weights_2hop: &[],
        };
        let mut p_empty = TsNetAttractionParams::new(g_empty, None, 1.5, 1.0, 0.0, 0.0, 0.0);
        p_empty.hop2_budget = budget;
        p_empty.affinity_epoch = 4;
        p_empty.twohop_shard = Some((4, TwoHopShardOrdering::PerSourceHashedCyclic, 3));
        kernels
            .compute_attraction(
                &mut kstate_f64,
                &layout_f64,
                &p_empty,
                ForceBufferMut::Soa2d {
                    x: &mut cx,
                    y: &mut cy,
                },
            )
            .unwrap();
        assert_eq!(cx, base1_x);
        assert_eq!(cy, base1_y);
    }
}

#[test]
fn all_edges_default_and_small_graph_sharding_parity() {
    let g = make_grid_graph(6, 6); // n = 36 (< 128 small graph path)
    let n = g.num_nodes();
    let cfg_default = TsNetConfig::rn_tsnet(n).with_stages(make_stages(4, 4, 4, 0.0));
    let cfg_explicit_all = cfg_default
        .clone()
        .with_twohop_shard_policy(TwoHopShardPolicy::AllEdges);
    let mut s_def = TsNetSolver::<Layout2d<f64>, Exact>::from_graph_row_normalized(
        &g,
        0.5,
        Some(64),
        cfg_default,
    )
    .unwrap();
    let mut s_all = TsNetSolver::<Layout2d<f64>, Exact>::from_graph_row_normalized(
        &g,
        0.5,
        Some(64),
        cfg_explicit_all,
    )
    .unwrap();
    let mut l_def = seeded_layout::<f64>(n, 1.0, 17);
    let mut l_all = l_def.clone();
    s_def.run(&mut l_def).unwrap();
    s_all.run(&mut l_all).unwrap();
    assert_eq!(l_def.x(), l_all.x());
    assert_eq!(l_def.y(), l_all.y());

    // Verify AfterFirstStage keeps Stage 0 bit-for-bit identical to AllEdges.
    let cfg_after = TsNetConfig::rn_tsnet(n)
        .with_stages(make_stages(4, 4, 4, 0.0))
        .with_twohop_shard_policy(TwoHopShardPolicy::unbiased_cyclic(4));
    let mut s_after = TsNetSolver::<Layout2d<f64>, Exact>::from_graph_row_normalized(
        &g,
        0.5,
        Some(64),
        cfg_after,
    )
    .unwrap();
    let mut s_ref = TsNetSolver::<Layout2d<f64>, Exact>::from_graph_row_normalized(
        &g,
        0.5,
        Some(64),
        TsNetConfig::rn_tsnet(n).with_stages(make_stages(4, 4, 4, 0.0)),
    )
    .unwrap();
    let mut l_after = seeded_layout::<f64>(n, 1.0, 17);
    let mut l_ref = l_after.clone();
    s_after.run_steps(&mut l_after, 4).unwrap();
    s_ref.run_steps(&mut l_ref, 4).unwrap();
    assert_eq!(l_after.x(), l_ref.x());
    assert_eq!(l_after.y(), l_ref.y());
    s_after.run(&mut l_after).unwrap();
    assert!(l_after.x().iter().chain(l_after.y()).all(|v| v.is_finite()));
}

#[test]
fn permuted_run_steps_matches_single_steps_with_edge_sharding() {
    let n = 4200usize;
    let mut edges = Vec::with_capacity(n * 3);
    for i in 0..n {
        for off in [1usize, 5, 19] {
            edges.push((i as u32, ((i + off) % n) as u32));
        }
    }
    let g = Graph::<()>::from_unweighted_edges(n, &edges, false, true).unwrap();
    let cfg = TsNetConfig::rn_tsnet(n)
        .with_stages(make_stages(10, 10, 10, 0.0))
        .with_twohop_shard_policy(TwoHopShardPolicy::UnbiasedCyclic {
            num_shards: 4,
            step_stride: 1,
            phase_offset: 1,
            stage_scope: TwoHopShardStageScope::AllStages,
            ordering: TwoHopShardOrdering::PerSourceHashedCyclic,
        });
    let mut s_step =
        TsNetSolver::<Layout2d<f64>>::from_graph_row_normalized(&g, 0.5, Some(64), cfg.clone())
            .unwrap();
    let mut s_bulk =
        TsNetSolver::<Layout2d<f64>>::from_graph_row_normalized(&g, 0.5, Some(64), cfg).unwrap();
    let mut l_step = seeded_layout::<f64>(n, 1.0, 23);
    let mut l_bulk = l_step.clone();
    for _ in 0..20 {
        s_step.step(&mut l_step).unwrap();
    }
    s_bulk.run_steps(&mut l_bulk, 20).unwrap();
    for i in 0..n {
        assert!((l_step.x()[i] - l_bulk.x()[i]).abs() <= 1e-12);
        assert!((l_step.y()[i] - l_bulk.y()[i]).abs() <= 1e-12);
    }
}

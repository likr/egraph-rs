use egraph_core::{Graph, IterativeSolver, Layout2d, SolverStatus};
use egraph_neighborhood::{
    BridgeCompConfig, Hop2Budget, RowNormalized12HopAffinities, RowNormalized12HopConfig,
};

use crate::backends::{FitFft, LinearFft};

use super::super::arn_state::{ArnLookaheadState, LaplacianMajorizerScratch};
use super::super::edge_shard::{TwoHopShardOrdering, TwoHopShardPolicy, TwoHopShardStageScope};
use super::super::secant_precond::DEFAULT_ARN_BETA_MAX;
use super::super::secant_precond_assemble::{
    assemble_secant_laplacian_backing_2d, spmv_backing_2rhs,
};
use super::super::secant_vtile::should_use_secant_vtile;
use super::super::space::TsNetAffinityBacking;
use super::super::step2d_polish::assemble_polish_attraction;
use super::super::{FieldAccelPolicy, ScaleNormalizedPolishConfig, TsNetConfig, TsNetSolver};
use super::{make_barbell_graph, make_grid_graph, make_stages, seeded_layout};

#[test]
fn vtile_all_edges_secant_and_polish_match_csr_reference() {
    let g = make_grid_graph(32, 32);
    let n = g.num_nodes();
    let rn_cfg = RowNormalized12HopConfig::new()
        .with_w2(0.45)
        .with_max_2hop_per_node(Some(64))
        .with_seed(42);
    let aff = RowNormalized12HopAffinities::from_graph_with_config(&g, &rn_cfg).unwrap();
    let probs = aff.to_sparse_probabilities().unwrap();
    let cfg = TsNetConfig::default()
        .with_stages(make_stages(4, 4, 4, 0.0))
        .with_accel_policy(FieldAccelPolicy::csafe_bcheb5_arn(false));
    let stage = cfg.stages[0].clone();

    let s_fact_solver =
        TsNetSolver::<Layout2d<f64>, LinearFft>::from_graph_row_normalized_with_config(
            &g,
            &rn_cfg,
            cfg.clone(),
        )
        .unwrap();
    let s_csr_solver =
        TsNetSolver::<Layout2d<f64>, LinearFft>::from_probabilities(probs, cfg).unwrap();
    let core_fact = s_fact_solver.core;
    let core_csr = s_csr_solver.core;
    let TsNetAffinityBacking::Factorized12Hop(aff_ref) = &core_fact.affinity else {
        panic!("expected Factorized12Hop backing");
    };
    assert!(
        should_use_secant_vtile(aff_ref, aff_ref.u2().len(), None),
        "32x32 grid must trigger VTile unsharded secant/polish path"
    );

    let layout = seeded_layout::<f64>(n, 1.0, 77);
    let xs = layout.x();
    let ys = layout.y();
    let mut vx = vec![0.0_f64; n];
    let mut vy = vec![0.0_f64; n];
    for i in 0..n {
        vx[i] = ((i * 17 % 29) as f64 - 14.0) * 0.1;
        vy[i] = ((i * 31 % 23) as f64 - 11.0) * 0.1;
    }
    let damp: Vec<f64> = (0..n).map(|i| 0.05 + (i % 7) as f64 * 0.01).collect();

    let mut s_fact = LaplacianMajorizerScratch::new(n, 0);
    let mut s_csr = LaplacianMajorizerScratch::new(n, 0);
    let mut ax_fact = vec![0.0_f64; n];
    let mut ay_fact = vec![0.0_f64; n];
    let mut ax_csr = vec![0.0_f64; n];
    let mut ay_csr = vec![0.0_f64; n];

    for attr_b in [1.0, 1.5] {
        assemble_secant_laplacian_backing_2d(
            &core_fact,
            &stage,
            xs,
            ys,
            attr_b,
            &mut s_fact.vtile_cache,
            &mut ax_fact,
            &mut ay_fact,
            &mut s_fact.edge_w_lap,
            &mut s_fact.edge_w_lap_2hop,
            &mut s_fact.edge_w_lap_bridge,
            &mut s_fact.diag_lap,
        );
        assemble_secant_laplacian_backing_2d(
            &core_csr,
            &stage,
            xs,
            ys,
            attr_b,
            &mut s_csr.vtile_cache,
            &mut ax_csr,
            &mut ay_csr,
            &mut s_csr.edge_w_lap,
            &mut s_csr.edge_w_lap_2hop,
            &mut s_csr.edge_w_lap_bridge,
            &mut s_csr.diag_lap,
        );
        let mut diag_tot_fact = vec![0.0_f64; n];
        let mut diag_tot_csr = vec![0.0_f64; n];
        for i in 0..n {
            assert!((ax_fact[i] - ax_csr[i]).abs() <= 1e-11);
            assert!((ay_fact[i] - ay_csr[i]).abs() <= 1e-11);
            assert!((s_fact.diag_lap[i] - s_csr.diag_lap[i]).abs() <= 1e-11);
            diag_tot_fact[i] = s_fact.diag_lap[i] + damp[i];
            diag_tot_csr[i] = s_csr.diag_lap[i] + damp[i];
        }
        let mut out_xf = vec![0.0_f64; n];
        let mut out_yf = vec![0.0_f64; n];
        let mut out_xc = vec![0.0_f64; n];
        let mut out_yc = vec![0.0_f64; n];
        spmv_backing_2rhs(
            n,
            &core_fact.affinity,
            core_fact.active_w2,
            core_fact.active_use_coarse,
            None,
            &mut s_fact.vtile_cache,
            &s_fact.edge_w_lap,
            &s_fact.edge_w_lap_2hop,
            &s_fact.edge_w_lap_bridge,
            &diag_tot_fact,
            &vx,
            &vy,
            &mut out_xf,
            &mut out_yf,
        );
        spmv_backing_2rhs(
            n,
            &core_csr.affinity,
            core_csr.active_w2,
            core_csr.active_use_coarse,
            None,
            &mut s_csr.vtile_cache,
            &s_csr.edge_w_lap,
            &s_csr.edge_w_lap_2hop,
            &s_csr.edge_w_lap_bridge,
            &diag_tot_csr,
            &vx,
            &vy,
            &mut out_xc,
            &mut out_yc,
        );
        for i in 0..n {
            assert!((out_xf[i] - out_xc[i]).abs() <= 1e-11);
            assert!((out_yf[i] - out_yc[i]).abs() <= 1e-11);
        }

        let mut pol_xf = vec![0.0_f64; n];
        let mut pol_yf = vec![0.0_f64; n];
        let mut pol_xc = vec![0.0_f64; n];
        let mut pol_yc = vec![0.0_f64; n];
        assemble_polish_attraction(
            &core_fact,
            xs,
            ys,
            attr_b,
            &mut s_fact.vtile_cache,
            &mut pol_xf,
            &mut pol_yf,
        );
        assemble_polish_attraction(
            &core_csr,
            xs,
            ys,
            attr_b,
            &mut s_csr.vtile_cache,
            &mut pol_xc,
            &mut pol_yc,
        );
        for i in 0..n {
            assert!((pol_xf[i] - pol_xc[i]).abs() <= 1e-11);
            assert!((pol_yf[i] - pol_yc[i]).abs() <= 1e-11);
        }
    }
}

#[test]
fn unbiased_cyclic_secant_spmv_and_polish_keep_1hop_unsharded_and_2hop_4x_unbiased() {
    let g: Graph<f64> = make_barbell_graph(16);
    let n = g.num_nodes();
    let layout = seeded_layout::<f64>(n, 1.0, 99);
    let xs = layout.x();
    let ys = layout.y();
    let vx: Vec<f64> = (0..n).map(|i| ((i * 13 % 19) as f64 - 9.0) * 0.2).collect();
    let vy: Vec<f64> = (0..n).map(|i| ((i * 23 % 17) as f64 - 8.0) * 0.2).collect();
    let damp: Vec<f64> = (0..n).map(|i| 0.04 + (i % 5) as f64 * 0.01).collect();

    for budget in [Hop2Budget::Uncapped, Hop2Budget::Capped { alpha: 0.25 }] {
        for ordering in [
            TwoHopShardOrdering::PerSourceHashedCyclic,
            TwoHopShardOrdering::TwinInvariantHashedCyclic,
        ] {
            let rn_cfg = RowNormalized12HopConfig::new()
                .with_w2(0.5)
                .with_hop2_budget(budget)
                .with_max_2hop_per_node(Some(32))
                .with_coarse_max_2hop_per_node(Some(8))
                .with_bridge_comp(Some(BridgeCompConfig::default()))
                .with_seed(42);
            let base_cfg = TsNetConfig::default()
                .with_stages(make_stages(4, 4, 4, 0.0))
                .with_accel_policy(FieldAccelPolicy::csafe_bcheb5_arn(false));
            let shard_cfg =
                base_cfg
                    .clone()
                    .with_twohop_shard_policy(TwoHopShardPolicy::UnbiasedCyclic {
                        num_shards: 4,
                        step_stride: 1,
                        phase_offset: 0,
                        ordering,
                        stage_scope: TwoHopShardStageScope::AllStages,
                    });
            let stage_full = base_cfg.stages[0].clone();

            // 1. Compare w2 == 0.0 (1-hop only): UnbiasedCyclic(4) MUST keep 1-hop strictly at 1.0x.
            let mut stages_1hop = base_cfg.stages.clone();
            for st in &mut stages_1hop {
                st.w2 = Some(0.0);
            }
            let s_1hop =
                TsNetSolver::<Layout2d<f64>, LinearFft>::from_graph_row_normalized_with_config(
                    &g,
                    &rn_cfg,
                    shard_cfg.clone().with_stages(stages_1hop.clone()),
                )
                .unwrap();
            let s_all_1hop =
                TsNetSolver::<Layout2d<f64>, LinearFft>::from_graph_row_normalized_with_config(
                    &g,
                    &rn_cfg,
                    base_cfg.clone().with_stages(stages_1hop),
                )
                .unwrap();
            let core_1hop = s_1hop.core;
            let core_all_1hop = s_all_1hop.core;

            let mut s1 = LaplacianMajorizerScratch::new(n, 0);
            let mut s1_ref = LaplacianMajorizerScratch::new(n, 0);
            let mut ax_1 = vec![0.0_f64; n];
            let mut ay_1 = vec![0.0_f64; n];
            let mut ax_1_ref = vec![0.0_f64; n];
            let mut ay_1_ref = vec![0.0_f64; n];
            assemble_secant_laplacian_backing_2d(
                &core_1hop,
                &stage_full,
                xs,
                ys,
                1.5,
                &mut s1.vtile_cache,
                &mut ax_1,
                &mut ay_1,
                &mut s1.edge_w_lap,
                &mut s1.edge_w_lap_2hop,
                &mut s1.edge_w_lap_bridge,
                &mut s1.diag_lap,
            );
            assemble_secant_laplacian_backing_2d(
                &core_all_1hop,
                &stage_full,
                xs,
                ys,
                1.5,
                &mut s1_ref.vtile_cache,
                &mut ax_1_ref,
                &mut ay_1_ref,
                &mut s1_ref.edge_w_lap,
                &mut s1_ref.edge_w_lap_2hop,
                &mut s1_ref.edge_w_lap_bridge,
                &mut s1_ref.diag_lap,
            );
            for i in 0..n {
                assert!((ax_1[i] - ax_1_ref[i]).abs() <= 1e-12);
                assert!((ay_1[i] - ay_1_ref[i]).abs() <= 1e-12);
                assert!((s1.diag_lap[i] - s1_ref.diag_lap[i]).abs() <= 1e-12);
            }

            // 2. With 2-hop active (both fine and coarse splits), sum over shards 0..4 / 4 == AllEdges.
            for use_coarse in [false, true] {
                let mut stages_mode = base_cfg.stages.clone();
                for st in &mut stages_mode {
                    st.use_coarse_2hop = use_coarse;
                }
                let s_all_solver =
                    TsNetSolver::<Layout2d<f64>, LinearFft>::from_graph_row_normalized_with_config(
                        &g,
                        &rn_cfg,
                        base_cfg.clone().with_stages(stages_mode.clone()),
                    )
                    .unwrap();
                let core_all = s_all_solver.core;
                let mut s_all = LaplacianMajorizerScratch::new(n, 0);
                let mut ax_all = vec![0.0_f64; n];
                let mut ay_all = vec![0.0_f64; n];
                assemble_secant_laplacian_backing_2d(
                    &core_all,
                    &stage_full,
                    xs,
                    ys,
                    1.5,
                    &mut s_all.vtile_cache,
                    &mut ax_all,
                    &mut ay_all,
                    &mut s_all.edge_w_lap,
                    &mut s_all.edge_w_lap_2hop,
                    &mut s_all.edge_w_lap_bridge,
                    &mut s_all.diag_lap,
                );
                let dt_all: Vec<f64> = (0..n).map(|i| s_all.diag_lap[i] + damp[i]).collect();
                let mut spmv_all_x = vec![0.0_f64; n];
                let mut spmv_all_y = vec![0.0_f64; n];
                spmv_backing_2rhs(
                    n,
                    &core_all.affinity,
                    core_all.active_w2,
                    core_all.active_use_coarse,
                    None,
                    &mut s_all.vtile_cache,
                    &s_all.edge_w_lap,
                    &s_all.edge_w_lap_2hop,
                    &s_all.edge_w_lap_bridge,
                    &dt_all,
                    &vx,
                    &vy,
                    &mut spmv_all_x,
                    &mut spmv_all_y,
                );
                let mut pol_all_x = vec![0.0_f64; n];
                let mut pol_all_y = vec![0.0_f64; n];
                assemble_polish_attraction(
                    &core_all,
                    xs,
                    ys,
                    1.5,
                    &mut s_all.vtile_cache,
                    &mut pol_all_x,
                    &mut pol_all_y,
                );

                let mut sum_ax = vec![0.0_f64; n];
                let mut sum_ay = vec![0.0_f64; n];
                let mut sum_diag = vec![0.0_f64; n];
                let mut sum_sx = vec![0.0_f64; n];
                let mut sum_sy = vec![0.0_f64; n];
                let mut sum_px = vec![0.0_f64; n];
                let mut sum_py = vec![0.0_f64; n];
                let s_sh_solver =
                    TsNetSolver::<Layout2d<f64>, LinearFft>::from_graph_row_normalized_with_config(
                        &g,
                        &rn_cfg,
                        shard_cfg.clone().with_stages(stages_mode),
                    )
                    .unwrap();
                let mut core_sh = s_sh_solver.core;
                let mut s_sh = LaplacianMajorizerScratch::new(n, 0);
                let mut ax_sh = vec![0.0_f64; n];
                let mut ay_sh = vec![0.0_f64; n];

                for iter in 0..4 {
                    core_sh.stage_iter = iter;
                    assemble_secant_laplacian_backing_2d(
                        &core_sh,
                        &stage_full,
                        xs,
                        ys,
                        1.5,
                        &mut s_sh.vtile_cache,
                        &mut ax_sh,
                        &mut ay_sh,
                        &mut s_sh.edge_w_lap,
                        &mut s_sh.edge_w_lap_2hop,
                        &mut s_sh.edge_w_lap_bridge,
                        &mut s_sh.diag_lap,
                    );
                    let dt_sh: Vec<f64> = (0..n).map(|i| s_sh.diag_lap[i] + damp[i]).collect();
                    let mut spmv_sh_x = vec![0.0_f64; n];
                    let mut spmv_sh_y = vec![0.0_f64; n];
                    spmv_backing_2rhs(
                        n,
                        &core_sh.affinity,
                        core_sh.active_w2,
                        core_sh.active_use_coarse,
                        core_sh
                            .config
                            .twohop_shard_policy
                            .active_shard(core_sh.stage_idx, core_sh.stage_iter),
                        &mut s_sh.vtile_cache,
                        &s_sh.edge_w_lap,
                        &s_sh.edge_w_lap_2hop,
                        &s_sh.edge_w_lap_bridge,
                        &dt_sh,
                        &vx,
                        &vy,
                        &mut spmv_sh_x,
                        &mut spmv_sh_y,
                    );
                    let mut pol_sh_x = vec![0.0_f64; n];
                    let mut pol_sh_y = vec![0.0_f64; n];
                    assemble_polish_attraction(
                        &core_sh,
                        xs,
                        ys,
                        1.5,
                        &mut s_sh.vtile_cache,
                        &mut pol_sh_x,
                        &mut pol_sh_y,
                    );
                    for i in 0..n {
                        sum_ax[i] += 0.25 * ax_sh[i];
                        sum_ay[i] += 0.25 * ay_sh[i];
                        sum_diag[i] += 0.25 * s_sh.diag_lap[i];
                        sum_sx[i] += 0.25 * spmv_sh_x[i];
                        sum_sy[i] += 0.25 * spmv_sh_y[i];
                        sum_px[i] += 0.25 * pol_sh_x[i];
                        sum_py[i] += 0.25 * pol_sh_y[i];
                    }
                }
                for i in 0..n {
                    assert!((sum_ax[i] - ax_all[i]).abs() <= 1e-11);
                    assert!((sum_ay[i] - ay_all[i]).abs() <= 1e-11);
                    assert!((sum_diag[i] - s_all.diag_lap[i]).abs() <= 1e-11);
                    assert!((sum_sx[i] - spmv_all_x[i]).abs() <= 1e-11);
                    assert!((sum_sy[i] - spmv_all_y[i]).abs() <= 1e-11);
                    assert!((sum_px[i] - pol_all_x[i]).abs() <= 1e-11);
                    assert!((sum_py[i] - pol_all_y[i]).abs() <= 1e-11);
                }
            }
        }
    }
}

#[test]
fn arn_state_adaptive_restart_damping_and_clean_preservation() {
    let mut arn = ArnLookaheadState::new(2);
    let x0 = [1.0, -1.0];
    let y0 = [0.0, 0.0];
    arn.ensure_initialized(&x0, &y0);
    let mut out_x = [0.0; 2];
    let mut out_y = [0.0; 2];

    // Step 1 & 2: commit two clean steps so t_nest > 1.0, last_beta > 0.0, and vx_prev != 0.
    assert!(!arn.check_and_apply_restart(&[1.0, -1.0], &[0.0, 0.0]));
    arn.commit_and_extrapolate(&[2.0, -2.0], &[0.0, 0.0], &mut out_x, &mut out_y);
    arn.step_count += 1;
    arn.commit_and_extrapolate(&[3.0, -3.0], &[0.0, 0.0], &mut out_x, &mut out_y);
    arn.step_count += 1;
    assert_eq!(arn.consecutive_restarts(), 0);
    assert!((arn.effective_beta_max() - DEFAULT_ARN_BETA_MAX).abs() <= 1e-15);

    // First restart: returns true because previous step had extrapolation.
    assert!(arn.check_and_apply_restart(&[1.0, -1.0], &[0.0, 0.0]));
    assert_eq!(arn.consecutive_restarts(), 1);
    assert_eq!(arn.cooldown_remaining(), 0);
    assert!((arn.effective_beta_max() - DEFAULT_ARN_BETA_MAX).abs() <= 1e-15);

    // Commit immediately after restart (beta == 0, last_beta == 0); triggering another restart
    // within cascade window attenuates effective_beta_max, sets cooldown, and returns false
    // because last_beta == 0.0 (no redundant FFT eval at base).
    arn.commit_and_extrapolate(&[3.5, -3.5], &[0.0, 0.0], &mut out_x, &mut out_y);
    arn.step_count += 1;
    let prev_restarts = arn.restarts;
    assert!(!arn.check_and_apply_restart(&[1.0, -1.0], &[0.0, 0.0]));
    assert_eq!(arn.restarts, prev_restarts + 1);
    assert_eq!(arn.consecutive_restarts(), 2);
    assert_eq!(arn.cooldown_remaining(), 1);
    assert!((arn.effective_beta_max() - 0.5 * DEFAULT_ARN_BETA_MAX).abs() <= 1e-15);

    // Cooldown step consumes cooldown_remaining with beta = 0.0, then clean steps recover beta_max.
    arn.commit_and_extrapolate(&[4.0, -4.0], &[0.0, 0.0], &mut out_x, &mut out_y);
    assert_eq!(arn.cooldown_remaining(), 0);
    for step in 0..16 {
        let delta = (step + 1) as f64 * 0.1;
        arn.commit_and_extrapolate(
            &[4.0 + delta, -4.0 - delta],
            &[0.0, 0.0],
            &mut out_x,
            &mut out_y,
        );
    }
    assert_eq!(arn.consecutive_restarts(), 0);
    assert!((arn.effective_beta_max() - DEFAULT_ARN_BETA_MAX).abs() <= 1e-15);
}

#[test]
fn csafe_bcheb5_arn_polish_and_bridge_comp_end_to_end() {
    let mesh = make_grid_graph(12, 12);
    let mut cfg = TsNetConfig::rn_tsnet(mesh.num_nodes())
        .with_stages(make_stages(6, 6, 8, 0.0))
        .with_accel_policy(FieldAccelPolicy::csafe_bcheb5_arn(true))
        .with_scale_normalized_polish(Some(ScaleNormalizedPolishConfig::default()))
        .with_twohop_shard_policy(TwoHopShardPolicy::UnbiasedCyclic {
            num_shards: 4,
            step_stride: 1,
            phase_offset: 0,
            ordering: TwoHopShardOrdering::PerSourceHashedCyclic,
            stage_scope: TwoHopShardStageScope::AfterFirstStage,
        });
    let rn_no_bc = RowNormalized12HopConfig::new().with_w2(0.5).with_seed(42);
    let rn_with_bc = rn_no_bc
        .clone()
        .with_bridge_comp(Some(BridgeCompConfig::default()));
    rn_no_bc.validate().unwrap();

    let mut s_no_bc =
        TsNetSolver::<Layout2d<f64>, LinearFft>::from_graph_row_normalized_with_config(
            &mesh,
            &rn_no_bc,
            cfg.clone(),
        )
        .unwrap();
    let mut s_with_bc =
        TsNetSolver::<Layout2d<f64>, LinearFft>::from_graph_row_normalized_with_config(
            &mesh,
            &rn_with_bc,
            cfg.clone(),
        )
        .unwrap();
    let mut lay_no = Layout2d::<f64>::init(mesh.num_nodes(), 11, 1.0).unwrap();
    let mut lay_bc = Layout2d::<f64>::init(mesh.num_nodes(), 11, 1.0).unwrap();
    assert_eq!(
        s_no_bc.run_steps(&mut lay_no, 20).unwrap(),
        SolverStatus::Completed
    );
    assert_eq!(
        s_with_bc.run_steps(&mut lay_bc, 20).unwrap(),
        SolverStatus::Completed
    );
    assert_eq!(lay_no.x(), lay_bc.x());
    assert_eq!(lay_no.y(), lay_bc.y());

    // Barbell with bridges runs cleanly with CSafe-BCheb5-ARN + polish + sharding + BridgeComp.
    let bb = make_barbell_graph(12);
    cfg.stages = make_stages(6, 6, 8, 0.0);
    let mut s_bb = TsNetSolver::<Layout2d<f64>, FitFft>::from_graph_row_normalized_with_config(
        &bb,
        &rn_with_bc,
        cfg,
    )
    .unwrap();
    let mut lay_bb = Layout2d::<f64>::init(bb.num_nodes(), 11, 1.0).unwrap();
    assert_eq!(
        s_bb.run_steps(&mut lay_bb, 20).unwrap(),
        SolverStatus::Completed
    );
    assert!(lay_bb.x().iter().all(|v| v.is_finite()));
    assert!(lay_bb.y().iter().all(|v| v.is_finite()));
}

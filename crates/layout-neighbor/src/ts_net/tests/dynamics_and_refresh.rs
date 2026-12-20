use egraph_core::{CoreError, IterativeSolver, Layout2d};
use egraph_spatial_fft::{FieldRepulsionKernel, InterpolationOrder, KernelCompensationPolicy};

use crate::{
    Exact, FitFft, LinearFft, RepulsionRefreshPolicy, TsNetConfig, TsNetRepulsion, TsNetSolver,
    TsNetStage, VirialScaleJumpPolicy, tsnet_stability_capped_stage_lr_with_exaggeration,
};

use super::{make_grid_graph, rms_radius, seeded_layout};

#[test]
fn exaggeration_capped_stage_lr_matches_pairwise_gershgorin_formula() {
    let s0 = TsNetStage::new()
        .with_iterations(125)
        .with_exaggeration(4.0)
        .with_lambda_kl(1.0)
        .with_lambda_c(0.1)
        .with_lambda_r(0.0);
    let s1 = TsNetStage::new()
        .with_iterations(50)
        .with_exaggeration(1.0)
        .with_lambda_kl(1.0)
        .with_lambda_c(0.01)
        .with_lambda_r(0.0);
    let s2 = TsNetStage::new()
        .with_iterations(250)
        .with_exaggeration(1.0)
        .with_lambda_kl(1.0)
        .with_lambda_c(0.0)
        .with_lambda_r(0.0);

    let n = 3000usize;
    let base = (n as f64) / 3.0;
    let lr0 = tsnet_stability_capped_stage_lr_with_exaggeration(&s0, n, base, 0.8, 1e-12);
    let expected0 = 1.8 * 0.85 * 1.1 * (n as f64) / (4.0 * 4.0 * 1.0 + 0.05);
    assert!((lr0 - expected0).abs() < 1e-9);
    assert!(lr0 < base);

    let lr1 = tsnet_stability_capped_stage_lr_with_exaggeration(&s1, n, base, 0.8, 1e-12);
    let lr2 = tsnet_stability_capped_stage_lr_with_exaggeration(&s2, n, base, 0.8, 1e-12);
    assert!((lr1 - base).abs() < 1e-12);
    assert!((lr2 - base).abs() < 1e-12);

    // Small-graph cap (num_nodes < 100) still applies.
    let small_n = 20usize;
    let s_zero = TsNetStage::new()
        .with_exaggeration(0.0)
        .with_lambda_kl(0.0)
        .with_lambda_c(0.0)
        .with_lambda_r(0.0);
    let lr_small =
        tsnet_stability_capped_stage_lr_with_exaggeration(&s_zero, small_n, 100.0, 0.8, 1e-12);
    assert!((lr_small - 40.0).abs() < 1e-12);

    let cfg = TsNetConfig::rn_tsnet(n).with_exaggeration_capped_lrs(n, 3.0);
    assert!((cfg.stages()[0].learning_rate().unwrap() - expected0).abs() < 1e-9);
}

#[test]
fn rn_tsnet_fast_entropy_free_preset_runs_with_zero_entropy() {
    let g = make_grid_graph(6, 6);
    let cfg = TsNetConfig::rn_tsnet_fast_entropy_free(g.num_nodes());
    assert_eq!(cfg.stages().len(), 3);
    let iters: Vec<usize> = cfg.stages().iter().map(|s| s.iterations).collect();
    assert_eq!(iters, vec![125, 50, 250]);
    assert!(cfg.stages().iter().all(|s| s.lambda_r == 0.0));
    assert_eq!(cfg.coarse_max_2hop_per_node(), Some(64));
    assert!((cfg.final_lr_floor() - 0.02).abs() < 1e-12);

    let mut cfg_short = cfg;
    cfg_short.stages[0].iterations = 4;
    cfg_short.stages[1].iterations = 3;
    cfg_short.stages[2].iterations = 4;
    let mut layout = seeded_layout::<f64>(g.num_nodes(), 1.0, 7);
    let mut solver =
        TsNetSolver::<Layout2d<f64>, LinearFft>::rn_tsnet_fast_entropy_free(&g, cfg_short).unwrap();
    let status = solver.run(&mut layout).unwrap();
    assert!(status.is_finished());
    assert!(layout.is_all_finite());
    assert_eq!(solver.total_repulsion_refreshes(), 11);
}

#[test]
fn virial_scale_jump_validation_and_stage_transition() {
    let invalid_stage = TsNetStage::new().with_lambda_c(0.0).with_virial_scale_jump(
        VirialScaleJumpPolicy::EulerPade {
            max_scale_factor: 4.0,
            reset_velocity: true,
        },
    );
    assert!(matches!(
        invalid_stage.validate(),
        Err(CoreError::InvalidInput(_))
    ));

    let bad_cap = TsNetStage::new()
        .with_lambda_c(0.01)
        .with_virial_scale_jump(VirialScaleJumpPolicy::EulerPade {
            max_scale_factor: 1.0,
            reset_velocity: true,
        });
    assert!(matches!(
        bad_cap.validate(),
        Err(CoreError::InvalidInput(_))
    ));

    let g = make_grid_graph(6, 6);
    // Exact backend does not expose last_virial_q -> fail fast with NumericalBreakdown.
    let cfg_exact = TsNetConfig::pure_2hop()
        .with_stages(vec![
            TsNetStage::new()
                .with_iterations(2)
                .with_exaggeration(4.0)
                .with_lambda_c(0.1),
            TsNetStage::new()
                .with_iterations(2)
                .with_exaggeration(1.0)
                .with_lambda_c(0.01)
                .with_virial_scale_jump(VirialScaleJumpPolicy::EulerPade {
                    max_scale_factor: 4.0,
                    reset_velocity: true,
                }),
        ])
        .with_learning_rate(12.0);
    let mut lay_ex = seeded_layout::<f64>(g.num_nodes(), 1.0, 11);
    let mut sol_ex = TsNetSolver::<Layout2d<f64>, Exact>::rn_tsnet_with_backend(
        &g,
        cfg_exact.clone(),
        Exact::new(),
    )
    .unwrap();
    assert!(matches!(
        sol_ex.run(&mut lay_ex),
        Err(CoreError::NumericalBreakdown(_))
    ));

    // LinearFft exposes last_virial_q with zero extra FFTs and expands compressed Stage 0.
    let mut lay_reset = seeded_layout::<f64>(g.num_nodes(), 1.0, 11);
    let mut sol_reset =
        TsNetSolver::<Layout2d<f64>, LinearFft>::rn_tsnet(&g, cfg_exact.clone()).unwrap();
    sol_reset.run_steps(&mut lay_reset, 2).unwrap();
    let r_before = rms_radius(&lay_reset);
    let ffts_before = sol_reset.total_fft_2d_calls();
    sol_reset.run_steps(&mut lay_reset, 1).unwrap();
    let r_after = rms_radius(&lay_reset);
    assert!(
        r_after > r_before,
        "expected expansion: {r_before} -> {r_after}"
    );
    assert_eq!(sol_reset.total_repulsion_refreshes(), 3);
    assert!(sol_reset.total_fft_2d_calls() >= ffts_before);
    assert!(lay_reset.is_all_finite());

    // reset_velocity = false also succeeds deterministically with finite coordinates.
    let mut cfg_scale = cfg_exact.clone();
    cfg_scale.stages[1].virial_scale_jump = VirialScaleJumpPolicy::EulerPade {
        max_scale_factor: 4.0,
        reset_velocity: false,
    };
    let mut lay_scale = seeded_layout::<f64>(g.num_nodes(), 1.0, 11);
    let mut sol_scale = TsNetSolver::<Layout2d<f64>, LinearFft>::rn_tsnet(&g, cfg_scale).unwrap();
    sol_scale.run(&mut lay_scale).unwrap();
    assert!(lay_scale.is_all_finite());
    assert!(rms_radius(&lay_scale) > 0.0);

    // Direct call to apply_virial_scale_jump_2d rejects out-of-range vq1 with NumericalBreakdown.
    let mut cfg_oob = cfg_exact.clone();
    cfg_oob.stages[1].virial_scale_jump = VirialScaleJumpPolicy::EulerPade {
        max_scale_factor: 4.0,
        reset_velocity: true,
    };
    let mut sol_oob = TsNetSolver::<Layout2d<f64>, LinearFft>::rn_tsnet(&g, cfg_oob).unwrap();
    let mut lay_oob = seeded_layout::<f64>(g.num_nodes(), 1.0, 11);
    sol_oob.run_steps(&mut lay_oob, 2).unwrap();
    let stage1 = sol_oob.stages()[1].clone();
    let crate::ts_net::repulsion::TsNetSpaceKind::Euclidean2d(ref mut ws2d) = sol_oob.space.0
    else {
        panic!("expected Euclidean2d workspace");
    };
    for bad_vq in [None, Some(0.0), Some(1.0), Some(1.023), Some(f64::NAN)] {
        let res = crate::ts_net::virial_jump::apply_virial_scale_jump_2d(
            &mut lay_oob,
            &sol_oob.core,
            ws2d,
            &stage1,
            bad_vq,
            1.0,
        );
        assert!(
            matches!(res, Err(CoreError::NumericalBreakdown(_))),
            "expected NumericalBreakdown for vq1={bad_vq:?}, got {res:?}"
        );
    }

    // Direct backend validation: before any refresh, has_eval is false so None is returned.
    let bad_backend = LinearFft::new();
    let mut st = <LinearFft as TsNetRepulsion<Layout2d<f64>>>::init_state(
        &bad_backend,
        g.num_nodes(),
        0.05,
        false,
        false,
        egraph_spatial_fft::EntropyKernel::InverseSquaredSoftened,
    )
    .unwrap();
    assert!(
        <LinearFft as TsNetRepulsion<Layout2d<f64>>>::last_virial_q(&bad_backend, &st).is_none()
    );
    st.fit_out.total_z = 1.0;
    st.fit_out.total_z2 = 2.0;
    assert!(
        <LinearFft as TsNetRepulsion<Layout2d<f64>>>::last_virial_q(&bad_backend, &st).is_none()
    );
}

#[test]
fn adaptive_force_drift_and_kernel_compensation_wiring() {
    assert!(matches!(
        RepulsionRefreshPolicy::AdaptiveForceDrift {
            drift_tol: 0.0,
            max_skip: 2,
            extrapolate_linear: false,
        }
        .validate(),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        RepulsionRefreshPolicy::AdaptiveForceDrift {
            drift_tol: 0.05,
            max_skip: 0,
            extrapolate_linear: false,
        }
        .validate(),
        Err(CoreError::InvalidInput(_))
    ));

    // FitFft defaults to Cubic -> non-None KernelCompensationPolicy must fail fast.
    let bad_cubic = FitFft::new()
        .with_kernel_compensation(KernelCompensationPolicy::CurvatureCompensated { scale: 1.0 });
    assert!(matches!(
        bad_cubic.validate(),
        Err(CoreError::InvalidInput(_))
    ));

    let g = make_grid_graph(6, 6);
    let cfg_bad_kernel = TsNetConfig::pure_2hop()
        .with_stages(vec![TsNetStage::new().with_iterations(2)])
        .with_repulsion_kernel(FieldRepulsionKernel::GeneralizedCauchy { gamma: 1.5 });
    let comp_backend = FitFft::new()
        .with_order(InterpolationOrder::Bilinear)
        .with_kernel_compensation(KernelCompensationPolicy::HockneyEastwoodSeparable {
            blend: 0.5,
        });
    let mut lay_bad = seeded_layout::<f64>(g.num_nodes(), 1.0, 42);
    let err = TsNetSolver::<Layout2d<f64>, FitFft>::rn_tsnet_with_backend(
        &g,
        cfg_bad_kernel,
        comp_backend.clone(),
    )
    .and_then(|mut s| s.run(&mut lay_bad));
    assert!(matches!(err, Err(CoreError::InvalidInput(_))));

    // AdaptiveForceDrift (both FF-0 and FF-1) reduces refreshes strictly and is deterministic.
    let cfg = TsNetConfig::pure_2hop()
        .with_stages(vec![
            TsNetStage::new()
                .with_iterations(12)
                .with_exaggeration(1.0)
                .with_lambda_c(0.01),
            TsNetStage::new()
                .with_iterations(12)
                .with_exaggeration(1.0)
                .with_lambda_c(0.0),
        ])
        .with_learning_rate(1.0);
    for extrap in [false, true] {
        let backend = LinearFft::new()
            .with_kernel_compensation(KernelCompensationPolicy::CurvatureCompensated { scale: 0.9 })
            .with_repulsion_refresh_policy(RepulsionRefreshPolicy::AdaptiveForceDrift {
                drift_tol: 0.5,
                max_skip: 3,
                extrapolate_linear: extrap,
            });
        let mut lay1 = seeded_layout::<f64>(g.num_nodes(), 2.0, 99);
        let mut lay2 = lay1.clone();
        let mut s1 = TsNetSolver::<Layout2d<f64>, LinearFft>::rn_tsnet_with_backend(
            &g,
            cfg.clone(),
            backend.clone(),
        )
        .unwrap();
        let mut s2 = TsNetSolver::<Layout2d<f64>, LinearFft>::rn_tsnet_with_backend(
            &g,
            cfg.clone(),
            backend,
        )
        .unwrap();
        s1.run(&mut lay1).unwrap();
        s2.run(&mut lay2).unwrap();
        assert!(lay1.is_all_finite());
        assert_eq!(lay1.x(), lay2.x());
        assert_eq!(lay1.y(), lay2.y());
        assert!(
            s1.total_repulsion_refreshes() < 24,
            "expected fewer refreshes than 24 (extrap={extrap}), got {}",
            s1.total_repulsion_refreshes()
        );
        assert_eq!(
            s1.total_repulsion_refreshes(),
            s2.total_repulsion_refreshes()
        );
    }
}

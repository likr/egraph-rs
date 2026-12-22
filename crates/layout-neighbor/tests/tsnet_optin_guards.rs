//! Regression tests for Wave D `TsNetConfig` opt-in fail-fast target/backend guards
//! (`solver_init.rs`) and `SpectralBelowCritical` stage learning-rate & virial scale jump
//! synchronization (`step2d.rs`, `virial_jump.rs`).

use egraph_core::{
    CoreError, DeterministicRng, Graph, IterativeSolver, Layout2d, Layout3d, LayoutNd,
    ManifoldLayout2d,
};
use egraph_layout_neighbor::{
    ExaggerationReleasePolicy, ExaggerationSchedulePolicy, FieldAccelPolicy, FitFft, TsNetConfig,
    TsNetSolver, TsNetStage, VirialScaleJumpPolicy, compute_critical_exaggeration,
    tsnet_stability_capped_stage_lr_with_exaggeration,
};
use egraph_neighborhood::graph_row_normalized_probabilities;

fn make_complete_graph(n: usize) -> Graph<()> {
    let edges: Vec<(u32, u32)> = (0..n)
        .flat_map(|u| ((u + 1)..n).map(move |v| (u as u32, v as u32)))
        .collect();
    Graph::from_unweighted_edges(n, &edges, false, false).unwrap()
}

fn seeded_layout_2d(n: usize, seed: u64, scale: f64) -> Layout2d<f64> {
    let mut rng = DeterministicRng::from_seed_u64(seed);
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    for _ in 0..n {
        xs.push((rng.next_f64() - 0.5) * scale);
        ys.push((rng.next_f64() - 0.5) * scale);
    }
    Layout2d::from_xy(xs, ys).unwrap()
}

#[test]
fn non_2d_targets_and_preconditioned_arn_fail_fast_on_wave_d_optins() {
    let g = make_complete_graph(8);
    let base = TsNetConfig::pure_2hop()
        .with_stages(vec![TsNetStage::new().with_iterations(4)])
        .with_learning_rate(2.0);

    // Defaults (`None`, `FixedStages`, `Standard`) succeed on 3D, N-D, Manifold, and CSafeBCheb5Arn.
    assert!(TsNetSolver::<Layout3d<f64>>::new(&g, base.clone()).is_ok());
    assert!(TsNetSolver::<LayoutNd<f64>>::new(&g, base.clone()).is_ok());
    assert!(TsNetSolver::<ManifoldLayout2d<f64>>::new(&g, base.clone()).is_ok());
    assert!(
        TsNetSolver::<Layout2d<f64>>::new(
            &g,
            base.clone()
                .with_accel_policy(FieldAccelPolicy::csafe_bcheb5_arn(false)),
        )
        .is_ok()
    );

    let optin_configs = [
        ("amari_alpha", base.clone().with_amari_alpha(Some(0.5))),
        (
            "exaggeration_schedule",
            base.clone().with_exaggeration_schedule(
                ExaggerationSchedulePolicy::SpectralBelowCritical { margin: 0.15 },
            ),
        ),
        (
            "release_damping",
            base.clone()
                .with_release_damping(ExaggerationReleasePolicy::CriticallyDampedZetaOne),
        ),
    ];

    for (label, cfg) in optin_configs {
        let err_3d = TsNetSolver::<Layout3d<f64>>::new(&g, cfg.clone()).unwrap_err();
        assert!(
            matches!(err_3d, CoreError::InvalidInput(_)),
            "{label} on Layout3d should fail with InvalidInput, got {err_3d:?}"
        );

        let err_nd = TsNetSolver::<LayoutNd<f64>>::new(&g, cfg.clone()).unwrap_err();
        assert!(
            matches!(err_nd, CoreError::InvalidInput(_)),
            "{label} on LayoutNd should fail with InvalidInput, got {err_nd:?}"
        );

        let err_man = TsNetSolver::<ManifoldLayout2d<f64>>::new(&g, cfg.clone()).unwrap_err();
        assert!(
            matches!(err_man, CoreError::InvalidInput(_)),
            "{label} on ManifoldLayout2d should fail with InvalidInput, got {err_man:?}"
        );

        let cfg_arn = cfg.with_accel_policy(FieldAccelPolicy::csafe_bcheb5_arn(false));
        let err_arn = TsNetSolver::<Layout2d<f64>>::new(&g, cfg_arn).unwrap_err();
        assert!(
            matches!(err_arn, CoreError::InvalidInput(_)),
            "{label} with CSafeBCheb5Arn should fail with InvalidInput, got {err_arn:?}"
        );
    }
}

#[test]
fn spectral_below_critical_syncs_default_stage_lr_and_virial_scale_jump() {
    let k8 = make_complete_graph(8);
    let probs = graph_row_normalized_probabilities(&k8).unwrap();
    let alpha_crit = compute_critical_exaggeration(&k8, &probs).unwrap();
    let margin = 0.15;
    let target_exag = (1.0 - margin) * alpha_crit;

    // 1. Default stage_lr (stage.learning_rate == None) uses target_exag when SpectralBelowCritical
    //    lowers stage.exaggeration (4.0 -> 0.85), while FixedStages preserves base learning_rate.
    let stage0 = TsNetStage::new()
        .with_iterations(4)
        .with_exaggeration(4.0)
        .with_lambda_kl(1.0)
        .with_lambda_c(0.1);
    let base_lr = 10.0;
    let cfg_fixed = TsNetConfig::pure_2hop()
        .with_learning_rate(base_lr)
        .with_stages(vec![stage0.clone()])
        .with_exaggeration_schedule(ExaggerationSchedulePolicy::FixedStages);
    let cfg_spec = cfg_fixed
        .clone()
        .with_exaggeration_schedule(ExaggerationSchedulePolicy::SpectralBelowCritical { margin });

    let mut l_fixed = seeded_layout_2d(8, 17, 1.5);
    let mut l_spec = l_fixed.clone();
    let mut s_fixed =
        TsNetSolver::<Layout2d<f64>, FitFft>::from_probabilities(probs.clone(), cfg_fixed).unwrap();
    let mut s_spec =
        TsNetSolver::<Layout2d<f64>, FitFft>::from_probabilities(probs.clone(), cfg_spec).unwrap();

    s_fixed.step(&mut l_fixed).unwrap();
    s_spec.step(&mut l_spec).unwrap();
    assert_eq!(s_fixed.current_stage_lr().to_bits(), base_lr.to_bits());

    let eff_stage0 = stage0.with_exaggeration(target_exag);
    let expected_spec_lr =
        tsnet_stability_capped_stage_lr_with_exaggeration(&eff_stage0, 8, base_lr, 0.8, 1e-12);
    assert!(expected_spec_lr < base_lr);
    assert_eq!(
        s_spec.current_stage_lr().to_bits(),
        expected_spec_lr.to_bits()
    );

    // 2. Explicit stage.learning_rate stays untouched under SpectralBelowCritical, and Stage-1
    //    VirialScaleJumpPolicy::EulerPade uses target_exag (matching FixedStages with target_exag).
    let explicit_lr = 0.5;
    let jump_policy = VirialScaleJumpPolicy::EulerPade {
        max_scale_factor: 4.0,
        reset_velocity: false,
    };
    let s0_exp = TsNetStage::new()
        .with_iterations(4)
        .with_exaggeration(4.0)
        .with_lambda_kl(1.0)
        .with_lambda_c(0.1)
        .with_learning_rate(Some(explicit_lr));
    let s1_spec = TsNetStage::new()
        .with_iterations(4)
        .with_exaggeration(4.0)
        .with_lambda_kl(1.0)
        .with_lambda_c(0.1)
        .with_learning_rate(Some(explicit_lr))
        .with_virial_scale_jump(jump_policy);

    let cfg_vj_spec = TsNetConfig::pure_2hop()
        .with_stages(vec![s0_exp.clone(), s1_spec.clone()])
        .with_exaggeration_schedule(ExaggerationSchedulePolicy::SpectralBelowCritical { margin });
    let cfg_vj_equiv = TsNetConfig::pure_2hop().with_stages(vec![
        s0_exp.with_exaggeration(target_exag),
        s1_spec.with_exaggeration(target_exag),
    ]);

    let mut l_vj_spec = seeded_layout_2d(8, 31, 1.5);
    let mut l_vj_equiv = l_vj_spec.clone();
    let mut s_vj_spec =
        TsNetSolver::<Layout2d<f64>, FitFft>::from_probabilities(probs.clone(), cfg_vj_spec)
            .unwrap();
    let mut s_vj_equiv =
        TsNetSolver::<Layout2d<f64>, FitFft>::from_probabilities(probs, cfg_vj_equiv).unwrap();

    s_vj_spec.run(&mut l_vj_spec).unwrap();
    s_vj_equiv.run(&mut l_vj_equiv).unwrap();
    assert_eq!(
        s_vj_spec.current_stage_lr().to_bits(),
        explicit_lr.to_bits()
    );
    for i in 0..8 {
        assert!((l_vj_spec.x()[i] - l_vj_equiv.x()[i]).abs() < 1e-12);
        assert!((l_vj_spec.y()[i] - l_vj_equiv.y()[i]).abs() < 1e-12);
    }
}

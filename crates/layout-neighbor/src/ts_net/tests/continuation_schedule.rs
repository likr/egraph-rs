use egraph_core::{Graph, IterativeSolver, Layout2d};

use super::super::continuation::{
    PlateauHyperbolicSchedule, StageContinuationPolicy, solve_lambert_wm1_gap,
};
use crate::Exact;

use super::super::{TsNetConfig, TsNetSolver, TsNetStage};
use super::{make_grid_graph, seeded_layout};

#[test]
fn lambert_wm1_gap_identity_and_monotonicity() {
    let gaps = [
        1e-12,
        1e-8,
        1e-4,
        0.01,
        0.5,
        1.0,
        8.3333333333,
        10.4166666667,
        18.8958333333,
        50.0,
        1000.0,
    ];
    let mut prev_x = 0.0_f64;
    for &gap in &gaps {
        let x = solve_lambert_wm1_gap(gap).expect("valid positive gap");
        assert!(
            x.is_finite() && x > prev_x,
            "expected strict monotonicity at gap={gap}"
        );
        prev_x = x;

        let residual = (x - x.ln_1p()) - gap;
        let tol = 1e-12 * gap.max(1.0);
        assert!(
            residual.abs() <= tol,
            "gap={gap}: x={x}, residual={residual}, tol={tol}"
        );

        // Verify the Lambert W_{-1} defining equation w * exp(w) == -exp(-1 - gap) where representable.
        if gap < 600.0 {
            let w = -1.0 - x;
            let lhs = w * w.exp();
            let rhs = -(-1.0 - gap).exp();
            let rel = (lhs - rhs).abs() / rhs.abs().max(1e-300);
            assert!(rel <= 1e-12, "gap={gap}: Lambert identity rel err={rel}");
        }
    }
}

#[test]
fn approved_preset_schedules_match_exact_integrals_and_monotonicity() {
    let i_star = 2500.0 / 3.0;
    let h_ref = 0.05;
    let cases = [
        (
            "plateau_425",
            TsNetConfig::rn_tsnet_plateau_hyperbolic_425(1000),
            425usize,
            187.3120_f64,
            13.0600_f64,
            0.0711_f64,
            835.2498_f64,
        ),
        (
            "plateau_450",
            TsNetConfig::rn_tsnet_plateau_hyperbolic_450(1000),
            450usize,
            235.1906_f64,
            10.8016_f64,
            0.0847_f64,
            834.8633_f64,
        ),
        (
            "jury_450",
            TsNetConfig::rn_tsnet_jury_hyperbolic_450(1000),
            450usize,
            190.8594_f64,
            22.0328_f64,
            0.0434_f64,
            835.2805_f64,
        ),
    ];

    for (name, cfg, expected_total_iters, exp_ts, exp_x, exp_f, exp_disc) in cases {
        cfg.validate()
            .unwrap_or_else(|e| panic!("{name} invalid: {e}"));
        assert_eq!(
            cfg.final_lr_floor(),
            1.0,
            "{name} must keep final_lr_floor == 1.0"
        );
        let total: usize = cfg.stages().iter().map(|s| s.iterations).sum();
        assert_eq!(total, expected_total_iters, "{name} total iterations");

        let s2 = &cfg.stages()[2];
        let StageContinuationPolicy::PlateauHyperbolic {
            target_expansion_integral,
            curvature_ref,
            end_momentum,
        } = s2.continuation()
        else {
            panic!("{name} stage 2 must use PlateauHyperbolic");
        };
        assert!((target_expansion_integral - i_star).abs() < 1e-12);
        assert!((curvature_ref - h_ref).abs() < 1e-12);
        assert_eq!(end_momentum, Some(0.80));

        let stage_lr = cfg.stage_lr(s2);
        let mu0 = s2.momentum().expect("stage 2 momentum");
        let sched = PlateauHyperbolicSchedule::solve(
            s2.iterations,
            stage_lr,
            1000,
            s2.lambda_kl + s2.lambda_c + s2.lambda_r,
            mu0,
            target_expansion_integral,
            curvature_ref,
            end_momentum,
        )
        .unwrap();

        assert!(
            (sched.plateau_end() - exp_ts).abs() < 1e-3,
            "{name} t_s={}",
            sched.plateau_end()
        );
        assert!(
            (sched.tail_param_x() - exp_x).abs() < 1e-3,
            "{name} x={}",
            sched.tail_param_x()
        );
        assert!(
            (sched.final_rate_fraction() - exp_f).abs() < 1e-3,
            "{name} f*={}",
            sched.final_rate_fraction()
        );

        let disc = sched.discrete_expansion_integral();
        assert!((disc - exp_disc).abs() < 1e-3, "{name} disc_theta={disc}");
        assert!(
            (disc - i_star) / i_star < 0.004,
            "{name} discrete integral drift"
        );

        // Verify plateau constancy and strict tail monotonicity of rate, momentum, and effective LR.
        let mut prev_u = sched.rate_at(0);
        let mut prev_mu = sched.momentum_at(0);
        let mut prev_lr = sched.effective_lr_and_momentum(0, 1000, 1.0).0;
        for k in 1..s2.iterations {
            let u = sched.rate_at(k);
            let mu = sched.momentum_at(k);
            let (lr, mu_pair) = sched.effective_lr_and_momentum(k, 1000, 1.0);
            assert_eq!(mu, mu_pair);
            if (k as f64) <= sched.plateau_end() {
                assert_eq!(u, sched.max_effective_rate());
                assert_eq!(mu, mu0);
                assert_eq!(lr, stage_lr);
            } else {
                assert!(u < prev_u, "{name} rate must strictly decrease at k={k}");
                assert!(mu <= prev_mu, "{name} momentum must not increase at k={k}");
                assert!(
                    lr < prev_lr,
                    "{name} effective_lr must strictly decrease at k={k}"
                );
            }
            prev_u = u;
            prev_mu = mu;
            prev_lr = lr;
        }
        assert!((prev_mu - 0.80).abs() < 1e-12, "{name} terminal momentum");
    }
}

#[test]
fn unconstrained_regime_matches_exact_analytical_integral() {
    let iterations = 100usize;
    let num_nodes = 100usize;
    let stage_lr = 100.0; // beta_0 = 1.0
    let mu0 = 0.80; // u_max = 5.0
    let h_ref = 0.2; // c = 1.0, c * T = 100.0, ln(1 + c*T) = 4.615
    let i_star = 10.0; // h * I* = 2.0 <= 4.615 -> unconstrained
    let sched = PlateauHyperbolicSchedule::solve(
        iterations, stage_lr, num_nodes, 1.0, mu0, i_star, h_ref, None,
    )
    .unwrap();

    assert_eq!(sched.plateau_end(), 0.0);
    assert!((sched.final_rate_fraction() - (-(h_ref * i_star)).exp()).abs() < 1e-12);
    assert_eq!(sched.momentum_at(0), mu0);
    assert_eq!(sched.momentum_at(iterations - 1), mu0);

    // Exact integral via composite Simpson rule on continuous curve.
    let t0 = (iterations as f64) / (h_ref * i_star).exp_m1();
    let m = 2000usize;
    let dt = (iterations as f64) / (m as f64);
    let mut sum = 0.0_f64;
    for i in 0..=m {
        let t = (i as f64) * dt;
        let u = 1.0 / (h_ref * (t + t0));
        let w = if i == 0 || i == m {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        sum += w * u;
    }
    let integral = sum * dt / 3.0;
    assert!(
        (integral - i_star).abs() < 1e-8,
        "integral={integral}, expected={i_star}"
    );
    for k in 1..iterations {
        assert!(sched.rate_at(k) < sched.rate_at(k - 1));
    }
}

#[test]
fn continuation_fail_fast_validation_guards() {
    let g = make_grid_graph(4, 4);
    let ph = StageContinuationPolicy::PlateauHyperbolic {
        target_expansion_integral: 2500.0 / 3.0,
        curvature_ref: 0.05,
        end_momentum: Some(0.80),
    };

    // Reject double decay (final_lr_floor < 1.0).
    let cfg_double_decay =
        TsNetConfig::rn_tsnet_plateau_hyperbolic_425(g.num_nodes()).with_final_lr_floor(0.5);
    assert!(cfg_double_decay.validate().is_err());
    assert!(
        TsNetSolver::<Layout2d<f64>, Exact>::from_graph_row_normalized(
            &g,
            0.5,
            Some(64),
            cfg_double_decay,
        )
        .is_err()
    );

    // Reject stage-0 warmup combined with stage-0 PlateauHyperbolic.
    let cfg_warmup = TsNetConfig::pure_2hop()
        .with_stages(vec![
            TsNetStage::new()
                .with_iterations(20)
                .with_momentum(Some(0.8))
                .with_continuation(StageContinuationPolicy::PlateauHyperbolic {
                    target_expansion_integral: 10.0,
                    curvature_ref: 0.05,
                    end_momentum: None,
                }),
        ])
        .with_lr_warmup_steps(5)
        .with_final_lr_floor(1.0);
    assert!(cfg_warmup.validate().is_err());

    // Reject zero iterations.
    let bad_zero_iters = TsNetStage::new().with_iterations(0).with_continuation(ph);
    assert!(bad_zero_iters.validate().is_err());

    // Reject non-finite / non-positive parameters and out-of-range end_momentum.
    for bad in [
        StageContinuationPolicy::PlateauHyperbolic {
            target_expansion_integral: 0.0,
            curvature_ref: 0.05,
            end_momentum: None,
        },
        StageContinuationPolicy::PlateauHyperbolic {
            target_expansion_integral: -5.0,
            curvature_ref: 0.05,
            end_momentum: None,
        },
        StageContinuationPolicy::PlateauHyperbolic {
            target_expansion_integral: f64::NAN,
            curvature_ref: 0.05,
            end_momentum: None,
        },
        StageContinuationPolicy::PlateauHyperbolic {
            target_expansion_integral: 10.0,
            curvature_ref: 0.0,
            end_momentum: None,
        },
        StageContinuationPolicy::PlateauHyperbolic {
            target_expansion_integral: 10.0,
            curvature_ref: f64::INFINITY,
            end_momentum: None,
        },
        StageContinuationPolicy::PlateauHyperbolic {
            target_expansion_integral: 10.0,
            curvature_ref: 0.05,
            end_momentum: Some(-0.1),
        },
        StageContinuationPolicy::PlateauHyperbolic {
            target_expansion_integral: 10.0,
            curvature_ref: 0.05,
            end_momentum: Some(1.0),
        },
        StageContinuationPolicy::PlateauHyperbolic {
            target_expansion_integral: 10.0,
            curvature_ref: 0.05,
            end_momentum: Some(f64::NAN),
        },
    ] {
        assert!(bad.validate(50).is_err(), "expected error for {bad:?}");
    }

    // Reject infeasible I* >= u_max * T directly and via solver construction.
    assert!(PlateauHyperbolicSchedule::solve(10, 10.0, 10, 1.0, 0.8, 50.0, 0.05, None).is_err());
    assert!(PlateauHyperbolicSchedule::solve(10, 10.0, 10, 1.0, 0.8, 50.1, 0.05, None).is_err());
    assert!(PlateauHyperbolicSchedule::solve(10, 10.0, 0, 1.0, 0.8, 1.0, 0.05, None).is_err());
    assert!(PlateauHyperbolicSchedule::solve(10, 0.0, 10, 1.0, 0.8, 1.0, 0.05, None).is_err());
    assert!(PlateauHyperbolicSchedule::solve(10, 10.0, 10, 0.0, 0.8, 1.0, 0.05, None).is_err());
    assert!(solve_lambert_wm1_gap(0.0).is_err());
    assert!(solve_lambert_wm1_gap(-1.0).is_err());
    assert!(solve_lambert_wm1_gap(f64::NAN).is_err());

    let infeasible_cfg = TsNetConfig::pure_2hop()
        .with_stages(vec![
            TsNetStage::new()
                .with_iterations(10)
                .with_learning_rate(Some(g.num_nodes() as f64))
                .with_momentum(Some(0.8))
                .with_continuation(StageContinuationPolicy::PlateauHyperbolic {
                    target_expansion_integral: 50.0, // u_max * T == 5.0 * 10 == 50.0 -> rejected
                    curvature_ref: 0.05,
                    end_momentum: None,
                }),
        ])
        .with_lr_warmup_steps(0)
        .with_final_lr_floor(1.0);
    infeasible_cfg.validate().unwrap();
    assert!(
        TsNetSolver::<Layout2d<f64>, Exact>::from_graph_row_normalized(
            &g,
            0.5,
            Some(64),
            infeasible_cfg,
        )
        .is_err()
    );
}

#[test]
fn solver_executes_continuation_lr_and_matches_schedule() {
    let g = make_grid_graph(4, 4);
    let n = g.num_nodes();
    let cfg = TsNetConfig::pure_2hop()
        .with_stages(vec![
            TsNetStage::new()
                .with_iterations(40)
                .with_lambda_kl(1.0)
                .with_lambda_c(0.0)
                .with_lambda_r(0.0)
                .with_learning_rate(Some(0.5 * (n as f64)))
                .with_momentum(Some(0.88))
                .with_continuation(StageContinuationPolicy::PlateauHyperbolic {
                    target_expansion_integral: 120.0,
                    curvature_ref: 0.05,
                    end_momentum: Some(0.80),
                }),
        ])
        .with_lr_warmup_steps(0)
        .with_final_lr_floor(1.0)
        .with_seed(42);
    let expected = PlateauHyperbolicSchedule::solve(
        40,
        0.5 * (n as f64),
        n,
        1.0,
        0.88,
        120.0,
        0.05,
        Some(0.80),
    )
    .unwrap();

    let mut solver =
        TsNetSolver::<Layout2d<f64>, Exact>::from_graph_row_normalized(&g, 0.5, Some(64), cfg)
            .unwrap();
    let mut layout = seeded_layout::<f64>(n, 1.0, 7);
    for k in 0..40 {
        let (exp_lr, _) = expected.effective_lr_and_momentum(k, n, 1.0);
        let got_lr = solver.current_effective_lr();
        assert!(
            (got_lr - exp_lr).abs() <= 1e-12 * exp_lr.max(1.0),
            "step {k}: got_lr={got_lr}, exp_lr={exp_lr}"
        );
        solver.step(&mut layout).unwrap();
    }
    assert_eq!(solver.current_effective_lr(), 0.0);
    assert!(layout.x().iter().chain(layout.y()).all(|v| v.is_finite()));

    // Confirm all three approved presets construct and advance cleanly.
    let g_small: Graph<()> = Graph::from_unweighted_edges(
        n,
        &(0..n as u32)
            .flat_map(|u| {
                let mut e = Vec::new();
                if u + 1 < n as u32 {
                    e.push((u, u + 1));
                }
                if u + 4 < n as u32 {
                    e.push((u, u + 4));
                }
                e
            })
            .collect::<Vec<_>>(),
        false,
        false,
    )
    .unwrap();
    for preset in [
        TsNetConfig::rn_tsnet_plateau_hyperbolic_425(n),
        TsNetConfig::rn_tsnet_plateau_hyperbolic_450(n),
        TsNetConfig::rn_tsnet_jury_hyperbolic_450(n),
    ] {
        let mut s = TsNetSolver::<Layout2d<f64>, Exact>::from_graph_row_normalized(
            &g_small,
            0.5,
            Some(64),
            preset,
        )
        .unwrap();
        let mut l = seeded_layout::<f64>(n, 1.0, 11);
        s.run_steps(&mut l, 5).unwrap();
        assert!(l.x().iter().chain(l.y()).all(|v| v.is_finite()));
    }
}

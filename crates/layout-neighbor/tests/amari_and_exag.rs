//! Integration tests for Wave D `R-W7-TsNet` extensions:
//! - Amari alpha-divergence escort scaling (`T95(b)`)
//! - Spectral below-critical exaggeration policy and `compute_critical_exaggeration` (`T99`)
//! - Critically damped zeta=1 exaggeration release (`T121(c)`)

use egraph_core::{CoreError, DeterministicRng, Graph, IterativeSolver, Layout2d, SolverStatus};
use egraph_layout_neighbor::{
    BarnesHut, Exact, ExaggerationReleasePolicy, ExaggerationSchedulePolicy, FitFft, LinearFft,
    TsNetConfig, TsNetSolver, TsNetStage, compute_critical_exaggeration,
    critically_damped_release_step,
};
use egraph_neighborhood::{
    SparseProbabilities, graph_12hop_row_normalized_probabilities,
    graph_row_normalized_probabilities,
};
use egraph_spatial_fft::FieldRepulsionKernel;

fn make_complete_graph(n: usize) -> Graph<()> {
    let edges: Vec<(u32, u32)> = (0..n)
        .flat_map(|u| ((u + 1)..n).map(move |v| (u as u32, v as u32)))
        .collect();
    Graph::from_unweighted_edges(n, &edges, false, false).unwrap()
}

fn make_cycle_graph(n: usize) -> Graph<()> {
    let edges: Vec<(u32, u32)> = (0..n).map(|i| (i as u32, ((i + 1) % n) as u32)).collect();
    Graph::from_unweighted_edges(n, &edges, false, false).unwrap()
}

fn make_path_graph(n: usize) -> Graph<()> {
    let edges: Vec<(u32, u32)> = (0..n - 1).map(|i| (i as u32, (i + 1) as u32)).collect();
    Graph::from_unweighted_edges(n, &edges, false, false).unwrap()
}

fn make_grid_graph(rows: usize, cols: usize) -> Graph<()> {
    let mut edges = Vec::new();
    for r in 0..rows {
        for c in 0..cols {
            let u = (r * cols + c) as u32;
            if r + 1 < rows {
                edges.push((u, ((r + 1) * cols + c) as u32));
            }
            if c + 1 < cols {
                edges.push((u, (r * cols + c + 1) as u32));
            }
        }
    }
    Graph::from_unweighted_edges(rows * cols, &edges, false, false).unwrap()
}

fn seeded_layout(n: usize, seed: u64, scale: f64) -> Layout2d<f64> {
    let mut rng = DeterministicRng::from_seed_u64(seed);
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    for _ in 0..n {
        xs.push((rng.next_f64() - 0.5) * scale);
        ys.push((rng.next_f64() - 0.5) * scale);
    }
    Layout2d::from_xy(xs, ys).unwrap()
}

fn rms_radius(layout: &Layout2d<f64>) -> f64 {
    let n = layout.len() as f64;
    let mx = layout.x().iter().sum::<f64>() / n;
    let my = layout.y().iter().sum::<f64>() / n;
    let s2: f64 = layout
        .x()
        .iter()
        .zip(layout.y().iter())
        .map(|(&x, &y)| {
            let dx = x - mx;
            let dy = y - my;
            dx * dx + dy * dy
        })
        .sum();
    (s2 / n).sqrt()
}

fn underdamped_release_step(
    x: f64,
    v: f64,
    x_target: f64,
    omega0: f64,
    dt: f64,
    zeta: f64,
) -> (f64, f64) {
    let e = x - x_target;
    let wd = omega0 * (1.0 - zeta * zeta).sqrt();
    let decay = (-zeta * omega0 * dt).exp();
    let c = (wd * dt).cos();
    let s = (wd * dt).sin();
    let e_new = decay * (e * (c + (zeta * omega0 / wd) * s) + (v / wd) * s);
    let v_new = decay * (v * (c - (zeta * omega0 / wd) * s) - (omega0 * omega0 / wd) * e * s);
    (x_target + e_new, v_new)
}

fn two_stage_cfg(lr: f64, it1: usize, it2: usize, exag1: f64) -> TsNetConfig {
    TsNetConfig::pure_2hop()
        .with_learning_rate(lr)
        .with_stages(vec![
            TsNetStage::new()
                .with_iterations(it1)
                .with_exaggeration(exag1)
                .with_lambda_kl(1.0)
                .with_lambda_c(0.1),
            TsNetStage::new()
                .with_iterations(it2)
                .with_exaggeration(1.0)
                .with_lambda_kl(1.0)
                .with_lambda_c(0.01),
        ])
}

#[test]
fn default_config_matches_v6_0_0_bit_for_bit() {
    let def = TsNetConfig::default();
    assert_eq!(def.amari_alpha(), None);
    assert_eq!(
        def.exaggeration_schedule(),
        ExaggerationSchedulePolicy::FixedStages
    );
    assert_eq!(def.release_damping(), ExaggerationReleasePolicy::Standard);

    let g = make_grid_graph(4, 4);
    let mut cfg = two_stage_cfg(200.0, 8, 8, 4.0);
    let cfg_explicit = cfg
        .clone()
        .with_amari_alpha(None)
        .with_exaggeration_schedule(ExaggerationSchedulePolicy::FixedStages)
        .with_release_damping(ExaggerationReleasePolicy::Standard);
    assert_eq!(cfg, cfg_explicit);

    let init = seeded_layout(16, 101, 2.0);
    let mut l1 = init.clone();
    let mut l2 = init.clone();
    let mut s1 = TsNetSolver::<Layout2d<f64>, Exact>::new(&g, cfg.clone()).unwrap();
    let mut s2 = TsNetSolver::<Layout2d<f64>, Exact>::new(&g, cfg_explicit).unwrap();
    assert_eq!(s1.run(&mut l1).unwrap(), SolverStatus::Completed);
    assert_eq!(s2.run(&mut l2).unwrap(), SolverStatus::Completed);
    for i in 0..16 {
        assert_eq!(l1.x()[i].to_bits(), l2.x()[i].to_bits());
        assert_eq!(l1.y()[i].to_bits(), l2.y()[i].to_bits());
    }

    // Also verify factorized row-normalized bit-exactness with default opt-in fields.
    cfg.set_amari_alpha(None).unwrap();
    let mut l3 = init.clone();
    let mut l4 = init;
    let mut s3 = TsNetSolver::<Layout2d<f64>, FitFft>::from_graph_row_normalized(
        &g,
        0.5,
        Some(16),
        cfg.clone(),
    )
    .unwrap();
    let mut s4 =
        TsNetSolver::<Layout2d<f64>, FitFft>::from_graph_row_normalized(&g, 0.5, Some(16), cfg)
            .unwrap();
    s3.run(&mut l3).unwrap();
    s4.run(&mut l4).unwrap();
    for i in 0..16 {
        assert_eq!(l3.x()[i].to_bits(), l4.x()[i].to_bits());
        assert_eq!(l3.y()[i].to_bits(), l4.y()[i].to_bits());
    }
}

#[test]
fn invalid_amari_alpha_and_margin_fail_fast_with_setter_rollback() {
    let base = TsNetConfig::pure_2hop();
    for bad_alpha in [1.0, 1.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let cfg = base.clone().with_amari_alpha(Some(bad_alpha));
        assert!(cfg.validate().is_err(), "alpha={bad_alpha} must fail");
        if bad_alpha.is_finite() {
            assert!(matches!(cfg.validate(), Err(CoreError::InvalidInput(_))));
        } else {
            assert!(matches!(
                cfg.validate(),
                Err(CoreError::NonFiniteValue { .. })
            ));
        }

        let mut mutable = base.clone().with_amari_alpha(Some(0.25));
        assert!(mutable.set_amari_alpha(Some(bad_alpha)).is_err());
        assert_eq!(mutable.amari_alpha(), Some(0.25));
    }

    for good_alpha in [
        None,
        Some(-2.0),
        Some(-1.0),
        Some(0.0),
        Some(0.5),
        Some(0.99),
    ] {
        assert!(base.clone().with_amari_alpha(good_alpha).validate().is_ok());
    }

    for bad_margin in [0.0, -0.25, 1.0, 1.5, f64::NAN, f64::INFINITY] {
        let policy = ExaggerationSchedulePolicy::SpectralBelowCritical { margin: bad_margin };
        let cfg = base.clone().with_exaggeration_schedule(policy);
        assert!(cfg.validate().is_err(), "margin={bad_margin} must fail");

        let mut mutable = base.clone().with_exaggeration_schedule(
            ExaggerationSchedulePolicy::SpectralBelowCritical { margin: 0.2 },
        );
        assert!(mutable.set_exaggeration_schedule(policy).is_err());
        assert_eq!(
            mutable.exaggeration_schedule(),
            ExaggerationSchedulePolicy::SpectralBelowCritical { margin: 0.2 }
        );
    }

    let mut rd_cfg = base;
    rd_cfg
        .set_release_damping(ExaggerationReleasePolicy::CriticallyDampedZetaOne)
        .unwrap();
    assert_eq!(
        rd_cfg.release_damping(),
        ExaggerationReleasePolicy::CriticallyDampedZetaOne
    );

    // compute_critical_exaggeration fails fast on mismatched sizes, n < 2, and disconnected graphs.
    let g2 = make_complete_graph(4);
    let g_mismatch = make_complete_graph(3);
    let p2 = graph_row_normalized_probabilities(&g2).unwrap();
    assert!(compute_critical_exaggeration(&g_mismatch, &p2).is_err());

    let g_one = Graph::<()>::from_unweighted_edges(1, &[], false, false).unwrap();
    let p_one = SparseProbabilities::empty(1);
    assert!(compute_critical_exaggeration(&g_one, &p_one).is_err());

    let g_disc = Graph::<()>::from_unweighted_edges(4, &[(0, 1), (2, 3)], false, false).unwrap();
    let p_disc = graph_row_normalized_probabilities(&g_disc).unwrap();
    assert!(compute_critical_exaggeration(&g_disc, &p_disc).is_err());
}

#[test]
fn compute_critical_exaggeration_matches_exact_kn_cn_and_pn_values() {
    // 1. Complete graph K_N: P_ij = 1 / (N * (N - 1)) => lambda_2(L_P) = 1 / (N - 1) => alpha_crit = 1.0.
    for n in [6usize, 12] {
        let kn = make_complete_graph(n);
        let probs = graph_row_normalized_probabilities(&kn).unwrap();
        let alpha_crit = compute_critical_exaggeration(&kn, &probs).unwrap();
        assert!(
            (alpha_crit - 1.0).abs() < 1e-10,
            "K_{n}: expected alpha_crit=1.0, got {alpha_crit}"
        );
    }

    // 2. Cyclic graph C_N (Jacobi N<=64 & Lanczos N>64): alpha_crit = N / ((N-1)*(1 - cos(2*pi/N))).
    for n in [16usize, 80] {
        let cn = make_cycle_graph(n);
        let probs = graph_row_normalized_probabilities(&cn).unwrap();
        let alpha_crit = compute_critical_exaggeration(&cn, &probs).unwrap();
        let expected = (n as f64)
            / (((n - 1) as f64) * (1.0 - (2.0 * std::f64::consts::PI / (n as f64)).cos()));
        let rel_err = (alpha_crit - expected).abs() / expected;
        assert!(
            rel_err < 1e-10,
            "C_{n}: expected {expected}, got {alpha_crit}"
        );
        if n <= 64 {
            assert!((alpha_crit - expected).abs() < 1e-10);
        }
    }

    // 3. Path graph P_4 (row-normalized): analytical verification against exact eigenvalues of L_P.
    //    For P_4, degrees are [1, 2, 2, 1], so P_{01} = P_{23} = (1 + 0.5)/(2*4) = 3/16,
    //    and P_{12} = (0.5 + 0.5)/(2*4) = 1/8 = 2/16.
    //    Antisymmetric modes [1, a, -a, -1] of 16 * L_P satisfy 3a^2 + 4a - 3 = 0, giving
    //    lambda_2(L_P) = (5 - sqrt(13)) / 16.
    let p4 = make_path_graph(4);
    let probs_p4 = graph_row_normalized_probabilities(&p4).unwrap();
    let alpha_p4 = compute_critical_exaggeration(&p4, &probs_p4).unwrap();
    let lam2_p4 = (5.0 - 13.0_f64.sqrt()) / 16.0;
    let expected_p4 = 1.0 / (3.0 * lam2_p4);
    assert!(
        (alpha_p4 - expected_p4).abs() < 1e-12,
        "P_4: expected {expected_p4}, got {alpha_p4}"
    );
}

#[test]
fn spectral_below_critical_stays_below_threshold_without_collapse() {
    let k8 = make_complete_graph(8);
    let probs = graph_row_normalized_probabilities(&k8).unwrap();
    let alpha_crit = compute_critical_exaggeration(&k8, &probs).unwrap();
    assert!((alpha_crit - 1.0).abs() < 1e-10);

    let cfg_below = TsNetConfig::pure_2hop()
        .with_learning_rate(0.6)
        .with_stages(vec![
            TsNetStage::new()
                .with_iterations(120)
                .with_exaggeration(4.0)
                .with_lambda_kl(1.0)
                .with_lambda_c(0.1),
        ])
        .with_exaggeration_schedule(ExaggerationSchedulePolicy::SpectralBelowCritical {
            margin: 0.15,
        });
    let resolved = cfg_below
        .resolve_spectral_exaggeration(&k8, &probs)
        .unwrap()
        .unwrap();
    assert!((resolved - 0.85 * alpha_crit).abs() < 1e-12);
    assert!(resolved < alpha_crit);

    let cfg_supercrit = cfg_below
        .clone()
        .with_exaggeration_schedule(ExaggerationSchedulePolicy::FixedStages);

    let init = seeded_layout(8, 7, 1.5);
    let mut l_below = init.clone();
    let mut l_super = init;

    let mut s_below =
        TsNetSolver::<Layout2d<f64>, Exact>::from_probabilities(probs.clone(), cfg_below).unwrap();
    let mut s_super =
        TsNetSolver::<Layout2d<f64>, Exact>::from_probabilities(probs, cfg_supercrit).unwrap();
    s_below.run(&mut l_below).unwrap();
    s_super.run(&mut l_super).unwrap();

    let r_below = rms_radius(&l_below);
    let r_super = rms_radius(&l_super);
    assert!(
        r_below > 0.35,
        "SpectralBelowCritical must prevent K_8 collapse: r_below={r_below}"
    );
    assert!(
        r_super < 0.05 && r_below > 8.0 * r_super,
        "Supercritical FixedStages (exag=4 > alpha_crit=1) should collapse K_8: r_super={r_super}, r_below={r_below}"
    );

    // Also verify factorized row-normalized path executes cleanly with SpectralBelowCritical.
    let c12 = make_cycle_graph(12);
    let mut l_cyc = seeded_layout(12, 99, 2.0);
    let cfg_cyc = TsNetConfig::pure_2hop()
        .with_learning_rate(2.0)
        .with_stages(vec![
            TsNetStage::new().with_iterations(25).with_exaggeration(8.0),
            TsNetStage::new().with_iterations(25).with_exaggeration(1.0),
        ])
        .with_exaggeration_schedule(ExaggerationSchedulePolicy::SpectralBelowCritical {
            margin: 0.2,
        });
    let mut s_cyc = TsNetSolver::<Layout2d<f64>, FitFft>::from_graph_row_normalized(
        &c12,
        0.5,
        Some(12),
        cfg_cyc,
    )
    .unwrap();
    assert_eq!(s_cyc.run(&mut l_cyc).unwrap(), SolverStatus::Completed);
    assert!(rms_radius(&l_cyc) > 0.2);
}

#[test]
fn critically_damped_zeta_one_eliminates_step_recoil() {
    // 1. Analytical T121(c) invariant: zeta = 1 has zero overshoot on both monotone exponential
    //    and step-drop schedules, whereas underdamped zeta = 0.2 exhibits ~52.66% overshoot.
    let (mut x_crit, mut v_crit) = (0.0_f64, 0.0_f64);
    let (mut x_und, mut v_und) = (0.0_f64, 0.0_f64);
    let (mut max_crit, mut max_und) = (0.0_f64, 0.0_f64);
    for step in 0..40 {
        let target = 1.0 - (-0.25 * (step as f64)).exp();
        (x_crit, v_crit) = critically_damped_release_step(x_crit, v_crit, target, 0.5, 1.0);
        (x_und, v_und) = underdamped_release_step(x_und, v_und, target, 0.5, 1.0, 0.2);
        max_crit = max_crit.max(x_crit);
        max_und = max_und.max(x_und);
    }
    assert!(max_crit <= 1.0 + 1e-12, "zeta=1 overshoot: {max_crit}");
    assert!(max_und > 1.08, "expected underdamped overshoot: {max_und}");

    let (mut xs_c, mut vs_c) = (0.0_f64, 0.0_f64);
    let (mut xs_u, mut vs_u) = (0.0_f64, 0.0_f64);
    let (mut peak_c, mut peak_u) = (0.0_f64, 0.0_f64);
    for _ in 0..120 {
        (xs_c, vs_c) = critically_damped_release_step(xs_c, vs_c, 1.0, 0.5, 0.2);
        (xs_u, vs_u) = underdamped_release_step(xs_u, vs_u, 1.0, 0.5, 0.2, 0.2);
        peak_c = peak_c.max(xs_c);
        peak_u = peak_u.max(xs_u);
    }
    assert!(
        peak_c <= 1.0 + 1e-12,
        "step drop zeta=1 overshoot: {peak_c}"
    );
    assert!(
        ((peak_u - 1.0) - 0.5266).abs() < 0.01,
        "expected ~52.66% overshoot for zeta=0.2, got {}",
        peak_u - 1.0
    );

    // 2. Solver stage transition (exaggeration 6.0 -> 1.0): CriticallyDampedZetaOne suppresses
    //    the sharp transient step-norm spike/recoil at Stage 1 entry compared to Standard.
    let g = make_grid_graph(4, 4);
    let probs = graph_12hop_row_normalized_probabilities(&g, 0.5, None, 42).unwrap();
    let cfg_std =
        two_stage_cfg(0.8, 40, 60, 6.0).with_release_damping(ExaggerationReleasePolicy::Standard);
    let cfg_cd = cfg_std
        .clone()
        .with_release_damping(ExaggerationReleasePolicy::CriticallyDampedZetaOne);

    let init = seeded_layout(16, 55, 2.0);
    let mut l_std = init.clone();
    let mut l_cd = init;
    let mut s_std =
        TsNetSolver::<Layout2d<f64>, Exact>::from_probabilities(probs.clone(), cfg_std).unwrap();
    let mut s_cd = TsNetSolver::<Layout2d<f64>, Exact>::from_probabilities(probs, cfg_cd).unwrap();
    s_std.run_steps(&mut l_std, 40).unwrap();
    s_cd.run_steps(&mut l_cd, 40).unwrap();

    let max_step_disp =
        |solver: &mut TsNetSolver<Layout2d<f64>, Exact>, layout: &mut Layout2d<f64>| -> f64 {
            let mut peak = 0.0_f64;
            for _ in 0..15 {
                let (px, py) = (layout.x().to_vec(), layout.y().to_vec());
                solver.step(layout).unwrap();
                let s2: f64 = layout
                    .x()
                    .iter()
                    .zip(layout.y().iter())
                    .enumerate()
                    .map(|(i, (&x, &y))| (x - px[i]).powi(2) + (y - py[i]).powi(2))
                    .sum();
                peak = peak.max((s2 / (layout.len() as f64)).sqrt());
            }
            peak
        };
    let (peak_std, peak_cd) = (
        max_step_disp(&mut s_std, &mut l_std),
        max_step_disp(&mut s_cd, &mut l_cd),
    );
    assert!(
        peak_cd < peak_std,
        "CriticallyDampedZetaOne should reduce transition step recoil: peak_cd={peak_cd}, peak_std={peak_std}"
    );
}

#[test]
fn amari_alpha_escort_runs_cleanly_and_matches_kl_limit_at_minus_one() {
    let g = make_grid_graph(4, 4);
    let probs = graph_12hop_row_normalized_probabilities(&g, 0.5, None, 42).unwrap();
    let probs_unit = graph_row_normalized_probabilities(&g).unwrap();
    let cfg_kl = two_stage_cfg(2.0, 20, 20, 4.0);
    let cfg_amari_kl = cfg_kl.clone().with_amari_alpha(Some(-1.0));
    let init = seeded_layout(16, 123, 2.0);
    let (mut l_kl, mut l_amari_kl) = (init.clone(), init.clone());
    TsNetSolver::<Layout2d<f64>, Exact>::from_probabilities(probs_unit.clone(), cfg_kl.clone())
        .unwrap()
        .run(&mut l_kl)
        .unwrap();
    TsNetSolver::<Layout2d<f64>, Exact>::from_probabilities(probs_unit, cfg_amari_kl)
        .unwrap()
        .run(&mut l_amari_kl)
        .unwrap();
    for i in 0..16 {
        assert!((l_kl.x()[i] - l_amari_kl.x()[i]).abs() < 1e-11);
        assert!((l_kl.y()[i] - l_amari_kl.y()[i]).abs() < 1e-11);
    }

    let cfg_half = cfg_kl.with_amari_alpha(Some(0.5));
    let (mut l_ex, mut l_bh, mut l_fit, mut l_lin) =
        (init.clone(), init.clone(), init.clone(), init.clone());
    TsNetSolver::<Layout2d<f64>, Exact>::from_probabilities(probs.clone(), cfg_half.clone())
        .unwrap()
        .run(&mut l_ex)
        .unwrap();
    TsNetSolver::<Layout2d<f64>, BarnesHut>::from_probabilities(probs.clone(), cfg_half.clone())
        .unwrap()
        .run(&mut l_bh)
        .unwrap();
    TsNetSolver::<Layout2d<f64>, FitFft>::from_probabilities(probs.clone(), cfg_half.clone())
        .unwrap()
        .run(&mut l_fit)
        .unwrap();
    TsNetSolver::<Layout2d<f64>, LinearFft>::from_probabilities(probs, cfg_half.clone())
        .unwrap()
        .run(&mut l_lin)
        .unwrap();
    for l in [&l_ex, &l_bh, &l_fit, &l_lin] {
        assert!(l.x().iter().all(|v| v.is_finite()) && l.y().iter().all(|v| v.is_finite()));
        assert!(rms_radius(l) > 0.2);
    }

    let cfg_fact =
        cfg_half.with_repulsion_kernel(FieldRepulsionKernel::GeneralizedCauchy { gamma: 1.5 });
    let mut l_fact = init;
    let mut s_fact = TsNetSolver::<Layout2d<f64>, FitFft>::from_graph_row_normalized(
        &g,
        0.5,
        Some(16),
        cfg_fact,
    )
    .unwrap();
    assert_eq!(s_fact.run(&mut l_fact).unwrap(), SolverStatus::Completed);
    assert!(l_fact.x().iter().all(|v| v.is_finite()) && l_fact.y().iter().all(|v| v.is_finite()));
    assert!(rms_radius(&l_fact) > 0.2);
}

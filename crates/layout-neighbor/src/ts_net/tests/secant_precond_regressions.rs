use egraph_core::{CoreError, Graph, IterativeSolver, Layout2d, SolverStatus};
use egraph_spatial_fft::{InterpolationOrder, KernelCompensationPolicy};

use crate::backends::{FitFft, LinearFft, RepulsionRefreshPolicy, TsNetBackend2d};

use super::super::{
    FieldAccelPolicy, ScaleNormalizedPolishConfig, TsNetConfig, TsNetSolver,
    scale_normalized_attr_factor,
};
use super::make_stages;

fn grid_graph(rows: usize, cols: usize) -> Graph<f64> {
    let mut edges = Vec::new();
    for r in 0..rows {
        for c in 0..cols {
            let u = (r * cols + c) as u32;
            if r + 1 < rows {
                edges.push((u, u + cols as u32));
            }
            if c + 1 < cols {
                edges.push((u, u + 1));
            }
        }
    }
    Graph::from_unweighted_edges(rows * cols, &edges, false, false).unwrap()
}

#[test]
fn scale_normalized_attr_factor_extreme_and_non_finite_guards() {
    assert_eq!(scale_normalized_attr_factor(f64::INFINITY, 4.0), 0.0);
    assert_eq!(scale_normalized_attr_factor(f64::NEG_INFINITY, 1.0), 0.0);
    assert_eq!(scale_normalized_attr_factor(f64::NAN, 2.5), 0.0);

    let f_overflow = scale_normalized_attr_factor(1e100, 4.0);
    assert!(f_overflow.is_finite());
    assert!((f_overflow - 1e-100).abs() <= 1e-115);

    assert_eq!(scale_normalized_attr_factor(0.0, 4.0), 0.0);
    assert!((scale_normalized_attr_factor(0.0, 1.0) - 1.0).abs() < 1e-15);
}

#[test]
fn linear_fft_with_kernel_compensation_resets_before_generalized_cauchy_polish() {
    let g = grid_graph(4, 4);
    let n = g.num_nodes();
    let cfg = TsNetConfig::default()
        .with_stages(make_stages(4, 4, 6, 0.0))
        .with_accel_policy(FieldAccelPolicy::csafe_bcheb5_arn(true))
        .with_scale_normalized_polish(Some(
            ScaleNormalizedPolishConfig::default()
                .with_attr_b(1.5)
                .with_gamma_end(1.5)
                .with_polish_frac(0.3),
        ));
    let lin_comp = LinearFft::default()
        .with_kernel_compensation(KernelCompensationPolicy::CurvatureCompensated { scale: 0.35 });

    let mut lay_typed = Layout2d::<f64>::init(n, 7, 1.0).unwrap();
    let mut s_typed = TsNetSolver::<Layout2d<f64>, LinearFft>::new_with_backend(
        &g,
        cfg.clone(),
        lin_comp.clone(),
    )
    .unwrap();
    assert_eq!(
        s_typed.run(&mut lay_typed).unwrap(),
        SolverStatus::Completed
    );
    assert!(
        lay_typed
            .x()
            .iter()
            .chain(lay_typed.y())
            .all(|v| v.is_finite())
    );

    let mut lay_wrapped = Layout2d::<f64>::init(n, 7, 1.0).unwrap();
    let mut s_wrapped = TsNetSolver::<Layout2d<f64>, TsNetBackend2d>::new_with_backend(
        &g,
        cfg,
        TsNetBackend2d::LinearFft(lin_comp),
    )
    .unwrap();
    assert_eq!(
        s_wrapped.run(&mut lay_wrapped).unwrap(),
        SolverStatus::Completed
    );
    assert_eq!(lay_typed.x(), lay_wrapped.x());
    assert_eq!(lay_typed.y(), lay_wrapped.y());
}

#[test]
fn adaptive_force_drift_refreshes_immediately_on_polish_entry() {
    let g = grid_graph(4, 4);
    let n = g.num_nodes();
    // Single stage without entropy (lambda_r = 0) ensures `cfg_changed` is minimal while
    // `polish_frac = 0.2` starts polish at step 8 of 10 with `gamma_end = 1.5`.
    let stages = vec![
        super::super::TsNetStage::new()
            .with_iterations(10)
            .with_exaggeration(1.0)
            .with_lambda_kl(1.0)
            .with_lambda_c(0.1)
            .with_lambda_r(0.0),
    ];
    let cfg = TsNetConfig::default()
        .with_stages(stages)
        .with_scale_normalized_polish(Some(
            ScaleNormalizedPolishConfig::default()
                .with_attr_b(1.5)
                .with_gamma_end(1.5)
                .with_polish_frac(0.2),
        ));
    let drift_policy = RepulsionRefreshPolicy::AdaptiveForceDrift {
        drift_tol: 10.0,
        max_skip: 8,
        extrapolate_linear: false,
    };

    for use_fit in [false, true] {
        let backend = if use_fit {
            TsNetBackend2d::FitFft(FitFft::default().with_repulsion_refresh_policy(drift_policy))
        } else {
            TsNetBackend2d::LinearFft(
                LinearFft::default().with_repulsion_refresh_policy(drift_policy),
            )
        };
        let mut solver = TsNetSolver::<Layout2d<f64>, TsNetBackend2d>::new_with_backend(
            &g,
            cfg.clone(),
            backend,
        )
        .unwrap();
        let mut layout = Layout2d::<f64>::init(n, 11, 1.0).unwrap();
        solver.run_steps(&mut layout, 8).unwrap();
        let refreshes_before_polish = solver.total_repulsion_refreshes();
        // Step 8 (0-indexed) enters polish (`polish_start = 10 - 2 = 8`): must NOT skip!
        solver.step(&mut layout).unwrap();
        assert_eq!(
            solver.total_repulsion_refreshes(),
            refreshes_before_polish + 1,
            "polish entry step must force a fresh FFT evaluation under AdaptiveForceDrift (use_fit={use_fit})"
        );
    }
}

#[test]
fn fit_fft_fixed_grid_below_32_with_polish_fails_fast_at_construction() {
    let g = grid_graph(4, 4);
    let cfg = TsNetConfig::default()
        .with_stages(make_stages(4, 4, 4, 0.0))
        .with_scale_normalized_polish(Some(ScaleNormalizedPolishConfig::default()));
    let small_bilinear_fit = FitFft::default()
        .with_order(InterpolationOrder::Bilinear)
        .with_fixed_grid(16, 16);

    let err_typed = TsNetSolver::<Layout2d<f64>, FitFft>::new_with_backend(
        &g,
        cfg.clone(),
        small_bilinear_fit.clone(),
    )
    .unwrap_err();
    assert!(
        matches!(err_typed, CoreError::InvalidInput(_)),
        "expected InvalidInput for typed FitFft fixed 16x16 + polish, got {err_typed:?}"
    );

    let err_wrapped = TsNetSolver::<Layout2d<f64>, TsNetBackend2d>::new_with_backend(
        &g,
        cfg,
        TsNetBackend2d::FitFft(small_bilinear_fit),
    )
    .unwrap_err();
    assert!(
        matches!(err_wrapped, CoreError::InvalidInput(_)),
        "expected InvalidInput for TsNetBackend2d::FitFft fixed 16x16 + polish, got {err_wrapped:?}"
    );
}

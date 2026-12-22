use super::*;
use crate::ts_net::{TsNetConfig, TsNetSolver, TsNetStage};
use egraph_core::{IterativeSolver, LayoutNd, ManifoldKind, ManifoldLayout2d, MetricSpace};
use egraph_neighborhood::SparseProbabilities;

#[test]
fn test_t33_riemannian_kernels_restores_grad_c_compression() {
    // Pure compression (lambda_kl = 0, lambda_r = 0, lambda_c = 1.0) must contract points
    // toward their mean instead of leaving coordinates untouched.
    let mut l_nd = LayoutNd::<f64>::from_flat(
        4,
        3,
        &[
            2.0, 0.0, 0.0, //
            -2.0, 0.0, 0.0, //
            0.0, 2.0, 0.0, //
            0.0, -2.0, 0.0,
        ],
    )
    .unwrap();
    let probs = SparseProbabilities::empty(4);
    let cfg = TsNetConfig::pure_2hop()
        .with_learning_rate(1.0)
        .with_jacobi_precondition(false)
        .with_adaptive_gains(false)
        .with_stages(vec![
            TsNetStage::new()
                .with_iterations(3)
                .with_lambda_kl(0.0)
                .with_lambda_c(1.0)
                .with_lambda_r(0.0),
        ]);
    let mut solver = TsNetSolver::<LayoutNd<f64>>::from_probabilities(probs, cfg).unwrap();
    let d_before = l_nd.distance(0, 1);
    solver.run(&mut l_nd).unwrap();
    let d_after = l_nd.distance(0, 1);
    assert!(
        d_after < d_before * 0.7,
        "grad_c must compress layout when lambda_c > 0 ({d_before} -> {d_after})"
    );
}

#[test]
fn test_t33_riemannian_kernels_so2_equivariance_with_adaptive_gains() {
    // Verify isotropic Jacobs gains preserve SO(2) equivariance on Poincaré disk.
    let xs = [0.2, 0.45, -0.15, 0.3];
    let ys = [0.1, -0.2, 0.35, 0.25];
    let theta = 0.73_f64;
    let (st, ct) = theta.sin_cos();
    let rxs: Vec<f64> = xs.iter().zip(&ys).map(|(&x, &y)| ct * x - st * y).collect();
    let rys: Vec<f64> = xs.iter().zip(&ys).map(|(&x, &y)| st * x + ct * y).collect();

    let mut l1 =
        ManifoldLayout2d::from_xy(ManifoldKind::HyperbolicPoincare, xs.to_vec(), ys.to_vec())
            .unwrap();
    let mut l2 = ManifoldLayout2d::from_xy(ManifoldKind::HyperbolicPoincare, rxs, rys).unwrap();

    let probs = SparseProbabilities::from_csr(
        4,
        vec![0, 2, 4, 6, 8],
        vec![1, 2, 0, 3, 0, 3, 1, 2],
        vec![0.15, 0.1, 0.15, 0.1, 0.1, 0.15, 0.1, 0.15],
    )
    .unwrap();
    let cfg = TsNetConfig::pure_2hop()
        .with_learning_rate(0.4)
        .with_adaptive_gains(true)
        .with_jacobi_precondition(false)
        .with_stages(vec![
            TsNetStage::new()
                .with_iterations(8)
                .with_lambda_kl(1.0)
                .with_lambda_c(0.1)
                .with_lambda_r(0.2),
        ]);

    let mut s1 = TsNetSolver::<
        ManifoldLayout2d<f64>,
        crate::backends::Exact,
        RiemannianTsNetKernels,
    >::from_probabilities_with_backend_and_kernels(
        probs.clone(),
        cfg.clone(),
        crate::backends::Exact::new(),
        RiemannianTsNetKernels::new(),
    )
    .unwrap();
    let mut s2 = TsNetSolver::<
        ManifoldLayout2d<f64>,
        crate::backends::Exact,
        RiemannianTsNetKernels,
    >::from_probabilities_with_backend_and_kernels(
        probs,
        cfg,
        crate::backends::Exact::new(),
        RiemannianTsNetKernels::new(),
    )
    .unwrap();
    s1.run(&mut l1).unwrap();
    s2.run(&mut l2).unwrap();

    for i in 0..4 {
        let ex = ct * l1.x()[i] - st * l1.y()[i];
        let ey = st * l1.x()[i] + ct * l1.y()[i];
        assert!(
            (ex - l2.x()[i]).abs() < 1e-11 && (ey - l2.y()[i]).abs() < 1e-11,
            "vertex {i} broke SO(2) equivariance: ({ex}, {ey}) vs ({}, {})",
            l2.x()[i],
            l2.y()[i]
        );
    }
}

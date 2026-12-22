use egraph_core::{CoreError, Graph};
use egraph_linalg::{
    GeneralizedDavidsonEigen, LanczosEigen, LaplacianKind, LinearOperator,
    smallest_eigenpairs_from_inverse_operator, smallest_sym_laplacian_eigenpairs,
    smallest_sym_laplacian_eigenpairs_preconditioned, symmetric_normalized_laplacian,
};

use super::{
    AmgPcgConfig, AmgPcgInverseOperator, AmgPcgSolver, smallest_sym_laplacian_eigenpairs_amg,
};

fn make_grid_unit(rows: usize, cols: usize, periodic: bool) -> Graph<()> {
    let n = rows * cols;
    let mut edges = Vec::new();
    for r in 0..rows {
        for c in 0..cols {
            let u = (r * cols + c) as u32;
            if c + 1 < cols {
                edges.push((u, u + 1));
            } else if periodic && cols > 2 {
                edges.push((u, (r * cols) as u32));
            }
            if r + 1 < rows {
                edges.push((u, u + cols as u32));
            } else if periodic && rows > 2 {
                edges.push((u, c as u32));
            }
        }
    }
    Graph::<()>::from_unweighted_edges(n, &edges, false, true).unwrap()
}

#[test]
fn test_amg_inverse_operator_bridges_shift_invert_lanczos_and_davidson() {
    let g = make_grid_unit(12, 12, false);
    let n = g.num_nodes();
    let n_modes = 5;
    let shift = 1e-3;
    let (_, inv_sqrt_deg) = symmetric_normalized_laplacian(&g);
    let ref_eig = smallest_sym_laplacian_eigenpairs(&g, n_modes, 1e-8, 400, 42).unwrap();

    // 1. Owned AmgPcgInverseOperator -> smallest_eigenpairs_from_inverse_operator.
    let tight_cfg = AmgPcgConfig::new()
        .with_rel_tol(1e-11)
        .with_max_iterations(200);
    let mut inv_op = AmgPcgInverseOperator::from_shifted_laplacian(
        &g,
        LaplacianKind::SymmetricNormalized,
        shift,
        tight_cfg,
    )
    .unwrap();
    let si_res = smallest_eigenpairs_from_inverse_operator(
        &mut inv_op,
        inv_sqrt_deg,
        n_modes,
        shift,
        &LanczosEigen::new(1e-6, 100, 42),
    )
    .unwrap();
    assert!(inv_op.last_solve_result().is_some());
    assert_eq!(inv_op.dim(), n);
    for m in 0..n_modes {
        assert!(
            (si_res.lambdas[m] - ref_eig.lambdas[m]).abs() < 1e-5,
            "shift-invert AMG mode {m}: {} vs {}",
            si_res.lambdas[m],
            ref_eig.lambdas[m]
        );
    }

    // 2. Single V-cycle AmgPcgSolver as direct preconditioner for GeneralizedDavidsonEigen.
    let mut vcycle_amg = AmgPcgSolver::from_laplacian(
        &g,
        LaplacianKind::SymmetricNormalized,
        shift,
        AmgPcgConfig::new(),
    )
    .unwrap();
    let dav_cfg = GeneralizedDavidsonEigen::new(1e-5, 60, 42);
    let dav_vcycle =
        smallest_sym_laplacian_eigenpairs_preconditioned(&g, &mut vcycle_amg, n_modes, &dav_cfg)
            .unwrap();
    for m in 0..n_modes {
        assert!(
            (dav_vcycle.lambdas[m] - ref_eig.lambdas[m]).abs() < 1e-5,
            "Davidson V-cycle mode {m}: {} vs {}",
            dav_vcycle.lambdas[m],
            ref_eig.lambdas[m]
        );
    }

    // 3. Borrowed inexact AmgPcgInverseOperator (8 PCG iters, rel_tol=1e-2) + one-shot helper.
    let inexact_cfg = AmgPcgConfig::new()
        .with_rel_tol(1e-2)
        .with_max_iterations(8);
    let amg_inexact = AmgPcgSolver::from_laplacian(
        &g,
        LaplacianKind::SymmetricNormalized,
        shift,
        inexact_cfg.clone(),
    )
    .unwrap();
    let mut borrowed_op = amg_inexact.as_inverse_operator();
    let dav_borrowed =
        smallest_sym_laplacian_eigenpairs_preconditioned(&g, &mut borrowed_op, n_modes, &dav_cfg)
            .unwrap();
    let dav_oneshot =
        smallest_sym_laplacian_eigenpairs_amg(&g, n_modes, shift, &dav_cfg, inexact_cfg).unwrap();
    assert_eq!(dav_borrowed.lambdas, dav_oneshot.lambdas);
    for m in 0..n_modes {
        assert!(
            (dav_oneshot.lambdas[m] - ref_eig.lambdas[m]).abs() < 1e-5,
            "Davidson AMG one-shot mode {m}: {} vs {}",
            dav_oneshot.lambdas[m],
            ref_eig.lambdas[m]
        );
    }
}

#[test]
fn test_amg_inverse_operator_validation_and_degenerate_graphs() {
    let g = make_grid_unit(4, 4, true);
    let mut op = AmgPcgInverseOperator::from_shifted_laplacian(
        &g,
        LaplacianKind::SymmetricNormalized,
        1e-2,
        AmgPcgConfig::new(),
    )
    .unwrap();

    // Dimension mismatch and NaN fail fast.
    let mut y_ok = vec![0.0; 16];
    let mut y_bad = vec![0.0; 15];
    assert!(matches!(
        op.apply(&[1.0; 15], &mut y_ok),
        Err(CoreError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        op.apply(&[1.0; 16], &mut y_bad),
        Err(CoreError::DimensionMismatch { .. })
    ));
    let mut x_nan = vec![1.0; 16];
    x_nan[3] = f64::NAN;
    assert!(matches!(
        op.apply(&x_nan, &mut y_ok),
        Err(CoreError::NonFiniteValue { .. })
    ));

    // Invalid shift or n_modes on one-shot helper fails fast.
    assert!(matches!(
        smallest_sym_laplacian_eigenpairs_amg(
            &g,
            0,
            1e-3,
            &GeneralizedDavidsonEigen::default(),
            AmgPcgConfig::new(),
        ),
        Err(CoreError::InvalidInput(_))
    ));
    // shift = 0.0 now succeeds (T70.3 O(1) conditioning), while negative/NaN shifts fail fast.
    let res_zero_shift = smallest_sym_laplacian_eigenpairs_amg(
        &g,
        2,
        0.0,
        &GeneralizedDavidsonEigen::default(),
        AmgPcgConfig::new(),
    )
    .unwrap();
    assert_eq!(res_zero_shift.num_modes, 2);
    assert!(res_zero_shift.lambdas[0] > 0.0);
    assert!(matches!(
        smallest_sym_laplacian_eigenpairs_amg(
            &g,
            2,
            -1e-3,
            &GeneralizedDavidsonEigen::default(),
            AmgPcgConfig::new(),
        ),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        smallest_sym_laplacian_eigenpairs_amg(
            &g,
            2,
            f64::NAN,
            &GeneralizedDavidsonEigen::default(),
            AmgPcgConfig::new(),
        ),
        Err(CoreError::NonFiniteValue { .. })
    ));

    // Edgeless & singleton graphs succeed cleanly.
    let edgeless = Graph::<()>::from_unweighted_edges(6, &[], false, false).unwrap();
    let r_iso = smallest_sym_laplacian_eigenpairs_amg(
        &edgeless,
        3,
        1e-3,
        &GeneralizedDavidsonEigen::default(),
        AmgPcgConfig::new(),
    )
    .unwrap();
    assert_eq!(r_iso.lambdas, vec![1.0, 1.0, 1.0]);

    let single = Graph::<()>::from_unweighted_edges(1, &[], false, false).unwrap();
    let r_one = smallest_sym_laplacian_eigenpairs_amg(
        &single,
        2,
        1e-3,
        &GeneralizedDavidsonEigen::default(),
        AmgPcgConfig::new(),
    )
    .unwrap();
    assert_eq!(r_one.num_modes, 0);
}

#[test]
fn test_amg_davidson_adversarial_disconnected_isolated_weighted_and_extreme_shifts() {
    // 1. Disconnected graph (three 8-cycles + 2 isolated vertices): all 3 component zero modes deflated.
    let mut edges = Vec::new();
    for c in 0..3u32 {
        let base = c * 8;
        for i in 0..8u32 {
            edges.push((base + i, base + ((i + 1) % 8)));
        }
    }
    let disc = Graph::<()>::from_unweighted_edges(26, &edges, false, false).unwrap();
    let ref_disc = smallest_sym_laplacian_eigenpairs(&disc, 5, 1e-9, 300, 42).unwrap();
    let amg_disc = smallest_sym_laplacian_eigenpairs_amg(
        &disc,
        5,
        1e-4,
        &GeneralizedDavidsonEigen::new(1e-5, 50, 42),
        AmgPcgConfig::new()
            .with_rel_tol(1e-2)
            .with_max_iterations(8),
    )
    .unwrap();
    let expected_c8 = 1.0 - (std::f64::consts::TAU / 8.0).cos();
    assert!(amg_disc.lambdas[0] > 1e-3);
    for m in 0..5 {
        assert!((amg_disc.lambdas[m] - expected_c8).abs() < 1e-4);
        assert!(
            (amg_disc.lambdas[m] - ref_disc.lambdas[m]).abs() < 1e-4,
            "disconnected AMG-Davidson mode {m}: {} vs {}",
            amg_disc.lambdas[m],
            ref_disc.lambdas[m]
        );
    }

    // 2. Strongly non-uniform weighted graph (weights spanning 1e-3 to 1e3).
    let mut w_edges = Vec::new();
    let mut weights = Vec::new();
    for r in 0..6usize {
        for c in 0..6usize {
            let u = (r * 6 + c) as u32;
            if c + 1 < 6 {
                w_edges.push((u, u + 1));
                weights.push(if r % 2 == 0 { 1e3 } else { 1e-3 });
            }
            if r + 1 < 6 {
                w_edges.push((u, u + 6));
                weights.push(1.0);
            }
        }
    }
    let wg = Graph::<f64>::from_edges(36, &w_edges, Some(&weights), false, false).unwrap();
    let ref_w = smallest_sym_laplacian_eigenpairs(&wg, 4, 1e-9, 400, 7).unwrap();
    let amg_w = smallest_sym_laplacian_eigenpairs_amg(
        &wg,
        4,
        1e-4,
        &GeneralizedDavidsonEigen::new(1e-5, 60, 7),
        AmgPcgConfig::new()
            .with_rel_tol(1e-2)
            .with_max_iterations(8),
    )
    .unwrap();
    for m in 0..4 {
        assert!(
            (amg_w.lambdas[m] - ref_w.lambdas[m]).abs() < 1e-4,
            "weighted AMG-Davidson mode {m}: {} vs {}",
            amg_w.lambdas[m],
            ref_w.lambdas[m]
        );
    }

    // 3. Extreme shifts (sigma << lambda_1 and sigma >> lambda_1) both converge via exact Rayleigh-Ritz.
    let grid = make_grid_unit(8, 8, false);
    let ref_g = smallest_sym_laplacian_eigenpairs(&grid, 3, 1e-9, 300, 11).unwrap();
    for &sigma in &[1e-7_f64, 10.0_f64] {
        let res = smallest_sym_laplacian_eigenpairs_amg(
            &grid,
            3,
            sigma,
            &GeneralizedDavidsonEigen::new(1e-5, 80, 11),
            AmgPcgConfig::new()
                .with_rel_tol(1e-2)
                .with_max_iterations(8),
        )
        .unwrap();
        for m in 0..3 {
            assert!(
                (res.lambdas[m] - ref_g.lambdas[m]).abs() < 1e-4,
                "shift={sigma} mode {m}: {} vs {}",
                res.lambdas[m],
                ref_g.lambdas[m]
            );
        }
    }

    // 4. apply_block parity on AmgPcgSolver vs AmgPcgInverseOperator.
    let mut amg = AmgPcgSolver::from_laplacian(
        &grid,
        LaplacianKind::SymmetricNormalized,
        1e-2,
        AmgPcgConfig::new()
            .with_rel_tol(1e-10)
            .with_max_iterations(100),
    )
    .unwrap();
    let x0: Vec<f64> = (0..64).map(|i| ((i as f64) * 0.3).sin()).collect();
    let x1: Vec<f64> = (0..64).map(|i| ((i as f64) * 0.7).cos()).collect();
    let mut y0_v = vec![0.0; 64];
    let mut y1_v = vec![0.0; 64];
    amg.apply_block(&[&x0, &x1], &mut [&mut y0_v, &mut y1_v])
        .unwrap();
    assert!(y0_v.iter().all(|v| v.is_finite()) && y1_v.iter().all(|v| v.is_finite()));

    let mut inv = amg.as_inverse_operator();
    let mut y0_inv = vec![0.0; 64];
    let mut y1_inv = vec![0.0; 64];
    inv.apply_block(&[&x0, &x1], &mut [&mut y0_inv, &mut y1_inv])
        .unwrap();
    let mut y0_single = vec![0.0; 64];
    inv.apply(&x0, &mut y0_single).unwrap();
    assert_eq!(y0_inv, y0_single);
}

#[test]
fn test_t70_3_zero_shift_amg_davidson_o1_conditioning_on_path() {
    // Path P_200 has lambda_1 ~ 1.23e-4: fixed shift=0.1 suffers O(N^2) ill-conditioning,
    // whereas shift=0.0 AMG-Davidson achieves O(1) outer iterations.
    let n = 200usize;
    let edges: Vec<(u32, u32)> = (0..(n - 1) as u32).map(|i| (i, i + 1)).collect();
    let path = Graph::<()>::from_unweighted_edges(n, &edges, false, false).unwrap();
    let ref_p = smallest_sym_laplacian_eigenpairs(&path, 3, 1e-8, 500, 42).unwrap();
    let res0 = smallest_sym_laplacian_eigenpairs_amg(
        &path,
        3,
        0.0,
        &GeneralizedDavidsonEigen::new(1e-6, 15, 42),
        AmgPcgConfig::new()
            .with_rel_tol(1e-3)
            .with_max_iterations(12),
    )
    .unwrap();
    assert!(
        res0.iterations <= 10,
        "expected O(1) outer Davidson iterations at shift=0.0, got {}",
        res0.iterations
    );
    for m in 0..3 {
        assert!(
            (res0.lambdas[m] - ref_p.lambdas[m]).abs() < 1e-6,
            "shift=0.0 path mode {m}: {} vs {}",
            res0.lambdas[m],
            ref_p.lambdas[m]
        );
    }
}

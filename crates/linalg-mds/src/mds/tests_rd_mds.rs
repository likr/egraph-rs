use egraph_core::{CoreError, Graph, Layout2d, LayoutGenerator, LayoutNd};
use egraph_linalg::{
    LanczosEigen, combinatorial_laplacian, smallest_sym_laplacian_eigenpairs_with_config,
    symmetric_eigen_jacobi,
};

use super::*;

fn matrix_rank(rows: &[Vec<f64>], tol: f64) -> usize {
    if rows.is_empty() {
        return 0;
    }
    let d = rows[0].len();
    let mut gram = vec![0.0_f64; d * d];
    for r in rows {
        for a in 0..d {
            for b in 0..d {
                gram[a * d + b] += r[a] * r[b];
            }
        }
    }
    let (evals, _) = symmetric_eigen_jacobi(&gram, d, 64, 1e-12).unwrap();
    evals.into_iter().filter(|&v| v > tol).count()
}

#[test]
fn test_t80a_no_rank_collapse_across_both_regimes_and_fail_fast_degenerate() {
    // Regime 1: P_6 + K_2 and P_6 + 2 K_2 must preserve full 2D rank (no zero-mode leakage).
    let mut p6_k2_edges: Vec<(u32, u32)> = (0..5).map(|i| (i, i + 1)).collect();
    p6_k2_edges.push((6, 7));
    let p6_k2 = Graph::<f64>::from_edges(8, &p6_k2_edges, None, false, false).unwrap();
    let l_p6_k2: Layout2d<f64> = RdMds::new(&p6_k2)
        .with_target_std(Some(1.0))
        .generate()
        .unwrap();
    let rows_1: Vec<Vec<f64>> = (0..8)
        .map(|i| vec![l_p6_k2.x()[i], l_p6_k2.y()[i]])
        .collect();
    assert_eq!(matrix_rank(&rows_1, 1e-10), 2);

    let mut p6_2k2_edges = p6_k2_edges;
    p6_2k2_edges.push((8, 9));
    let p6_2k2 = Graph::<f64>::from_edges(10, &p6_2k2_edges, None, false, false).unwrap();
    let l_p6_2k2: Layout2d<f64> = RdMds::new(&p6_2k2)
        .with_target_std(Some(1.0))
        .generate()
        .unwrap();
    let rows_2: Vec<Vec<f64>> = (0..10)
        .map(|i| vec![l_p6_2k2.x()[i], l_p6_2k2.y()[i]])
        .collect();
    assert_eq!(matrix_rank(&rows_2, 1e-10), 2);

    // Regime 2: K_6 + 1 iso and K_6 + 2 iso must preserve full 2D rank (no L_sym[iso,iso]=1.0
    // intrusion below lambda_2(K_6) = 6/5 = 1.2).
    let mut k6_edges = Vec::new();
    for i in 0..6u32 {
        for j in (i + 1)..6u32 {
            k6_edges.push((i, j));
        }
    }
    let k6_1iso = Graph::<f64>::from_edges(7, &k6_edges, None, false, false).unwrap();
    let l_k6_1: Layout2d<f64> = RdMds::new(&k6_1iso)
        .with_target_std(Some(1.0))
        .generate()
        .unwrap();
    assert!(l_k6_1.x()[6].abs() < 1e-12);
    assert!(l_k6_1.y()[6].abs() < 1e-12);
    let rows_k1: Vec<Vec<f64>> = (0..7).map(|i| vec![l_k6_1.x()[i], l_k6_1.y()[i]]).collect();
    assert_eq!(matrix_rank(&rows_k1, 1e-10), 2);

    let k6_2iso = Graph::<f64>::from_edges(8, &k6_edges, None, false, false).unwrap();
    let l_k6_2: Layout2d<f64> = RdMds::new(&k6_2iso)
        .with_target_std(Some(1.0))
        .generate()
        .unwrap();
    let rows_k2: Vec<Vec<f64>> = (0..8).map(|i| vec![l_k6_2.x()[i], l_k6_2.y()[i]]).collect();
    assert_eq!(matrix_rank(&rows_k2, 1e-10), 2);

    // Fail-fast on edgeless graph and degenerate eigenpairs (zero silent Gaussian noise).
    let edgeless = Graph::<f64>::from_edges(5, &[], None, false, false).unwrap();
    assert!(matches!(
        RdMds::<Layout2d<f64>>::new(&edgeless)
            .with_target_std(Some(1.0))
            .generate(),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        RdMds::<Layout2d<f64>>::from_eigenpairs(&[0.0, 0.0], &[1.0; 8], &[1.0; 4], 4, 2)
            .with_target_std(Some(1.0))
            .generate(),
        Err(CoreError::NumericalBreakdown(_))
    ));
}

#[test]
fn test_t80b_lollipop_effective_resistance_and_degree_product_duality() {
    // Lollipop(K_8, P_8) (16 nodes): full (n-1)-D RdMds matches exact effective resistance,
    // while d-D truncation minimizes degree-product weighted Gram error rather than unweighted L^+.
    let mut edges = Vec::new();
    for i in 0..8u32 {
        for j in (i + 1)..8u32 {
            edges.push((i, j));
        }
    }
    for i in 7..15u32 {
        edges.push((i, i + 1));
    }
    let g = Graph::<f64>::from_edges(16, &edges, None, false, false).unwrap();
    let n = g.num_nodes();

    // Exact combinatorial Laplacian pseudoinverse L^+.
    let l_comb = combinatorial_laplacian(&g).to_dense().unwrap();
    let (evals, evecs) = symmetric_eigen_jacobi(&l_comb, n, 128, 1e-13).unwrap();
    let mut l_pinv = vec![0.0_f64; n * n];
    for m in 1..n {
        let inv_lam = 1.0 / evals[m];
        for i in 0..n {
            for j in 0..n {
                l_pinv[i * n + j] += evecs[i * n + m] * evecs[j * n + m] * inv_lam;
            }
        }
    }

    // Full (n-1)-D RdMds recovers exact R_eff(i, j) = ||x_i - x_j||^2.
    let rd_full: LayoutNd<f64> = RdMds::new(&g)
        .with_dims(n - 1)
        .with_tol(1e-12)
        .with_max_iters(500)
        .generate()
        .unwrap();
    let mut max_reff_err = 0.0_f64;
    for i in 0..n {
        let xi = rd_full.node(i).unwrap();
        for j in (i + 1)..n {
            let xj = rd_full.node(j).unwrap();
            let emb_sq: f64 = xi.iter().zip(xj).map(|(&a, &b)| (a - b) * (a - b)).sum();
            let reff = l_pinv[i * n + i] + l_pinv[j * n + j] - 2.0 * l_pinv[i * n + j];
            max_reff_err = max_reff_err.max((emb_sq - reff).abs());
        }
    }
    assert!(
        max_reff_err < 1e-7,
        "full (n-1)-D RdMds effective resistance error too large: {max_reff_err}"
    );

    // Centered weighted pseudoinverse L_tilde^+ = P L^+ P where P = I - 1 d^T / (1^T d).
    let degs: Vec<f64> = (0..n).map(|i| g.degree(i) as f64).collect();
    let total_deg: f64 = degs.iter().sum();
    let mut row_d = vec![0.0_f64; n];
    for i in 0..n {
        for j in 0..n {
            row_d[i] += l_pinv[i * n + j] * degs[j];
        }
        row_d[i] /= total_deg;
    }
    let d_quad: f64 = degs
        .iter()
        .zip(&row_d)
        .map(|(&di, &ri)| di * ri)
        .sum::<f64>()
        / total_deg;
    let mut l_tilde_pinv = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..n {
            l_tilde_pinv[i * n + j] = l_pinv[i * n + j] - row_d[i] - row_d[j] + d_quad;
        }
    }

    // Compare 2D RdMds vs 2D unweighted L^+ truncation under degree-product weighted Gram error.
    let rd_2d: Layout2d<f64> = RdMds::new(&g).with_tol(1e-12).generate().unwrap();
    let mut unwt_2d = vec![[0.0_f64; 2]; n];
    for (i, row) in unwt_2d.iter_mut().enumerate() {
        row[0] = evecs[i * n + 1] / evals[1].sqrt();
        row[1] = evecs[i * n + 2] / evals[2].sqrt();
    }

    let mut err_rd_deg = 0.0_f64;
    let mut err_unwt_deg = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            let g_rd = rd_2d.x()[i] * rd_2d.x()[j] + rd_2d.y()[i] * rd_2d.y()[j];
            let g_un = unwt_2d[i][0] * unwt_2d[j][0] + unwt_2d[i][1] * unwt_2d[j][1];
            let target = l_tilde_pinv[i * n + j];
            err_rd_deg += degs[i] * degs[j] * (g_rd - target).powi(2);
            err_unwt_deg += degs[i] * degs[j] * (g_un - target).powi(2);
        }
    }
    assert!(
        err_rd_deg < err_unwt_deg,
        "T80(b) duality: 2D RdMds degree-weighted Gram error ({err_rd_deg}) must be < unweighted ({err_unwt_deg})"
    );
}

#[test]
fn test_all_mds_generators_unit_graph_and_rd_mds_from_eigenpairs() {
    let mut edges = Vec::new();
    for r in 0..10usize {
        for c in 0..10usize {
            let u = (r * 10 + c) as u32;
            if c + 1 < 10 {
                edges.push((u, u + 1));
            }
            if r + 1 < 10 {
                edges.push((u, u + 10));
            }
        }
    }
    let g_unit = Graph::<()>::from_unweighted_edges(100, &edges, false, false).unwrap();
    let g_f64 = Graph::<f64>::from_edges(100, &edges, None, false, false).unwrap();

    // All 5 generators support Graph<()> and match Graph<f64> bit-for-bit
    let small_edges = vec![(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)];
    let s_unit = Graph::<()>::from_unweighted_edges(4, &small_edges, false, false).unwrap();
    let s_f64 = Graph::<f64>::from_edges(4, &small_edges, None, false, false).unwrap();
    assert_eq!(
        ClassicalMds::<Layout2d<f64>, _>::new(&s_unit)
            .generate()
            .unwrap(),
        ClassicalMds::<Layout2d<f64>, _>::new(&s_f64)
            .generate()
            .unwrap()
    );
    assert_eq!(
        PivotMds::<Layout2d<f64>, _>::new(&g_unit)
            .generate()
            .unwrap(),
        PivotMds::<Layout2d<f64>, _>::new(&g_f64)
            .generate()
            .unwrap()
    );
    assert_eq!(
        Hde::<Layout2d<f64>, _>::new(&g_unit).generate().unwrap(),
        Hde::<Layout2d<f64>, _>::new(&g_f64).generate().unwrap()
    );
    assert_eq!(
        KorenSpectral::<Layout2d<f64>, _>::new(&g_unit)
            .generate()
            .unwrap(),
        KorenSpectral::<Layout2d<f64>, _>::new(&g_f64)
            .generate()
            .unwrap()
    );

    // RdMds with subspace_dim matches explicit LanczosEigen + RdMds::from_eigenpairs
    let rd_cfg = RdMdsConfig::new()
        .with_dims(Some(2))
        .with_subspace_dim(Some(24))
        .with_tol(1e-7)
        .with_max_iters(400)
        .with_seed(42)
        .with_target_std(Some(1.5));
    let rd_unit: Layout2d<f64> = RdMds::from_config(&g_unit, rd_cfg.clone())
        .generate()
        .unwrap();
    let rd_f64: Layout2d<f64> = RdMds::from_config(&g_f64, rd_cfg.clone())
        .generate()
        .unwrap();
    assert_eq!(rd_unit, rd_f64);

    let lanczos = LanczosEigen::new(rd_cfg.tol, rd_cfg.max_iters, rd_cfg.seed)
        .with_subspace_dim(rd_cfg.subspace_dim);
    let eig = smallest_sym_laplacian_eigenpairs_with_config(&g_unit, 2, &lanczos).unwrap();
    let rd_from_eig: Layout2d<f64> = RdMds::from_eigenpairs(
        &eig.lambdas,
        &eig.vectors,
        &eig.inv_sqrt_deg,
        eig.num_nodes,
        eig.num_modes,
    )
    .with_config(rd_cfg)
    .generate()
    .unwrap();
    assert_eq!(rd_unit, rd_from_eig);

    // RdMds::from_eigenpairs validation errors
    assert!(matches!(
        RdMds::<Layout2d<f64>>::from_eigenpairs(&[0.5], &eig.vectors, &eig.inv_sqrt_deg, 100, 2)
            .generate(),
        Err(CoreError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        RdMds::<Layout2d<f64>>::from_eigenpairs(
            &eig.lambdas,
            &eig.vectors[..10],
            &eig.inv_sqrt_deg,
            100,
            2
        )
        .generate(),
        Err(CoreError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        RdMds::<Layout2d<f64>>::from_eigenpairs(
            &eig.lambdas,
            &eig.vectors,
            &eig.inv_sqrt_deg[..10],
            100,
            2
        )
        .generate(),
        Err(CoreError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        RdMds::<Layout2d<f64>>::from_eigenpairs(
            &[f64::NAN, 0.5],
            &eig.vectors,
            &eig.inv_sqrt_deg,
            100,
            2
        )
        .generate(),
        Err(CoreError::NonFiniteValue { .. })
    ));
}

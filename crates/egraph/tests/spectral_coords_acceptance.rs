#![cfg(feature = "linalg")]

use std::f64::consts::PI;

use egraph::linalg::{EigenResult, symmetric_normalized_laplacian};
use egraph::prelude::*;

fn make_path_graph(n: usize) -> Graph<()> {
    let edges: Vec<(u32, u32)> = (0..n.saturating_sub(1))
        .map(|i| (i as u32, (i + 1) as u32))
        .collect();
    Graph::<()>::from_unweighted_edges(n, &edges, false, false).expect("valid path graph")
}

fn make_cycle_graph(n: usize) -> Graph<()> {
    let mut edges: Vec<(u32, u32)> = (0..n.saturating_sub(1))
        .map(|i| (i as u32, (i + 1) as u32))
        .collect();
    if n >= 3 {
        edges.push(((n - 1) as u32, 0));
    }
    Graph::<()>::from_unweighted_edges(n, &edges, false, false).expect("valid cycle graph")
}

fn make_grid_graph(rows: usize, cols: usize) -> Graph<()> {
    let mut edges = Vec::new();
    for r in 0..rows {
        for c in 0..cols {
            let u = (r * cols + c) as u32;
            if c + 1 < cols {
                edges.push((u, u + 1));
            }
            if r + 1 < rows {
                edges.push((u, u + cols as u32));
            }
        }
    }
    Graph::<()>::from_unweighted_edges(rows * cols, &edges, false, false).expect("valid grid graph")
}

struct IdentityPrecond(usize);

impl LinearOperator<f64> for IdentityPrecond {
    fn dim(&self) -> usize {
        self.0
    }

    fn apply(&mut self, x: &[f64], y: &mut [f64]) -> CoreResult<()> {
        y.copy_from_slice(x);
        Ok(())
    }
}

fn solve_with_ops(graph: &Graph<()>, n_modes: usize, seed: u64) -> EigenResult {
    let (mut l_sym, inv_sqrt_deg) = symmetric_normalized_laplacian(graph);
    let mut precond = IdentityPrecond(graph.num_nodes());
    let cfg = GeneralizedDavidsonEigen::new(1e-9, 500, seed).with_block_size(Some(4));
    smallest_sym_laplacian_eigenpairs_with_ops(
        graph,
        &mut l_sym,
        &mut precond,
        inv_sqrt_deg,
        n_modes,
        &cfg,
    )
    .expect("davidson with_ops should succeed")
}

fn assert_canonical_signs(vectors: &[f64], n: usize, k: usize) {
    for m in 0..k {
        let mut max_abs = -1.0_f64;
        let mut i_max = 0usize;
        for i in 0..n {
            let av = vectors[i * k + m].abs();
            if av > max_abs {
                max_abs = av;
                i_max = i;
            }
        }
        if max_abs > 0.0 {
            assert!(
                vectors[i_max * k + m] > 0.0,
                "mode {m} max-abs entry at {i_max} is negative: {}",
                vectors[i_max * k + m]
            );
        }
    }
}

fn assert_lsym_residuals(graph: &Graph<()>, eig: &EigenResult, tol: f64) {
    let n = eig.num_nodes;
    let k = eig.num_modes;
    let (mut l_sym, _) = symmetric_normalized_laplacian(graph);
    let mut x = vec![0.0_f64; n];
    let mut ax = vec![0.0_f64; n];
    for m in 0..k {
        for i in 0..n {
            x[i] = eig.vectors[i * k + m];
        }
        l_sym.apply(&x, &mut ax).unwrap();
        let lam = eig.lambdas[m];
        let res = x
            .iter()
            .zip(&ax)
            .map(|(&xi, &axi)| (axi - lam * xi).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(res < tol, "mode {m} residual {res} >= {tol}");
    }
    for a in 0..k {
        for b in a..k {
            let dot: f64 = (0..n)
                .map(|i| eig.vectors[i * k + a] * eig.vectors[i * k + b])
                .sum();
            let target = if a == b { 1.0 } else { 0.0 };
            assert!((dot - target).abs() < 1e-8, "V^T V ({a},{b}) = {dot}");
        }
    }
}

#[test]
fn path_cycle_and_grid_analytical_eigenpairs_and_coords() {
    // Path P_10: exact L_sym eigenvalues are 1 - cos(pi * k / (N - 1)) for k >= 1.
    let n_path = 10;
    let path = make_path_graph(n_path);
    let eig_p = solve_with_ops(&path, 3, 42);
    assert_eq!(eig_p.num_nodes, n_path);
    assert_eq!(eig_p.num_modes, 3);
    assert_canonical_signs(&eig_p.vectors, n_path, 3);
    assert_lsym_residuals(&path, &eig_p, 1e-7);
    for (idx, &lam) in eig_p.lambdas.iter().enumerate() {
        let k = (idx + 1) as f64;
        let expected = 1.0 - (PI * k / ((n_path - 1) as f64)).cos();
        assert!(
            (lam - expected).abs() < 1e-7,
            "path lambda_{} mismatch: got {lam}, expected {expected}",
            idx + 1
        );
    }

    // Koren generalized eigenvectors on P_10 without scaling are proportional to cos(pi*i/(N-1)).
    let koren_cfg = SpectralCoordsConfig::new()
        .with_num_modes(1)
        .with_filter(SpectralFilter::Koren);
    let coords_p = SpectralCoords::from_eigenpairs(&eig_p, Some(&path), &koren_cfg).unwrap();
    let ratio = coords_p.coords[0] / 1.0;
    for (i, &val) in coords_p.coords.iter().enumerate() {
        let expected_shape = (PI * (i as f64) / ((n_path - 1) as f64)).cos();
        assert!(
            (val - ratio * expected_shape).abs() < 1e-6,
            "path mode-1 shape mismatch at node {i}"
        );
    }

    // Cycle C_12: first two nontrivial eigenvalues equal 1 - cos(2*pi/12), forming a circle.
    let n_cyc = 12;
    let cycle = make_cycle_graph(n_cyc);
    let eig_c = solve_with_ops(&cycle, 2, 42);
    let expected_c = 1.0 - (2.0 * PI / (n_cyc as f64)).cos();
    for &lam in &eig_c.lambdas {
        assert!((lam - expected_c).abs() < 1e-7);
    }
    let coords_c = SpectralCoords::from_eigenpairs(
        &eig_c,
        Some(&cycle),
        &SpectralCoordsConfig::new()
            .with_num_modes(2)
            .with_filter(SpectralFilter::Koren),
    )
    .unwrap();
    let r0 = coords_c.row(0)[0].hypot(coords_c.row(0)[1]);
    assert!(r0 > 0.1);
    for i in 1..n_cyc {
        let ri = coords_c.row(i)[0].hypot(coords_c.row(i)[1]);
        assert!((ri - r0).abs() < 1e-6, "cycle radius mismatch at {i}");
    }

    // 2D Grid 5x6: verify residual, orthonormality, and match against dense Jacobi spectrum.
    let grid = make_grid_graph(5, 6);
    let eig_g = solve_with_ops(&grid, 4, 42);
    assert_canonical_signs(&eig_g.vectors, 30, 4);
    assert_lsym_residuals(&grid, &eig_g, 1e-7);
    let (l_dense_src, _) = symmetric_normalized_laplacian(&grid);
    let (jac_vals, _) =
        egraph::linalg::symmetric_eigen_jacobi(&l_dense_src.to_dense().unwrap(), 30, 120, 1e-12)
            .unwrap();
    for m in 0..4 {
        assert!((eig_g.lambdas[m] - jac_vals[m + 1]).abs() < 1e-7);
    }
}

#[test]
fn disconnected_edgeless_and_isolated_vertex_invariants() {
    // Disconnected graph: K4 + K4 has all component zero modes deflated -> positive Fiedler modes (4/3).
    let mut edges = Vec::new();
    for base in [0u32, 4u32] {
        for i in 0..4 {
            for j in (i + 1)..4 {
                edges.push((base + i, base + j));
            }
        }
    }
    let disc = Graph::<()>::from_unweighted_edges(8, &edges, false, false).unwrap();
    let eig_d = solve_with_ops(&disc, 4, 7);
    let expected_k4 = 4.0 / 3.0;
    assert!(eig_d.lambdas[0] > 0.5, "got {:?}", eig_d.lambdas);
    assert!((eig_d.lambdas[0] - expected_k4).abs() < 1e-7);

    let sc_skip = SpectralCoords::from_eigenpairs(
        &eig_d,
        Some(&disc),
        &SpectralCoordsConfig::new().with_num_modes(3),
    )
    .unwrap();
    assert_eq!(sc_skip.dim, 3);
    assert!(sc_skip.report.lambdas_used[0] > 0.5);

    let mut eig_zero = eig_d.clone();
    eig_zero.lambdas[0] = 0.0;
    let sc_zero_skip = SpectralCoords::from_eigenpairs(
        &eig_zero,
        Some(&disc),
        &SpectralCoordsConfig::new().with_num_modes(3),
    )
    .unwrap();
    assert_eq!(sc_zero_skip.dim, 3);
    assert!(sc_zero_skip.report.lambdas_used[0] > 0.5);

    let sc_keep = SpectralCoords::from_eigenpairs(
        &eig_zero,
        Some(&disc),
        &SpectralCoordsConfig::new()
            .with_num_modes(3)
            .with_include_trivial_mode(true),
    )
    .unwrap();
    assert_eq!(sc_keep.dim, 3);
    assert!(sc_keep.report.lambdas_used[0] <= 1e-10);

    // Edgeless graph (N = 5) and degenerate N <= 1.
    let edgeless = Graph::<()>::from_unweighted_edges(5, &[], false, false).unwrap();
    let eig_e = solve_with_ops(&edgeless, 3, 11);
    assert_eq!(eig_e.lambdas, vec![1.0, 1.0, 1.0]);
    assert_eq!(eig_e.inv_sqrt_deg, vec![0.0; 5]);
    assert_eq!(eig_e.iterations, 0);
    assert_eq!(eig_e.vectors[0], 1.0);
    assert_eq!(eig_e.vectors[4], 1.0);
    assert_eq!(eig_e.vectors[8], 1.0);

    for n_small in [0usize, 1usize] {
        let g_small = Graph::<()>::from_unweighted_edges(n_small, &[], false, false).unwrap();
        let eig_s = solve_with_ops(&g_small, 2, 11);
        assert_eq!(eig_s.num_modes, 0);
        assert!(eig_s.lambdas.is_empty());
        assert!(eig_s.vectors.is_empty());
    }

    // Isolated vertex in partially connected graph (P4 + isolated node 4): diag[4] = 1.0,
    // eigenvalue 1.0 appears for e_4, and inv_sqrt_deg[4] == 0.0 zeroes generalized coords.
    let partial =
        Graph::<()>::from_unweighted_edges(5, &[(0, 1), (1, 2), (2, 3)], false, false).unwrap();
    let (l_part, isd_part) = symmetric_normalized_laplacian(&partial);
    assert_eq!(isd_part[4], 0.0);
    let mut l_part_mut = l_part;
    let mut e4 = vec![0.0; 5];
    let mut out_e4 = vec![0.0; 5];
    e4[4] = 1.0;
    l_part_mut.apply(&e4, &mut out_e4).unwrap();
    assert_eq!(out_e4, e4);

    let eig_part = solve_with_ops(&partial, 4, 19);
    assert!(eig_part.lambdas.iter().any(|&l| (l - 1.0).abs() < 1e-8));
    let sc_part = SpectralCoords::from_eigenpairs(
        &eig_part,
        Some(&partial),
        &SpectralCoordsConfig::new().with_num_modes(4),
    )
    .unwrap();
    assert!(sc_part.row(4).iter().all(|&c| c == 0.0));
}

#[test]
fn sign_canonicalization_filters_scaling_and_validation() {
    // Row-major (3, 2) tie-breaking: smallest row index wins tie, negative max flips column.
    let mut mat = vec![-0.5, 0.3, 0.5, -0.3, 0.1, 0.0];
    canonicalize_eigenpair_signs(&mut mat, 3, 2).unwrap();
    assert_eq!(mat, vec![0.5, 0.3, -0.5, -0.3, -0.1, 0.0]);

    assert!(matches!(
        canonicalize_eigenpair_signs(&mut [1.0, 2.0, 3.0], 2, 2),
        Err(CoreError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        canonicalize_eigenpair_signs(&mut [1.0, f64::NAN], 1, 2),
        Err(CoreError::NonFiniteValue { .. })
    ));

    // Deterministic sign canonicalization invariant under arbitrary column negation.
    let path = make_path_graph(12);
    let eig = solve_with_ops(&path, 5, 42);
    let mut flipped = eig.clone();
    for i in 0..flipped.num_nodes {
        flipped.vectors[i * flipped.num_modes] *= -1.0;
        flipped.vectors[i * flipped.num_modes + 2] *= -1.0;
    }
    canonicalize_eigenpair_signs(&mut flipped.vectors, flipped.num_nodes, flipped.num_modes)
        .unwrap();
    assert_eq!(flipped.vectors, eig.vectors);

    // Verify all 4 filters + 1-hop median == 1.0 scaling.
    let (l1, l3) = (eig.lambdas[0], eig.lambdas[2]);
    let cases = [
        (SpectralFilter::Koren, 1.0, 1.0),
        (SpectralFilter::Resistance, l1.powf(-0.5), l3.powf(-0.5)),
        (
            SpectralFilter::BiharmonicFractional {
                alpha: 1.5,
                c_tau: 0.25,
            },
            (l1.powf(1.5) + 0.25 * l1).powf(-0.5),
            (l3.powf(1.5) + 0.25 * l1).powf(-0.5),
        ),
        (
            SpectralFilter::DiffusionMap { time: 1.5 },
            (-1.5_f64 * l1).exp(),
            (-1.5_f64 * l3).exp(),
        ),
    ];
    for (filter, w0, w2) in cases {
        let cfg = SpectralCoordsConfig::new()
            .with_num_modes(4)
            .with_filter(filter)
            .with_scale_one_hop_median(true);
        let sc = SpectralCoords::from_eigenpairs(&eig, Some(&path), &cfg).unwrap();
        assert!((sc.report.filter_weights[0] - w0).abs() < 1e-12);
        assert!((sc.report.filter_weights[2] - w2).abs() < 1e-12);
        assert_eq!(sc.report.used_modes, 4);
        let raw = sc.report.raw_one_hop_median.expect("raw median recorded");
        assert!((sc.report.applied_scale - (1.0 / raw)).abs() < 1e-12);

        let mut edge_lens: Vec<f64> = (0..11).map(|u| sc.distance(u, u + 1)).collect();
        edge_lens.sort_unstable_by(f64::total_cmp);
        assert!((edge_lens[5] - 1.0).abs() < 1e-12);
        assert!((sc.squared_distance(2, 7) - sc.distance(2, 7).powi(2)).abs() < 1e-12);
    }

    // Fail-fast on 0-edge graphs and missing graph when scale_one_hop_median is enabled.
    let scale_cfg = SpectralCoordsConfig::new().with_scale_one_hop_median(true);
    assert!(SpectralCoords::from_eigenpairs(&eig, None::<&Graph<()>>, &scale_cfg).is_err());
    let edgeless = Graph::<()>::from_unweighted_edges(4, &[], false, false).unwrap();
    let eig_empty = solve_with_ops(&edgeless, 2, 42);
    assert!(SpectralCoords::from_eigenpairs(&eig_empty, Some(&edgeless), &scale_cfg).is_err());
    assert!(
        SpectralCoordsConfig::new()
            .with_num_modes(0)
            .validate()
            .is_err()
    );
    assert!(
        SpectralCoordsConfig::new()
            .with_filter(SpectralFilter::BiharmonicFractional {
                alpha: 0.0,
                c_tau: 0.1
            })
            .validate()
            .is_err()
    );
    assert!(
        SpectralCoordsConfig::new()
            .with_filter(SpectralFilter::DiffusionMap { time: 0.0 })
            .validate()
            .is_err()
    );
}

#[cfg(feature = "serde")]
#[test]
fn serde_feature_types_construct_and_match_equality() {
    let path = make_path_graph(6);
    let eig = solve_with_ops(&path, 3, 42);
    let cfg = SpectralCoordsConfig::new().with_num_modes(2).with_filter(
        SpectralFilter::BiharmonicFractional {
            alpha: 1.5,
            c_tau: 0.1,
        },
    );
    let sc = SpectralCoords::from_eigenpairs(&eig, Some(&path), &cfg).unwrap();
    let cloned: SpectralCoords = sc.clone();
    assert_eq!(sc, cloned);
    assert_eq!(sc.report, cloned.report);
}

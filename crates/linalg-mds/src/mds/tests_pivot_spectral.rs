use egraph_core::{CoreError, Graph, Layout2d};
use egraph_linalg::{BfsWorkspace, symmetric_eigen_tridiagonal_qr};

use super::pivot_spectral::{
    build_spectral_projection, build_spectral_projection_from_b_pp, double_center_squared_distances,
};
use super::{Evr2FormulaPolicy, PivotMds, PivotMdsConfig, PivotMdsSpectralPolicy};

pub(super) fn double_center_rect(d_nk: &[f64], n: usize, h: usize) -> Vec<f64> {
    let mut row_means = vec![0.0_f64; n];
    let mut col_means = vec![0.0_f64; h];
    for i in 0..n {
        for j in 0..h {
            let sq = d_nk[i * h + j] * d_nk[i * h + j];
            row_means[i] += sq;
            col_means[j] += sq;
        }
    }
    let inv_cols = 1.0 / (h as f64);
    let inv_rows = 1.0 / (n as f64);
    for rm in &mut row_means {
        *rm *= inv_cols;
    }
    for cm in &mut col_means {
        *cm *= inv_rows;
    }
    let grand = row_means.iter().sum::<f64>() * inv_rows;
    let mut c = vec![0.0_f64; n * h];
    for i in 0..n {
        for j in 0..h {
            let sq = d_nk[i * h + j] * d_nk[i * h + j];
            c[i * h + j] = 0.5 * (row_means[i] + col_means[j] - sq - grand);
        }
    }
    c
}

pub(super) fn mat_ct_c(c: &[f64], n: usize, h: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; h * h];
    for i in 0..n {
        for a in 0..h {
            let ca = c[i * h + a];
            for b in a..h {
                out[a * h + b] += ca * c[i * h + b];
            }
        }
    }
    for a in 0..h {
        for b in 0..a {
            out[a * h + b] = out[b * h + a];
        }
    }
    out
}

#[test]
fn test_spectral_policy_config_validation_and_pivot_rows_guards() {
    let mut cfg = PivotMdsConfig::default();
    assert_eq!(
        cfg.spectral_policy(),
        PivotMdsSpectralPolicy::LegacyBrandesPich
    );
    assert_eq!(cfg.evr2_policy(), Evr2FormulaPolicy::LegacySquared);
    cfg.validate().unwrap();

    for bad_nonfinite in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            cfg.set_spectral_policy(PivotMdsSpectralPolicy::SchurEuclideanWhitened {
                eps_rel: bad_nonfinite,
            }),
            Err(CoreError::NonFiniteValue { .. })
        ));
        assert_eq!(
            cfg.spectral_policy(),
            PivotMdsSpectralPolicy::LegacyBrandesPich
        );
    }
    for bad_range in [-1e-6, 0.0, 1.0, 1.5] {
        assert!(matches!(
            cfg.set_spectral_policy(PivotMdsSpectralPolicy::SchurEuclideanWhitened {
                eps_rel: bad_range,
            }),
            Err(CoreError::InvalidInput(_))
        ));
        assert_eq!(
            cfg.spectral_policy(),
            PivotMdsSpectralPolicy::LegacyBrandesPich
        );
    }

    cfg.set_spectral_policy(PivotMdsSpectralPolicy::schur_euclidean_whitened())
        .unwrap();
    cfg.set_evr2_policy(Evr2FormulaPolicy::GhostFreeSqrt)
        .unwrap();
    cfg.validate().unwrap();

    let d_nk = vec![0.0, 1.0, 1.0, 0.0, 1.0, 1.0];
    for policy in [
        PivotMdsSpectralPolicy::GhostFreeBrandesPich,
        PivotMdsSpectralPolicy::LandmarkMds,
        PivotMdsSpectralPolicy::schur_euclidean_whitened(),
    ] {
        assert!(matches!(
            PivotMds::<Layout2d<f64>>::from_distances(&d_nk, 3, 2)
                .with_spectral_policy(policy)
                .generate_with_report(),
            Err(CoreError::InvalidInput(_))
        ));
    }
    assert!(matches!(
        PivotMds::<Layout2d<f64>>::from_distances(&d_nk, 3, 2)
            .with_evr2_policy(Evr2FormulaPolicy::GhostFreeSqrt)
            .generate_with_report(),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        PivotMds::<Layout2d<f64>>::from_distances(&d_nk, 3, 2)
            .with_pivot_rows(&[0])
            .with_spectral_policy(PivotMdsSpectralPolicy::LandmarkMds)
            .generate_with_report(),
        Err(CoreError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        PivotMds::<Layout2d<f64>>::from_distances(&d_nk, 3, 2)
            .with_pivot_rows(&[0, 5])
            .with_spectral_policy(PivotMdsSpectralPolicy::LandmarkMds)
            .generate_with_report(),
        Err(CoreError::IndexOutOfBounds { .. })
    ));
    let g = Graph::<()>::from_unweighted_edges(3, &[(0, 1), (1, 2)], false, false).unwrap();
    assert!(matches!(
        PivotMds::<Layout2d<f64>, ()>::new(&g)
            .with_pivot_rows(&[0, 2])
            .generate_with_report(),
        Err(CoreError::InvalidInput(_))
    ));
}

#[test]
fn test_rank1_collapse_counterexample_and_weak_purity_damping() {
    // Part A: B_PP = diag(10, -8, 0) (n_+ = 1 < D = 2).
    // Orthogonal v1, v2 both have q1 = q2 = +1 > 0, yet S_2 = [[1, 9], [9, 1]] is indefinite.
    let b_pp_3 = [10.0, 0.0, 0.0, 0.0, -8.0, 0.0, 0.0, 0.0, 0.0];
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    let v1 = [inv_s2, inv_s2, 0.0];
    let v2 = [inv_s2, -inv_s2, 0.0];
    let mut ct_c_3 = [0.0_f64; 9];
    for a in 0..3 {
        for b in 0..3 {
            ct_c_3[a * 3 + b] = 100.0 * v1[a] * v1[b] + 50.0 * v2[a] * v2[b];
        }
    }

    let leg = build_spectral_projection_from_b_pp(
        10,
        3,
        2,
        &ct_c_3,
        Some(&b_pp_3),
        PivotMdsSpectralPolicy::LegacyBrandesPich,
        Evr2FormulaPolicy::GhostFreeSqrt,
    )
    .unwrap();
    let gf = build_spectral_projection_from_b_pp(
        10,
        3,
        2,
        &ct_c_3,
        Some(&b_pp_3),
        PivotMdsSpectralPolicy::GhostFreeBrandesPich,
        Evr2FormulaPolicy::GhostFreeSqrt,
    )
    .unwrap();
    let schur = build_spectral_projection_from_b_pp(
        10,
        3,
        2,
        &ct_c_3,
        Some(&b_pp_3),
        PivotMdsSpectralPolicy::SchurEuclideanWhitened { eps_rel: 1e-6 },
        Evr2FormulaPolicy::GhostFreeSqrt,
    )
    .unwrap();

    assert_eq!(leg.report.selected_rank, 2);
    assert_eq!(gf.report.selected_rank, 2);
    assert_eq!(schur.report.selected_rank, 1);
    for j in 0..3 {
        assert_eq!(schur.proj[j * 2 + 1], 0.0);
    }

    // Part B: Valid non-negative distance table with B_PP eigenvalues (10, 9, -8, 0) (n_+ = 2 = D).
    let u1 = [0.5, 0.5, -0.5, -0.5];
    let u2 = [0.5, -0.5, 0.5, -0.5];
    let u3 = [0.5, -0.5, -0.5, 0.5];
    let v1_4: Vec<f64> = (0..4).map(|j| inv_s2 * (u1[j] + u3[j])).collect();
    let v2_4: Vec<f64> = (0..4).map(|j| inv_s2 * (u1[j] - u3[j])).collect();

    let d_pp_sq_4: [[f64; 4]; 4] = [
        [0.0, 1.0, 2.0, 19.0],
        [1.0, 0.0, 19.0, 2.0],
        [2.0, 19.0, 0.0, 1.0],
        [19.0, 2.0, 1.0, 0.0],
    ];
    let c0 = 2000.0_f64;
    let mut d_nk = Vec::new();
    for row in &d_pp_sq_4 {
        for &sq in row {
            d_nk.push(sq.sqrt());
        }
    }
    for &(amp, vec) in &[(40.0_f64, &v1_4[..]), (28.0, &v2_4[..]), (16.0, &u2[..])] {
        for _ in 0..8 {
            for sign in [1.0_f64, -1.0_f64] {
                for &vj in vec {
                    let sq = c0 - 2.0 * sign * amp * vj;
                    assert!(sq > 0.0);
                    d_nk.push(sq.sqrt());
                }
            }
        }
    }
    let n_tot = d_nk.len() / 4;
    let pivot_rows = [0usize, 1, 2, 3];
    let group_c_start = 4 + 32;

    let (lay_leg, rep_leg) = PivotMds::<Layout2d<f64>>::from_distances(&d_nk, n_tot, 4)
        .with_pivot_rows(&pivot_rows)
        .with_target_std(None)
        .with_spectral_policy(PivotMdsSpectralPolicy::LegacyBrandesPich)
        .generate_with_report()
        .unwrap();
    let (lay_gf, _) = PivotMds::<Layout2d<f64>>::from_distances(&d_nk, n_tot, 4)
        .with_pivot_rows(&pivot_rows)
        .with_target_std(None)
        .with_spectral_policy(PivotMdsSpectralPolicy::GhostFreeBrandesPich)
        .generate_with_report()
        .unwrap();
    let (lay_schur, rep_schur) = PivotMds::<Layout2d<f64>>::from_distances(&d_nk, n_tot, 4)
        .with_pivot_rows(&pivot_rows)
        .with_target_std(None)
        .with_spectral_policy(PivotMdsSpectralPolicy::SchurEuclideanWhitened { eps_rel: 1e-6 })
        .generate_with_report()
        .unwrap();

    assert_eq!(rep_leg.selected_rank, 2);
    assert_eq!(rep_schur.selected_rank, 2);
    let group_c_spread = |lay: &Layout2d<f64>| -> f64 {
        (group_c_start..n_tot)
            .map(|i| lay.x()[i].hypot(lay.y()[i]))
            .fold(0.0_f64, f64::max)
    };
    assert!(group_c_spread(&lay_leg) < 1e-2);
    assert!(group_c_spread(&lay_gf) < 1e-2);
    assert!(group_c_spread(&lay_schur) > 1.0);

    // Verify W^T B_PP W = P_D^2 is strictly SPD with eigenvalues in (0, 1].
    let c_mat = double_center_rect(&d_nk, n_tot, 4);
    let ct_c_4 = mat_ct_c(&c_mat, n_tot, 4);
    let d_pp_flat: Vec<f64> = d_pp_sq_4.iter().flatten().copied().collect();
    let sp = build_spectral_projection(
        n_tot,
        4,
        2,
        &ct_c_4,
        Some(&d_pp_flat),
        PivotMdsSpectralPolicy::SchurEuclideanWhitened { eps_rel: 1e-6 },
        Evr2FormulaPolicy::GhostFreeSqrt,
    )
    .unwrap();
    let b_pp_4 = double_center_squared_distances(&d_pp_flat, 4);
    let mut w_b_w = [0.0_f64; 4];
    for p in 0..2 {
        for q in 0..2 {
            let mut acc = 0.0;
            for a in 0..4 {
                for b in 0..4 {
                    acc += sp.proj[a * 2 + p] * b_pp_4[a * 4 + b] * sp.proj[b * 2 + q];
                }
            }
            w_b_w[p * 2 + q] = acc;
        }
    }
    let (wbw_evals, _) = symmetric_eigen_tridiagonal_qr(&w_b_w, 2).unwrap();
    assert!(wbw_evals[0] > 0.0 && wbw_evals[1] <= 1.0 + 1e-9);

    // Part C: Weak positive indefinite mode (0 < pi_k << 1) is smoothly damped by sqrt(pi_k).
    let cos_sq: f64 = (8.0 + 1e-3) / 18.0;
    let sin_sq: f64 = 1.0 - cos_sq;
    let v_weak = [cos_sq.sqrt(), sin_sq.sqrt(), 0.0];
    let mut ct_c_weak = [0.0_f64; 9];
    for a in 0..3 {
        for b in 0..3 {
            ct_c_weak[a * 3 + b] = 100.0 * v_weak[a] * v_weak[b];
        }
    }
    let weak_sp = build_spectral_projection_from_b_pp(
        10,
        3,
        1,
        &ct_c_weak,
        Some(&b_pp_3),
        PivotMdsSpectralPolicy::SchurEuclideanWhitened { eps_rel: 1e-6 },
        Evr2FormulaPolicy::GhostFreeSqrt,
    )
    .unwrap();
    assert_eq!(weak_sp.report.selected_rank, 1);
    let w_norm = weak_sp.proj.iter().map(|&x| x * x).sum::<f64>().sqrt();
    let a1 = 10.0 * cos_sq + 8.0 * sin_sq;
    let q1 = 10.0 * cos_sq - 8.0 * sin_sq;
    let expected_damped = (q1 / a1).sqrt() / a1.sqrt();
    let naive_blowup = 1.0 / q1.sqrt();
    assert!((w_norm - expected_damped).abs() < 1e-10);
    assert!(w_norm < naive_blowup * 1e-3);
}

#[test]
fn test_ghost_free_sqrt_evr2_closer_to_classical_mds_than_legacy_squared() {
    // Anisotropic 3D grid (6 x 4 x 3 = 72 nodes): non-Euclidean L1 graph metric with
    // distinct intrinsic axis spans and genuine negative Gram eigenvalues from 4-cycles.
    let (nx, ny, nz) = (6usize, 4usize, 3usize);
    let n = nx * ny * nz;
    let idx = |x: usize, y: usize, z: usize| -> u32 { ((z * ny + y) * nx + x) as u32 };
    let mut edges = Vec::new();
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let u = idx(x, y, z);
                if x + 1 < nx {
                    edges.push((u, idx(x + 1, y, z)));
                }
                if y + 1 < ny {
                    edges.push((u, idx(x, y + 1, z)));
                }
                if z + 1 < nz {
                    edges.push((u, idx(x, y, z + 1)));
                }
            }
        }
    }
    let graph = Graph::<()>::from_unweighted_edges(n, &edges, false, false).unwrap();

    // Full N x N classical-MDS Gram matrix B = -1/2 J D^(2) J.
    let mut bfs = BfsWorkspace::new(n);
    let mut d_full_sq = vec![0.0_f64; n * n];
    let mut dist_row = vec![u32::MAX; n];
    for u in 0..n {
        bfs.bfs_from_u32(&graph, u, &mut dist_row).unwrap();
        for v in 0..n {
            let d = f64::from(dist_row[v]);
            d_full_sq[u * n + v] = d * d;
        }
    }
    let b_full = double_center_squared_distances(&d_full_sq, n);
    let (mu_asc, _) = symmetric_eigen_tridiagonal_qr(&b_full, n).unwrap();
    let pos_mu: Vec<f64> = mu_asc.iter().rev().copied().filter(|&m| m > 1e-9).collect();
    assert!(
        mu_asc.iter().any(|&m| m < -1e-9),
        "3D grid graph metric must be non-Euclidean"
    );
    let cmds_evr2 = (pos_mu[0] + pos_mu[1]) / pos_mu.iter().sum::<f64>();

    let (_, rep_leg) = PivotMds::<Layout2d<f64>, ()>::new(&graph)
        .with_num_pivots(36)
        .with_seed(42)
        .with_evr2_policy(Evr2FormulaPolicy::LegacySquared)
        .generate_with_report()
        .unwrap();
    let (_, rep_gf) = PivotMds::<Layout2d<f64>, ()>::new(&graph)
        .with_num_pivots(36)
        .with_seed(42)
        .with_evr2_policy(Evr2FormulaPolicy::GhostFreeSqrt)
        .generate_with_report()
        .unwrap();

    assert_eq!(
        rep_leg.embeddability_2d.to_bits(),
        rep_gf.embeddability_2d.to_bits()
    );
    assert_eq!(rep_leg.evr2.to_bits(), rep_leg.embeddability_2d.to_bits());
    assert!(rep_gf.ghost_mode_count > 0);

    let err_leg = (rep_leg.evr2 - cmds_evr2).abs();
    let err_gf = (rep_gf.evr2 - cmds_evr2).abs();
    assert!(
        err_gf < err_leg,
        "GhostFreeSqrt evr2 ({:.4}, err={:.4}) must be closer to classical-MDS evr2 ({:.4}) than LegacySquared ({:.4}, err={:.4})",
        rep_gf.evr2,
        err_gf,
        cmds_evr2,
        rep_leg.evr2,
        err_leg
    );
}

#[test]
fn test_default_config_bit_identical_to_legacy_brandes_pich_reference() {
    let (rows, cols) = (6usize, 5usize);
    let n = rows * cols;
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
    let g = Graph::<()>::from_unweighted_edges(n, &edges, false, false).unwrap();
    let pivots = [0u32, 4, 12, 17, 25, 29];
    let h = pivots.len();

    let mut bfs = BfsWorkspace::new(n);
    let mut d_nk = vec![0.0_f64; n * h];
    let mut dist = vec![u32::MAX; n];
    for (k, &p) in pivots.iter().enumerate() {
        bfs.bfs_from_u32(&g, p as usize, &mut dist).unwrap();
        for i in 0..n {
            d_nk[i * h + k] = f64::from(dist[i]);
        }
    }

    let c_mat = double_center_rect(&d_nk, n, h);
    let ct_c = mat_ct_c(&c_mat, n, h);
    let (evals, evecs) = symmetric_eigen_tridiagonal_qr(&ct_c, h).unwrap();
    let scale = ((n as f64) / (h as f64)).powf(0.25);
    let mut ref_proj = vec![0.0_f64; h * 2];
    for m in 0..2 {
        let eig_idx = h - 1 - m;
        let ev = evals[eig_idx];
        let w = if ev > 1e-10 {
            scale / ev.sqrt().sqrt()
        } else {
            0.0
        };
        for j in 0..h {
            ref_proj[j * 2 + m] = w * evecs[j * h + eig_idx];
        }
    }
    let mut ref_x = vec![0.0_f64; n];
    let mut ref_y = vec![0.0_f64; n];
    for i in 0..n {
        for j in 0..h {
            let cij = c_mat[i * h + j];
            ref_x[i] += cij * ref_proj[j * 2];
            ref_y[i] += cij * ref_proj[j * 2 + 1];
        }
    }

    let (lay_row, rep_row) = PivotMds::<Layout2d<f64>>::from_distances(&d_nk, n, h)
        .with_target_std(None)
        .generate_with_report()
        .unwrap();
    for i in 0..n {
        assert_eq!(lay_row.x()[i].to_bits(), ref_x[i].to_bits());
        assert_eq!(lay_row.y()[i].to_bits(), ref_y[i].to_bits());
    }
    assert_eq!(rep_row.evr2.to_bits(), rep_row.embeddability_2d.to_bits());
    assert_eq!(rep_row.selected_rank, 2);
    assert_eq!(rep_row.ghost_mode_count, 0);

    let (lay_def, rep_def) = PivotMds::<Layout2d<f64>, ()>::new(&g)
        .with_pivots(&pivots)
        .generate_with_report()
        .unwrap();
    let (lay_exp, rep_exp) = PivotMds::<Layout2d<f64>, ()>::new(&g)
        .with_pivots(&pivots)
        .with_spectral_policy(PivotMdsSpectralPolicy::LegacyBrandesPich)
        .with_evr2_policy(Evr2FormulaPolicy::LegacySquared)
        .generate_with_report()
        .unwrap();
    for i in 0..n {
        assert_eq!(lay_def.x()[i].to_bits(), lay_exp.x()[i].to_bits());
        assert_eq!(lay_def.y()[i].to_bits(), lay_exp.y()[i].to_bits());
    }
    assert_eq!(rep_def, rep_exp);
}

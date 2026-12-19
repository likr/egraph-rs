use egraph_core::{Layout3d, LayoutNd};
use egraph_linalg::symmetric_eigen_tridiagonal_qr;

use super::pivot_spectral::build_spectral_projection;
use super::tests_pivot_spectral::{double_center_rect, mat_ct_c};
use super::{Evr2FormulaPolicy, PivotMds, PivotMdsSpectralPolicy};

fn make_euclidean_cloud(n: usize, r: usize, seed: u64) -> Vec<Vec<f64>> {
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    let mut next_unit = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = (state >> 11) as f64 / ((1u64 << 53) as f64);
        2.0 * bits - 1.0
    };
    let mut pts = Vec::with_capacity(n);
    for _ in 0..n {
        let mut p = Vec::with_capacity(r);
        for d in 0..r {
            let axis_scale = 1.0 + 0.35 * ((r - d) as f64);
            p.push(axis_scale * next_unit());
        }
        pts.push(p);
    }
    pts
}

fn euclid_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

fn build_distance_tables(pts: &[Vec<f64>], pivot_rows: &[usize]) -> (Vec<f64>, Vec<f64>) {
    let n = pts.len();
    let h = pivot_rows.len();
    let mut d_nk = vec![0.0_f64; n * h];
    let mut d_kn = vec![0.0_f64; h * n];
    for i in 0..n {
        for (k, &p) in pivot_rows.iter().enumerate() {
            let d = euclid_dist(&pts[i], &pts[p]);
            d_nk[i * h + k] = d;
            d_kn[k * n + i] = d;
        }
    }
    (d_nk, d_kn)
}

fn max_pairwise_dist_error_nd(pts: &[Vec<f64>], layout: &LayoutNd<f64>) -> f64 {
    let n = pts.len();
    let d = layout.dims();
    let coords = layout.coords();
    let mut max_err = 0.0_f64;
    for i in 0..n {
        for j in (i + 1)..n {
            let d_true = euclid_dist(&pts[i], &pts[j]);
            let d_out = euclid_dist(&coords[i * d..(i + 1) * d], &coords[j * d..(j + 1) * d]);
            max_err = max_err.max((d_out - d_true).abs());
        }
    }
    max_err
}

#[test]
fn test_exact_zero_distance_error_on_euclidean_clouds() {
    for &dims in &[2usize, 3, 5] {
        let n = 28;
        let h = dims + 6;
        let pts = make_euclidean_cloud(n, dims, 100 + dims as u64);
        let pivot_rows: Vec<usize> = (0..h).map(|k| k * 2).collect();
        let (d_nk, d_kn) = build_distance_tables(&pts, &pivot_rows);

        for policy in [
            PivotMdsSpectralPolicy::SchurEuclideanWhitened { eps_rel: 1e-6 },
            PivotMdsSpectralPolicy::LandmarkMds,
        ] {
            let (lay_row, rep_row) = PivotMds::<LayoutNd<f64>>::from_distances(&d_nk, n, h)
                .with_dims(dims)
                .with_pivot_rows(&pivot_rows)
                .with_target_std(None)
                .with_spectral_policy(policy)
                .generate_with_report()
                .unwrap();
            let (lay_piv, rep_piv) = PivotMds::<LayoutNd<f64>>::from_pivot_distances(&d_kn, n, h)
                .with_dims(dims)
                .with_pivot_rows(&pivot_rows)
                .with_target_std(None)
                .with_spectral_policy(policy)
                .generate_with_report()
                .unwrap();

            assert_eq!(rep_row.selected_rank, dims);
            assert_eq!(rep_row.ghost_mode_count, 0);
            assert_eq!(rep_piv.selected_rank, dims);

            let err_row = max_pairwise_dist_error_nd(&pts, &lay_row);
            let err_piv = max_pairwise_dist_error_nd(&pts, &lay_piv);
            assert!(
                err_row < 1e-9,
                "dims={dims} policy={policy:?} row-major max distance err={err_row:e}"
            );
            assert!(
                err_piv < 1e-9,
                "dims={dims} policy={policy:?} pivot-major max distance err={err_piv:e}"
            );
            for (&a, &b) in lay_row.coords().iter().zip(lay_piv.coords().iter()) {
                assert!((a - b).abs() < 1e-11);
            }
        }
    }
}

#[test]
fn test_orthogonal_projection_qtq_equals_identity_when_rank_exceeds_dims() {
    let n = 36;
    let r = 6;
    let h = 12;
    let pts = make_euclidean_cloud(n, r, 777);
    let pivot_rows: Vec<usize> = (0..h).map(|k| k * 3).collect();
    let (d_nk, _) = build_distance_tables(&pts, &pivot_rows);

    let mut p_mean = vec![0.0_f64; r];
    for &p in &pivot_rows {
        for d in 0..r {
            p_mean[d] += pts[p][d] / (h as f64);
        }
    }
    let y_piv: Vec<Vec<f64>> = pivot_rows
        .iter()
        .map(|&p| (0..r).map(|d| pts[p][d] - p_mean[d]).collect())
        .collect();

    let mut x_mean = vec![0.0_f64; r];
    for pt in &pts {
        for d in 0..r {
            x_mean[d] += pt[d] / (n as f64);
        }
    }
    let x_hat: Vec<Vec<f64>> = pts
        .iter()
        .map(|pt| (0..r).map(|d| pt[d] - x_mean[d]).collect())
        .collect();

    let c_mat = double_center_rect(&d_nk, n, h);
    let ct_c = mat_ct_c(&c_mat, n, h);
    let mut d_pp_sq = vec![0.0_f64; h * h];
    for (a, &pa) in pivot_rows.iter().enumerate() {
        for b in 0..h {
            let d = d_nk[pa * h + b];
            d_pp_sq[a * h + b] = d * d;
        }
    }

    for &dims in &[2usize, 3] {
        for policy in [
            PivotMdsSpectralPolicy::SchurEuclideanWhitened { eps_rel: 1e-6 },
            PivotMdsSpectralPolicy::LandmarkMds,
        ] {
            let sp = build_spectral_projection(
                n,
                h,
                dims,
                &ct_c,
                Some(&d_pp_sq),
                policy,
                Evr2FormulaPolicy::GhostFreeSqrt,
            )
            .unwrap();
            assert_eq!(sp.report.selected_rank, dims);
            assert_eq!(sp.report.ghost_mode_count, 0);

            // Q = Y^T W (r x dims), verify Q^T Q = I_dims.
            let mut q_mat = vec![0.0_f64; r * dims];
            for c_idx in 0..r {
                for m in 0..dims {
                    q_mat[c_idx * dims + m] = (0..h)
                        .map(|j| y_piv[j][c_idx] * sp.proj[j * dims + m])
                        .sum();
                }
            }
            for m1 in 0..dims {
                for m2 in 0..dims {
                    let dot_val: f64 = (0..r)
                        .map(|c_idx| q_mat[c_idx * dims + m1] * q_mat[c_idx * dims + m2])
                        .sum();
                    let expected = if m1 == m2 { 1.0 } else { 0.0 };
                    assert!(
                        (dot_val - expected).abs() < 1e-10,
                        "dims={dims} policy={policy:?} (Q^T Q)[{m1},{m2}] = {dot_val}"
                    );
                }
            }

            // End-to-end PivotMds output matches X_hat * Q exactly.
            let (lay, _) = PivotMds::<LayoutNd<f64>>::from_distances(&d_nk, n, h)
                .with_dims(dims)
                .with_pivot_rows(&pivot_rows)
                .with_target_std(None)
                .with_spectral_policy(policy)
                .generate_with_report()
                .unwrap();
            for (i, x_row) in x_hat.iter().enumerate() {
                for m in 0..dims {
                    let expected: f64 = (0..r)
                        .map(|c_idx| x_row[c_idx] * q_mat[c_idx * dims + m])
                        .sum();
                    let got = lay.coords()[i * dims + m];
                    assert!((got - expected).abs() < 1e-10);
                }
            }
        }
    }
}

#[test]
fn test_no_rank_collapse_at_dims_2_3_8_on_euclidean_clouds() {
    for &(dims, r) in &[(2usize, 2usize), (2, 5), (3, 3), (3, 6), (8, 8), (8, 10)] {
        let n = 40;
        let h = r + 6;
        let pts = make_euclidean_cloud(n, r, 900 + (dims * 17 + r) as u64);
        let pivot_rows: Vec<usize> = (0..h).collect();
        let (d_nk, _) = build_distance_tables(&pts, &pivot_rows);

        let (lay, rep) = PivotMds::<LayoutNd<f64>>::from_distances(&d_nk, n, h)
            .with_dims(dims)
            .with_pivot_rows(&pivot_rows)
            .with_target_std(None)
            .with_spectral_policy(PivotMdsSpectralPolicy::SchurEuclideanWhitened { eps_rel: 1e-6 })
            .generate_with_report()
            .unwrap();
        assert_eq!(rep.selected_rank, dims);
        assert_eq!(rep.ghost_mode_count, 0);

        let coords = lay.coords();
        let mut cov = vec![0.0_f64; dims * dims];
        for i in 0..n {
            for a in 0..dims {
                for b in a..dims {
                    cov[a * dims + b] += coords[i * dims + a] * coords[i * dims + b];
                }
            }
        }
        for a in 0..dims {
            for b in 0..a {
                cov[a * dims + b] = cov[b * dims + a];
            }
        }
        let (cov_evals, _) = symmetric_eigen_tridiagonal_qr(&cov, dims).unwrap();
        assert!(
            cov_evals[0] > 1e-2,
            "dims={dims} r={r} suffered rank collapse: min cov eval = {:e}",
            cov_evals[0]
        );
        if r == dims {
            assert!(max_pairwise_dist_error_nd(&pts, &lay) < 1e-9);
        }
    }

    let pts3 = make_euclidean_cloud(24, 3, 314);
    let piv3: Vec<usize> = (0..8).collect();
    let (d_nk3, _) = build_distance_tables(&pts3, &piv3);
    let (lay3, rep3) = PivotMds::<Layout3d<f64>>::from_distances(&d_nk3, 24, 8)
        .with_pivot_rows(&piv3)
        .with_target_std(None)
        .with_spectral_policy(PivotMdsSpectralPolicy::SchurEuclideanWhitened { eps_rel: 1e-6 })
        .generate_with_report()
        .unwrap();
    assert_eq!(rep3.selected_rank, 3);
    for i in 0..24 {
        for j in (i + 1)..24 {
            let d_true = euclid_dist(&pts3[i], &pts3[j]);
            let dx = lay3.x()[i] - lay3.x()[j];
            let dy = lay3.y()[i] - lay3.y()[j];
            let dz = lay3.z()[i] - lay3.z()[j];
            assert!(((dx * dx + dy * dy + dz * dz).sqrt() - d_true).abs() < 1e-9);
        }
    }
}

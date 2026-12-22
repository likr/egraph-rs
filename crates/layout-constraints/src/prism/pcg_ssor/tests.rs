use super::super::pcg::SparsePcgWorkspace;

#[test]
fn amg_vcycle_maintains_constant_iterations_across_multi_cluster_stiffness_b() {
    // 4 clusters of 6 nodes each (24 nodes): dense intra-cluster overlap stiffness B
    // vs unit inter-cluster springs. Plain SSOR degrades as Theta(B); AMG stays O(1).
    let n = 24usize;
    let clusters = 4usize;
    let csize = 6usize;

    let mut iter_counts = Vec::new();
    for b_val in [10.0_f64, 100.0_f64, 1000.0_f64] {
        let mut diag = vec![1e-6_f64; n]; // tiny grounding for non-trivial SPD
        let mut l_rows: Vec<Vec<(u32, f64)>> = vec![Vec::new(); n];
        let mut u_rows: Vec<Vec<(u32, f64)>> = vec![Vec::new(); n];

        // Intra-cluster heavy edges (weight B).
        for c in 0..clusters {
            let base = c * csize;
            for i in 0..csize {
                for j in (i + 1)..csize {
                    let u = base + i;
                    let v = base + j;
                    diag[u] += b_val;
                    diag[v] += b_val;
                    u_rows[u].push((v as u32, -b_val));
                    l_rows[v].push((u as u32, -b_val));
                }
            }
        }
        // Inter-cluster weak bridge chain (weight 1.0).
        for c in 0..(clusters - 1) {
            let u = c * csize;
            let v = (c + 1) * csize;
            diag[u] += 1.0;
            diag[v] += 1.0;
            u_rows[u].push((v as u32, -1.0));
            l_rows[v].push((u as u32, -1.0));
        }

        let mut l_indptr = vec![0u32; n + 1];
        let mut u_indptr = vec![0u32; n + 1];
        let mut l_indices = Vec::new();
        let mut l_values = Vec::new();
        let mut u_indices = Vec::new();
        let mut u_values = Vec::new();
        for i in 0..n {
            for &(j, v) in &l_rows[i] {
                l_indices.push(j);
                l_values.push(v);
            }
            for &(j, v) in &u_rows[i] {
                u_indices.push(j);
                u_values.push(v);
            }
            l_indptr[i + 1] = l_indices.len() as u32;
            u_indptr[i + 1] = u_indices.len() as u32;
        }
        let diag_inv: Vec<f64> = diag.iter().map(|&d| 1.0 / d).collect();
        let bx: Vec<f64> = (0..n).map(|i| ((i as f64) + 1.0).sin()).collect();
        let by: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.7).cos()).collect();
        let mut x = vec![0.0_f64; n];
        let mut y = vec![0.0_f64; n];
        let mut pcg = SparsePcgWorkspace::new(n);

        let iters = pcg
            .solve_ldu_2rhs_ssor(
                &diag, &diag_inv, &l_indptr, &l_indices, &l_values, &u_indptr, &u_indices,
                &u_values, &bx, &by, &mut x, &mut y, 1e-8, 200, 1.0,
            )
            .unwrap();
        iter_counts.push((b_val, iters));
        assert!(
            iters <= 25,
            "AMG-PCG should stay O(1) at B={b_val}, got {iters} iters"
        );

        // Verify actual residual norm <= 1e-7 * ||b||.
        let mut res_sq = 0.0_f64;
        let mut b_sq = 0.0_f64;
        for i in 0..n {
            let mut ax = diag[i] * x[i];
            for pos in l_indptr[i] as usize..l_indptr[i + 1] as usize {
                ax += l_values[pos] * x[l_indices[pos] as usize];
            }
            for pos in u_indptr[i] as usize..u_indptr[i + 1] as usize {
                ax += u_values[pos] * x[u_indices[pos] as usize];
            }
            let r = bx[i] - ax;
            res_sq += r * r;
            b_sq += bx[i] * bx[i];
        }
        assert!(res_sq.sqrt() <= 1e-7 * b_sq.sqrt());
    }
}

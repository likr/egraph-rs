use egraph_core::{CoreError, CoreResult, DeterministicRng, EdgeWeight, Graph};

use crate::csr_matrix::symmetric_normalized_laplacian;
use crate::operator::LinearOperator;

pub use super::davidson_config::GeneralizedDavidsonEigen;
use super::jacobi::symmetric_eigen_jacobi;
use super::laplacian_eigen::{EigenResult, build_trivial_nullspace_unit};
use super::subspace::{fill_random_unit_orthogonal_buf, norm_slice};

impl GeneralizedDavidsonEigen {
    /// Computes the `k` smallest eigenpairs of a symmetric operator `op` using preconditioner
    /// `precond` (both invoked via [`LinearOperator::apply_block`]), optionally deflating a
    /// known unit eigenvector `deflate_unit`.
    ///
    /// Returns `(eigenvalues_asc, row_major_vectors, outer_iterations)` where `vectors` has
    /// shape `(op.dim(), k)`.
    pub fn smallest_eigenpairs_preconditioned<A, P>(
        &self,
        op: &mut A,
        precond: &mut P,
        k: usize,
        deflate_unit: Option<&[f64]>,
    ) -> CoreResult<(Vec<f64>, Vec<f64>, usize)>
    where
        A: LinearOperator<f64> + ?Sized,
        P: LinearOperator<f64> + ?Sized,
    {
        self.validate()?;
        let n = op.dim();
        if precond.dim() != n {
            return Err(CoreError::dimension_mismatch(
                n,
                precond.dim(),
                "GeneralizedDavidsonEigen::precond",
            ));
        }
        if let Some(v0) = deflate_unit {
            if v0.len() != n {
                return Err(CoreError::dimension_mismatch(
                    n,
                    v0.len(),
                    "GeneralizedDavidsonEigen::deflate_unit",
                ));
            }
            if v0.iter().any(|x| !x.is_finite()) {
                return Err(CoreError::non_finite(
                    "GeneralizedDavidsonEigen::deflate_unit",
                ));
            }
            let nrm = norm_slice(v0);
            if !nrm.is_finite() || (nrm - 1.0).abs() > 1e-6 {
                return Err(CoreError::invalid_input(format!(
                    "GeneralizedDavidsonEigen::deflate_unit must have unit Euclidean norm, got {nrm}"
                )));
            }
        }
        let max_dim = if deflate_unit.is_some() {
            n.saturating_sub(1)
        } else {
            n
        };
        if k == 0 {
            return Err(CoreError::invalid_input("k must be >= 1"));
        }
        if k > max_dim {
            return Err(CoreError::invalid_input(format!(
                "requested k={k} exceeds available search dimension {max_dim}"
            )));
        }

        let default_sub = (k * 4 + 16).min((k * 2 + 16).max(64)).max(36);
        let max_subspace = self
            .subspace_dim
            .unwrap_or(default_sub)
            .max(k + 1)
            .min(max_dim);
        let block_width = self.block_size.unwrap_or(8);
        let init_block = (k + 4).max(block_width).min(max_subspace).max(k);
        let expand_cap = block_width.min(max_subspace.saturating_sub(k).max(1));

        // Seed initial smooth low-frequency block by filtering random deflated vectors with `precond`.
        let mut rng = DeterministicRng::from_seed_u64(self.seed);
        let mut seed_rhs: Vec<Vec<f64>> = Vec::with_capacity(init_block);
        for _ in 0..init_block {
            let mut col: Vec<f64> = (0..n).map(|_| rng.next_f64() * 2.0 - 1.0).collect();
            if let Some(v0) = deflate_unit {
                let d0 = dot_slice(&col, v0);
                for (c, &u) in col.iter_mut().zip(v0.iter()) {
                    *c -= d0 * u;
                }
            }
            let nrm = norm_slice(&col);
            if nrm > 1e-14 {
                let inv = 1.0 / nrm;
                for c in &mut col {
                    *c *= inv;
                }
            }
            seed_rhs.push(col);
        }

        let mut init_filtered: Vec<Vec<f64>> = (0..init_block).map(|_| vec![0.0_f64; n]).collect();
        apply_block_vecs(
            precond,
            &seed_rhs,
            &mut init_filtered,
            "GeneralizedDavidsonEigen::precond",
        )?;

        let mut v_basis: Vec<Vec<f64>> = Vec::with_capacity(max_subspace);
        for mut col in init_filtered {
            if project_and_normalize(&mut col, deflate_unit, &v_basis) {
                v_basis.push(col);
            }
        }
        if v_basis.is_empty() {
            return Err(CoreError::numerical_breakdown(
                "GeneralizedDavidsonEigen: initial preconditioned subspace collapsed to zero rank",
            ));
        }

        // Guarantee at least `k` linearly independent starting vectors if `precond` was rank-deficient.
        if v_basis.len() < k {
            for mut col in seed_rhs {
                if v_basis.len() >= k {
                    break;
                }
                if project_and_normalize(&mut col, deflate_unit, &v_basis) {
                    v_basis.push(col);
                }
            }
            while v_basis.len() < k {
                let flat_v: Vec<f64> = v_basis.iter().flat_map(|c| c.iter().copied()).collect();
                let mut tmp = vec![0.0_f64; n];
                if !fill_random_unit_orthogonal_buf(
                    &flat_v,
                    v_basis.len(),
                    &[],
                    0,
                    deflate_unit,
                    n,
                    &mut tmp,
                    &mut rng,
                ) {
                    return Err(CoreError::numerical_breakdown(
                        "GeneralizedDavidsonEigen: failed to construct k orthogonal basis vectors",
                    ));
                }
                v_basis.push(tmp);
            }
        }

        let mut w_basis: Vec<Vec<f64>> = (0..v_basis.len()).map(|_| vec![0.0_f64; n]).collect();
        apply_block_vecs(op, &v_basis, &mut w_basis, "GeneralizedDavidsonEigen::op")?;

        let mut best_lambdas = vec![0.0_f64; k];
        let mut best_u: Vec<Vec<f64>> = (0..k).map(|_| vec![0.0_f64; n]).collect();
        let mut executed_iters = 0usize;

        for outer in 0..self.max_iters {
            executed_iters = outer + 1;
            let m = v_basis.len();

            // 1. Assemble exact symmetric Rayleigh-Ritz matrix H = V^T W (m x m).
            let mut h_mat = vec![0.0_f64; m * m];
            for a in 0..m {
                for b in a..m {
                    let dot = dot_slice(&v_basis[a], &w_basis[b]);
                    h_mat[a * m + b] = dot;
                    h_mat[b * m + a] = dot;
                }
            }
            let (evals, evecs) = symmetric_eigen_jacobi(&h_mat, m, 150, 1e-14)?;

            // 2. Form Ritz vectors u_j = V z_j and exact residuals r_j = W z_j - eval_j u_j.
            let eval_count = (k + 4).min(m);
            let mut ritz_rel = Vec::with_capacity(eval_count);
            let mut ritz_res: Vec<Vec<f64>> = Vec::with_capacity(eval_count);
            for j in 0..eval_count {
                let lam = evals[j];
                let mut u = vec![0.0_f64; n];
                let mut r = vec![0.0_f64; n];
                for a in 0..m {
                    let z = evecs[a * m + j];
                    if z != 0.0 {
                        let va = &v_basis[a];
                        let wa = &w_basis[a];
                        for i in 0..n {
                            u[i] += z * va[i];
                            r[i] += z * wa[i];
                        }
                    }
                }
                let mut sq = 0.0_f64;
                for i in 0..n {
                    let diff = r[i] - lam * u[i];
                    r[i] = diff;
                    sq += diff * diff;
                }
                let rel_res = sq.sqrt() / lam.abs().max(self.rel_scale_floor);
                if j < k {
                    best_lambdas[j] = lam;
                    best_u[j] = u;
                }
                ritz_rel.push(rel_res);
                ritz_res.push(r);
            }

            // 3. Relative residual convergence check across target modes 0..k.
            let mut unconverged: Vec<usize> = (0..k).filter(|&j| ritz_rel[j] > self.tol).collect();
            if unconverged.is_empty() || m == max_dim || outer + 1 == self.max_iters {
                break;
            }

            // Pad unconverged block with guard modes to separate near-degenerate boundary eigenvalues.
            let target_block = expand_cap.min(eval_count);
            if unconverged.len() < target_block {
                for (j, &rel) in ritz_rel.iter().enumerate().take(eval_count).skip(k) {
                    if unconverged.len() >= target_block {
                        break;
                    }
                    if rel > self.tol {
                        unconverged.push(j);
                    }
                }
            }
            unconverged.truncate(expand_cap);

            // 4. Unit-normalize selected residuals for preconditioning.
            let mut norm_res_cols: Vec<Vec<f64>> = Vec::with_capacity(unconverged.len());
            for &j in &unconverged {
                let mut r = std::mem::take(&mut ritz_res[j]);
                let rn = norm_slice(&r);
                if rn.is_finite() && rn > 1e-15 {
                    let inv = 1.0 / rn;
                    for v in &mut r {
                        *v *= inv;
                    }
                    norm_res_cols.push(r);
                }
            }
            if norm_res_cols.is_empty() {
                break;
            }

            // 5. Thick restart whenever basis expansion would exceed `max_subspace`.
            if v_basis.len() + norm_res_cols.len() > max_subspace {
                let keep_m = (k + 6)
                    .min(m)
                    .min(max_subspace.saturating_sub(norm_res_cols.len()).max(k));
                let mut new_v = Vec::with_capacity(max_subspace);
                let mut new_w = Vec::with_capacity(max_subspace);
                for j in 0..keep_m {
                    let mut nv = vec![0.0_f64; n];
                    let mut nw = vec![0.0_f64; n];
                    for a in 0..m {
                        let z = evecs[a * m + j];
                        if z != 0.0 {
                            let va = &v_basis[a];
                            let wa = &w_basis[a];
                            for i in 0..n {
                                nv[i] += z * va[i];
                                nw[i] += z * wa[i];
                            }
                        }
                    }
                    new_v.push(nv);
                    new_w.push(nw);
                }
                v_basis = new_v;
                w_basis = new_w;
            }

            // 6. Precondition selected residuals as a single block.
            let mut corr_cols: Vec<Vec<f64>> =
                (0..norm_res_cols.len()).map(|_| vec![0.0_f64; n]).collect();
            apply_block_vecs(
                precond,
                &norm_res_cols,
                &mut corr_cols,
                "GeneralizedDavidsonEigen::precond",
            )?;

            // 7. Orthogonalize corrections against `deflate_unit` and `v_basis`.
            let mut accepted_v: Vec<Vec<f64>> = Vec::with_capacity(corr_cols.len());
            for mut col in corr_cols {
                if v_basis.len() >= max_subspace {
                    break;
                }
                if project_and_normalize(&mut col, deflate_unit, &v_basis) {
                    accepted_v.push(col.clone());
                    v_basis.push(col);
                }
            }
            if accepted_v.is_empty() {
                break;
            }

            // 8. Compute W_new = A * V_new in a single block call and append to `w_basis`.
            let mut new_w: Vec<Vec<f64>> =
                (0..accepted_v.len()).map(|_| vec![0.0_f64; n]).collect();
            apply_block_vecs(op, &accepted_v, &mut new_w, "GeneralizedDavidsonEigen::op")?;
            w_basis.extend(new_w);
        }

        // Pack row-major (n, k) orthonormalized eigenvectors.
        let mut vectors = vec![0.0_f64; n * k];
        for j in 0..k {
            let nrm = norm_slice(&best_u[j]);
            let inv = if nrm > 1e-14 { 1.0 / nrm } else { 1.0 };
            for i in 0..n {
                vectors[i * k + j] = best_u[j][i] * inv;
            }
        }

        Ok((best_lambdas, vectors, executed_iters))
    }
}

/// Canonicalizes the sign of each eigenvector column in a row-major `(num_nodes, num_modes)`
/// matrix `vectors` (`vectors[i * num_modes + m]`) so the largest-magnitude entry (breaking ties
/// by the smallest node index) is positive.
pub fn canonicalize_eigenpair_signs(
    vectors: &mut [f64],
    num_nodes: usize,
    num_modes: usize,
) -> CoreResult<()> {
    let expected_len = num_nodes.checked_mul(num_modes).ok_or_else(|| {
        CoreError::invalid_input("canonicalize_eigenpair_signs matrix size overflow")
    })?;
    if vectors.len() != expected_len {
        return Err(CoreError::dimension_mismatch(
            expected_len,
            vectors.len(),
            "canonicalize_eigenpair_signs::vectors",
        ));
    }
    if vectors.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::non_finite(
            "canonicalize_eigenpair_signs::vectors",
        ));
    }

    for m in 0..num_modes {
        let mut max_abs = -1.0_f64;
        let mut i_max = 0usize;
        for i in 0..num_nodes {
            let abs_val = vectors[i * num_modes + m].abs();
            if abs_val > max_abs {
                max_abs = abs_val;
                i_max = i;
            }
        }
        if max_abs > 0.0 && vectors[i_max * num_modes + m] < 0.0 {
            for i in 0..num_nodes {
                vectors[i * num_modes + m] = -vectors[i * num_modes + m];
            }
        }
    }
    Ok(())
}

/// Computes the smallest `n_modes` nontrivial eigenpairs of $L_{\mathrm{sym}} = I - D^{-1/2} A D^{-1/2}$
/// via preconditioned block [`GeneralizedDavidsonEigen`] using caller-supplied symmetric operator
/// `op`, preconditioner `precond`, and precomputed inverse square-root degree vector `inv_sqrt_deg`,
/// explicitly deflating $v_0 = D^{1/2}\mathbf{1}$ and canonicalizing eigenvector signs.
pub fn smallest_sym_laplacian_eigenpairs_with_ops<W, A, P>(
    graph: &Graph<W>,
    op: &mut A,
    precond: &mut P,
    inv_sqrt_deg: Vec<f64>,
    n_modes: usize,
    config: &GeneralizedDavidsonEigen,
) -> CoreResult<EigenResult>
where
    W: EdgeWeight,
    A: LinearOperator<f64> + ?Sized,
    P: LinearOperator<f64> + ?Sized,
{
    if n_modes == 0 {
        return Err(CoreError::invalid_input("n_modes must be >= 1"));
    }
    config.validate()?;

    let n = graph.num_nodes();
    if op.dim() != n {
        return Err(CoreError::dimension_mismatch(
            n,
            op.dim(),
            "smallest_sym_laplacian_eigenpairs_with_ops::op",
        ));
    }
    if precond.dim() != n {
        return Err(CoreError::dimension_mismatch(
            n,
            precond.dim(),
            "smallest_sym_laplacian_eigenpairs_with_ops::precond",
        ));
    }
    if inv_sqrt_deg.len() != n {
        return Err(CoreError::dimension_mismatch(
            n,
            inv_sqrt_deg.len(),
            "smallest_sym_laplacian_eigenpairs_with_ops::inv_sqrt_deg",
        ));
    }

    let v0_opt = build_trivial_nullspace_unit(&inv_sqrt_deg)?;
    if n <= 1 {
        return Ok(EigenResult {
            lambdas: Vec::new(),
            vectors: Vec::new(),
            inv_sqrt_deg,
            num_nodes: n,
            num_modes: 0,
            used_dense_fallback: false,
            iterations: 0,
        });
    }

    let actual_modes = n_modes.min(n - 1);
    if v0_opt.is_none() {
        // Edgeless graph: L_sym = I, so every unit coordinate vector has exact eigenvalue 1.0.
        let mut vectors = vec![0.0_f64; n * actual_modes];
        for m in 0..actual_modes {
            vectors[m * actual_modes + m] = 1.0;
        }
        canonicalize_eigenpair_signs(&mut vectors, n, actual_modes)?;
        return Ok(EigenResult {
            lambdas: vec![1.0_f64; actual_modes],
            vectors,
            inv_sqrt_deg,
            num_nodes: n,
            num_modes: actual_modes,
            used_dense_fallback: false,
            iterations: 0,
        });
    }

    let (raw_lambdas, mut vectors, iterations) =
        config.smallest_eigenpairs_preconditioned(op, precond, actual_modes, v0_opt.as_deref())?;
    let lambdas: Vec<f64> = raw_lambdas.into_iter().map(|lam| lam.max(0.0)).collect();
    canonicalize_eigenpair_signs(&mut vectors, n, actual_modes)?;

    Ok(EigenResult {
        lambdas,
        vectors,
        inv_sqrt_deg,
        num_nodes: n,
        num_modes: actual_modes,
        used_dense_fallback: false,
        iterations,
    })
}

/// Computes the smallest `n_modes` nontrivial eigenpairs of $L_{\mathrm{sym}} = I - D^{-1/2} A D^{-1/2}$
/// via preconditioned block [`GeneralizedDavidsonEigen`], explicitly deflating $v_0 = D^{1/2}\mathbf{1}$.
///
/// Any [`LinearOperator<f64>`] preconditioner (such as a single V-cycle `AmgPcgSolver`, an
/// inexact `AmgPcgInverseOperator`, or an external parallel `apply_block` preconditioner) can be
/// supplied directly without coupling `egraph-linalg` to linear-solver crates.
pub fn smallest_sym_laplacian_eigenpairs_preconditioned<W, P>(
    graph: &Graph<W>,
    precond: &mut P,
    n_modes: usize,
    config: &GeneralizedDavidsonEigen,
) -> CoreResult<EigenResult>
where
    W: EdgeWeight,
    P: LinearOperator<f64> + ?Sized,
{
    if n_modes == 0 {
        return Err(CoreError::invalid_input("n_modes must be >= 1"));
    }
    config.validate()?;

    let n = graph.num_nodes();
    if precond.dim() != n {
        return Err(CoreError::dimension_mismatch(
            n,
            precond.dim(),
            "smallest_sym_laplacian_eigenpairs_preconditioned::precond",
        ));
    }

    let (l_sym, inv_sqrt_deg) = symmetric_normalized_laplacian(graph);
    let mut l_sym_ref = &l_sym;
    smallest_sym_laplacian_eigenpairs_with_ops(
        graph,
        &mut l_sym_ref,
        precond,
        inv_sqrt_deg,
        n_modes,
        config,
    )
}

#[inline]
fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn apply_block_vecs<O: LinearOperator<f64> + ?Sized>(
    op: &mut O,
    xs: &[Vec<f64>],
    ys: &mut [Vec<f64>],
    ctx: &'static str,
) -> CoreResult<()> {
    let x_refs: Vec<&[f64]> = xs.iter().map(Vec::as_slice).collect();
    let mut y_refs: Vec<&mut [f64]> = ys.iter_mut().map(Vec::as_mut_slice).collect();
    op.apply_block(&x_refs, &mut y_refs)?;
    for col in ys.iter() {
        if col.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::non_finite(ctx));
        }
    }
    Ok(())
}

fn project_and_normalize(
    col: &mut [f64],
    deflate_unit: Option<&[f64]>,
    basis: &[Vec<f64>],
) -> bool {
    for _pass in 0..2 {
        if let Some(v0) = deflate_unit {
            let dot0 = dot_slice(col, v0);
            if dot0 != 0.0 {
                for (c, &u) in col.iter_mut().zip(v0.iter()) {
                    *c -= dot0 * u;
                }
            }
        }
        for b in basis {
            let dot = dot_slice(col, b);
            if dot != 0.0 {
                for (c, &bv) in col.iter_mut().zip(b.iter()) {
                    *c -= dot * bv;
                }
            }
        }
    }
    let nrm = norm_slice(col);
    if !nrm.is_finite() || nrm <= 1e-12 {
        return false;
    }
    let inv = 1.0 / nrm;
    for v in col.iter_mut() {
        *v *= inv;
    }
    true
}

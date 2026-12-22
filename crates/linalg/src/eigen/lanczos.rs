use egraph_core::{CoreError, CoreResult, DeterministicRng};

use crate::csr_matrix::estimate_lambda_max_operator;
use crate::operator::{FnOperator, LinearOperator, ShiftedOperator};

use super::jacobi::symmetric_eigen_jacobi;
pub use super::lanczos_config::LanczosEigen;
use super::subspace::{SubspaceEigen, fill_random_unit_orthogonal_buf, norm_slice};

impl LanczosEigen {
    fn validate_params(&self, n: usize, k: usize) -> CoreResult<()> {
        if k == 0 {
            return Err(CoreError::invalid_input("k must be >= 1"));
        }
        if k > n {
            return Err(CoreError::invalid_input(format!(
                "requested k={k} exceeds matrix dimension n={n}"
            )));
        }
        self.validate()
    }

    /// Computes the `k` largest eigenpairs of a symmetric [`LinearOperator<f64>`],
    /// returning `(eigenvalues_desc, row_major_vectors)` with `vectors` shape `(op.dim(), k)`.
    pub fn largest_eigenpairs_operator<O: LinearOperator<f64> + ?Sized>(
        &self,
        op: &mut O,
        k: usize,
    ) -> CoreResult<(Vec<f64>, Vec<f64>)> {
        let (lambdas, vectors, _) = self.largest_eigenpairs_operator_with_iters(op, k)?;
        Ok((lambdas, vectors))
    }

    /// Computes the `k` smallest eigenpairs of a symmetric [`LinearOperator<f64>`] via the
    /// shifted operator $M v = \sigma v - A v$, returning `(eigenvalues_asc, row_major_vectors)`.
    ///
    /// When `shift` is `Some(s)`, uses $\sigma = s$ directly (requiring $\sigma > \lambda_{\max}(A)$
    /// for optimal convergence). When `shift` is `None`, estimates an upper spectral bound via
    /// [`estimate_lambda_max_operator`].
    pub fn smallest_eigenpairs_operator<O: LinearOperator<f64> + ?Sized>(
        &self,
        op: &mut O,
        k: usize,
        shift: Option<f64>,
    ) -> CoreResult<(Vec<f64>, Vec<f64>)> {
        let (lambdas, vectors, _) = self.smallest_eigenpairs_operator_with_iters(op, k, shift)?;
        Ok((lambdas, vectors))
    }

    pub(crate) fn smallest_eigenpairs_operator_with_iters<O: LinearOperator<f64> + ?Sized>(
        &self,
        op: &mut O,
        k: usize,
        shift: Option<f64>,
    ) -> CoreResult<(Vec<f64>, Vec<f64>, usize)> {
        self.smallest_eigenpairs_operator_deflated_basis(op, k, shift, &[])
    }

    pub(crate) fn smallest_eigenpairs_operator_deflated_basis<O: LinearOperator<f64> + ?Sized>(
        &self,
        op: &mut O,
        k: usize,
        shift: Option<f64>,
        deflate_basis: &[Vec<f64>],
    ) -> CoreResult<(Vec<f64>, Vec<f64>, usize)> {
        let n = op.dim();
        let max_dim = n.saturating_sub(deflate_basis.len());
        self.validate_params(max_dim, k)?;
        let eff_shift = match shift {
            Some(s) => {
                if !s.is_finite() {
                    return Err(CoreError::non_finite(
                        "LanczosEigen::smallest_eigenpairs_operator::shift",
                    ));
                }
                s
            }
            None => {
                let bound = estimate_lambda_max_operator(op, 16.min(n).max(1), 1.25, self.seed)?;
                if bound == 0.0 { 1.0 } else { bound + 0.5 }
            }
        };
        let mut shifted = ShiftedOperator::new(op, eff_shift);
        let (mu_desc, vectors, iters) = if deflate_basis.is_empty() {
            self.largest_eigenpairs_operator_internal(&mut shifted, k, &[], Some(eff_shift))?
        } else {
            let mut deflated = MultiDeflatedOperator::new(&mut shifted, deflate_basis);
            self.largest_eigenpairs_operator_internal(
                &mut deflated,
                k,
                deflate_basis,
                Some(eff_shift),
            )?
        };
        let lambdas_asc: Vec<f64> = mu_desc.into_iter().map(|mu| eff_shift - mu).collect();
        Ok((lambdas_asc, vectors, iters))
    }

    /// Computes the `k` largest eigenpairs of an $n \times n$ symmetric linear operator `matvec`
    /// returning `(eigenvalues_desc, row_major_vectors)` with `vectors` shape `(n, k)`.
    pub fn largest_eigenpairs<F>(
        &self,
        n: usize,
        k: usize,
        matvec: F,
    ) -> CoreResult<(Vec<f64>, Vec<f64>)>
    where
        F: FnMut(&[f64], &mut [f64]) -> CoreResult<()>,
    {
        let mut op = FnOperator::new(n, matvec);
        self.largest_eigenpairs_operator(&mut op, k)
    }

    pub(crate) fn largest_eigenpairs_operator_with_iters<O: LinearOperator<f64> + ?Sized>(
        &self,
        op: &mut O,
        k: usize,
    ) -> CoreResult<(Vec<f64>, Vec<f64>, usize)> {
        self.largest_eigenpairs_operator_internal(op, k, &[], None)
    }

    pub(crate) fn largest_eigenpairs_operator_deflated<O: LinearOperator<f64> + ?Sized>(
        &self,
        op: &mut O,
        k: usize,
        deflate_unit: Option<&[f64]>,
    ) -> CoreResult<(Vec<f64>, Vec<f64>, usize)> {
        let n = op.dim();
        if let Some(v0) = deflate_unit {
            if v0.len() != n {
                return Err(CoreError::dimension_mismatch(
                    n,
                    v0.len(),
                    "LanczosEigen::deflate_unit",
                ));
            }
            let basis = [v0.to_vec()];
            self.largest_eigenpairs_operator_internal(op, k, &basis, None)
        } else {
            self.largest_eigenpairs_operator_internal(op, k, &[], None)
        }
    }

    fn largest_eigenpairs_operator_internal<O: LinearOperator<f64> + ?Sized>(
        &self,
        op: &mut O,
        k: usize,
        deflate_basis: &[Vec<f64>],
        shift_for_scale: Option<f64>,
    ) -> CoreResult<(Vec<f64>, Vec<f64>, usize)> {
        let n = op.dim();
        for v0 in deflate_basis {
            if v0.len() != n {
                return Err(CoreError::dimension_mismatch(
                    n,
                    v0.len(),
                    "LanczosEigen::deflate_basis",
                ));
            }
        }
        let max_dim = n.saturating_sub(deflate_basis.len());
        self.validate_params(max_dim, k)?;

        let b = if k == 1 || max_dim <= 64 {
            1
        } else {
            4.min(max_dim / 8).max(1)
        };
        let default_m = if b > 1 {
            (4 * k).max(64)
        } else {
            (3 * k).max(48)
        };
        let mut m_sub = self
            .subspace_dim
            .unwrap_or(default_m)
            .max(k + 2 * b)
            .min(max_dim);
        if m_sub < max_dim && b > 1 {
            m_sub = (m_sub / b).max(4) * b;
            m_sub = m_sub.min(max_dim);
        }
        let eff_b = if m_sub == max_dim { 1 } else { b };

        let primary_deflate = deflate_basis.first().map(Vec::as_slice);
        let mut ws = SubspaceEigen::with_deflation(n, m_sub, eff_b, primary_deflate);
        let mut rng = DeterministicRng::from_seed_u64(self.seed);

        let mut tmp_vec = vec![0.0_f64; n];
        for c in 0..eff_b {
            let mut ok = false;
            for _attempt in 0..8 {
                if !fill_random_unit_orthogonal_buf(
                    &ws.q_vecs,
                    c,
                    &[],
                    0,
                    primary_deflate,
                    n,
                    &mut tmp_vec,
                    &mut rng,
                ) {
                    break;
                }
                if deflate_basis.len() <= 1
                    || project_against_basis(&mut tmp_vec, deflate_basis, &ws.q_vecs, c, n)
                {
                    ok = true;
                    break;
                }
            }
            if !ok {
                return Err(CoreError::numerical_breakdown(
                    "failed to initialize orthogonal Lanczos starting block",
                ));
            }
            ws.q_vecs[c * n..(c + 1) * n].copy_from_slice(&tmp_vec);
        }

        let mut start_j = 0usize;
        let k_keep = if m_sub < max_dim {
            (k + ((m_sub - k) / 3).max(2 * eff_b)).min(m_sub.saturating_sub(2 * eff_b))
        } else {
            k
        };

        let mut final_evals = Vec::new();
        let mut final_evecs = Vec::new();
        let mut final_m = m_sub;
        let mut executed_iters = 0usize;
        let mut w_orig_norms = vec![0.0_f64; eff_b];

        for iter in 0..self.max_iters {
            let mut j = start_j;
            let mut effective_m = m_sub;

            while j + eff_b <= m_sub {
                {
                    let q_slice = &ws.q_vecs[j * n..(j + eff_b) * n];
                    let x_cols: Vec<&[f64]> = q_slice.chunks_exact(n).collect();
                    let mut y_cols: Vec<&mut [f64]> =
                        ws.w_block[..eff_b * n].chunks_exact_mut(n).collect();
                    op.apply_block(&x_cols, &mut y_cols)?;
                }
                for (c, w_norm) in w_orig_norms.iter_mut().enumerate().take(eff_b) {
                    *w_norm = norm_slice(&ws.w_block[c * n..(c + 1) * n]);
                }

                ws.orthogonalize_w_against_q(j, start_j);
                let dst_slot = j + eff_b;
                let rank_ok = ws.qr_next_block(j + eff_b, &w_orig_norms, dst_slot, &mut rng);

                if j + 2 * eff_b <= m_sub {
                    for r in 0..eff_b {
                        for c in 0..eff_b {
                            let val = ws.r_block[r * eff_b + c];
                            ws.b_mat[(j + eff_b + r) * m_sub + (j + c)] = val;
                            ws.b_mat[(j + c) * m_sub + (j + eff_b + r)] = val;
                        }
                    }
                    if rank_ok < eff_b {
                        effective_m = j + eff_b + rank_ok;
                        ws.r_block.fill(0.0);
                        break;
                    }
                } else {
                    effective_m = dst_slot;
                    break;
                }
                j += eff_b;
            }

            let mut b_sub = Vec::with_capacity(effective_m * effective_m);
            for r in 0..effective_m {
                b_sub.extend_from_slice(&ws.b_mat[r * m_sub..r * m_sub + effective_m]);
            }
            let (evals, evecs) = symmetric_eigen_jacobi(&b_sub, effective_m, 120, 1e-14)?;

            let gap_factor = if effective_m > k {
                (evals[effective_m - k] - evals[effective_m - k - 1])
                    .abs()
                    .clamp(1e-3, 1.0)
            } else {
                1.0
            };
            let eff_tol = (self.tol * gap_factor).max(1e-13);

            let bot_start = effective_m.saturating_sub(eff_b);
            let mut all_converged = true;
            for p in 0..k {
                let eig_idx = effective_m - 1 - p;
                let mut res_sq = 0.0_f64;
                for r in 0..(effective_m - bot_start) {
                    let mut rho_r = 0.0_f64;
                    for c in r..(effective_m - bot_start) {
                        rho_r += ws.r_block[r * eff_b + c]
                            * evecs[(bot_start + c) * effective_m + eig_idx];
                    }
                    res_sq += rho_r * rho_r;
                }
                let res_norm = res_sq.sqrt();
                let tol_abs = if let Some(eff_shift) = shift_for_scale {
                    let lam = eff_shift - evals[eig_idx];
                    let rel_floor = 1e-6_f64;
                    let scale = lam.abs().max(rel_floor);
                    let op_floor = 1e-13 * evals[eig_idx].abs().max(1.0);
                    (eff_tol * scale).max(op_floor)
                } else {
                    let scale = evals[eig_idx].abs().max(1.0);
                    eff_tol * scale
                };
                if res_norm > tol_abs {
                    all_converged = false;
                    break;
                }
            }

            if all_converged
                || effective_m == max_dim
                || effective_m < k_keep + eff_b
                || iter + 1 == self.max_iters
            {
                final_evals = evals;
                final_evecs = evecs;
                final_m = effective_m;
                executed_iters = iter + 1;
                break;
            }

            ws.restart_with_ritz(effective_m, k_keep, &evals, &evecs, &mut rng);
            if deflate_basis.len() > 1 {
                for slot in 0..(k_keep + eff_b) {
                    let off = slot * n;
                    for _pass in 0..2 {
                        for b_vec in deflate_basis {
                            let dot: f64 = b_vec
                                .iter()
                                .zip(ws.q_vecs[off..off + n].iter())
                                .map(|(&bv, &qv)| bv * qv)
                                .sum();
                            if dot != 0.0 {
                                for (qv, &bv) in
                                    ws.q_vecs[off..off + n].iter_mut().zip(b_vec.iter())
                                {
                                    *qv -= dot * bv;
                                }
                            }
                        }
                    }
                }
            }
            start_j = k_keep;
        }

        let mut lambdas_desc = Vec::with_capacity(k);
        let mut vectors = vec![0.0_f64; n * k];
        for r in 0..k {
            let eig_idx = final_m - 1 - r;
            lambdas_desc.push(final_evals[eig_idx]);
            for p in 0..final_m {
                let coeff = final_evecs[p * final_m + eig_idx];
                let q_p = &ws.q_vecs[p * n..(p + 1) * n];
                for row in 0..n {
                    vectors[row * k + r] += coeff * q_p[row];
                }
            }
            let mut nrm_sq = 0.0_f64;
            for row in 0..n {
                let val = vectors[row * k + r];
                nrm_sq += val * val;
            }
            let nrm = nrm_sq.sqrt();
            if nrm > 1e-14 {
                let inv = 1.0 / nrm;
                for row in 0..n {
                    vectors[row * k + r] *= inv;
                }
            }
        }

        Ok((lambdas_desc, vectors, executed_iters))
    }
}

fn project_against_basis(
    vec: &mut [f64],
    deflate_basis: &[Vec<f64>],
    q_vecs: &[f64],
    num_q: usize,
    n: usize,
) -> bool {
    for _pass in 0..2 {
        for b_vec in deflate_basis {
            let dot: f64 = b_vec.iter().zip(vec.iter()).map(|(&b, &v)| b * v).sum();
            if dot != 0.0 {
                for (v, &b) in vec.iter_mut().zip(b_vec.iter()) {
                    *v -= dot * b;
                }
            }
        }
        for prev in 0..num_q {
            let q = &q_vecs[prev * n..(prev + 1) * n];
            let dot: f64 = q.iter().zip(vec.iter()).map(|(&a, &v)| a * v).sum();
            if dot != 0.0 {
                for (v, &a) in vec.iter_mut().zip(q.iter()) {
                    *v -= dot * a;
                }
            }
        }
    }
    let nrm = norm_slice(vec);
    if nrm > 1e-12 {
        let inv = 1.0 / nrm;
        for v in vec.iter_mut() {
            *v *= inv;
        }
        true
    } else {
        false
    }
}

struct MultiDeflatedOperator<'a, O: ?Sized> {
    inner: &'a mut O,
    basis: &'a [Vec<f64>],
}

impl<'a, O: LinearOperator<f64> + ?Sized> MultiDeflatedOperator<'a, O> {
    fn new(inner: &'a mut O, basis: &'a [Vec<f64>]) -> Self {
        Self { inner, basis }
    }

    fn project_slice(&self, v: &mut [f64]) {
        for b in self.basis {
            let dot: f64 = b.iter().zip(v.iter()).map(|(&bi, &vi)| bi * vi).sum();
            if dot != 0.0 {
                for (vi, &bi) in v.iter_mut().zip(b.iter()) {
                    *vi -= dot * bi;
                }
            }
        }
    }
}

impl<O: LinearOperator<f64> + ?Sized> LinearOperator<f64> for MultiDeflatedOperator<'_, O> {
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn apply(&mut self, x: &[f64], y: &mut [f64]) -> CoreResult<()> {
        let mut x_proj = x.to_vec();
        self.project_slice(&mut x_proj);
        self.inner.apply(&x_proj, y)?;
        self.project_slice(y);
        Ok(())
    }

    fn apply_block(&mut self, x_cols: &[&[f64]], y_cols: &mut [&mut [f64]]) -> CoreResult<()> {
        let mut x_proj: Vec<Vec<f64>> = x_cols
            .iter()
            .map(|&col| {
                let mut v = col.to_vec();
                self.project_slice(&mut v);
                v
            })
            .collect();
        let x_refs: Vec<&[f64]> = x_proj.iter().map(Vec::as_slice).collect();
        self.inner.apply_block(&x_refs, y_cols)?;
        for col in y_cols.iter_mut() {
            self.project_slice(col);
        }
        let _ = &mut x_proj;
        Ok(())
    }
}

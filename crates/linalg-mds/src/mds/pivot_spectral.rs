//! Spectral projection policies and ghost-free EVR2 diagnostics for [`PivotMds`](super::PivotMds).

use egraph_core::{CoreError, CoreResult};
use egraph_linalg::symmetric_eigen_tridiagonal_qr;

use super::pivot_config::{Evr2FormulaPolicy, PivotMdsSpectralPolicy};
use super::pivot_kernel::PivotMdsReport;

/// Output of PivotMDS spectral projection construction: row-major `(num_reps, used_dims)`
/// projection matrix $W$ (applied as $X = C W$) paired with [`PivotMdsReport`].
pub(super) struct SpectralProjection {
    pub(super) proj: Vec<f64>,
    pub(super) report: PivotMdsReport,
}

#[inline]
pub(super) fn finite_sq_or_fallback(d: f64, fallback_sq: f64) -> f64 {
    if d.is_finite() {
        let sq = d * d;
        if sq.is_finite() { sq } else { fallback_sq }
    } else {
        fallback_sq
    }
}

/// Forms the symmetric double-centered pivot Gram matrix
/// $B_{PP} = -\frac{1}{2} J_h D_{PP}^{(2)} J_h$ from a row-major `h x h` squared-distance block.
pub(super) fn double_center_squared_distances(d_pp_sq: &[f64], h: usize) -> Vec<f64> {
    if h == 0 {
        return Vec::new();
    }
    let mut sym_sq = vec![0.0_f64; h * h];
    let mut row_means = vec![0.0_f64; h];
    let inv_h = 1.0 / (h as f64);
    for a in 0..h {
        let mut r_sum = 0.0_f64;
        for b in 0..h {
            let s = 0.5 * (d_pp_sq[a * h + b] + d_pp_sq[b * h + a]);
            sym_sq[a * h + b] = s;
            r_sum += s;
        }
        row_means[a] = r_sum * inv_h;
    }
    let grand_mean = row_means.iter().sum::<f64>() * inv_h;
    let mut b_pp = vec![0.0_f64; h * h];
    for a in 0..h {
        for b in a..h {
            let val = 0.5 * (row_means[a] + row_means[b] - sym_sq[a * h + b] - grand_mean);
            b_pp[a * h + b] = val;
            b_pp[b * h + a] = val;
        }
    }
    b_pp
}

/// Builds the PivotMDS projection matrix $W \in \mathbb{R}^{h \times \text{used\_dims}}$ and
/// [`PivotMdsReport`] from $C^T C$ and an optional squared pivot-pivot distance block $D_{PP}^{(2)}$.
pub(super) fn build_spectral_projection(
    num_nodes: usize,
    num_reps: usize,
    used_dims: usize,
    ct_c: &[f64],
    d_pp_sq: Option<&[f64]>,
    spectral_policy: PivotMdsSpectralPolicy,
    evr2_policy: Evr2FormulaPolicy,
) -> CoreResult<SpectralProjection> {
    let b_pp = if spectral_policy.requires_b_pp() || evr2_policy.requires_b_pp() {
        let block = d_pp_sq.ok_or_else(|| {
            CoreError::invalid_input(
                "PivotMds spectral/evr2 policy requires pivot row indices (pass PivotMds::with_pivot_rows)",
            )
        })?;
        Some(double_center_squared_distances(block, num_reps))
    } else {
        None
    };
    build_spectral_projection_from_b_pp(
        num_nodes,
        num_reps,
        used_dims,
        ct_c,
        b_pp.as_deref(),
        spectral_policy,
        evr2_policy,
    )
}

/// Builds the PivotMDS projection matrix $W$ and [`PivotMdsReport`] directly from $C^T C$
/// and an optional pre-formed symmetric $B_{PP} \in \mathbb{R}^{h \times h}$.
pub(super) fn build_spectral_projection_from_b_pp(
    num_nodes: usize,
    num_reps: usize,
    used_dims: usize,
    ct_c: &[f64],
    b_pp: Option<&[f64]>,
    spectral_policy: PivotMdsSpectralPolicy,
    evr2_policy: Evr2FormulaPolicy,
) -> CoreResult<SpectralProjection> {
    spectral_policy.validate()?;
    let (evals_asc, evecs) = symmetric_eigen_tridiagonal_qr(ct_c, num_reps)?;

    if !spectral_policy.requires_b_pp() && !evr2_policy.requires_b_pp() {
        let (proj, selected_rank) =
            legacy_brandes_pich_projection(num_nodes, num_reps, used_dims, &evals_asc, &evecs);
        let report = PivotMdsReport::from_ascending_eigenvalues(&evals_asc, selected_rank);
        return Ok(SpectralProjection { proj, report });
    }

    let b_pp = b_pp.ok_or_else(|| {
        CoreError::invalid_input(
            "PivotMds spectral/evr2 policy requires pivot-pivot Gram matrix B_PP",
        )
    })?;

    let b_eig = match spectral_policy {
        PivotMdsSpectralPolicy::LandmarkMds
        | PivotMdsSpectralPolicy::SchurEuclideanWhitened { .. } => {
            Some(symmetric_eigen_tridiagonal_qr(b_pp, num_reps)?)
        }
        PivotMdsSpectralPolicy::LegacyBrandesPich
        | PivotMdsSpectralPolicy::GhostFreeBrandesPich => None,
    };

    let b_scale = match &b_eig {
        Some((mu_asc, _)) => mu_asc.iter().map(|v| v.abs()).fold(0.0_f64, f64::max),
        None => b_pp.iter().map(|v| v * v).sum::<f64>().sqrt(),
    };
    let q_tol = 1e-12 * b_scale;
    let q_vals = compute_rayleigh_quotients(b_pp, &evecs, num_reps);

    let (ghost_free_evr2, ghost_mode_count) =
        compute_ghost_free_evr2_and_count(&evals_asc, &q_vals, q_tol);

    let (proj, selected_rank) = match spectral_policy {
        PivotMdsSpectralPolicy::LegacyBrandesPich => {
            legacy_brandes_pich_projection(num_nodes, num_reps, used_dims, &evals_asc, &evecs)
        }
        PivotMdsSpectralPolicy::GhostFreeBrandesPich => ghost_free_brandes_pich_projection(
            num_nodes, num_reps, used_dims, &evals_asc, &evecs, &q_vals, q_tol,
        ),
        PivotMdsSpectralPolicy::LandmarkMds => {
            let (mu_asc, u_b) = b_eig
                .as_ref()
                .expect("B_PP eigendecomposition computed for LandmarkMds");
            landmark_mds_projection(num_reps, used_dims, mu_asc, u_b)
        }
        PivotMdsSpectralPolicy::SchurEuclideanWhitened { eps_rel } => {
            let (mu_asc, u_b) = b_eig
                .as_ref()
                .expect("B_PP eigendecomposition computed for SchurEuclideanWhitened");
            schur_euclidean_whitened_projection(
                num_reps, used_dims, &evecs, b_pp, mu_asc, u_b, b_scale, eps_rel,
            )?
        }
    };

    let mut report = PivotMdsReport::from_ascending_eigenvalues(&evals_asc, selected_rank);
    report.ghost_mode_count = ghost_mode_count;
    report.evr2 = match evr2_policy {
        Evr2FormulaPolicy::LegacySquared => report.embeddability_2d,
        Evr2FormulaPolicy::GhostFreeSqrt => ghost_free_evr2,
    };

    Ok(SpectralProjection { proj, report })
}

fn legacy_brandes_pich_projection(
    num_nodes: usize,
    num_reps: usize,
    used_dims: usize,
    evals_asc: &[f64],
    evecs: &[f64],
) -> (Vec<f64>, usize) {
    let scale = ((num_nodes as f64) / (num_reps as f64)).powf(0.25);
    let mut proj = vec![0.0_f64; num_reps * used_dims];
    let mut selected_rank = 0usize;
    for m in 0..used_dims {
        let eig_idx = num_reps - 1 - m;
        let eig_val = evals_asc[eig_idx];
        let weight = if eig_val > 1e-10 {
            selected_rank += 1;
            scale / eig_val.sqrt().sqrt()
        } else {
            0.0
        };
        for j in 0..num_reps {
            proj[j * used_dims + m] = weight * evecs[j * num_reps + eig_idx];
        }
    }
    (proj, selected_rank)
}

fn ghost_free_brandes_pich_projection(
    num_nodes: usize,
    num_reps: usize,
    used_dims: usize,
    evals_asc: &[f64],
    evecs: &[f64],
    q_vals: &[f64],
    q_tol: f64,
) -> (Vec<f64>, usize) {
    let scale = ((num_nodes as f64) / (num_reps as f64)).powf(0.25);
    let mut proj = vec![0.0_f64; num_reps * used_dims];
    let mut selected_rank = 0usize;
    for (k, &q_k) in q_vals.iter().enumerate() {
        if selected_rank >= used_dims {
            break;
        }
        let eig_idx = num_reps - 1 - k;
        let eig_val = evals_asc[eig_idx];
        if eig_val <= 1e-10 {
            break;
        }
        if q_k <= q_tol {
            continue;
        }
        let weight = scale / eig_val.sqrt().sqrt();
        for j in 0..num_reps {
            proj[j * used_dims + selected_rank] = weight * evecs[j * num_reps + eig_idx];
        }
        selected_rank += 1;
    }
    (proj, selected_rank)
}

fn landmark_mds_projection(
    num_reps: usize,
    used_dims: usize,
    mu_asc: &[f64],
    u_b: &[f64],
) -> (Vec<f64>, usize) {
    let mu_max = mu_asc.last().copied().unwrap_or(0.0).max(0.0);
    let mu_tol = (1e-12 * mu_max).max(1e-24);
    let mut proj = vec![0.0_f64; num_reps * used_dims];
    let mut selected_rank = 0usize;
    for m in 0..used_dims {
        let eig_idx = num_reps - 1 - m;
        let mu = mu_asc[eig_idx];
        if mu <= mu_tol {
            break;
        }
        let weight = 1.0 / mu.sqrt();
        for j in 0..num_reps {
            proj[j * used_dims + selected_rank] = weight * u_b[j * num_reps + eig_idx];
        }
        selected_rank += 1;
    }
    (proj, selected_rank)
}

#[allow(clippy::too_many_arguments)]
fn schur_euclidean_whitened_projection(
    num_reps: usize,
    used_dims: usize,
    evecs: &[f64],
    b_pp: &[f64],
    mu_asc: &[f64],
    u_b: &[f64],
    b_scale: f64,
    eps_rel: f64,
) -> CoreResult<(Vec<f64>, usize)> {
    let mut proj = vec![0.0_f64; num_reps * used_dims];
    if used_dims == 0 || b_scale <= 1e-24 {
        return Ok((proj, 0));
    }

    // Form matrix absolute value |B_PP| = U diag(|mu|) U^T.
    let mut abs_b_pp = vec![0.0_f64; num_reps * num_reps];
    for a in 0..num_reps {
        for b in a..num_reps {
            let mut acc = 0.0_f64;
            for t in 0..num_reps {
                acc += mu_asc[t].abs() * u_b[a * num_reps + t] * u_b[b * num_reps + t];
            }
            abs_b_pp[a * num_reps + b] = acc;
            abs_b_pp[b * num_reps + a] = acc;
        }
    }

    // Greedy Sylvester/Schur PD selection via incremental Cholesky of S_r = V_r^T B_PP V_r.
    let a_kk_tol = (1e-15 * b_scale).max(1e-30);
    let mut v_sel: Vec<Vec<f64>> = Vec::with_capacity(used_dims);
    let mut b_v_sel: Vec<Vec<f64>> = Vec::with_capacity(used_dims);
    let mut abs_b_v_sel: Vec<Vec<f64>> = Vec::with_capacity(used_dims);
    let mut chol_l: Vec<Vec<f64>> = Vec::with_capacity(used_dims);

    let mut v_k = vec![0.0_f64; num_reps];
    let mut b_v_k = vec![0.0_f64; num_reps];
    let mut abs_b_v_k = vec![0.0_f64; num_reps];

    for k in 0..num_reps {
        if v_sel.len() >= used_dims {
            break;
        }
        let eig_idx = num_reps - 1 - k;
        for j in 0..num_reps {
            v_k[j] = evecs[j * num_reps + eig_idx];
        }
        sym_matvec(&abs_b_pp, &v_k, &mut abs_b_v_k, num_reps);
        let a_kk = dot(&v_k, &abs_b_v_k);
        if a_kk <= a_kk_tol {
            continue;
        }

        sym_matvec(b_pp, &v_k, &mut b_v_k, num_reps);
        let q_k = dot(&v_k, &b_v_k);

        let r = v_sel.len();
        let mut y = vec![0.0_f64; r];
        let mut y_norm_sq = 0.0_f64;
        for i in 0..r {
            let mut sum = dot(&v_sel[i], &b_v_k);
            for j in 0..i {
                sum -= chol_l[i][j] * y[j];
            }
            let yi = sum / chol_l[i][i];
            y[i] = yi;
            y_norm_sq += yi * yi;
        }
        let s_eff = q_k - y_norm_sq;
        if s_eff > eps_rel * a_kk {
            let mut row = Vec::with_capacity(r + 1);
            row.extend_from_slice(&y);
            row.push(s_eff.sqrt());
            chol_l.push(row);
            v_sel.push(v_k.clone());
            b_v_sel.push(b_v_k.clone());
            abs_b_v_sel.push(abs_b_v_k.clone());
        }
    }

    let r = v_sel.len();
    if r == 0 {
        return Ok((proj, 0));
    }

    // Form r x r symmetric PD Rayleigh matrices A_r = V_r^T |B_PP| V_r and S_r = V_r^T B_PP V_r.
    let mut a_r = vec![0.0_f64; r * r];
    let mut s_r = vec![0.0_f64; r * r];
    for p in 0..r {
        for q in p..r {
            let a_pq = 0.5 * (dot(&v_sel[p], &abs_b_v_sel[q]) + dot(&v_sel[q], &abs_b_v_sel[p]));
            let s_pq = 0.5 * (dot(&v_sel[p], &b_v_sel[q]) + dot(&v_sel[q], &b_v_sel[p]));
            a_r[p * r + q] = a_pq;
            a_r[q * r + p] = a_pq;
            s_r[p * r + q] = s_pq;
            s_r[q * r + p] = s_pq;
        }
    }

    // Dimensionless purity P_r = A_r^{-1/2} S_r A_r^{-1/2}, W = V_r A_r^{-1/2} P_r^{+1/2}.
    let a_inv_sqrt = sym_matrix_power(
        &a_r,
        r,
        SymHalfPower::InvSqrt,
        "SchurEuclideanWhitened::A_r",
    )?;
    let tmp = matmul_square(&a_inv_sqrt, &s_r, r);
    let p_r_raw = matmul_square(&tmp, &a_inv_sqrt, r);
    let mut p_r = vec![0.0_f64; r * r];
    for p in 0..r {
        for q in p..r {
            let sym = 0.5 * (p_r_raw[p * r + q] + p_r_raw[q * r + p]);
            p_r[p * r + q] = sym;
            p_r[q * r + p] = sym;
        }
    }
    let p_sqrt = sym_matrix_power(&p_r, r, SymHalfPower::Sqrt, "SchurEuclideanWhitened::P_r")?;
    let m_r = matmul_square(&a_inv_sqrt, &p_sqrt, r);

    for j in 0..num_reps {
        for m in 0..r {
            proj[j * used_dims + m] = (0..r).map(|p| v_sel[p][j] * m_r[p * r + m]).sum();
        }
    }

    Ok((proj, r))
}

#[derive(Clone, Copy)]
enum SymHalfPower {
    Sqrt,
    InvSqrt,
}

fn sym_matrix_power(
    mat: &[f64],
    r: usize,
    power: SymHalfPower,
    ctx: &'static str,
) -> CoreResult<Vec<f64>> {
    let (evals, evecs) = symmetric_eigen_tridiagonal_qr(mat, r)?;
    let mut weights = vec![0.0_f64; r];
    for (dst, &ev) in weights.iter_mut().zip(evals.iter()) {
        if !ev.is_finite() || ev <= 0.0 {
            return Err(CoreError::numerical_breakdown(format!(
                "{ctx} is not strictly positive definite (min eigenvalue {ev:e})"
            )));
        }
        *dst = match power {
            SymHalfPower::Sqrt => ev.sqrt(),
            SymHalfPower::InvSqrt => 1.0 / ev.sqrt(),
        };
    }
    let mut out = vec![0.0_f64; r * r];
    for p in 0..r {
        for q in p..r {
            let mut acc = 0.0_f64;
            for t in 0..r {
                acc += weights[t] * evecs[p * r + t] * evecs[q * r + t];
            }
            out[p * r + q] = acc;
            out[q * r + p] = acc;
        }
    }
    Ok(out)
}

fn compute_rayleigh_quotients(b_pp: &[f64], evecs: &[f64], h: usize) -> Vec<f64> {
    let mut q_vals = vec![0.0_f64; h];
    let mut v_k = vec![0.0_f64; h];
    let mut bv = vec![0.0_f64; h];
    for (k, q_slot) in q_vals.iter_mut().enumerate() {
        let eig_idx = h - 1 - k;
        for j in 0..h {
            v_k[j] = evecs[j * h + eig_idx];
        }
        sym_matvec(b_pp, &v_k, &mut bv, h);
        *q_slot = dot(&v_k, &bv);
    }
    q_vals
}

fn compute_ghost_free_evr2_and_count(
    evals_asc: &[f64],
    q_vals: &[f64],
    q_tol: f64,
) -> (f64, usize) {
    let h = evals_asc.len();
    let lambda_max = evals_asc.last().copied().unwrap_or(0.0).max(0.0);
    let lambda_tol = (1e-12 * lambda_max).max(1e-24);

    let mut ghost_mode_count = 0usize;
    let mut sqrt_sum = 0.0_f64;
    let mut top1 = 0.0_f64;
    let mut top2 = 0.0_f64;
    let mut pos_count = 0usize;

    for (k, &q_k) in q_vals.iter().enumerate() {
        let lam = evals_asc[h - 1 - k];
        if lam <= lambda_tol {
            continue;
        }
        if q_k > q_tol {
            let s = lam.sqrt();
            sqrt_sum += s;
            if pos_count == 0 {
                top1 = s;
            } else if pos_count == 1 {
                top2 = s;
            }
            pos_count += 1;
        } else {
            ghost_mode_count += 1;
        }
    }

    let evr2 = if lambda_max <= 1e-24 {
        1.0
    } else if sqrt_sum > 1e-24 {
        ((top1 + top2) / sqrt_sum).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (evr2, ghost_mode_count)
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn sym_matvec(mat: &[f64], x: &[f64], out: &mut [f64], n: usize) {
    for (i, dst) in out.iter_mut().enumerate() {
        *dst = dot(&mat[i * n..(i + 1) * n], x);
    }
}

fn matmul_square(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..n {
            out[i * n + j] = (0..n).map(|k| a[i * n + k] * b[k * n + j]).sum();
        }
    }
    out
}

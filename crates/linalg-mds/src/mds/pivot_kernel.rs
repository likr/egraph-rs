use egraph_core::{CoreError, CoreResult};
use egraph_linalg::symmetric_eigen_jacobi;

/// Spectral summary produced alongside a [`PivotMds`](super::PivotMds) projection.
///
/// The 2D spectral embeddability ratio $\rho_{2\mathrm{D}} \in [0, 1]$ measures the fraction of
/// positive variance in the double-centered pivot Gram matrix $C^T C$ captured by its top two
/// eigenvectors, distinguishing intrinsically 2D meshes ($\rho_{2\mathrm{D}} \approx 0.9\text{--}1.0$)
/// from high-dimensional expanders ($\rho_{2\mathrm{D}} \approx 0.2\text{--}0.6$) at zero extra cost.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct PivotMdsReport {
    /// Eigenvalues of $C^T C \in \mathbb{R}^{h \times h}$ sorted in descending order
    /// (empty when `num_nodes <= 1`).
    pub eigenvalues: Vec<f64>,
    /// 2D spectral metric embeddability ratio
    /// $\rho_{2\mathrm{D}} = (\max(\lambda_1, 0) + \max(\lambda_2, 0)) / \sum_j \max(\lambda_j, 0) \in [0, 1]$.
    pub embeddability_2d: f64,
}

impl PivotMdsReport {
    #[inline]
    pub(super) fn trivial() -> Self {
        Self {
            eigenvalues: Vec::new(),
            embeddability_2d: 1.0,
        }
    }

    pub(super) fn from_ascending_eigenvalues(evals_asc: &[f64]) -> Self {
        let mut eigenvalues: Vec<f64> = evals_asc.iter().rev().copied().collect();
        let pos_sum: f64 = eigenvalues.iter().map(|&v| v.max(0.0)).sum();
        let top2: f64 = eigenvalues.iter().take(2).map(|&v| v.max(0.0)).sum();
        let embeddability_2d = if pos_sum > 1e-24 {
            (top2 / pos_sum).clamp(0.0, 1.0)
        } else {
            1.0
        };
        if eigenvalues.len() <= 1 && pos_sum <= 1e-24 {
            eigenvalues.iter_mut().for_each(|v| {
                if *v == -0.0 {
                    *v = 0.0;
                }
            });
        }
        Self {
            eigenvalues,
            embeddability_2d,
        }
    }

    /// Returns the fraction of positive Gram-matrix variance explained by the top `dims` modes.
    #[inline]
    pub fn explained_variance_ratio(&self, dims: usize) -> f64 {
        if dims == 0 {
            return 0.0;
        }
        let pos_sum: f64 = self.eigenvalues.iter().map(|&v| v.max(0.0)).sum();
        if pos_sum <= 1e-24 {
            return 1.0;
        }
        let top_sum: f64 = self
            .eigenvalues
            .iter()
            .take(dims)
            .map(|&v| v.max(0.0))
            .sum();
        (top_sum / pos_sum).clamp(0.0, 1.0)
    }
}

/// Streams a `(num_nodes, num_reps)` row-major distance table in 3 passes with zero `(N, k)`
/// temporary `f64` buffers, computing $(n / k)^{1/4} C V \mathrm{diag}(e^{-1/4})$ and returning
/// [`PivotMdsReport`] with descending eigenvalues and $\rho_{2\mathrm{D}}$.
pub(super) fn mds_from_row_major_distances<F, W>(
    num_nodes: usize,
    num_reps: usize,
    dims: usize,
    fill_row: F,
    mut write_row: W,
) -> CoreResult<PivotMdsReport>
where
    F: Fn(usize, &mut [f64]),
    W: FnMut(usize, &[f64]),
{
    if num_nodes <= 1 || num_reps == 0 {
        return Ok(PivotMdsReport::trivial());
    }

    let mut row_means = vec![0.0_f64; num_nodes];
    let mut col_means = vec![0.0_f64; num_reps];
    let mut row_inf_cnt = vec![0u32; num_nodes];
    let mut col_inf_cnt = vec![0usize; num_reps];
    let mut row_buf = vec![0.0_f64; num_reps];
    let mut max_finite_sq = 0.0_f64;
    let mut has_nonfinite = false;

    for i in 0..num_nodes {
        fill_row(i, &mut row_buf);
        let mut r_sum = 0.0_f64;
        let mut r_inf = 0u32;
        for (j, &d) in row_buf.iter().enumerate() {
            if d.is_nan() || d == f64::NEG_INFINITY {
                return Err(CoreError::non_finite(
                    "mds_from_row_major_distances::distances",
                ));
            }
            if d < 0.0 {
                return Err(CoreError::invalid_input(
                    "mds_from_row_major_distances::distances must be >= 0",
                ));
            }
            if d.is_finite() {
                let sq = d * d;
                if sq.is_finite() {
                    r_sum += sq;
                    col_means[j] += sq;
                    if sq > max_finite_sq {
                        max_finite_sq = sq;
                    }
                    continue;
                }
            }
            r_inf = r_inf.saturating_add(1);
            col_inf_cnt[j] += 1;
            has_nonfinite = true;
        }
        row_means[i] = r_sum;
        row_inf_cnt[i] = r_inf;
    }

    let total = num_nodes.saturating_mul(num_reps);
    let fallback_sq = if has_nonfinite {
        let denom = (total.max(1) * 4) as f64;
        let safe_cap = f64::MAX / denom;
        if max_finite_sq > 0.0 {
            (max_finite_sq * 4.0).min(safe_cap)
        } else {
            1.0
        }
    } else {
        0.0
    };

    let inv_cols = 1.0 / (num_reps as f64);
    let inv_rows = 1.0 / (num_nodes as f64);
    for (rm, &cnt) in row_means.iter_mut().zip(row_inf_cnt.iter()) {
        if cnt > 0 {
            *rm += (cnt as f64) * fallback_sq;
        }
        *rm *= inv_cols;
    }
    for (cm, &cnt) in col_means.iter_mut().zip(col_inf_cnt.iter()) {
        if cnt > 0 {
            *cm += (cnt as f64) * fallback_sq;
        }
        *cm *= inv_rows;
    }
    let grand_mean = row_means.iter().sum::<f64>() * inv_rows;

    let mut ct_c = vec![0.0_f64; num_reps * num_reps];
    for (i, &rm) in row_means.iter().enumerate() {
        fill_row(i, &mut row_buf);
        for (j, val) in row_buf.iter_mut().enumerate() {
            let d = *val;
            let delta_ij = if d.is_finite() {
                let sq = d * d;
                if sq.is_finite() { sq } else { fallback_sq }
            } else {
                fallback_sq
            };
            *val = 0.5 * (rm + col_means[j] - delta_ij - grand_mean);
        }
        for a in 0..num_reps {
            let ca = row_buf[a];
            for b in a..num_reps {
                ct_c[a * num_reps + b] += ca * row_buf[b];
            }
        }
    }
    for a in 0..num_reps {
        for b in 0..a {
            ct_c[a * num_reps + b] = ct_c[b * num_reps + a];
        }
    }

    let (evals, evecs) = symmetric_eigen_jacobi(&ct_c, num_reps, 120, 1e-12)?;
    let report = PivotMdsReport::from_ascending_eigenvalues(&evals);
    let used_dims = dims.min(num_reps);
    let scale = ((num_nodes as f64) / (num_reps as f64)).powf(0.25);

    let mut proj = vec![0.0_f64; num_reps * used_dims];
    for m in 0..used_dims {
        let eig_idx = num_reps - 1 - m;
        let eig_val = evals[eig_idx];
        let weight = if eig_val > 1e-10 {
            scale / eig_val.sqrt().sqrt()
        } else {
            0.0
        };
        for j in 0..num_reps {
            proj[j * used_dims + m] = weight * evecs[j * num_reps + eig_idx];
        }
    }

    let mut out_acc = vec![0.0_f64; used_dims];
    for (i, &rm) in row_means.iter().enumerate() {
        fill_row(i, &mut row_buf);
        out_acc.fill(0.0);
        for (j, &d) in row_buf.iter().enumerate() {
            let delta_ij = if d.is_finite() {
                let sq = d * d;
                if sq.is_finite() { sq } else { fallback_sq }
            } else {
                fallback_sq
            };
            let cij = 0.5 * (rm + col_means[j] - delta_ij - grand_mean);
            let p_row = &proj[j * used_dims..(j + 1) * used_dims];
            for m in 0..used_dims {
                out_acc[m] += cij * p_row[m];
            }
        }
        write_row(i, &out_acc);
    }
    Ok(report)
}

/// L1-tiled streaming MDS for pivot-major `(num_reps, num_nodes)` distance slices
/// (`distances_kn[k * num_nodes + i]`), reading source rows sequentially in `tile_nodes`-vertex
/// tiles without allocating a full transposed `(num_nodes, num_reps)` `f64` buffer.
pub(super) fn mds_from_pivot_major_distances<D, C, W>(
    num_nodes: usize,
    num_reps: usize,
    dims: usize,
    tile_nodes: usize,
    distances_kn: &[D],
    to_f64: C,
    mut write_row: W,
) -> CoreResult<PivotMdsReport>
where
    D: Copy,
    C: Fn(D) -> f64,
    W: FnMut(usize, &[f64]),
{
    if tile_nodes == 0 {
        return Err(CoreError::invalid_input("tile_nodes must be >= 1"));
    }
    if num_nodes <= 1 || num_reps == 0 {
        return Ok(PivotMdsReport::trivial());
    }

    let mut row_means = vec![0.0_f64; num_nodes];
    let mut col_means = vec![0.0_f64; num_reps];
    let mut row_inf_cnt = vec![0u32; num_nodes];
    let mut col_inf_cnt = vec![0usize; num_reps];
    let mut max_finite_sq = 0.0_f64;
    let mut has_nonfinite = false;

    // Pass 1: sequential scan over each pivot row k (100% linear reads).
    for k in 0..num_reps {
        let src = &distances_kn[k * num_nodes..(k + 1) * num_nodes];
        let mut c_sum = 0.0_f64;
        let mut c_inf = 0usize;
        for (i, &raw) in src.iter().enumerate() {
            let d = to_f64(raw);
            if d.is_nan() || d == f64::NEG_INFINITY {
                return Err(CoreError::non_finite(
                    "mds_from_pivot_major_distances::distances",
                ));
            }
            if d < 0.0 {
                return Err(CoreError::invalid_input(
                    "mds_from_pivot_major_distances::distances must be >= 0",
                ));
            }
            if d.is_finite() {
                let sq = d * d;
                if sq.is_finite() {
                    row_means[i] += sq;
                    c_sum += sq;
                    if sq > max_finite_sq {
                        max_finite_sq = sq;
                    }
                    continue;
                }
            }
            row_inf_cnt[i] = row_inf_cnt[i].saturating_add(1);
            c_inf += 1;
            has_nonfinite = true;
        }
        col_means[k] = c_sum;
        col_inf_cnt[k] = c_inf;
    }

    let total = num_nodes.saturating_mul(num_reps);
    let fallback_sq = if has_nonfinite {
        let denom = (total.max(1) * 4) as f64;
        let safe_cap = f64::MAX / denom;
        if max_finite_sq > 0.0 {
            (max_finite_sq * 4.0).min(safe_cap)
        } else {
            1.0
        }
    } else {
        0.0
    };

    let inv_cols = 1.0 / (num_reps as f64);
    let inv_rows = 1.0 / (num_nodes as f64);
    for (rm, &cnt) in row_means.iter_mut().zip(row_inf_cnt.iter()) {
        if cnt > 0 {
            *rm += (cnt as f64) * fallback_sq;
        }
        *rm *= inv_cols;
    }
    for (cm, &cnt) in col_means.iter_mut().zip(col_inf_cnt.iter()) {
        if cnt > 0 {
            *cm += (cnt as f64) * fallback_sq;
        }
        *cm *= inv_rows;
    }
    let grand_mean = row_means.iter().sum::<f64>() * inv_rows;

    // Pass 2: L1-tiled transpose accumulating C^T C in (num_reps x num_reps).
    let mut ct_c = vec![0.0_f64; num_reps * num_reps];
    let tile_cap = num_nodes.min(tile_nodes);
    let mut tile = vec![0.0_f64; tile_cap * num_reps];
    let mut v_base = 0usize;
    while v_base < num_nodes {
        let tile_len = (num_nodes - v_base).min(tile_nodes);
        for k in 0..num_reps {
            let src = &distances_kn[k * num_nodes + v_base..k * num_nodes + v_base + tile_len];
            let cm = col_means[k];
            for local_v in 0..tile_len {
                let d = to_f64(src[local_v]);
                let delta_ij = if d.is_finite() {
                    let sq = d * d;
                    if sq.is_finite() { sq } else { fallback_sq }
                } else {
                    fallback_sq
                };
                tile[local_v * num_reps + k] =
                    0.5 * (row_means[v_base + local_v] + cm - delta_ij - grand_mean);
            }
        }
        for local_v in 0..tile_len {
            let c_row = &tile[local_v * num_reps..(local_v + 1) * num_reps];
            for a in 0..num_reps {
                let ca = c_row[a];
                let off = a * num_reps;
                for b in a..num_reps {
                    ct_c[off + b] += ca * c_row[b];
                }
            }
        }
        v_base += tile_len;
    }
    for a in 0..num_reps {
        for b in 0..a {
            ct_c[a * num_reps + b] = ct_c[b * num_reps + a];
        }
    }

    let (evals, evecs) = symmetric_eigen_jacobi(&ct_c, num_reps, 120, 1e-12)?;
    let report = PivotMdsReport::from_ascending_eigenvalues(&evals);
    let used_dims = dims.min(num_reps);
    let scale = ((num_nodes as f64) / (num_reps as f64)).powf(0.25);

    let mut proj = vec![0.0_f64; num_reps * used_dims];
    for m in 0..used_dims {
        let eig_idx = num_reps - 1 - m;
        let eig_val = evals[eig_idx];
        let weight = if eig_val > 1e-10 {
            scale / eig_val.sqrt().sqrt()
        } else {
            0.0
        };
        for j in 0..num_reps {
            proj[j * used_dims + m] = weight * evecs[j * num_reps + eig_idx];
        }
    }

    // Pass 3: L1-tiled transpose projecting C * proj into output coordinates.
    let mut out_acc = vec![0.0_f64; used_dims];
    v_base = 0;
    while v_base < num_nodes {
        let tile_len = (num_nodes - v_base).min(tile_nodes);
        for k in 0..num_reps {
            let src = &distances_kn[k * num_nodes + v_base..k * num_nodes + v_base + tile_len];
            let cm = col_means[k];
            for local_v in 0..tile_len {
                let d = to_f64(src[local_v]);
                let delta_ij = if d.is_finite() {
                    let sq = d * d;
                    if sq.is_finite() { sq } else { fallback_sq }
                } else {
                    fallback_sq
                };
                tile[local_v * num_reps + k] =
                    0.5 * (row_means[v_base + local_v] + cm - delta_ij - grand_mean);
            }
        }
        for local_v in 0..tile_len {
            let c_row = &tile[local_v * num_reps..(local_v + 1) * num_reps];
            out_acc.fill(0.0);
            for (j, &cij) in c_row.iter().enumerate() {
                let p_row = &proj[j * used_dims..(j + 1) * used_dims];
                for m in 0..used_dims {
                    out_acc[m] += cij * p_row[m];
                }
            }
            write_row(v_base + local_v, &out_acc);
        }
        v_base += tile_len;
    }

    Ok(report)
}

//! UMAP / GuMap fuzzy simplicial set probability computation and `(a, b)` curve fitting
//! strictly in `f64` without per-row `HashMap` allocations.

use egraph_core::{CoreError, CoreResult, VisitStamp};

use crate::knn::KnnGraph;
use crate::perplexity::{PerplexityConfig, SparseProbabilities};

/// Computes the UMAP / GuMap fuzzy simplicial set probabilities from a [`KnnGraph`].
///
/// Uses `VisitStamp` deduplication (retaining minimum non-negative distance and stripping
/// self-loops), `f64` $\sigma_i$ binary search with an overlap-adjusted excess-mass target
/// $S_i(\sigma) = m_1 + \min(m_2 - \epsilon, \max(\log_2(m_i) - 1, \tau_{\min}))$ (matching
/// $\log_2(m_i)$ when $m_1 = 1, m_i \ge 3$ while guaranteeing a finite positive $\sigma_i$ when
/// ties occur at $\rho_i$), fuzzy union symmetrization $p_{ij} = p_{j|i} + p_{i|j} - p_{j|i} p_{i|j}$,
/// and `1e-7` edge thresholding into canonical sorted symmetric CSR [`SparseProbabilities`].
pub fn compute_fuzzy_simplicial_set(
    knn: &KnnGraph,
    sigma_iters: usize,
    sigma_tolerance: f64,
) -> CoreResult<SparseProbabilities> {
    let config = PerplexityConfig::default()
        .with_sigma_iters(sigma_iters)
        .with_sigma_tolerance(sigma_tolerance);
    compute_fuzzy_simplicial_set_with_config(knn, &config)
}

/// Computes the UMAP / GuMap fuzzy simplicial set probabilities from a [`KnnGraph`] using
/// [`PerplexityConfig`] (`sigma_iters`, `sigma_tolerance`, `fuzzy_threshold`).
pub fn compute_fuzzy_simplicial_set_with_config(
    knn: &KnnGraph,
    config: &PerplexityConfig,
) -> CoreResult<SparseProbabilities> {
    config.validate()?;
    let sigma_iters = config.sigma_iters;
    let sigma_tolerance = config.sigma_tolerance;
    let threshold = config.fuzzy_threshold;

    let n = knn.num_nodes();
    if n < 2 {
        return Ok(SparseProbabilities::empty(n));
    }

    let mut seen = VisitStamp::new(n);
    let mut seen_pos = vec![0usize; n];
    let mut collected: Vec<(u32, f64)> = Vec::new();
    let mut directed_pairs: Vec<(u32, u32, f64)> = Vec::with_capacity(knn.nnz());

    for i in 0..n {
        seen.clear();
        collected.clear();

        let (row_idx, row_dist) = knn.row(i);
        for (&j, &d) in row_idx.iter().zip(row_dist.iter()) {
            let j_usize = j as usize;
            if j_usize == i || j_usize >= n || !d.is_finite() {
                continue;
            }
            let d_nonneg = d.max(0.0);
            if seen.visit(j_usize) {
                seen_pos[j_usize] = collected.len();
                collected.push((j, d_nonneg));
            } else {
                let pos = seen_pos[j_usize];
                if d_nonneg < collected[pos].1 {
                    collected[pos].1 = d_nonneg;
                }
            }
        }

        let m_i = collected.len();
        if m_i == 0 {
            continue;
        }

        let mut rho_i = collected[0].1;
        let mut max_d = collected[0].1;
        for &(_, d) in &collected[1..] {
            if d < rho_i {
                rho_i = d;
            }
            if d > max_d {
                max_d = d;
            }
        }

        let i_u32 = i as u32;
        if m_i == 1 || max_d <= rho_i {
            for &(j, _) in &collected {
                let (u, v) = if i_u32 < j { (i_u32, j) } else { (j, i_u32) };
                directed_pairs.push((u, v, 1.0));
            }
            continue;
        }

        let m_1 = collected.iter().filter(|&&(_, d)| d <= rho_i).count();
        let m_2 = m_i - m_1;
        debug_assert!(m_2 >= 1);

        const EXCESS_EPS: f64 = 1e-3;
        const TAU_MIN: f64 = 0.1;
        let k_eff = m_i as f64;
        let std_target = k_eff.log2();
        let target_sum = if std_target > (m_1 as f64) + TAU_MIN {
            std_target
        } else {
            let target_excess = (std_target - 1.0)
                .max(TAU_MIN)
                .min((m_2 as f64) - EXCESS_EPS);
            (m_1 as f64) + target_excess
        };
        let mut sigma_min = 0.0_f64;
        let mut sigma_max = f64::INFINITY;
        let mut sigma_i = 1.0_f64;

        for _ in 0..sigma_iters {
            let mut p_sum = 0.0_f64;
            for &(_, d_ij) in &collected {
                let dist_diff = (d_ij - rho_i).max(0.0);
                p_sum += (-dist_diff / sigma_i).exp();
            }

            let diff = p_sum - target_sum;
            if diff.abs() < sigma_tolerance {
                break;
            }

            if diff > 0.0 {
                sigma_max = sigma_i;
                sigma_i = 0.5 * (sigma_min + sigma_max);
            } else {
                sigma_min = sigma_i;
                if sigma_max.is_infinite() {
                    let next = sigma_i * 2.0;
                    if !next.is_finite() {
                        break;
                    }
                    sigma_i = next;
                } else {
                    sigma_i = 0.5 * (sigma_min + sigma_max);
                }
            }
        }

        for &(j, d_ij) in &collected {
            let dist_diff = (d_ij - rho_i).max(0.0);
            let p_val = (-dist_diff / sigma_i).exp();
            if p_val > 0.0 {
                let (u, v) = if i_u32 < j { (i_u32, j) } else { (j, i_u32) };
                directed_pairs.push((u, v, p_val));
            }
        }
    }

    drop(seen);
    drop(seen_pos);
    drop(collected);

    if directed_pairs.is_empty() {
        return Ok(SparseProbabilities::empty(n));
    }

    directed_pairs.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut deg = vec![0usize; n];
    let mut write_idx = 0usize;
    let mut pos = 0usize;
    let len = directed_pairs.len();
    while pos < len {
        let (u, v, mut w) = directed_pairs[pos];
        pos += 1;
        while pos < len && directed_pairs[pos].0 == u && directed_pairs[pos].1 == v {
            let p = directed_pairs[pos].2;
            w = w + p - w * p;
            pos += 1;
        }
        if w > threshold {
            directed_pairs[write_idx] = (u, v, w);
            write_idx += 1;
            deg[u as usize] += 1;
            deg[v as usize] += 1;
        }
    }
    directed_pairs.truncate(write_idx);

    if write_idx == 0 {
        return Ok(SparseProbabilities::empty(n));
    }

    let mut indptr = Vec::with_capacity(n + 1);
    indptr.push(0u32);
    let mut total = 0usize;
    for d in &deg {
        total += *d;
        let ptr = u32::try_from(total)
            .map_err(|_| CoreError::invalid_csr("fuzzy simplicial set nnz exceeds u32::MAX"))?;
        indptr.push(ptr);
    }
    drop(deg);
    let mut cursor: Vec<usize> = indptr[..n].iter().map(|&p| p as usize).collect();
    let mut indices = vec![0u32; total];
    let mut values = vec![0.0_f64; total];

    for (u, v, w) in directed_pairs {
        let pu = cursor[u as usize];
        indices[pu] = v;
        values[pu] = w;
        cursor[u as usize] += 1;

        let pv = cursor[v as usize];
        indices[pv] = u;
        values[pv] = w;
        cursor[v as usize] += 1;
    }

    Ok(SparseProbabilities::from_validated_parts(
        n, indptr, indices, values,
    ))
}

/// Fits low-dimensional UMAP parameters `(a, b)` from `min_dist` and `spread` strictly in `f64`
/// via Levenberg-Marquardt non-linear least squares.
pub fn find_ab_params(min_dist: f64, spread: f64) -> CoreResult<(f64, f64)> {
    find_ab_params_with_config(min_dist, spread, &PerplexityConfig::default())
}

/// Fits low-dimensional UMAP parameters `(a, b)` from `min_dist` and `spread` strictly in `f64`
/// via Levenberg-Marquardt non-linear least squares using `config.ab_fit_num_samples`.
pub fn find_ab_params_with_config(
    min_dist: f64,
    spread: f64,
    config: &PerplexityConfig,
) -> CoreResult<(f64, f64)> {
    config.validate()?;
    if !min_dist.is_finite() {
        return Err(CoreError::non_finite("find_ab_params::min_dist"));
    }
    if min_dist < 0.0 {
        return Err(CoreError::invalid_input(format!(
            "min_dist must be >= 0, got {min_dist}"
        )));
    }
    if !spread.is_finite() {
        return Err(CoreError::non_finite("find_ab_params::spread"));
    }
    if spread <= 0.0 {
        return Err(CoreError::invalid_input(format!(
            "spread must be > 0, got {spread}"
        )));
    }

    let num_samples = config.ab_fit_num_samples;
    let max_dist = spread * 3.0;
    let step = max_dist / (num_samples as f64);

    let mut d_vals = Vec::with_capacity(num_samples);
    let mut target_vals = Vec::with_capacity(num_samples);
    for i in 1..=num_samples {
        let d = (i as f64) * step;
        let target = if d <= min_dist {
            1.0
        } else {
            (-(d - min_dist) / spread).exp()
        };
        d_vals.push(d);
        target_vals.push(target);
    }

    let mut a = 1.0_f64;
    let mut b = 1.0_f64;
    let mut lambda = 1e-3_f64;

    for _ in 0..100 {
        let mut jtj00 = 0.0_f64;
        let mut jtj01 = 0.0_f64;
        let mut jtj11 = 0.0_f64;
        let mut g0 = 0.0_f64;
        let mut g1 = 0.0_f64;
        let mut total_error = 0.0_f64;

        for i in 0..num_samples {
            let d = d_vals[i];
            let target = target_vals[i];

            let d_2b = d.powf(2.0 * b);
            let denom = 1.0 + a * d_2b;
            let denom_sq = denom * denom;
            let f_val = 1.0 / denom;
            let res = f_val - target;
            total_error += res * res;

            let j0 = -d_2b / denom_sq;
            let j1 = -(2.0 * a * d_2b * d.ln()) / denom_sq;

            jtj00 += j0 * j0;
            jtj01 += j0 * j1;
            jtj11 += j1 * j1;

            g0 -= j0 * res;
            g1 -= j1 * res;
        }

        let a00 = jtj00 + lambda;
        let a01 = jtj01;
        let a11 = jtj11 + lambda;

        let det = a00 * a11 - a01 * a01;
        if det.abs() < 1e-12 {
            lambda *= 10.0;
            continue;
        }

        let delta_a = (a11 * g0 - a01 * g1) / det;
        let delta_b = (-a01 * g0 + a00 * g1) / det;

        let new_a = (a + delta_a).max(1e-4);
        let new_b = (b + delta_b).max(1e-4);

        let mut new_error = 0.0_f64;
        for i in 0..num_samples {
            let d = d_vals[i];
            let target = target_vals[i];
            let d_2b = d.powf(2.0 * new_b);
            let f_val = 1.0 / (1.0 + new_a * d_2b);
            let res = f_val - target;
            new_error += res * res;
        }

        if new_error < total_error {
            a = new_a;
            b = new_b;
            lambda = (lambda * 0.8).max(1e-7);
            if delta_a.abs() < 1e-6 && delta_b.abs() < 1e-6 {
                break;
            }
        } else {
            lambda *= 2.0;
        }
    }

    Ok((a, b))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fuzzy_simplicial_set_symmetry_dedup_and_determinism() {
        // Asymmetric k-NN with duplicate entry and self-loop on row 0.
        let knn = KnnGraph::new_validated(
            4,
            vec![0, 5, 8, 10, 11],
            vec![0, 1, 1, 2, 3, 0, 2, 3, 0, 1, 2],
            vec![0.0, 2.0, 0.2, 0.8, 1.5, 0.2, 0.5, 1.0, 0.8, 0.5, 1.0],
        )
        .unwrap();

        let p1 = compute_fuzzy_simplicial_set(&knn, 64, 1e-5).unwrap();
        let p2 = compute_fuzzy_simplicial_set(&knn, 64, 1e-5).unwrap();
        assert_eq!(p1, p2);

        for i in 0..4 {
            let (cols, vals) = p1.row(i);
            assert!(cols.windows(2).all(|w| w[0] < w[1]));
            assert!(!cols.contains(&(i as u32)));
            for (&j, &w_ij) in cols.iter().zip(vals.iter()) {
                assert!(w_ij > 1e-7 && w_ij <= 1.0);
                let (rcols, rvals) = p1.row(j as usize);
                let pos = rcols.binary_search(&(i as u32)).unwrap();
                assert_eq!(w_ij.to_bits(), rvals[pos].to_bits());
            }
        }

        // Closest neighbor gets weight 1.0 (since exp(-(rho_i - rho_i)/sigma_i) = 1.0).
        let (r0_cols, r0_vals) = p1.row(0);
        assert_eq!(r0_cols[0], 1);
        assert!((r0_vals[0] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_find_ab_params_matches_umap_reference_and_rejects_bad_inputs() {
        let (a, b) = find_ab_params(0.1, 1.0).unwrap();
        assert!((a - 1.577).abs() < 0.01, "expected a ~ 1.577, got {a}");
        assert!((b - 0.895).abs() < 0.01, "expected b ~ 0.895, got {b}");

        assert!(find_ab_params(-0.1, 1.0).is_err());
        assert!(find_ab_params(f64::NAN, 1.0).is_err());
        assert!(find_ab_params(0.1, 0.0).is_err());
        assert!(find_ab_params(0.1, f64::INFINITY).is_err());
    }

    #[test]
    fn test_fuzzy_edge_cases() {
        let empty = KnnGraph::empty(0).unwrap();
        let pe = compute_fuzzy_simplicial_set(&empty, 64, 1e-5).unwrap();
        assert_eq!(pe.num_nodes(), 0);
        assert_eq!(pe.nnz(), 0);

        let single = KnnGraph::empty(1).unwrap();
        let ps = compute_fuzzy_simplicial_set(&single, 64, 1e-5).unwrap();
        assert_eq!(ps.num_nodes(), 1);
        assert_eq!(ps.nnz(), 0);

        assert!(compute_fuzzy_simplicial_set(&single, 0, 1e-5).is_err());
        assert!(compute_fuzzy_simplicial_set(&single, 64, f64::NAN).is_err());
    }

    #[test]
    fn test_fuzzy_overlap_adjusted_excess_mass_prevents_2hop_collapse() {
        let make_two_tier = |m1: usize, m2: usize| -> SparseProbabilities {
            let n = 1 + m1 + m2;
            let mut indptr = Vec::with_capacity(n + 1);
            let mut indices = Vec::with_capacity(m1 + m2);
            let mut dists = Vec::with_capacity(m1 + m2);
            indptr.push(0u32);
            for k in 0..m1 {
                indices.push((1 + k) as u32);
                dists.push(1.0);
            }
            for k in 0..m2 {
                indices.push((1 + m1 + k) as u32);
                dists.push(2.0);
            }
            indptr.push(indices.len() as u32);
            for _ in 1..n {
                indptr.push(indices.len() as u32);
            }
            let knn = KnnGraph::new_validated(n, indptr, indices, dists).unwrap();
            compute_fuzzy_simplicial_set(&knn, 64, 1e-5).unwrap()
        };

        let lookup_2hop = |probs: &SparseProbabilities, m1: usize| -> f64 {
            let v = (1 + m1) as u32;
            let (cols, vals) = probs.row(0);
            let pos = cols.binary_search(&v).expect("expected 2-hop edge");
            vals[pos]
        };

        // Path interior (m_1=2, m_2=2): excess target = log2(4) - 1 = 1.0 -> w_2 = 0.5
        let p_path = make_two_tier(2, 2);
        assert!((lookup_2hop(&p_path, 2) - 0.5).abs() < 1e-4);

        // 2D grid interior (m_1=4, m_2=8): excess target = log2(12) - 1 ~ 2.585 -> w_2 ~ 0.323
        let p_grid = make_two_tier(4, 8);
        assert!((lookup_2hop(&p_grid, 4) - (12.0_f64.log2() - 1.0) / 8.0).abs() < 1e-4);

        // Triangular mesh interior (m_1=6, m_2=12): excess target = log2(18) - 1 -> w_2 ~ 0.264
        let p_tri = make_two_tier(6, 12);
        assert!((lookup_2hop(&p_tri, 6) - (18.0_f64.log2() - 1.0) / 12.0).abs() < 1e-4);

        // Hub (m_1=20, m_2=1): capped at m_2 - 1e-3 = 0.999
        let p_hub = make_two_tier(20, 1);
        assert!((lookup_2hop(&p_hub, 20) - 0.999).abs() < 1e-4);

        // Non-overlapping case (m_1=2, m_2=14, log2(16)=4.0 > m_1+0.1): preserves standard UMAP
        // target log2(16) - 2 = 2.0 -> w_2 = 2 / 14.
        let p_std = make_two_tier(2, 14);
        assert!((lookup_2hop(&p_std, 2) - 2.0 / 14.0).abs() < 1e-4);
    }
}

//! Degree-normalized 1-hop slack-tether extraction for conformal [`TsNetSolver`](super::TsNetSolver).

use egraph_core::{CoreError, CoreResult, CsrGraph, VisitStamp};
use egraph_neighborhood::SparseProbabilities;

use crate::validation::validate_sparse_probabilities;

/// Computes continuous degree-normalized 1-hop slack-tether weights for every CSR entry of `probs`:
///
/// $$\tau_{ij} = \mathbf{1}_{(i,j)\in E_1} \cdot \left(\frac{2}{\max(\deg(i), \deg(j), 2)}\right)^q.$$
///
/// - For `degree_exponent == 0.0`, returns binary `{0.0, 1.0}` 1-hop indicators.
/// - For `degree_exponent > 0.0` (e.g., `2.0`), degree-2 filament/ribbon edges receive full weight
///   `1.0` while high-degree hub edges and dense mesh interiors smoothly attenuate toward `0.0`.
///
/// Works on both sorted and unsorted, directed and undirected [`CsrGraph<W>`] inputs without
/// requiring `W: Scalar`.
pub fn extract_1hop_tether_weights<W>(
    graph: &CsrGraph<W>,
    probs: &SparseProbabilities,
    degree_exponent: f64,
) -> CoreResult<Vec<f32>> {
    validate_sparse_probabilities(probs)?;
    if !degree_exponent.is_finite() || degree_exponent < 0.0 {
        return Err(CoreError::invalid_input(format!(
            "degree_exponent must be finite and >= 0.0, got {degree_exponent}"
        )));
    }
    let n = graph.num_nodes();
    if probs.num_nodes() != n {
        return Err(CoreError::dimension_mismatch(
            n,
            probs.num_nodes(),
            "extract_1hop_tether_weights",
        ));
    }

    let nnz = probs.indices().len();
    let mut weights = vec![0.0_f32; nnz];
    if n <= 1 || nnz == 0 || graph.nnz() == 0 {
        return Ok(weights);
    }

    let (undir_indptr, undir_indices, degs): (Vec<u32>, Vec<u32>, Vec<usize>) =
        if !graph.is_directed() {
            let degs = (0..n).map(|u| graph.degree(u)).collect();
            (Vec::new(), Vec::new(), degs)
        } else {
            let mut pairs: Vec<(u32, u32)> = Vec::with_capacity(graph.nnz() * 2);
            for u in 0..n {
                let u32_u = u as u32;
                for &v in graph.neighbors(u) {
                    if v != u32_u && (v as usize) < n {
                        pairs.push((u32_u, v));
                        pairs.push((v, u32_u));
                    }
                }
            }
            pairs.sort_unstable();
            pairs.dedup();
            let mut indptr = vec![0u32; n + 1];
            for &(u, _) in &pairs {
                indptr[u as usize + 1] += 1;
            }
            for u in 0..n {
                indptr[u + 1] += indptr[u];
            }
            let mut degs = vec![0usize; n];
            for u in 0..n {
                degs[u] = (indptr[u + 1] - indptr[u]) as usize;
            }
            let indices: Vec<u32> = pairs.into_iter().map(|(_, v)| v).collect();
            (indptr, indices, degs)
        };

    let mut stamp = VisitStamp::new(n);
    let p_indptr = probs.indptr();
    let p_indices = probs.indices();
    for i in 0..n {
        stamp.clear();
        let nbrs: &[u32] = if !graph.is_directed() {
            graph.neighbors(i)
        } else {
            let s = undir_indptr[i] as usize;
            let e = undir_indptr[i + 1] as usize;
            &undir_indices[s..e]
        };
        for &v in nbrs {
            let vi = v as usize;
            if vi != i && vi < n {
                let _ = stamp.visit(vi);
            }
        }
        let di = degs[i].max(2) as f64;
        let s = p_indptr[i] as usize;
        let e = p_indptr[i + 1] as usize;
        for pos in s..e {
            let j = p_indices[pos] as usize;
            if j < n && stamp.is_visited(j) {
                let tw = if degree_exponent == 0.0 {
                    1.0
                } else {
                    let dj = degs[j].max(2) as f64;
                    (2.0 / di.max(dj)).powf(degree_exponent)
                };
                weights[pos] = tw as f32;
            }
        }
    }
    Ok(weights)
}

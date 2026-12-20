//! Directly row-normalized 1+2-hop joint probabilities with optional hub-safe capping,
//! configurable 2-hop sampling mode, and symmetric degree decay.

use egraph_core::{CoreError, CoreResult, Graph};

use crate::knn::{
    Sparse12HopPairs, TwoHopSamplingMode, canonical_unweighted_1hop, extract_1hop_2hop_csr,
    extract_sparse_1hop_2hop_pairs, extract_sparse_1hop_2hop_pairs_with_mode,
};

use super::pair_csr::{compact_csr_rows, validate_disjoint_sorted_pairs, validate_pair_slice};
use super::probabilities::SparseProbabilities;

/// Computes directly row-normalized 1+2-hop joint probabilities
/// $P = (D_{\mathrm{row}}^{-1} A + A^T D_{\mathrm{row}}^{-1}) / (2 N)$ for $A = A_1 + w_2 A_2$.
///
/// When `max_2hop_per_node` is `None`, exact uncapped 1+2-hop neighborhoods from
/// [`extract_1hop_2hop_csr`] are used; when `Some(cap)`, 2-hop pairs are capped via
/// [`extract_sparse_1hop_2hop_pairs_with_mode`] using [`TwoHopSamplingMode::TwoStepRandomWalk`]
/// and `seed`.
pub fn graph_12hop_row_normalized_probabilities<W>(
    graph: &Graph<W>,
    w2: f64,
    max_2hop_per_node: Option<usize>,
    seed: u64,
) -> CoreResult<SparseProbabilities> {
    graph_12hop_row_normalized_probabilities_with_options(
        graph,
        w2,
        max_2hop_per_node,
        0.0,
        TwoHopSamplingMode::TwoStepRandomWalk,
        None,
        seed,
    )
}

/// Computes directly row-normalized 1+2-hop joint probabilities with symmetric degree decay
/// $(d_i d_j)^{-\beta}$ applied to edge weights before row normalization and symmetrization:
/// $A_{ij} = c_{ij} \cdot (\max(\deg_1(i), 1) \cdot \max(\deg_1(j), 1))^{-\beta}$, where
/// $c_{ij} = 1$ for 1-hop edges and $c_{ij} = w_2$ for pure 2-hop edges.
///
/// Defaults to [`TwoHopSamplingMode::TwoStepRandomWalk`] when `max_2hop_per_node` is `Some(cap)`.
pub fn graph_12hop_row_normalized_probabilities_with_degree_decay<W>(
    graph: &Graph<W>,
    w2: f64,
    max_2hop_per_node: Option<usize>,
    degree_beta: f64,
    seed: u64,
) -> CoreResult<SparseProbabilities> {
    graph_12hop_row_normalized_probabilities_with_options(
        graph,
        w2,
        max_2hop_per_node,
        degree_beta,
        TwoHopSamplingMode::TwoStepRandomWalk,
        None,
        seed,
    )
}

/// Computes directly row-normalized 1+2-hop joint probabilities with configurable
/// [`TwoHopSamplingMode`], optional `max_bridge_degree`, and symmetric degree decay
/// $(d_i d_j)^{-\beta}$.
pub fn graph_12hop_row_normalized_probabilities_with_options<W>(
    graph: &Graph<W>,
    w2: f64,
    max_2hop_per_node: Option<usize>,
    degree_beta: f64,
    sampling_mode: TwoHopSamplingMode,
    max_bridge_degree: Option<usize>,
    seed: u64,
) -> CoreResult<SparseProbabilities> {
    if !w2.is_finite() {
        return Err(CoreError::non_finite(
            "graph_12hop_row_normalized_probabilities::w2",
        ));
    }
    if w2 < 0.0 {
        return Err(CoreError::invalid_input(format!(
            "w2 must be >= 0.0, got {w2}"
        )));
    }
    if !degree_beta.is_finite() {
        return Err(CoreError::non_finite(
            "graph_12hop_row_normalized_probabilities::degree_beta",
        ));
    }
    if degree_beta < 0.0 {
        return Err(CoreError::invalid_input(format!(
            "degree_beta must be >= 0.0, got {degree_beta}"
        )));
    }
    sampling_mode.validate()?;
    let n = graph.num_nodes();
    if u32::try_from(n).is_err() {
        return Err(CoreError::invalid_csr("num_nodes exceeds u32::MAX"));
    }
    if n < 2 {
        return Ok(SparseProbabilities::empty(n));
    }

    if w2 == 0.0 || max_2hop_per_node == Some(0) {
        let adj1 = canonical_unweighted_1hop(graph)?;
        return build_1hop_only_rn(n, &adj1, degree_beta);
    }

    match max_2hop_per_node {
        None => {
            let (adj1, adj2) = extract_1hop_2hop_csr(graph)?;
            build_uncapped_12hop_rn(n, &adj1, &adj2, w2, degree_beta)
        }
        Some(cap) => {
            let sp =
                if sampling_mode == TwoHopSamplingMode::default() && max_bridge_degree.is_none() {
                    extract_sparse_1hop_2hop_pairs(graph, cap, seed)?
                } else {
                    extract_sparse_1hop_2hop_pairs_with_mode(
                        graph,
                        cap,
                        sampling_mode,
                        max_bridge_degree,
                        seed,
                    )?
                };
            build_capped_12hop_rn(n, sp, w2, degree_beta)
        }
    }
}

#[inline]
fn sym_row_norm_val(w_uv: f64, ru: f64, rv: f64) -> Option<f64> {
    if w_uv <= 0.0 {
        return None;
    }
    let p_uv = if ru > 0.0 { w_uv / ru } else { 0.0 };
    let p_vu = if rv > 0.0 { w_uv / rv } else { 0.0 };
    let val = p_uv + p_vu;
    (val.is_finite() && val > 0.0).then_some(val)
}

fn build_1hop_only_rn(
    n: usize,
    adj1: &Graph<f64>,
    degree_beta: f64,
) -> CoreResult<SparseProbabilities> {
    if adj1.nnz() == 0 {
        return Ok(SparseProbabilities::empty(n));
    }
    let total_nnz = adj1.nnz();
    if u32::try_from(total_nnz).is_err() {
        return Err(CoreError::invalid_csr(
            "SparseProbabilities nnz exceeds u32::MAX",
        ));
    }

    let inv_two_n = 1.0 / (2.0 * (n as f64));
    let mut indptr = Vec::with_capacity(n + 1);
    indptr.push(0u32);
    let mut indices = Vec::with_capacity(total_nnz);
    let mut values = Vec::with_capacity(total_nnz);

    if degree_beta == 0.0 {
        for u in 0..n {
            let du = adj1.degree(u) as f64;
            let inv_u = if du > 0.0 { 1.0 / du } else { 0.0 };
            for &v in adj1.neighbors(u) {
                let dv = adj1.degree(v as usize) as f64;
                let inv_v = if dv > 0.0 { 1.0 / dv } else { 0.0 };
                let p_sym = (inv_u + inv_v) * inv_two_n;
                if p_sym.is_finite() && p_sym > 0.0 {
                    indices.push(v);
                    values.push(p_sym);
                }
            }
            indptr.push(indices.len() as u32);
        }
    } else {
        let deg_scale: Vec<f64> = (0..n)
            .map(|u| (adj1.degree(u).max(1) as f64).powf(-degree_beta))
            .collect();
        let mut row_sum = vec![0.0_f64; n];
        for u in 0..n {
            let u_u32 = u as u32;
            let su = deg_scale[u];
            for &v in adj1.neighbors(u) {
                if u_u32 < v {
                    let vi = v as usize;
                    let w_uv = su * deg_scale[vi];
                    row_sum[u] += w_uv;
                    row_sum[vi] += w_uv;
                }
            }
        }
        for u in 0..n {
            let su = deg_scale[u];
            let ru = row_sum[u];
            for &v in adj1.neighbors(u) {
                let vi = v as usize;
                if let Some(val) = sym_row_norm_val(su * deg_scale[vi], ru, row_sum[vi]) {
                    let p_sym = val * inv_two_n;
                    if p_sym.is_finite() && p_sym > 0.0 {
                        indices.push(v);
                        values.push(p_sym);
                    }
                }
            }
            indptr.push(indices.len() as u32);
        }
    }

    Ok(SparseProbabilities::from_validated_parts(
        n, indptr, indices, values,
    ))
}

fn build_uncapped_12hop_rn(
    n: usize,
    adj1: &Graph<f64>,
    adj2: &Graph<f64>,
    w2: f64,
    degree_beta: f64,
) -> CoreResult<SparseProbabilities> {
    if adj1.nnz() == 0 && adj2.nnz() == 0 {
        return Ok(SparseProbabilities::empty(n));
    }
    let total_nnz = adj1.nnz().saturating_add(adj2.nnz());
    if u32::try_from(total_nnz).is_err() {
        return Err(CoreError::invalid_csr(
            "SparseProbabilities nnz exceeds u32::MAX",
        ));
    }

    let deg_scale: Vec<f64> = if degree_beta == 0.0 {
        Vec::new()
    } else {
        (0..n)
            .map(|u| (adj1.degree(u).max(1) as f64).powf(-degree_beta))
            .collect()
    };

    let mut row_sum = vec![0.0_f64; n];
    if deg_scale.is_empty() {
        for (u, rs) in row_sum.iter_mut().enumerate() {
            *rs = (adj1.degree(u) as f64) + w2 * (adj2.degree(u) as f64);
        }
    } else {
        for u in 0..n {
            let u_u32 = u as u32;
            let su = deg_scale[u];
            for &v in adj1.neighbors(u) {
                if u_u32 < v {
                    let vi = v as usize;
                    let w_uv = su * deg_scale[vi];
                    row_sum[u] += w_uv;
                    row_sum[vi] += w_uv;
                }
            }
            for &v in adj2.neighbors(u) {
                if u_u32 < v {
                    let vi = v as usize;
                    let w_uv = w2 * (su * deg_scale[vi]);
                    row_sum[u] += w_uv;
                    row_sum[vi] += w_uv;
                }
            }
        }
    }

    let inv_two_n = 1.0 / (2.0 * (n as f64));
    let mut indptr = Vec::with_capacity(n + 1);
    indptr.push(0u32);
    let mut indices = Vec::with_capacity(total_nnz);
    let mut values = Vec::with_capacity(total_nnz);

    for u in 0..n {
        let ru = row_sum[u];
        let r1 = adj1.neighbors(u);
        let r2 = adj2.neighbors(u);
        let mut i1 = 0usize;
        let mut i2 = 0usize;
        while i1 < r1.len() || i2 < r2.len() {
            let take_1hop = match (i1 < r1.len(), i2 < r2.len()) {
                (true, true) => r1[i1] <= r2[i2],
                (true, false) => true,
                (false, true) => false,
                (false, false) => unreachable!(),
            };
            let v = if take_1hop {
                let col = r1[i1];
                i1 += 1;
                col
            } else {
                let col = r2[i2];
                i2 += 1;
                col
            };
            let vi = v as usize;
            let w_base = if deg_scale.is_empty() {
                1.0
            } else {
                deg_scale[u] * deg_scale[vi]
            };
            let w_uv = if take_1hop { w_base } else { w2 * w_base };
            if let Some(val) = sym_row_norm_val(w_uv, ru, row_sum[vi]) {
                let p_sym = val * inv_two_n;
                if p_sym.is_finite() && p_sym > 0.0 {
                    indices.push(v);
                    values.push(p_sym);
                }
            }
        }
        indptr.push(indices.len() as u32);
    }

    Ok(SparseProbabilities::from_validated_parts(
        n, indptr, indices, values,
    ))
}

fn build_capped_12hop_rn(
    n: usize,
    sp: Sparse12HopPairs,
    w2: f64,
    degree_beta: f64,
) -> CoreResult<SparseProbabilities> {
    if n < 2 || sp.is_empty() {
        return Ok(SparseProbabilities::empty(n));
    }
    let (u1, v1, mut u2, mut v2) = sp.into_parts();
    if w2 == 0.0 {
        u2 = Vec::new();
        v2 = Vec::new();
    }
    if u1.is_empty() && u2.is_empty() {
        return Ok(SparseProbabilities::empty(n));
    }
    validate_pair_slice(n, &u1, &v1, "build_capped_12hop_rn::tier1")?;
    validate_pair_slice(n, &u2, &v2, "build_capped_12hop_rn::tier2")?;
    validate_disjoint_sorted_pairs(&u1, &v1, &u2, &v2, "build_capped_12hop_rn")?;

    let total_nnz = u1.len().saturating_add(u2.len()).saturating_mul(2);
    if u32::try_from(total_nnz).is_err() {
        return Err(CoreError::invalid_csr(
            "SparseProbabilities nnz exceeds u32::MAX",
        ));
    }

    // Pass 1: compute 1-hop degree, optional degree-decay scale, weighted row sums, and symmetric
    // CSR row offsets directly from the consumed pair buffers.
    let mut deg = vec![0usize; n];
    for (&u, &v) in u1.iter().zip(v1.iter()) {
        deg[u as usize] += 1;
        deg[v as usize] += 1;
    }

    let deg_scale: Vec<f64> = if degree_beta == 0.0 {
        Vec::new()
    } else {
        (0..n)
            .map(|u| (deg[u].max(1) as f64).powf(-degree_beta))
            .collect()
    };

    let mut row_sum = vec![0.0_f64; n];
    if deg_scale.is_empty() {
        for (u, &d1) in deg.iter().enumerate() {
            row_sum[u] = d1 as f64;
        }
        for (&u, &v) in u2.iter().zip(v2.iter()) {
            let ui = u as usize;
            let vi = v as usize;
            deg[ui] += 1;
            deg[vi] += 1;
            row_sum[ui] += w2;
            row_sum[vi] += w2;
        }
    } else {
        for (&u, &v) in u1.iter().zip(v1.iter()) {
            let ui = u as usize;
            let vi = v as usize;
            let w_uv = deg_scale[ui] * deg_scale[vi];
            row_sum[ui] += w_uv;
            row_sum[vi] += w_uv;
        }
        for (&u, &v) in u2.iter().zip(v2.iter()) {
            let ui = u as usize;
            let vi = v as usize;
            deg[ui] += 1;
            deg[vi] += 1;
            let w_uv = w2 * (deg_scale[ui] * deg_scale[vi]);
            row_sum[ui] += w_uv;
            row_sum[vi] += w_uv;
        }
    }

    let mut indptr = Vec::with_capacity(n + 1);
    indptr.push(0u32);
    let mut running = 0usize;
    for &d in &deg {
        running += d;
        indptr.push(running as u32);
    }
    drop(deg);

    // Pass 2: 2-way sorted merge scatter directly into preallocated symmetric CSR buffers.
    let mut cursor: Vec<usize> = indptr[..n].iter().map(|&p| p as usize).collect();
    let mut indices = vec![0u32; running];
    let mut values = vec![0.0_f64; running];

    let inv_two_n = 1.0 / (2.0 * (n as f64));
    let mut any_dropped = false;
    let mut i1 = 0usize;
    let mut i2 = 0usize;
    let len1 = u1.len();
    let len2 = u2.len();
    while i1 < len1 || i2 < len2 {
        let take_1hop = match (i1 < len1, i2 < len2) {
            (true, true) => (u1[i1], v1[i1]) <= (u2[i2], v2[i2]),
            (true, false) => true,
            (false, true) => false,
            (false, false) => unreachable!(),
        };
        let (u, v) = if take_1hop {
            let pair = (u1[i1], v1[i1]);
            i1 += 1;
            pair
        } else {
            let pair = (u2[i2], v2[i2]);
            i2 += 1;
            pair
        };
        let ui = u as usize;
        let vi = v as usize;
        let w_base = if deg_scale.is_empty() {
            1.0
        } else {
            deg_scale[ui] * deg_scale[vi]
        };
        let w_uv = if take_1hop { w_base } else { w2 * w_base };
        if let Some(val) = sym_row_norm_val(w_uv, row_sum[ui], row_sum[vi]) {
            let p_sym = val * inv_two_n;
            if p_sym.is_finite() && p_sym > 0.0 {
                let pu = cursor[ui];
                indices[pu] = v;
                values[pu] = p_sym;
                cursor[ui] = pu + 1;

                let pv = cursor[vi];
                indices[pv] = u;
                values[pv] = p_sym;
                cursor[vi] = pv + 1;
            } else {
                any_dropped = true;
            }
        } else {
            any_dropped = true;
        }
    }

    drop(u1);
    drop(v1);
    drop(u2);
    drop(v2);

    if any_dropped {
        indptr = compact_csr_rows(n, &indptr, &cursor, &mut indices, &mut values);
    }

    Ok(SparseProbabilities::from_validated_parts(
        n, indptr, indices, values,
    ))
}

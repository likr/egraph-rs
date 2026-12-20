use egraph_core::{CoreResult, DeterministicRng, Graph};

use super::super::graph::Sparse12HopPairs;
use super::super::two_hop::canonical_unweighted_1hop;
use super::capped_2hop_bsbs::{gate_allows_exact, sample_block_stratified_unweighted};
use super::capped_2hop_bucket::{
    finish_fwd_back_2hop_pairs, finish_fwd_back_2hop_pairs_weighted, sort_lockstep_vw,
};
use super::capped_2hop_policies::{ExactFirstProbePolicy, TwoHopEarlyStopPolicy};
use super::capped_2hop_ra::{
    advance_epoch, collect_1hop_and_non_leaf_bits, is_canonical_undirected_csr,
};
use super::capped_2hop_rw_exact::{emit_exact_row, flush_exact_buf, probe_exact_first};
use super::capped_2hop_rw_sample::{sample_rw_unweighted, sample_rw_weighted};

#[inline(always)]
fn mark_truncated(
    truncated_bits: &mut [u64],
    u: usize,
    n_truncated_2hop: &mut usize,
    any_truncated: &mut bool,
) {
    truncated_bits[u >> 6] |= 1u64 << (u & 63);
    *n_truncated_2hop += 1;
    *any_truncated = true;
}

pub(in crate::knn) fn extract_sparse_1hop_2hop_pairs_random_walk<W>(
    graph: &Graph<W>,
    max_2hop_per_node: usize,
    max_bridge_degree: Option<usize>,
    seed: u64,
) -> CoreResult<(Sparse12HopPairs, usize)> {
    extract_sparse_1hop_2hop_pairs_random_walk_with_policies(
        graph,
        max_2hop_per_node,
        max_bridge_degree,
        ExactFirstProbePolicy::default(),
        TwoHopEarlyStopPolicy::default(),
        seed,
    )
}

pub(in crate::knn) fn extract_sparse_1hop_2hop_pairs_random_walk_with_policies<W>(
    graph: &Graph<W>,
    max_2hop_per_node: usize,
    max_bridge_degree: Option<usize>,
    probe_policy: ExactFirstProbePolicy,
    early_stop_policy: TwoHopEarlyStopPolicy,
    seed: u64,
) -> CoreResult<(Sparse12HopPairs, usize)> {
    probe_policy.validate()?;
    early_stop_policy.validate()?;
    let (pairs, _w, n_trunc) = if is_canonical_undirected_csr(graph) {
        extract_rw_on_canonical_csr::<W, false>(
            graph,
            max_2hop_per_node,
            max_bridge_degree,
            probe_policy,
            early_stop_policy,
            None,
            seed,
        )?
    } else {
        let adj1 = canonical_unweighted_1hop(graph)?;
        extract_rw_on_canonical_csr::<f64, false>(
            &adj1,
            max_2hop_per_node,
            max_bridge_degree,
            probe_policy,
            early_stop_policy,
            None,
            seed,
        )?
    };
    Ok((pairs, n_trunc))
}

pub(in crate::knn) fn extract_sparse_1hop_2hop_pairs_block_stratified_with_policies<W>(
    graph: &Graph<W>,
    max_2hop_per_node: usize,
    max_bridge_degree: Option<usize>,
    probe_policy: ExactFirstProbePolicy,
    probe_kappa: usize,
) -> CoreResult<(Sparse12HopPairs, usize)> {
    probe_policy.validate()?;
    let (pairs, _w, n_trunc) = if is_canonical_undirected_csr(graph) {
        extract_rw_on_canonical_csr::<W, false>(
            graph,
            max_2hop_per_node,
            max_bridge_degree,
            probe_policy,
            TwoHopEarlyStopPolicy::None,
            Some(probe_kappa),
            0,
        )?
    } else {
        let adj1 = canonical_unweighted_1hop(graph)?;
        extract_rw_on_canonical_csr::<f64, false>(
            &adj1,
            max_2hop_per_node,
            max_bridge_degree,
            probe_policy,
            TwoHopEarlyStopPolicy::None,
            Some(probe_kappa),
            0,
        )?
    };
    Ok((pairs, n_trunc))
}

#[cfg(test)]
pub(in crate::knn) fn extract_sparse_1hop_2hop_pairs_random_walk_weighted<W>(
    graph: &Graph<W>,
    max_2hop_per_node: usize,
    max_bridge_degree: Option<usize>,
    seed: u64,
) -> CoreResult<(Sparse12HopPairs, Vec<f32>, usize)> {
    extract_sparse_1hop_2hop_pairs_random_walk_weighted_with_policies(
        graph,
        max_2hop_per_node,
        max_bridge_degree,
        ExactFirstProbePolicy::default(),
        TwoHopEarlyStopPolicy::default(),
        seed,
    )
}

pub(crate) fn extract_sparse_1hop_2hop_pairs_random_walk_weighted_with_policies<W>(
    graph: &Graph<W>,
    max_2hop_per_node: usize,
    max_bridge_degree: Option<usize>,
    probe_policy: ExactFirstProbePolicy,
    early_stop_policy: TwoHopEarlyStopPolicy,
    seed: u64,
) -> CoreResult<(Sparse12HopPairs, Vec<f32>, usize)> {
    probe_policy.validate()?;
    early_stop_policy.validate()?;
    let (pairs, w_opt, n_trunc) = if is_canonical_undirected_csr(graph) {
        extract_rw_on_canonical_csr::<W, true>(
            graph,
            max_2hop_per_node,
            max_bridge_degree,
            probe_policy,
            early_stop_policy,
            None,
            seed,
        )?
    } else {
        let adj1 = canonical_unweighted_1hop(graph)?;
        extract_rw_on_canonical_csr::<f64, true>(
            &adj1,
            max_2hop_per_node,
            max_bridge_degree,
            probe_policy,
            early_stop_policy,
            None,
            seed,
        )?
    };
    Ok((pairs, w_opt.unwrap_or_default(), n_trunc))
}

#[allow(clippy::too_many_arguments)]
fn extract_rw_on_canonical_csr<W, const WEIGHTED: bool>(
    adj1: &Graph<W>,
    max_2hop_per_node: usize,
    max_bridge_degree: Option<usize>,
    probe_policy: ExactFirstProbePolicy,
    early_stop_policy: TwoHopEarlyStopPolicy,
    bsbs_probe_kappa: Option<usize>,
    seed: u64,
) -> CoreResult<(Sparse12HopPairs, Option<Vec<f32>>, usize)> {
    debug_assert!(!(WEIGHTED && bsbs_probe_kappa.is_some()));
    let n = adj1.num_nodes();
    if n <= 1 || adj1.nnz() == 0 {
        return Ok((
            Sparse12HopPairs::default(),
            if WEIGHTED { Some(Vec::new()) } else { None },
            0,
        ));
    }

    let (u1, v1, non_leaf_bits) = collect_1hop_and_non_leaf_bits(adj1);
    if max_2hop_per_node == 0 || n <= 2 {
        let mut n_truncated_2hop = 0usize;
        if max_2hop_per_node == 0 && n > 2 {
            for u in 0..n {
                if adj1
                    .neighbors(u)
                    .iter()
                    .any(|&w| ((non_leaf_bits[w as usize >> 6] >> (w as usize & 63)) & 1) != 0)
                {
                    n_truncated_2hop += 1;
                }
            }
        }
        return Ok((
            Sparse12HopPairs::from_validated_parts(u1, v1, Vec::new(), Vec::new()),
            if WEIGHTED { Some(Vec::new()) } else { None },
            n_truncated_2hop,
        ));
    }

    let repeat_miss_limit = early_stop_policy.repeat_miss_limit(max_2hop_per_node);
    let two_state_marks = WEIGHTED || early_stop_policy.is_active();
    let adj_indptr = adj1.indptr();
    let adj_indices = adj1.indices();
    let mut non_leaf: Vec<(u32, u32)> = Vec::new();
    let mut rng = DeterministicRng::from_seed_u64(seed);
    let mut marks = vec![0u8; n];
    let mut epoch = 0u8;
    let cap_est = (adj1.num_edges().saturating_mul(16)).min(n.saturating_mul(max_2hop_per_node));
    let mut fwd_indptr = vec![0usize; n + 1];
    let mut fwd_v: Vec<u32> = Vec::with_capacity(cap_est);
    let mut fwd_w: Vec<f32> = if WEIGHTED {
        Vec::with_capacity(cap_est)
    } else {
        Vec::new()
    };
    let mut back_2hop: Vec<(u32, u32)> = Vec::new();
    let mut back_w: Vec<f32> = Vec::new();
    let mut back_deg = vec![0u32; n];
    let mut truncated_bits = vec![0u64; n.div_ceil(64)];
    let mut n_truncated_2hop = 0usize;
    let mut any_truncated = false;

    let probe_cap = max_2hop_per_node.saturating_add(1).min(n);
    let mut exact_buf: Vec<u32> = Vec::with_capacity(probe_cap);
    let mut pos_in_row: Vec<u32> = if WEIGHTED { vec![0u32; n] } else { Vec::new() };
    let mut row_weights: Vec<f64> = if WEIGHTED {
        Vec::with_capacity(probe_cap)
    } else {
        Vec::new()
    };
    let mut row_hits: Vec<u32> = if WEIGHTED {
        Vec::with_capacity(probe_cap)
    } else {
        Vec::new()
    };
    let mut bsbs_cursors: Vec<u32> = Vec::new();
    let line_words_opt = match probe_policy {
        ExactFirstProbePolicy::CacheLineGated { line_words, .. } => Some(line_words),
        _ => None,
    };
    let max_draws = max_2hop_per_node.saturating_mul(4);

    for u in 0..n {
        fwd_indptr[u] = fwd_v.len();
        let us = adj_indptr[u] as usize;
        let ue = adj_indptr[u + 1] as usize;
        if us == ue {
            continue;
        }
        let n1_u = &adj_indices[us..ue];
        let deg_u = n1_u.len();
        if two_state_marks {
            advance_epoch::<true>(&mut marks, &mut epoch);
        } else {
            advance_epoch::<false>(&mut marks, &mut epoch);
        }
        marks[u] = epoch;
        non_leaf.clear();
        let mut skipped_bridge = false;
        let mut pot = 0usize;
        let mut cl_cost = 0usize;
        let mut max_deg_w = 0usize;
        for &w in n1_u {
            let wi = w as usize;
            marks[wi] = epoch;
            if ((non_leaf_bits[wi >> 6] >> (wi & 63)) & 1) == 0 {
                continue;
            }
            let ws = adj_indptr[wi];
            let deg_w = (adj_indptr[wi + 1] - ws) as usize;
            if max_bridge_degree.is_some_and(|b| deg_w > b) {
                skipped_bridge = true;
                continue;
            }
            non_leaf.push((ws, deg_w as u32));
            pot = pot.saturating_add(deg_w - 1);
            if let Some(lw) = line_words_opt {
                cl_cost = cl_cost
                    .saturating_add(ExactFirstProbePolicy::bridge_cache_line_cost(deg_w, lw));
            }
            if deg_w > max_deg_w {
                max_deg_w = deg_w;
            }
        }
        if non_leaf.is_empty() {
            if skipped_bridge {
                mark_truncated(
                    &mut truncated_bits,
                    u,
                    &mut n_truncated_2hop,
                    &mut any_truncated,
                );
            }
            continue;
        }

        let u_u32 = u as u32;
        let need = pot.min(max_2hop_per_node);
        fwd_v.reserve(need);
        if WEIGHTED {
            fwd_w.reserve(need);
        }
        if any_truncated {
            back_2hop.reserve(need);
            if WEIGHTED {
                back_w.reserve(need);
            }
        }

        let allow_exact = gate_allows_exact(
            probe_policy,
            pot,
            non_leaf.len(),
            cl_cost,
            max_2hop_per_node,
        );

        if pot <= max_2hop_per_node && allow_exact {
            if skipped_bridge {
                mark_truncated(
                    &mut truncated_bits,
                    u,
                    &mut n_truncated_2hop,
                    &mut any_truncated,
                );
            }
            emit_exact_row::<WEIGHTED>(
                u_u32,
                &non_leaf,
                adj_indices,
                &mut marks,
                epoch,
                &mut pos_in_row,
                &mut exact_buf,
                &mut row_weights,
                any_truncated,
                &truncated_bits,
                &mut fwd_v,
                &mut fwd_w,
                &mut back_2hop,
                &mut back_w,
                &mut back_deg,
            );
            continue;
        }

        let mut exceeded = !allow_exact || max_deg_w.saturating_sub(deg_u) > max_2hop_per_node;
        if !exceeded {
            // Single-pass exact-first probe for both unweighted and weighted modes
            // (eliminates the redundant double CSR scan previously triggered above 24 * cap).
            exceeded = probe_exact_first::<WEIGHTED>(
                u_u32,
                &non_leaf,
                adj_indices,
                &mut marks,
                epoch,
                max_2hop_per_node,
                &mut pos_in_row,
                &mut exact_buf,
                &mut row_weights,
                any_truncated,
                &truncated_bits,
            );
        }

        if !exceeded {
            if skipped_bridge {
                mark_truncated(
                    &mut truncated_bits,
                    u,
                    &mut n_truncated_2hop,
                    &mut any_truncated,
                );
            }
            flush_exact_buf::<WEIGHTED>(
                u_u32,
                &exact_buf,
                &row_weights,
                any_truncated,
                &mut fwd_v,
                &mut fwd_w,
                &mut back_2hop,
                &mut back_w,
                &mut back_deg,
            );
            continue;
        }

        mark_truncated(
            &mut truncated_bits,
            u,
            &mut n_truncated_2hop,
            &mut any_truncated,
        );
        if two_state_marks {
            advance_epoch::<true>(&mut marks, &mut epoch);
        } else {
            advance_epoch::<false>(&mut marks, &mut epoch);
        }
        marks[u] = epoch;
        for &w in n1_u {
            marks[w as usize] = epoch;
        }

        if let Some(probe_kappa) = bsbs_probe_kappa {
            sample_block_stratified_unweighted(
                u_u32,
                &non_leaf,
                adj_indices,
                &mut marks,
                epoch,
                max_2hop_per_node,
                probe_kappa,
                &truncated_bits,
                &mut bsbs_cursors,
                &mut fwd_v,
                &mut back_2hop,
                &mut back_deg,
            );
        } else if !WEIGHTED {
            sample_rw_unweighted(
                u_u32,
                &non_leaf,
                adj_indices,
                &mut marks,
                epoch,
                max_2hop_per_node,
                max_draws,
                repeat_miss_limit,
                &truncated_bits,
                &mut rng,
                &mut fwd_v,
                &mut back_2hop,
                &mut back_deg,
            );
        } else {
            sample_rw_weighted(
                u_u32,
                &non_leaf,
                adj_indices,
                &mut marks,
                epoch,
                &mut pos_in_row,
                &mut exact_buf,
                &mut row_hits,
                max_2hop_per_node,
                max_draws,
                repeat_miss_limit,
                &truncated_bits,
                &mut rng,
                &mut fwd_v,
                &mut fwd_w,
                &mut back_2hop,
                &mut back_w,
                &mut back_deg,
            );
        }
    }
    fwd_indptr[n] = fwd_v.len();

    if back_2hop.is_empty() {
        let len = fwd_v.len();
        let mut u2 = vec![0u32; len];
        if !WEIGHTED {
            for u in 0..n {
                let s = fwd_indptr[u];
                let e = fwd_indptr[u + 1];
                if s < e {
                    fwd_v[s..e].sort_unstable();
                    u2[s..e].fill(u as u32);
                }
            }
            return Ok((
                Sparse12HopPairs::from_validated_parts(u1, v1, u2, fwd_v),
                None,
                n_truncated_2hop,
            ));
        }
        let mut scratch: Vec<(u32, f32)> = Vec::new();
        for u in 0..n {
            let s = fwd_indptr[u];
            let e = fwd_indptr[u + 1];
            if s < e {
                sort_lockstep_vw(&mut fwd_v[s..e], &mut fwd_w[s..e], &mut scratch);
                u2[s..e].fill(u as u32);
            }
        }
        return Ok((
            Sparse12HopPairs::from_validated_parts(u1, v1, u2, fwd_v),
            Some(fwd_w),
            n_truncated_2hop,
        ));
    }

    if !WEIGHTED {
        Ok((
            finish_fwd_back_2hop_pairs(n, u1, v1, fwd_indptr, fwd_v, back_2hop, back_deg),
            None,
            n_truncated_2hop,
        ))
    } else {
        let (pairs, w2h) = finish_fwd_back_2hop_pairs_weighted(
            n, u1, v1, fwd_indptr, fwd_v, fwd_w, back_2hop, back_w, back_deg,
        );
        Ok((pairs, Some(w2h), n_truncated_2hop))
    }
}

#[cfg(test)]
mod tests {
    use super::super::capped_2hop_ra::extract_uncapped_1hop_2hop_pairs_ra;
    use super::*;

    #[test]
    fn pigeonhole_and_mixed_truncated_exact_rows_match_ra() -> CoreResult<()> {
        let mut edges = Vec::new();
        for leaf in 1..=8u32 {
            edges.push((0, leaf));
        }
        edges.extend([(1, 9), (9, 10), (9, 11), (10, 12), (10, 13)]);
        let g = Graph::<()>::from_unweighted_edges(14, &edges, false, false)?;

        let (ra_pairs, ra_w) = extract_uncapped_1hop_2hop_pairs_ra(&g, None)?;
        let (rw_pairs, rw_w, trunc) =
            extract_sparse_1hop_2hop_pairs_random_walk_weighted(&g, 4, None, 42)?;
        assert_eq!(trunc, 8);

        for ((&u, &v), &w) in ra_pairs.u2().iter().zip(ra_pairs.v2()).zip(&ra_w) {
            if u >= 9 && v >= 9 {
                let pos = rw_pairs
                    .u2()
                    .iter()
                    .zip(rw_pairs.v2())
                    .position(|(&a, &b)| a == u && b == v)
                    .expect("non-truncated pair must be present");
                assert_eq!(rw_w[pos].to_bits(), w.to_bits());
            }
        }

        let (rw_unw, trunc_unw) = extract_sparse_1hop_2hop_pairs_random_walk(&g, 4, None, 42)?;
        assert_eq!(trunc_unw, 8);
        for (&u, &v) in ra_pairs.u2().iter().zip(ra_pairs.v2()) {
            if u >= 9 && v >= 9 {
                assert!(
                    rw_unw
                        .u2()
                        .iter()
                        .zip(rw_unw.v2())
                        .any(|(&a, &b)| a == u && b == v)
                );
            }
        }
        Ok(())
    }
}

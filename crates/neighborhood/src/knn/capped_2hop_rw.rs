use egraph_core::{CoreResult, DeterministicRng, Graph};

use super::super::graph::Sparse12HopPairs;
use super::super::two_hop::canonical_unweighted_1hop;
use super::capped_2hop_bucket::{
    clamp_pos_f32, finish_fwd_back_2hop_pairs, finish_fwd_back_2hop_pairs_weighted,
    sort_lockstep_vw,
};
use super::capped_2hop_extract::sample_non_u_neighbor;
use super::capped_2hop_ra::{
    advance_epoch, collect_1hop_and_non_leaf_bits, is_canonical_undirected_csr,
};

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
    let (pairs, _w, n_trunc) = if is_canonical_undirected_csr(graph) {
        extract_rw_on_canonical_csr::<W, false>(graph, max_2hop_per_node, max_bridge_degree, seed)?
    } else {
        let adj1 = canonical_unweighted_1hop(graph)?;
        extract_rw_on_canonical_csr::<f64, false>(
            &adj1,
            max_2hop_per_node,
            max_bridge_degree,
            seed,
        )?
    };
    Ok((pairs, n_trunc))
}

pub(crate) fn extract_sparse_1hop_2hop_pairs_random_walk_weighted<W>(
    graph: &Graph<W>,
    max_2hop_per_node: usize,
    max_bridge_degree: Option<usize>,
    seed: u64,
) -> CoreResult<(Sparse12HopPairs, Vec<f32>, usize)> {
    let (pairs, w_opt, n_trunc) = if is_canonical_undirected_csr(graph) {
        extract_rw_on_canonical_csr::<W, true>(graph, max_2hop_per_node, max_bridge_degree, seed)?
    } else {
        let adj1 = canonical_unweighted_1hop(graph)?;
        extract_rw_on_canonical_csr::<f64, true>(&adj1, max_2hop_per_node, max_bridge_degree, seed)?
    };
    Ok((pairs, w_opt.unwrap_or_default(), n_trunc))
}

fn extract_rw_on_canonical_csr<W, const WEIGHTED: bool>(
    adj1: &Graph<W>,
    max_2hop_per_node: usize,
    max_bridge_degree: Option<usize>,
    seed: u64,
) -> CoreResult<(Sparse12HopPairs, Option<Vec<f32>>, usize)> {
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

    for u in 0..n {
        fwd_indptr[u] = fwd_v.len();
        let us = adj_indptr[u] as usize;
        let ue = adj_indptr[u + 1] as usize;
        if us == ue {
            continue;
        }
        let n1_u = &adj_indices[us..ue];
        let deg_u = n1_u.len();
        advance_epoch::<WEIGHTED>(&mut marks, &mut epoch);
        marks[u] = epoch;
        non_leaf.clear();
        let mut skipped_bridge = false;
        let mut pot = 0usize;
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

        if pot <= max_2hop_per_node {
            if skipped_bridge {
                mark_truncated(
                    &mut truncated_bits,
                    u,
                    &mut n_truncated_2hop,
                    &mut any_truncated,
                );
            }
            if !WEIGHTED {
                for &(ws, deg_w) in &non_leaf {
                    let s = ws as usize;
                    for &v in &adj_indices[s..s + deg_w as usize] {
                        let vi = v as usize;
                        if v < u_u32 {
                            if !any_truncated || ((truncated_bits[vi >> 6] >> (vi & 63)) & 1) == 0 {
                                continue;
                            }
                        } else if v == u_u32 {
                            continue;
                        }
                        if marks[vi] != epoch {
                            marks[vi] = epoch;
                            if u_u32 < v {
                                fwd_v.push(v);
                            } else {
                                back_2hop.push((v, u_u32));
                                back_deg[vi] += 1;
                            }
                        }
                    }
                }
            } else {
                let seen_mark = epoch + 1;
                exact_buf.clear();
                row_weights.clear();
                for &(ws, deg_w) in &non_leaf {
                    let s = ws as usize;
                    let inv_w = 1.0_f64 / ((deg_w - 1) as f64);
                    for &v in &adj_indices[s..s + deg_w as usize] {
                        let vi = v as usize;
                        if v < u_u32 {
                            if !any_truncated || ((truncated_bits[vi >> 6] >> (vi & 63)) & 1) == 0 {
                                continue;
                            }
                        } else if v == u_u32 {
                            continue;
                        }
                        let m = marks[vi];
                        if m == epoch {
                            continue;
                        }
                        if m == seen_mark {
                            row_weights[pos_in_row[vi] as usize] += inv_w;
                        } else {
                            marks[vi] = seen_mark;
                            pos_in_row[vi] = exact_buf.len() as u32;
                            exact_buf.push(v);
                            row_weights.push(inv_w);
                        }
                    }
                }
                if !any_truncated {
                    fwd_v.extend_from_slice(&exact_buf);
                    for &w in &row_weights {
                        fwd_w.push(clamp_pos_f32(w));
                    }
                } else {
                    for (&v, &w) in exact_buf.iter().zip(row_weights.iter()) {
                        let w32 = clamp_pos_f32(w);
                        if u_u32 < v {
                            fwd_v.push(v);
                            fwd_w.push(w32);
                        } else {
                            back_2hop.push((v, u_u32));
                            back_w.push(w32);
                            back_deg[v as usize] += 1;
                        }
                    }
                }
            }
            continue;
        }

        // Pigeonhole lower bound: since `u in N1(w)` and at most `deg_u - 1` vertices in
        // `N1(w) \ {u}` can belong to `N1(u) \ {w}`, `|H2(u)| >= max_deg_w - deg_u`.
        // When this lower bound exceeds `max_2hop_per_node`, jump directly to RW sampling in O(1).
        let mut exceeded = max_deg_w.saturating_sub(deg_u) > max_2hop_per_node;
        if !exceeded && WEIGHTED && pot > max_2hop_per_node.saturating_mul(24) {
            // Very high potential: run a fast weightless probe first so nodes with
            // |H2(u)| > max_2hop_per_node skip all `pos_in_row`/`row_weights` work.
            let seen_probe = epoch + 1;
            let mut total_h2 = 0usize;
            'probe_fast: for &(ws, deg_w) in &non_leaf {
                let s = ws as usize;
                // SAFETY: `s + deg_w <= adj_indices.len()` and every `vi < n == marks.len()`.
                unsafe {
                    let base = adj_indices.as_ptr().add(s);
                    let marks_ptr = marks.as_mut_ptr();
                    for idx in 0..deg_w as usize {
                        let vi = *base.add(idx) as usize;
                        if *marks_ptr.add(vi) < epoch {
                            if total_h2 >= max_2hop_per_node {
                                exceeded = true;
                                break 'probe_fast;
                            }
                            total_h2 += 1;
                            *marks_ptr.add(vi) = seen_probe;
                        }
                    }
                }
            }
            if !exceeded {
                advance_epoch::<true>(&mut marks, &mut epoch);
                marks[u] = epoch;
                for &w in n1_u {
                    marks[w as usize] = epoch;
                }
            }
        }
        if !exceeded {
            // Single-pass exact-first probing when pot > max_2hop_per_node:
            // run RW only if |H2(u)| > max_2hop_per_node.
            exact_buf.clear();
            if WEIGHTED {
                row_weights.clear();
            }
            let seen_mark = if WEIGHTED { epoch + 1 } else { epoch };
            let mut total_h2 = 0usize;
            'probe: for &(ws, deg_w) in &non_leaf {
                let s = ws as usize;
                let inv_w = if WEIGHTED {
                    1.0_f64 / ((deg_w - 1) as f64)
                } else {
                    0.0
                };
                // SAFETY: `s + deg_w <= adj_indices.len()`, all `v < n`, and `pos_in_row`/`marks` have len `n`.
                unsafe {
                    let base = adj_indices.as_ptr().add(s);
                    let marks_ptr = marks.as_mut_ptr();
                    let pos_ptr = pos_in_row.as_mut_ptr();
                    let trunc_ptr = truncated_bits.as_ptr();
                    for idx in 0..deg_w as usize {
                        let v = *base.add(idx);
                        let vi = v as usize;
                        let m = *marks_ptr.add(vi);
                        if m == epoch {
                            continue;
                        }
                        if u_u32 < v
                            || (any_truncated && ((*trunc_ptr.add(vi >> 6) >> (vi & 63)) & 1) != 0)
                        {
                            if WEIGHTED && m == seen_mark {
                                let p = *pos_ptr.add(vi) as usize;
                                *row_weights.get_unchecked_mut(p) += inv_w;
                            } else {
                                if total_h2 >= max_2hop_per_node {
                                    exceeded = true;
                                    break 'probe;
                                }
                                total_h2 += 1;
                                *marks_ptr.add(vi) = seen_mark;
                                if WEIGHTED {
                                    *pos_ptr.add(vi) = exact_buf.len() as u32;
                                    row_weights.push(inv_w);
                                }
                                exact_buf.push(v);
                            }
                        } else {
                            if total_h2 >= max_2hop_per_node {
                                exceeded = true;
                                break 'probe;
                            }
                            total_h2 += 1;
                            *marks_ptr.add(vi) = epoch;
                        }
                    }
                }
            }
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
            if !any_truncated {
                fwd_v.extend_from_slice(&exact_buf);
                if WEIGHTED {
                    for &w in &row_weights {
                        fwd_w.push(clamp_pos_f32(w));
                    }
                }
            } else {
                for (idx, &v) in exact_buf.iter().enumerate() {
                    if u_u32 < v {
                        fwd_v.push(v);
                        if WEIGHTED {
                            fwd_w.push(clamp_pos_f32(row_weights[idx]));
                        }
                    } else {
                        back_2hop.push((v, u_u32));
                        if WEIGHTED {
                            back_w.push(clamp_pos_f32(row_weights[idx]));
                        }
                        back_deg[v as usize] += 1;
                    }
                }
            }
            continue;
        }

        mark_truncated(
            &mut truncated_bits,
            u,
            &mut n_truncated_2hop,
            &mut any_truncated,
        );
        advance_epoch::<WEIGHTED>(&mut marks, &mut epoch);
        marks[u] = epoch;
        for &w in n1_u {
            marks[w as usize] = epoch;
        }

        let max_draws = max_2hop_per_node.saturating_mul(4);
        if !WEIGHTED {
            let mut collected = 0usize;
            for _ in 0..max_draws {
                let (ws, deg_w) = non_leaf[rng.gen_range_usize(non_leaf.len())];
                let n1_w = &adj_indices[ws as usize..ws as usize + deg_w as usize];
                let v = sample_non_u_neighbor(n1_w, u_u32, &mut rng);
                let vi = v as usize;
                if marks[vi] != epoch {
                    marks[vi] = epoch;
                    if u_u32 < v {
                        fwd_v.push(v);
                    } else if ((truncated_bits[vi >> 6] >> (vi & 63)) & 1) != 0 {
                        back_2hop.push((v, u_u32));
                        back_deg[vi] += 1;
                    }
                    collected += 1;
                    if collected >= max_2hop_per_node {
                        break;
                    }
                }
            }
        } else {
            let seen_rw = epoch + 1;
            exact_buf.clear();
            row_hits.clear();
            let mut collected = 0usize;
            let nl_len = non_leaf.len();
            let mut draw = 0usize;
            // SAFETY: `nl_len >= 1`, all `(ws, deg_w)` in `non_leaf` satisfy `ws + deg_w <= adj_indices.len()`
            // and `deg_w >= 2`, and all `v` in `adj_indices` satisfy `(v as usize) < n`.
            unsafe {
                let nl_ptr = non_leaf.as_ptr();
                let adj_ptr = adj_indices.as_ptr();
                let marks_ptr = marks.as_mut_ptr();
                let pos_ptr = pos_in_row.as_mut_ptr();
                while draw < max_draws && collected < max_2hop_per_node {
                    draw += 1;
                    let b_idx = if nl_len == 1 {
                        0
                    } else {
                        rng.gen_range_usize(nl_len)
                    };
                    let (ws, deg_w) = *nl_ptr.add(b_idx);
                    let dw = deg_w as usize;
                    let n1_w_ptr = adj_ptr.add(ws as usize);
                    let v = if dw <= 2 {
                        let c0 = *n1_w_ptr;
                        if c0 == u_u32 && dw == 2 {
                            *n1_w_ptr.add(1)
                        } else {
                            c0
                        }
                    } else {
                        let j = rng.gen_range_usize(dw - 1);
                        let cand = *n1_w_ptr.add(j);
                        if cand == u_u32 {
                            *n1_w_ptr.add(dw - 1)
                        } else {
                            cand
                        }
                    };
                    let vi = v as usize;
                    let m = *marks_ptr.add(vi);
                    if m == epoch {
                        continue;
                    }
                    if m == seen_rw {
                        let p = *pos_ptr.add(vi) as usize;
                        *row_hits.get_unchecked_mut(p) += 1;
                    } else {
                        *marks_ptr.add(vi) = seen_rw;
                        *pos_ptr.add(vi) = exact_buf.len() as u32;
                        exact_buf.push(v);
                        row_hits.push(1);
                        collected += 1;
                    }
                }
                while draw < max_draws {
                    draw += 1;
                    let b_idx = if nl_len == 1 {
                        0
                    } else {
                        rng.gen_range_usize(nl_len)
                    };
                    let (ws, deg_w) = *nl_ptr.add(b_idx);
                    let dw = deg_w as usize;
                    let n1_w_ptr = adj_ptr.add(ws as usize);
                    let v = if dw <= 2 {
                        let c0 = *n1_w_ptr;
                        if c0 == u_u32 && dw == 2 {
                            *n1_w_ptr.add(1)
                        } else {
                            c0
                        }
                    } else {
                        let j = rng.gen_range_usize(dw - 1);
                        let cand = *n1_w_ptr.add(j);
                        if cand == u_u32 {
                            *n1_w_ptr.add(dw - 1)
                        } else {
                            cand
                        }
                    };
                    let vi = v as usize;
                    if *marks_ptr.add(vi) == seen_rw {
                        let p = *pos_ptr.add(vi) as usize;
                        *row_hits.get_unchecked_mut(p) += 1;
                    }
                }
            }
            let scale = (nl_len as f64) / (max_draws as f64);
            for (&v, &hits) in exact_buf.iter().zip(row_hits.iter()) {
                let w32 = clamp_pos_f32((hits as f64) * scale);
                if u_u32 < v {
                    fwd_v.push(v);
                    fwd_w.push(w32);
                } else if ((truncated_bits[v as usize >> 6] >> (v as usize & 63)) & 1) != 0 {
                    back_2hop.push((v, u_u32));
                    back_w.push(w32);
                    back_deg[v as usize] += 1;
                }
            }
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
        // Hub vertex 0 connects to 8 leaves {1..=8}, so node 0 has pot=0 and leaves have |H2|=7.
        // Vertex 9 connects to {10, 11}, and 10 connects to {12, 13}: |H2(9)|=2 <= cap=4.
        // Also connect leaf 1 to 9 so node 9 sees truncated node 1 (1 < 9) in its exact 2-hop set.
        let mut edges = Vec::new();
        for leaf in 1..=8u32 {
            edges.push((0, leaf));
        }
        edges.extend([(1, 9), (9, 10), (9, 11), (10, 12), (10, 13)]);
        let g = Graph::<()>::from_unweighted_edges(14, &edges, false, false)?;

        let (ra_pairs, ra_w) = extract_uncapped_1hop_2hop_pairs_ra(&g, None)?;
        let (rw_pairs, rw_w, trunc) =
            extract_sparse_1hop_2hop_pairs_random_walk_weighted(&g, 4, None, 42)?;
        // Leaves 2..=8 trigger pigeonhole (max_deg_w=9, deg_u=1 => 8 > 4); leaf 1 has deg_u=2 (7 > 4).
        assert_eq!(trunc, 8);

        // Verify exact row 9..=13 (none truncated, while earlier vertices 1..=8 ARE truncated):
        // every undirected pair involving u >= 9 and v >= 9 must match RA bit-for-bit.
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

        // Unweighted RW on the same mixed graph must also match exact non-truncated pairs.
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

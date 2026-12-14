use egraph_core::{CoreResult, DeterministicRng, Graph};

use super::super::graph::Sparse12HopPairs;
use super::super::two_hop::canonical_unweighted_1hop;
use super::capped_2hop_bucket::{
    clamp_pos_f32, finish_fwd_back_2hop_pairs, finish_fwd_back_2hop_pairs_weighted,
};
use super::capped_2hop_extract::sample_non_u_neighbor;
use super::capped_2hop_ra::{
    advance_epoch, collect_1hop_and_non_leaf_bits, is_canonical_undirected_csr,
};

#[inline(always)]
fn mark_truncated(truncated_bits: &mut [u64], u: usize, n_truncated_2hop: &mut usize) {
    truncated_bits[u >> 6] |= 1u64 << (u & 63);
    *n_truncated_2hop += 1;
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
    let mut back_2hop: Vec<(u32, u32)> = Vec::with_capacity(cap_est / 2);
    let mut back_w: Vec<f32> = if WEIGHTED {
        Vec::with_capacity(cap_est / 2)
    } else {
        Vec::new()
    };
    let mut back_deg = vec![0u32; n];
    let mut truncated_bits = vec![0u64; n.div_ceil(64)];
    let mut n_truncated_2hop = 0usize;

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
        advance_epoch::<WEIGHTED>(&mut marks, &mut epoch);
        marks[u] = epoch;
        non_leaf.clear();
        let mut skipped_bridge = false;
        let mut pot = 0usize;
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
        }
        if non_leaf.is_empty() {
            if skipped_bridge {
                mark_truncated(&mut truncated_bits, u, &mut n_truncated_2hop);
            }
            continue;
        }

        let u_u32 = u as u32;
        let need = pot.min(max_2hop_per_node);
        fwd_v.reserve(need);
        back_2hop.reserve(need);
        if WEIGHTED {
            fwd_w.reserve(need);
            back_w.reserve(need);
        }

        if pot <= max_2hop_per_node {
            if skipped_bridge {
                mark_truncated(&mut truncated_bits, u, &mut n_truncated_2hop);
            }
            if !WEIGHTED {
                for &(ws, deg_w) in &non_leaf {
                    let s = ws as usize;
                    for &v in &adj_indices[s..s + deg_w as usize] {
                        let vi = v as usize;
                        if marks[vi] != epoch {
                            marks[vi] = epoch;
                            if u_u32 < v {
                                fwd_v.push(v);
                            } else if ((truncated_bits[vi >> 6] >> (vi & 63)) & 1) != 0 {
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
                for (&v, &w) in exact_buf.iter().zip(row_weights.iter()) {
                    let w32 = clamp_pos_f32(w);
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
            continue;
        }

        // Exact-first probing when pot > max_2hop_per_node: run RW only if |H2(u)| > max_2hop_per_node.
        exact_buf.clear();
        if WEIGHTED {
            row_weights.clear();
        }
        let seen_mark = if WEIGHTED { epoch + 1 } else { epoch };
        let mut exceeded = false;
        'probe: for &(ws, deg_w) in &non_leaf {
            let s = ws as usize;
            let inv_w = if WEIGHTED {
                1.0_f64 / ((deg_w - 1) as f64)
            } else {
                0.0
            };
            for &v in &adj_indices[s..s + deg_w as usize] {
                let vi = v as usize;
                let m = marks[vi];
                if m == epoch {
                    continue;
                }
                if WEIGHTED && m == seen_mark {
                    row_weights[pos_in_row[vi] as usize] += inv_w;
                } else {
                    if exact_buf.len() >= max_2hop_per_node {
                        exceeded = true;
                        break 'probe;
                    }
                    marks[vi] = seen_mark;
                    if WEIGHTED {
                        pos_in_row[vi] = exact_buf.len() as u32;
                        row_weights.push(inv_w);
                    }
                    exact_buf.push(v);
                }
            }
        }

        if !exceeded {
            if skipped_bridge {
                mark_truncated(&mut truncated_bits, u, &mut n_truncated_2hop);
            }
            for (idx, &v) in exact_buf.iter().enumerate() {
                if u_u32 < v {
                    fwd_v.push(v);
                    if WEIGHTED {
                        fwd_w.push(clamp_pos_f32(row_weights[idx]));
                    }
                } else if ((truncated_bits[v as usize >> 6] >> (v as usize & 63)) & 1) != 0 {
                    back_2hop.push((v, u_u32));
                    if WEIGHTED {
                        back_w.push(clamp_pos_f32(row_weights[idx]));
                    }
                    back_deg[v as usize] += 1;
                }
            }
            continue;
        }

        mark_truncated(&mut truncated_bits, u, &mut n_truncated_2hop);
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
            for _ in 0..max_draws {
                let (ws, deg_w) = non_leaf[rng.gen_range_usize(non_leaf.len())];
                let n1_w = &adj_indices[ws as usize..ws as usize + deg_w as usize];
                let v = sample_non_u_neighbor(n1_w, u_u32, &mut rng);
                let vi = v as usize;
                let m = marks[vi];
                if m == epoch {
                    continue;
                }
                if m == seen_rw {
                    row_hits[pos_in_row[vi] as usize] += 1;
                } else if collected < max_2hop_per_node {
                    marks[vi] = seen_rw;
                    pos_in_row[vi] = exact_buf.len() as u32;
                    exact_buf.push(v);
                    row_hits.push(1);
                    collected += 1;
                }
            }
            let scale = (non_leaf.len() as f64) / (max_draws as f64);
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

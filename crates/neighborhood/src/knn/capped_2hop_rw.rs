use egraph_core::{CoreResult, DeterministicRng, Graph};

use super::super::graph::Sparse12HopPairs;
use super::super::two_hop::canonical_unweighted_1hop;
use super::capped_2hop_bucket::finish_fwd_back_2hop_pairs;
use super::capped_2hop_extract::sample_non_u_neighbor;

#[inline]
fn is_canonical_undirected_csr<W>(graph: &Graph<W>) -> bool {
    if graph.is_directed() {
        return false;
    }
    let n = graph.num_nodes();
    for u in 0..n {
        let u_u32 = u as u32;
        let row = graph.neighbors(u);
        if let Some((&first, rest)) = row.split_first() {
            if first == u_u32 {
                return false;
            }
            let mut prev = first;
            for &v in rest {
                if v <= prev || v == u_u32 {
                    return false;
                }
                prev = v;
            }
        }
    }
    true
}

#[inline]
fn collect_1hop_and_non_leaf_bits<W>(adj1: &Graph<W>) -> (Vec<u32>, Vec<u32>, Vec<u64>) {
    let n = adj1.num_nodes();
    let num_edges = adj1.num_edges();
    let mut u1: Vec<u32> = Vec::with_capacity(num_edges);
    let mut v1: Vec<u32> = Vec::with_capacity(num_edges);
    let mut non_leaf_bits = vec![0u64; n.div_ceil(64)];
    let indptr = adj1.indptr();
    let indices = adj1.indices();
    let u1_ptr = u1.as_mut_ptr();
    let v1_ptr = v1.as_mut_ptr();
    let mut len1 = 0usize;
    for (word_idx, word) in non_leaf_bits.iter_mut().enumerate() {
        let base = word_idx << 6;
        let end_u = (base + 64).min(n);
        let mut mask = 0u64;
        for u in base..end_u {
            // SAFETY: `u < n`, `indptr.len() == n + 1`, `len1 <= num_edges`.
            unsafe {
                let s = *indptr.get_unchecked(u) as usize;
                let e = *indptr.get_unchecked(u + 1) as usize;
                let deg = e - s;
                if deg > 1 {
                    mask |= 1u64 << (u - base);
                }
                let u_u32 = u as u32;
                let row = indices.get_unchecked(s..e);
                let first_gt = row.partition_point(|&v| v <= u_u32);
                for &v in row.get_unchecked(first_gt..) {
                    *u1_ptr.add(len1) = u_u32;
                    *v1_ptr.add(len1) = v;
                    len1 += 1;
                }
            }
        }
        *word = mask;
    }
    // SAFETY: `len1` elements written within `num_edges` capacity.
    unsafe {
        u1.set_len(len1);
        v1.set_len(len1);
    }
    (u1, v1, non_leaf_bits)
}

pub(in crate::knn) fn extract_sparse_1hop_2hop_pairs_random_walk<W>(
    graph: &Graph<W>,
    max_2hop_per_node: usize,
    max_bridge_degree: Option<usize>,
    seed: u64,
) -> CoreResult<(Sparse12HopPairs, usize)> {
    if is_canonical_undirected_csr(graph) {
        return extract_rw_on_canonical_csr(graph, max_2hop_per_node, max_bridge_degree, seed);
    }
    let adj1 = canonical_unweighted_1hop(graph)?;
    extract_rw_on_canonical_csr(&adj1, max_2hop_per_node, max_bridge_degree, seed)
}

fn extract_rw_on_canonical_csr<W>(
    adj1: &Graph<W>,
    max_2hop_per_node: usize,
    max_bridge_degree: Option<usize>,
    seed: u64,
) -> CoreResult<(Sparse12HopPairs, usize)> {
    let n = adj1.num_nodes();
    if n <= 1 || adj1.nnz() == 0 {
        return Ok((Sparse12HopPairs::default(), 0));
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
    let mut f_cap = fwd_v.capacity();
    let mut f_ptr = fwd_v.as_mut_ptr();
    let mut f_len = 0usize;
    let mut back_2hop: Vec<(u32, u32)> = Vec::with_capacity(cap_est / 2);
    let mut b_cap = back_2hop.capacity();
    let mut b_ptr = back_2hop.as_mut_ptr();
    let mut b_len = 0usize;
    let mut back_deg = vec![0u32; n];
    let mut truncated_bits = vec![0u64; n.div_ceil(64)];
    let mut n_truncated_2hop = 0usize;

    assert!(
        adj_indptr.len() > n
            && marks.len() >= n
            && non_leaf_bits.len() * 64 >= n
            && truncated_bits.len() * 64 >= n
            && back_deg.len() >= n
            && fwd_indptr.len() > n
    );
    let m_ptr = marks.as_mut_ptr();
    let idx_ptr = adj_indices.as_ptr();
    let ind_ptr = adj_indptr.as_ptr();
    let nlb_ptr = non_leaf_bits.as_ptr();
    let tb_ptr = truncated_bits.as_mut_ptr();
    let bd_ptr = back_deg.as_mut_ptr();

    for u in 0..n {
        // SAFETY: `u < n < fwd_indptr.len()`.
        unsafe {
            *fwd_indptr.get_unchecked_mut(u) = f_len;
        }
        // SAFETY: `u < n` and `adj_indptr.len() > n` verified above.
        let (us, ue) = unsafe { (*ind_ptr.add(u) as usize, *ind_ptr.add(u + 1) as usize) };
        if us == ue {
            continue;
        }
        let n1_u = unsafe { std::slice::from_raw_parts(idx_ptr.add(us), ue - us) };
        epoch = epoch.wrapping_add(1);
        if epoch == 0 {
            marks.fill(0);
            epoch = 1;
        }
        // SAFETY: `u < n` and every CSR neighbor `< n`.
        unsafe {
            *m_ptr.add(u) = epoch;
        }
        non_leaf.clear();
        let mut skipped_bridge = false;
        let mut pot = 0usize;
        for &w in n1_u {
            let wi = w as usize;
            // SAFETY: Validated CSR neighbor `wi < n`.
            unsafe {
                *m_ptr.add(wi) = epoch;
                // Skip dead-end leaves (deg == 1) in L1 cache without reading adj_indptr[wi].
                if ((*nlb_ptr.add(wi >> 6) >> (wi & 63)) & 1) == 0 {
                    continue;
                }
                let ws = *ind_ptr.add(wi);
                let deg_w = (*ind_ptr.add(wi + 1) - ws) as usize;
                if max_bridge_degree.is_some_and(|b| deg_w > b) {
                    skipped_bridge = true;
                    continue;
                }
                non_leaf.push((ws, deg_w as u32));
                pot = pot.saturating_add(deg_w - 1);
            }
        }
        if skipped_bridge || pot > max_2hop_per_node {
            // SAFETY: `u < n <= truncated_bits.len() * 64`.
            unsafe {
                *tb_ptr.add(u >> 6) |= 1u64 << (u & 63);
            }
            n_truncated_2hop += 1;
        }
        if non_leaf.is_empty() {
            continue;
        }

        let u_u32 = u as u32;
        let need = pot.min(max_2hop_per_node);
        if f_cap - f_len < need {
            // SAFETY: `f_len <= f_cap` and `[0..f_len)` elements are initialized.
            unsafe {
                fwd_v.set_len(f_len);
            }
            fwd_v.reserve(need);
            f_cap = fwd_v.capacity();
            f_ptr = fwd_v.as_mut_ptr();
        }
        if b_cap - b_len < need {
            // SAFETY: `b_len <= b_cap` and `[0..b_len)` elements are initialized.
            unsafe {
                back_2hop.set_len(b_len);
            }
            back_2hop.reserve(need);
            b_cap = back_2hop.capacity();
            b_ptr = back_2hop.as_mut_ptr();
        }
        if pot <= max_2hop_per_node {
            for &(ws, deg_w) in &non_leaf {
                let s = ws as usize;
                // SAFETY: Validated CSR slice, vertex indices `< n`, and `f_len < f_cap`, `b_len < b_cap`.
                unsafe {
                    for &v in std::slice::from_raw_parts(idx_ptr.add(s), deg_w as usize) {
                        let vi = v as usize;
                        let slot = m_ptr.add(vi);
                        if *slot != epoch {
                            *slot = epoch;
                            if u_u32 < v {
                                *f_ptr.add(f_len) = v;
                                f_len += 1;
                            } else if ((*tb_ptr.add(vi >> 6) >> (vi & 63)) & 1) != 0 {
                                *b_ptr.add(b_len) = (v, u_u32);
                                b_len += 1;
                                *bd_ptr.add(vi) += 1;
                            }
                        }
                    }
                }
            }
        } else {
            let max_draws = max_2hop_per_node.saturating_mul(4);
            let mut collected = 0usize;
            for _ in 0..max_draws {
                let (ws, deg_w) = non_leaf[rng.gen_range_usize(non_leaf.len())];
                let n1_w = &adj_indices[ws as usize..ws as usize + deg_w as usize];
                let v = sample_non_u_neighbor(n1_w, u_u32, &mut rng);
                let vi = v as usize;
                // SAFETY: `vi < n` and `collected < max_2hop_per_node == need <= f_cap - f_len`.
                unsafe {
                    let slot = m_ptr.add(vi);
                    if *slot != epoch {
                        *slot = epoch;
                        if u_u32 < v {
                            *f_ptr.add(f_len) = v;
                            f_len += 1;
                        } else if ((*tb_ptr.add(vi >> 6) >> (vi & 63)) & 1) != 0 {
                            *b_ptr.add(b_len) = (v, u_u32);
                            b_len += 1;
                            *bd_ptr.add(vi) += 1;
                        }
                        collected += 1;
                        if collected >= max_2hop_per_node {
                            break;
                        }
                    }
                }
            }
        }
    }
    fwd_indptr[n] = f_len;
    // SAFETY: `f_len <= fwd_v.capacity()` and `b_len <= back_2hop.capacity()`.
    unsafe {
        fwd_v.set_len(f_len);
        back_2hop.set_len(b_len);
    }

    Ok((
        finish_fwd_back_2hop_pairs(n, u1, v1, fwd_indptr, fwd_v, back_2hop, back_deg),
        n_truncated_2hop,
    ))
}

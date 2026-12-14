use egraph_core::{CoreResult, Graph};

use super::super::graph::Sparse12HopPairs;
use super::super::two_hop::canonical_unweighted_1hop_view;
use super::capped_2hop_bucket::{clamp_pos_f32, sort_lockstep_vw};

#[inline]
pub(super) fn is_canonical_undirected_csr<W>(graph: &Graph<W>) -> bool {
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
pub(super) fn collect_1hop_and_non_leaf_bits<W>(adj1: &Graph<W>) -> (Vec<u32>, Vec<u32>, Vec<u64>) {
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

#[inline(always)]
pub(super) fn advance_epoch<const WEIGHTED: bool>(marks: &mut [u8], epoch: &mut u8) {
    if WEIGHTED {
        if *epoch >= 253 {
            marks.fill(0);
            *epoch = 1;
        } else {
            *epoch += 2;
        }
    } else {
        *epoch = epoch.wrapping_add(1);
        if *epoch == 0 {
            marks.fill(0);
            *epoch = 1;
        }
    }
}

/// Extracts uncapped canonical 1+2-hop pairs alongside exact Resource-Allocation 2-hop weights
/// `sum_{w in N1(u) cap N1(v), 1 < deg(w) <= b} 1 / (deg(w) - 1)`.
pub(crate) fn extract_uncapped_1hop_2hop_pairs_ra<W>(
    graph: &Graph<W>,
    max_bridge_degree: Option<usize>,
) -> CoreResult<(Sparse12HopPairs, Vec<f32>)> {
    let adj1 = canonical_unweighted_1hop_view(graph)?;
    let n = adj1.num_nodes();
    if n <= 1 || adj1.nnz() == 0 {
        return Ok((Sparse12HopPairs::empty(), Vec::new()));
    }
    let indptr = adj1.indptr();
    let indices = adj1.indices();
    let mut u1 = Vec::with_capacity(adj1.num_edges());
    let mut v1 = Vec::with_capacity(adj1.num_edges());
    for u in 0..n {
        let u_u32 = u as u32;
        for &v in adj1.neighbors(u) {
            if u_u32 < v {
                u1.push(u_u32);
                v1.push(v);
            }
        }
    }
    if n <= 2 {
        return Ok((
            Sparse12HopPairs::from_validated_parts(u1, v1, Vec::new(), Vec::new()),
            Vec::new(),
        ));
    }

    let mut marks = vec![0u8; n];
    let mut epoch = 0u8;
    let mut pos_in_row = vec![0u32; n];
    let mut row_v: Vec<u32> = Vec::new();
    let mut row_w: Vec<f64> = Vec::new();
    let mut row_w32: Vec<f32> = Vec::new();
    let mut scratch: Vec<(u32, f32)> = Vec::new();
    let mut u2: Vec<u32> = Vec::new();
    let mut v2: Vec<u32> = Vec::new();
    let mut w2h: Vec<f32> = Vec::new();

    for u in 0..n {
        let n1_u = &indices[indptr[u] as usize..indptr[u + 1] as usize];
        if n1_u.is_empty() {
            continue;
        }
        advance_epoch::<true>(&mut marks, &mut epoch);
        let seen_mark = epoch + 1;
        marks[u] = epoch;
        for &w in n1_u {
            marks[w as usize] = epoch;
        }
        let u_u32 = u as u32;
        row_v.clear();
        row_w.clear();
        for &w in n1_u {
            let wi = w as usize;
            let ws = indptr[wi] as usize;
            let we = indptr[wi + 1] as usize;
            let deg_w = we - ws;
            if deg_w <= 1 || max_bridge_degree.is_some_and(|b| deg_w > b) {
                continue;
            }
            let inv_w = 1.0_f64 / ((deg_w - 1) as f64);
            for &v in &indices[ws..we] {
                if v <= u_u32 {
                    continue;
                }
                let vi = v as usize;
                let m = marks[vi];
                if m == epoch {
                    continue;
                }
                if m == seen_mark {
                    row_w[pos_in_row[vi] as usize] += inv_w;
                } else {
                    marks[vi] = seen_mark;
                    pos_in_row[vi] = row_v.len() as u32;
                    row_v.push(v);
                    row_w.push(inv_w);
                }
            }
        }
        if row_v.is_empty() {
            continue;
        }
        row_w32.clear();
        row_w32.extend(row_w.iter().map(|&w| clamp_pos_f32(w)));
        sort_lockstep_vw(&mut row_v, &mut row_w32, &mut scratch);
        u2.resize(u2.len() + row_v.len(), u_u32);
        v2.extend_from_slice(&row_v);
        w2h.extend_from_slice(&row_w32);
    }

    Ok((Sparse12HopPairs::from_validated_parts(u1, v1, u2, v2), w2h))
}

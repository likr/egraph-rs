//! Internal 1+2-hop extraction kernels for [`super::TwoHopSamplingMode`].

use egraph_core::{CoreResult, DeterministicRng, Graph, VisitStamp};

use super::super::graph::Sparse12HopPairs;
use super::super::two_hop::canonical_unweighted_1hop;

#[inline]
pub(super) fn super_hub_degree_threshold(n_nodes: usize) -> usize {
    64usize.max(n_nodes.isqrt())
}

#[inline]
pub(super) fn collect_1hop_pairs(adj1: &Graph<f64>) -> (Vec<u32>, Vec<u32>) {
    let n = adj1.num_nodes();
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
    (u1, v1)
}

#[inline]
pub(super) fn finish_2hop_pairs(
    u1: Vec<u32>,
    v1: Vec<u32>,
    mut raw_2hop: Vec<(u32, u32)>,
) -> Sparse12HopPairs {
    raw_2hop.sort_unstable();
    raw_2hop.dedup();
    let mut u2 = Vec::with_capacity(raw_2hop.len());
    let mut v2 = Vec::with_capacity(raw_2hop.len());
    for (a, b) in raw_2hop {
        u2.push(a);
        v2.push(b);
    }
    Sparse12HopPairs::from_validated_parts(u1, v1, u2, v2)
}

#[inline]
fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Chooses an allocation-free stride `s in 1..len` coprime to `len` (`len >= 2`).
#[inline]
fn choose_coprime_stride(len: usize, rng: &mut DeterministicRng) -> usize {
    if len <= 2 {
        return 1;
    }
    for _ in 0..32 {
        let candidate = 1 + rng.gen_range_usize(len - 1);
        if gcd_usize(candidate, len) == 1 {
            return candidate;
        }
    }
    let start = rng.gen_range_usize(len - 1);
    for offset in 0..(len - 1) {
        let candidate = 1 + ((start + offset) % (len - 1));
        if gcd_usize(candidate, len) == 1 {
            return candidate;
        }
    }
    1
}

/// Shuffles each equal-degree run inside `w_candidates` (already sorted by degree) in place
/// so equal-degree bridges have no ascending vertex-ID tie bias.
#[inline]
fn shuffle_equal_degree_runs(w_candidates: &mut [(usize, u32)], rng: &mut DeterministicRng) {
    let mut start = 0usize;
    while start < w_candidates.len() {
        let deg = w_candidates[start].0;
        let mut end = start + 1;
        while end < w_candidates.len() && w_candidates[end].0 == deg {
            end += 1;
        }
        if end - start > 1 {
            rng.shuffle(&mut w_candidates[start..end]);
        }
        start = end;
    }
}

/// Samples a neighbor distinct from `u_u32` in `O(1)` time when `n1_w` is a sorted symmetric
/// adjacency slice containing `u_u32`, falling back to `n1_w[0]` on singletons.
#[inline]
pub(super) fn sample_non_u_neighbor(n1_w: &[u32], u_u32: u32, rng: &mut DeterministicRng) -> u32 {
    let deg_w = n1_w.len();
    if deg_w >= 2 {
        let j = rng.gen_range_usize(deg_w - 1);
        let candidate = n1_w[j];
        if candidate == u_u32 {
            n1_w[deg_w - 1]
        } else {
            candidate
        }
    } else {
        n1_w[0]
    }
}

/// Guarded variant for irregular slices that may omit `u_u32`.
#[cfg(test)]
#[inline]
pub(super) fn sample_non_u_neighbor_guarded(
    n1_w: &[u32],
    u_u32: u32,
    rng: &mut DeterministicRng,
) -> u32 {
    let deg_w = n1_w.len();
    if deg_w >= 2 && n1_w.binary_search(&u_u32).is_ok() {
        sample_non_u_neighbor(n1_w, u_u32, rng)
    } else {
        n1_w[rng.gen_range_usize(deg_w)]
    }
}

pub(super) fn extract_sparse_1hop_2hop_pairs_degree_ordered<W>(
    graph: &Graph<W>,
    max_2hop_per_node: usize,
    max_bridge_degree: Option<usize>,
    seed: u64,
) -> CoreResult<(Sparse12HopPairs, usize)> {
    let adj1 = canonical_unweighted_1hop(graph)?;
    let n = adj1.num_nodes();
    if n <= 1 || adj1.nnz() == 0 {
        return Ok((Sparse12HopPairs::default(), 0));
    }

    let (u1, v1) = collect_1hop_pairs(&adj1);

    if max_2hop_per_node == 0 || n <= 2 {
        let mut n_truncated_2hop = 0usize;
        if max_2hop_per_node == 0 && n > 2 {
            for u in 0..n {
                if adj1
                    .neighbors(u)
                    .iter()
                    .any(|&w| adj1.degree(w as usize) > 1)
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

    let hub_threshold = match max_bridge_degree {
        Some(b) => super_hub_degree_threshold(n).min(b),
        None => super_hub_degree_threshold(n),
    };
    let mut w_candidates: Vec<(usize, u32)> = Vec::new();
    let mut rng = DeterministicRng::from_seed_u64(seed);
    let mut stamp = VisitStamp::new(n);
    let mut raw_2hop: Vec<(u32, u32)> = Vec::new();
    let mut n_truncated_2hop = 0usize;

    for u in 0..n {
        let n1_u = adj1.neighbors(u);
        if n1_u.is_empty() {
            continue;
        }
        stamp.clear();
        stamp.mark(u);
        w_candidates.clear();
        let mut truncated_u = false;
        let mut pot = 0usize;
        for &w in n1_u {
            stamp.mark(w as usize);
            let deg_w = adj1.degree(w as usize);
            if deg_w <= 1 {
                continue;
            }
            if deg_w > hub_threshold {
                truncated_u = true;
                continue;
            }
            w_candidates.push((deg_w, w));
            pot = pot.saturating_add(deg_w - 1);
        }
        w_candidates.sort_unstable();
        if pot > max_2hop_per_node {
            shuffle_equal_degree_runs(&mut w_candidates, &mut rng);
        }

        let u_u32 = u as u32;
        let mut collected = 0usize;
        for &(deg_w, w) in &w_candidates {
            let remaining = max_2hop_per_node - collected;
            if remaining == 0 {
                truncated_u = true;
                break;
            }
            let n1_w = adj1.neighbors(w as usize);
            if deg_w - 1 <= remaining {
                for &v in n1_w {
                    if stamp.visit(v as usize) {
                        raw_2hop.push(if u_u32 < v { (u_u32, v) } else { (v, u_u32) });
                        collected += 1;
                        if collected >= max_2hop_per_node {
                            truncated_u = true;
                            break;
                        }
                    }
                }
            } else {
                // Truncated bridge: traverse 0..deg_w via random-start coprime-stride indexing
                // without heap allocations so low vertex IDs are never preferentially sampled.
                let start = rng.gen_range_usize(deg_w);
                let stride = choose_coprime_stride(deg_w, &mut rng);
                let step_wrap = deg_w - stride;
                let mut idx = start;
                for _ in 0..deg_w {
                    let v = n1_w[idx];
                    idx = if idx >= step_wrap {
                        idx - step_wrap
                    } else {
                        idx + stride
                    };
                    if stamp.visit(v as usize) {
                        raw_2hop.push(if u_u32 < v { (u_u32, v) } else { (v, u_u32) });
                        collected += 1;
                        if collected >= max_2hop_per_node {
                            truncated_u = true;
                            break;
                        }
                    }
                }
            }
            if collected >= max_2hop_per_node {
                truncated_u = true;
                break;
            }
        }
        if truncated_u {
            n_truncated_2hop += 1;
        }
    }

    Ok((finish_2hop_pairs(u1, v1, raw_2hop), n_truncated_2hop))
}

pub(in crate::knn) fn extract_sparse_1hop_2hop_pairs_random_walk<W>(
    graph: &Graph<W>,
    max_2hop_per_node: usize,
    max_bridge_degree: Option<usize>,
    seed: u64,
) -> CoreResult<(Sparse12HopPairs, usize)> {
    let adj1 = canonical_unweighted_1hop(graph)?;
    let n = adj1.num_nodes();
    if n <= 1 || adj1.nnz() == 0 {
        return Ok((Sparse12HopPairs::default(), 0));
    }

    let (u1, v1) = collect_1hop_pairs(&adj1);
    if max_2hop_per_node == 0 || n <= 2 {
        let mut n_truncated_2hop = 0usize;
        if max_2hop_per_node == 0 && n > 2 {
            for u in 0..n {
                if adj1
                    .neighbors(u)
                    .iter()
                    .any(|&w| adj1.degree(w as usize) > 1)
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

    let mut non_leaf: Vec<u32> = Vec::new();
    let mut rng = DeterministicRng::from_seed_u64(seed);
    let mut stamp = VisitStamp::new(n);
    let mut raw_2hop: Vec<(u32, u32)> = Vec::new();
    let mut n_truncated_2hop = 0usize;

    for u in 0..n {
        let n1_u = adj1.neighbors(u);
        if n1_u.is_empty() {
            continue;
        }
        stamp.clear();
        stamp.mark(u);
        non_leaf.clear();
        let mut skipped_bridge = false;
        let mut pot = 0usize;
        for &w in n1_u {
            stamp.mark(w as usize);
            let deg_w = adj1.degree(w as usize);
            // Skip dead-end leaves (deg == 1) so star+branch hubs do not waste random-walk
            // draws bouncing straight back to u.
            if deg_w <= 1 {
                continue;
            }
            if max_bridge_degree.is_some_and(|b| deg_w > b) {
                skipped_bridge = true;
                continue;
            }
            non_leaf.push(w);
            pot = pot.saturating_add(deg_w - 1);
        }
        if skipped_bridge || pot > max_2hop_per_node {
            n_truncated_2hop += 1;
        }
        if non_leaf.is_empty() {
            continue;
        }

        let u_u32 = u as u32;
        if pot <= max_2hop_per_node {
            for &w in &non_leaf {
                for &v in adj1.neighbors(w as usize) {
                    if stamp.visit(v as usize) {
                        raw_2hop.push(if u_u32 < v { (u_u32, v) } else { (v, u_u32) });
                    }
                }
            }
        } else {
            let max_draws = max_2hop_per_node.saturating_mul(4);
            let mut collected = 0usize;
            for _ in 0..max_draws {
                let w = non_leaf[rng.gen_range_usize(non_leaf.len())];
                let n1_w = adj1.neighbors(w as usize);
                // `adj1` is a canonical symmetric simple CSR, so `u_u32` is present in `n1_w`
                // and `deg_w >= 2`; swap-with-last avoids bouncing back to `u` in O(1) time.
                let v = sample_non_u_neighbor(n1_w, u_u32, &mut rng);
                if stamp.visit(v as usize) {
                    raw_2hop.push(if u_u32 < v { (u_u32, v) } else { (v, u_u32) });
                    collected += 1;
                    if collected >= max_2hop_per_node {
                        break;
                    }
                }
            }
        }
    }

    Ok((finish_2hop_pairs(u1, v1, raw_2hop), n_truncated_2hop))
}

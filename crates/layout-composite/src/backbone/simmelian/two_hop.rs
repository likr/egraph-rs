use egraph_core::VisitStamp;

use super::{RankedNeighbor, SimpleUndirectedGraph};

#[inline]
fn filtered_tie_bounds(item: &RankedNeighbor, removed_tie_start: usize) -> (usize, usize) {
    if item.tie_end <= removed_tie_start {
        (item.tie_start, item.tie_end)
    } else if item.tie_start == removed_tie_start {
        (item.tie_start, item.tie_end - 1)
    } else {
        (item.tie_start - 1, item.tie_end - 1)
    }
}

pub(super) fn compute_two_hop_c4_induced_jaccard(
    g: &SimpleUndirectedGraph,
    ranked_lists: &[Vec<RankedNeighbor>],
    max_deg: usize,
) -> Vec<f64> {
    let n = g.num_nodes;
    let m = g.edges.len();
    let mut scores = vec![0.0_f64; m];
    if n == 0 || m == 0 || max_deg <= 1 {
        return scores;
    }

    let mut in_u = VisitStamp::new(n);
    let mut in_v = VisitStamp::new(n);
    let mut u_pos = vec![0usize; n];
    let mut v_pos = vec![0usize; n];
    let mut min_kv_for_u = vec![usize::MAX; max_deg];
    let mut min_ku_for_v = vec![usize::MAX; max_deg];
    let mut enter_ma = vec![0usize; max_deg + 1];
    let mut enter_mb = vec![0usize; max_deg + 1];
    let mut enter_inter = vec![0usize; max_deg + 1];

    for u in 0..n {
        let list_u = &ranked_lists[u];
        let deg_u = list_u.len();
        if deg_u <= 1 {
            continue;
        }
        in_u.clear();
        let mut deg_sum_u = 0usize;
        for (idx, item) in list_u.iter().enumerate() {
            let w = item.nbr as usize;
            in_u.mark(w);
            u_pos[w] = idx;
            deg_sum_u += (g.adj_indptr[w + 1] - g.adj_indptr[w]) as usize;
        }

        let start = g.adj_indptr[u] as usize;
        let end = g.adj_indptr[u + 1] as usize;
        for pos in start..end {
            let v = g.adj_indices[pos] as usize;
            if u >= v {
                continue;
            }
            let e_idx = g.adj_edge_id[pos] as usize;
            let list_v = &ranked_lists[v];
            let deg_v = list_v.len();
            let limit = (deg_u - 1).min(deg_v - 1);
            if limit == 0 {
                continue;
            }

            let v_idx_in_u = u_pos[v];
            let v_rm_ts = list_u[v_idx_in_u].tie_start;
            let mut u_idx_in_v = 0usize;
            let mut deg_sum_v = 0usize;
            in_v.clear();
            for (idx, item) in list_v.iter().enumerate() {
                let w = item.nbr as usize;
                if w == u {
                    u_idx_in_v = idx;
                } else {
                    in_v.mark(w);
                    v_pos[w] = idx;
                    deg_sum_v += (g.adj_indptr[w + 1] - g.adj_indptr[w]) as usize;
                }
            }
            let u_rm_ts = list_v[u_idx_in_v].tie_start;

            min_kv_for_u[..deg_u].fill(usize::MAX);
            min_ku_for_v[..deg_v].fill(usize::MAX);
            enter_ma[..=limit].fill(0);
            enter_mb[..=limit].fill(0);
            enter_inter[..=limit].fill(0);

            // Record 1-hop (triangle) witnesses for C3/C4-induced Jaccard.
            for (iu, item_u) in list_u.iter().enumerate() {
                let w = item_u.nbr as usize;
                if w != v && in_v.is_visited(w) {
                    let iv = v_pos[w];
                    let ku = filtered_tie_bounds(item_u, v_rm_ts).0 + 1;
                    let kv = filtered_tie_bounds(&list_v[iv], u_rm_ts).0 + 1;
                    min_kv_for_u[iu] = min_kv_for_u[iu].min(kv);
                    min_ku_for_v[iv] = min_ku_for_v[iv].min(ku);
                    let k_enter = ku.max(kv);
                    if k_enter <= limit {
                        enter_inter[k_enter] += 1;
                    }
                }
            }

            // Record 2-hop (quadrangle) witnesses across edges between N(u)\{v} and N(v)\{u}.
            let cost_u = deg_sum_u.saturating_sub(deg_v);
            let cost_v = deg_sum_v.saturating_sub(deg_u);
            if cost_u <= cost_v {
                for (iu, item_u) in list_u.iter().enumerate() {
                    let x = item_u.nbr as usize;
                    if x == v {
                        continue;
                    }
                    let ku = filtered_tie_bounds(item_u, v_rm_ts).0 + 1;
                    let xs = g.adj_indptr[x] as usize;
                    let xe = g.adj_indptr[x + 1] as usize;
                    for &y_u32 in &g.adj_indices[xs..xe] {
                        let y = y_u32 as usize;
                        if in_v.is_visited(y) {
                            let iv = v_pos[y];
                            let kv = filtered_tie_bounds(&list_v[iv], u_rm_ts).0 + 1;
                            min_kv_for_u[iu] = min_kv_for_u[iu].min(kv);
                            min_ku_for_v[iv] = min_ku_for_v[iv].min(ku);
                        }
                    }
                }
            } else {
                for (iv, item_v) in list_v.iter().enumerate() {
                    let y = item_v.nbr as usize;
                    if y == u {
                        continue;
                    }
                    let kv = filtered_tie_bounds(item_v, u_rm_ts).0 + 1;
                    let ys = g.adj_indptr[y] as usize;
                    let ye = g.adj_indptr[y + 1] as usize;
                    for &x_u32 in &g.adj_indices[ys..ye] {
                        let x = x_u32 as usize;
                        if x != v && in_u.is_visited(x) {
                            let iu = u_pos[x];
                            let ku = filtered_tie_bounds(&list_u[iu], v_rm_ts).0 + 1;
                            min_kv_for_u[iu] = min_kv_for_u[iu].min(kv);
                            min_ku_for_v[iv] = min_ku_for_v[iv].min(ku);
                        }
                    }
                }
            }

            for (iu, item_u) in list_u.iter().enumerate() {
                if iu != v_idx_in_u && min_kv_for_u[iu] != usize::MAX {
                    let ku = filtered_tie_bounds(item_u, v_rm_ts).0 + 1;
                    let k_enter = ku.max(min_kv_for_u[iu]);
                    if k_enter <= limit {
                        enter_ma[k_enter] += 1;
                    }
                }
            }
            for (iv, item_v) in list_v.iter().enumerate() {
                if iv != u_idx_in_v && min_ku_for_v[iv] != usize::MAX {
                    let kv = filtered_tie_bounds(item_v, u_rm_ts).0 + 1;
                    let k_enter = kv.max(min_ku_for_v[iv]);
                    if k_enter <= limit {
                        enter_mb[k_enter] += 1;
                    }
                }
            }

            let mut ma = 0usize;
            let mut mb = 0usize;
            let mut inter = 0usize;
            let mut best = 0.0_f64;
            for k in 1..=limit {
                ma += enter_ma[k];
                mb += enter_mb[k];
                inter += enter_inter[k];
                let idx_u = if k - 1 < v_idx_in_u { k - 1 } else { k };
                let idx_v = if k - 1 < u_idx_in_v { k - 1 } else { k };
                let size_a = filtered_tie_bounds(&list_u[idx_u], v_rm_ts).1;
                let size_b = filtered_tie_bounds(&list_v[idx_v], u_rm_ts).1;
                let union = size_a + size_b - inter;
                if union > 0 {
                    let score = ((ma + mb - inter) as f64) / (union as f64);
                    if score > best {
                        best = score;
                    }
                }
            }
            scores[e_idx] = best;
        }
    }

    scores
}

#[cfg(test)]
mod tests;
mod tree;

use std::collections::VecDeque;

use egraph_core::{CoreError, CoreResult, VisitStamp};
use tree::build_initial_tree;

pub(super) fn network_simplex_on_dag(
    n: usize,
    dag_indptr: &[u32],
    dag_indices: &[u32],
    lp_layers: &[u32],
) -> CoreResult<Vec<u32>> {
    if dag_indices.is_empty() {
        return Ok(vec![0u32; n]);
    }

    // Build reverse CSR of the DAG for weakly connected component discovery.
    let mut rev_counts = vec![0u32; n];
    for &v in dag_indices {
        rev_counts[v as usize] += 1;
    }
    let mut rev_indptr = Vec::with_capacity(n + 1);
    rev_indptr.push(0u32);
    let mut acc = 0u32;
    for &c in &rev_counts {
        acc += c;
        rev_indptr.push(acc);
    }
    let mut rev_cursor = rev_indptr[..n].to_vec();
    let mut rev_indices = vec![0u32; dag_indices.len()];
    for u in 0..n {
        let start = dag_indptr[u] as usize;
        let end = dag_indptr[u + 1] as usize;
        for &v in &dag_indices[start..end] {
            let dst = rev_cursor[v as usize] as usize;
            rev_indices[dst] = u as u32;
            rev_cursor[v as usize] += 1;
        }
    }

    let mut out_layers = vec![0u32; n];
    let mut visited = VisitStamp::new(n);
    let mut global_to_local = vec![u32::MAX; n];
    let mut comp_nodes: Vec<u32> = Vec::new();
    let mut comp_queue: VecDeque<u32> = VecDeque::new();

    for start_node in 0..n {
        if !visited.visit(start_node) {
            continue;
        }
        comp_nodes.clear();
        comp_queue.push_back(start_node as u32);
        while let Some(u) = comp_queue.pop_front() {
            comp_nodes.push(u);
            let us = u as usize;
            for &v in &dag_indices[dag_indptr[us] as usize..dag_indptr[us + 1] as usize] {
                if visited.visit(v as usize) {
                    comp_queue.push_back(v);
                }
            }
            for &v in &rev_indices[rev_indptr[us] as usize..rev_indptr[us + 1] as usize] {
                if visited.visit(v as usize) {
                    comp_queue.push_back(v);
                }
            }
        }

        let k = comp_nodes.len();
        if k <= 1 {
            out_layers[comp_nodes[0] as usize] = 0;
            continue;
        }

        comp_nodes.sort_unstable();
        for (local_idx, &global_u) in comp_nodes.iter().enumerate() {
            global_to_local[global_u as usize] = local_idx as u32;
        }

        let mut comp_edges: Vec<(u32, u32)> = Vec::new();
        let mut rank: Vec<i64> = Vec::with_capacity(k);
        for (local_u, &global_u) in comp_nodes.iter().enumerate() {
            rank.push(lp_layers[global_u as usize] as i64);
            let gs = global_u as usize;
            for &global_v in &dag_indices[dag_indptr[gs] as usize..dag_indptr[gs + 1] as usize] {
                let local_v = global_to_local[global_v as usize];
                comp_edges.push((local_u as u32, local_v));
            }
        }

        solve_component_network_simplex(k, &comp_edges, &mut rank)?;

        let min_rank = rank.iter().copied().min().unwrap_or(0);
        for (local_u, &global_u) in comp_nodes.iter().enumerate() {
            let delta = rank[local_u] - min_rank;
            out_layers[global_u as usize] = u32::try_from(delta)
                .map_err(|_| CoreError::invalid_input("assigned layer index exceeds u32::MAX"))?;
            global_to_local[global_u as usize] = u32::MAX;
        }
    }

    // Ensure global min layer is 0 (each component already has min_rank == 0).
    Ok(out_layers)
}

fn solve_component_network_simplex(
    k: usize,
    edges: &[(u32, u32)],
    rank: &mut [i64],
) -> CoreResult<()> {
    let m = edges.len();
    if k <= 1 || m == 0 {
        return Ok(());
    }
    let max_pivots = (k.saturating_mul(m)).clamp(10_000, 500_000);
    solve_component_network_simplex_with_limit(k, edges, rank, max_pivots)
}

fn solve_component_network_simplex_with_limit(
    k: usize,
    edges: &[(u32, u32)],
    rank: &mut [i64],
    max_pivots: usize,
) -> CoreResult<()> {
    let m = edges.len();
    if k <= 1 || m == 0 {
        return Ok(());
    }

    // Build undirected incidence CSR of component edges: each edge e=(u,v) appears at u and v.
    let mut deg = vec![0u32; k];
    let mut node_balance = vec![0i64; k];
    for &(u, v) in edges {
        deg[u as usize] += 1;
        deg[v as usize] += 1;
        node_balance[u as usize] -= 1;
        node_balance[v as usize] += 1;
    }
    let mut adj_indptr = Vec::with_capacity(k + 1);
    adj_indptr.push(0u32);
    let mut acc = 0u32;
    for &d in &deg {
        acc += d;
        adj_indptr.push(acc);
    }
    let mut adj_cursor = adj_indptr[..k].to_vec();
    let mut adj_to = vec![0u32; acc as usize];
    let mut adj_eidx = vec![0u32; acc as usize];
    for (e_idx, &(u, v)) in edges.iter().enumerate() {
        let eu = adj_cursor[u as usize] as usize;
        adj_to[eu] = v;
        adj_eidx[eu] = e_idx as u32;
        adj_cursor[u as usize] += 1;

        let ev = adj_cursor[v as usize] as usize;
        adj_to[ev] = u;
        adj_eidx[ev] = e_idx as u32;
        adj_cursor[v as usize] += 1;
    }

    // 1-2. Feasible tight spanning tree & initial postorder build.
    let mut is_tree_edge = vec![false; m];
    let mut tree = build_initial_tree(
        k,
        edges,
        &adj_indptr,
        &adj_to,
        &adj_eidx,
        &node_balance,
        rank,
        &mut is_tree_edge,
    )?;

    let mut rev_path: Vec<u32> = Vec::new();
    let mut old_sb: Vec<i64> = Vec::new();
    let mut old_pe: Vec<u32> = Vec::new();
    let mut old_dir: Vec<bool> = Vec::new();

    // 3. Incremental Network Simplex pivoting loop (no full DFS per pivot).
    for _pivot in 0..max_pivots {
        let mut best_leave: Option<(u32, i64, u32)> = None;
        let mut write = 0usize;
        for read in 0..tree.neg_nodes.len() {
            let x = tree.neg_nodes[read];
            let xs = x as usize;
            if !tree.in_neg[xs] {
                continue;
            }
            let cv = tree.cut_val(xs);
            if cv < 0 {
                tree.neg_nodes[write] = x;
                write += 1;
                let e_idx = tree.parent_eidx[xs];
                match best_leave {
                    None => best_leave = Some((x, cv, e_idx)),
                    Some((_, best_cut, best_e)) => {
                        if cv < best_cut || (cv == best_cut && e_idx < best_e) {
                            best_leave = Some((x, cv, e_idx));
                        }
                    }
                }
            } else {
                tree.in_neg[xs] = false;
            }
        }
        tree.neg_nodes.truncate(write);

        let Some((leave_node, _, e_leave_u32)) = best_leave else {
            return Ok(());
        };
        let e_leave = e_leave_u32 as usize;
        let ln_low = tree.low[leave_node as usize];
        let ln_lim = tree.lim[leave_node as usize];
        let sub_size = (ln_lim - ln_low + 1) as usize;
        let comp_size = k - sub_size;
        let head_is_subtree = tree.parent_dir_down[leave_node as usize];

        // Scan only edges incident to the smaller half (`min(sub_size, comp_size) <= k/2`).
        let mut best_enter: Option<(usize, i64)> = None;
        let update_enter = |e_idx: usize, best: &mut Option<(usize, i64)>| {
            let (ea, eb) = edges[e_idx];
            let slack = rank[eb as usize] - rank[ea as usize] - 1;
            match *best {
                None => *best = Some((e_idx, slack)),
                Some((be, bs)) => {
                    if slack < bs || (slack == bs && e_idx < be) {
                        *best = Some((e_idx, slack));
                    }
                }
            }
        };

        if sub_size <= comp_size {
            for &y in &tree.post_to_node[ln_low as usize..=ln_lim as usize] {
                for pos in adj_indptr[y as usize] as usize..adj_indptr[y as usize + 1] as usize {
                    let e_idx = adj_eidx[pos] as usize;
                    if is_tree_edge[e_idx] {
                        continue;
                    }
                    let other = adj_to[pos];
                    if tree.is_in_subtree(leave_node, other) {
                        continue;
                    }
                    let valid = if head_is_subtree {
                        edges[e_idx].0 == y
                    } else {
                        edges[e_idx].1 == y
                    };
                    if valid {
                        update_enter(e_idx, &mut best_enter);
                    }
                }
            }
        } else {
            for slice in [
                &tree.post_to_node[..ln_low as usize],
                &tree.post_to_node[(ln_lim as usize + 1)..],
            ] {
                for &y in slice {
                    for pos in adj_indptr[y as usize] as usize..adj_indptr[y as usize + 1] as usize
                    {
                        let e_idx = adj_eidx[pos] as usize;
                        if is_tree_edge[e_idx] {
                            continue;
                        }
                        let other = adj_to[pos];
                        if !tree.is_in_subtree(leave_node, other) {
                            continue;
                        }
                        let valid = if head_is_subtree {
                            edges[e_idx].1 == y
                        } else {
                            edges[e_idx].0 == y
                        };
                        if valid {
                            update_enter(e_idx, &mut best_enter);
                        }
                    }
                }
            }
        }

        let Some((e_enter, delta)) = best_enter else {
            return Err(CoreError::numerical_breakdown(
                "network_simplex found no entering edge for negative-cut tree edge",
            ));
        };

        // Shift ranks exclusively on the smaller half (`<= k/2` updates).
        if delta != 0 {
            if sub_size <= comp_size {
                let signed_delta = if head_is_subtree { delta } else { -delta };
                for &y in &tree.post_to_node[ln_low as usize..=ln_lim as usize] {
                    rank[y as usize] += signed_delta;
                }
            } else {
                let signed_delta = if head_is_subtree { -delta } else { delta };
                for &y in &tree.post_to_node[..ln_low as usize] {
                    rank[y as usize] += signed_delta;
                }
                for &y in &tree.post_to_node[(ln_lim as usize + 1)..] {
                    rank[y as usize] += signed_delta;
                }
            }
        }

        is_tree_edge[e_leave] = false;
        is_tree_edge[e_enter] = true;

        // Incremental tree re-rooting, sub_balance update, and local `low`/`lim` renumbering.
        let (ea, eb) = edges[e_enter];
        let (u_sub, v_comp) = if tree.is_in_subtree(leave_node, ea) {
            (ea, eb)
        } else {
            (eb, ea)
        };
        let p_old = tree.parent[leave_node as usize];
        let sb_leave = tree.sub_balance[leave_node as usize];

        let mut lca = p_old;
        while !tree.is_in_subtree(lca, v_comp) {
            lca = tree.parent[lca as usize];
        }
        let lca_low = tree.low[lca as usize];

        let mut x = p_old;
        while x != lca {
            tree.sub_balance[x as usize] -= sb_leave;
            tree.refresh_neg_entry(x);
            x = tree.parent[x as usize];
        }
        let mut x = v_comp;
        while x != lca {
            tree.sub_balance[x as usize] += sb_leave;
            tree.refresh_neg_entry(x);
            x = tree.parent[x as usize];
        }

        rev_path.clear();
        old_sb.clear();
        old_pe.clear();
        old_dir.clear();
        let mut cur = u_sub;
        loop {
            rev_path.push(cur);
            old_sb.push(tree.sub_balance[cur as usize]);
            if cur == leave_node {
                break;
            }
            old_pe.push(tree.parent_eidx[cur as usize]);
            old_dir.push(tree.parent_dir_down[cur as usize]);
            cur = tree.parent[cur as usize];
        }

        tree.detach_child(leave_node);
        for &w in &rev_path[..rev_path.len() - 1] {
            tree.detach_child(w);
        }

        tree.parent[u_sub as usize] = v_comp;
        tree.parent_eidx[u_sub as usize] = e_enter as u32;
        tree.parent_dir_down[u_sub as usize] = edges[e_enter].0 == v_comp;
        tree.sub_balance[u_sub as usize] = sb_leave;
        tree.attach_child(v_comp, u_sub);
        tree.refresh_neg_entry(u_sub);

        for idx in 1..rev_path.len() {
            let child = rev_path[idx];
            let new_parent = rev_path[idx - 1];
            tree.parent[child as usize] = new_parent;
            tree.parent_eidx[child as usize] = old_pe[idx - 1];
            tree.parent_dir_down[child as usize] = !old_dir[idx - 1];
            tree.sub_balance[child as usize] = sb_leave - old_sb[idx - 1];
            tree.attach_child(new_parent, child);
            tree.refresh_neg_entry(child);
        }

        tree.renumber_postorder(lca, lca_low);
    }

    // Check once more after the final pivot in case iteration max_pivots completed optimality.
    let still_negative = tree
        .neg_nodes
        .iter()
        .any(|&x| tree.in_neg[x as usize] && tree.cut_val(x as usize) < 0);
    if still_negative {
        return Err(CoreError::numerical_breakdown(format!(
            "network_simplex exceeded max_pivots={max_pivots} before reaching cut-value optimality"
        )));
    }
    Ok(())
}

use std::collections::VecDeque;

use egraph_core::{CoreError, CoreResult};

#[derive(Default)]
pub(super) struct TreeState {
    pub(super) parent: Vec<u32>,
    pub(super) parent_eidx: Vec<u32>,
    pub(super) parent_dir_down: Vec<bool>,
    pub(super) first_child: Vec<u32>,
    pub(super) next_sibling: Vec<u32>,
    pub(super) prev_sibling: Vec<u32>,
    pub(super) low: Vec<u32>,
    pub(super) lim: Vec<u32>,
    pub(super) post_to_node: Vec<u32>,
    pub(super) sub_balance: Vec<i64>,
    pub(super) in_neg: Vec<bool>,
    pub(super) neg_nodes: Vec<u32>,
    dfs_stack: Vec<(u32, u32)>,
}

impl TreeState {
    pub(super) fn new(k: usize, node_balance: &[i64]) -> Self {
        Self {
            parent: vec![u32::MAX; k],
            parent_eidx: vec![u32::MAX; k],
            parent_dir_down: vec![false; k],
            first_child: vec![u32::MAX; k],
            next_sibling: vec![u32::MAX; k],
            prev_sibling: vec![u32::MAX; k],
            low: vec![0u32; k],
            lim: vec![0u32; k],
            post_to_node: vec![0u32; k],
            sub_balance: node_balance.to_vec(),
            in_neg: vec![false; k],
            neg_nodes: Vec::new(),
            dfs_stack: Vec::with_capacity(k),
        }
    }

    #[inline]
    pub(super) fn attach_child(&mut self, parent: u32, child: u32) {
        let old_head = self.first_child[parent as usize];
        self.next_sibling[child as usize] = old_head;
        self.prev_sibling[child as usize] = u32::MAX;
        if old_head != u32::MAX {
            self.prev_sibling[old_head as usize] = child;
        }
        self.first_child[parent as usize] = child;
    }

    #[inline]
    pub(super) fn detach_child(&mut self, child: u32) {
        let p = self.parent[child as usize];
        let prev = self.prev_sibling[child as usize];
        let next = self.next_sibling[child as usize];
        if prev != u32::MAX {
            self.next_sibling[prev as usize] = next;
        } else if p != u32::MAX {
            self.first_child[p as usize] = next;
        }
        if next != u32::MAX {
            self.prev_sibling[next as usize] = prev;
        }
        self.prev_sibling[child as usize] = u32::MAX;
        self.next_sibling[child as usize] = u32::MAX;
    }

    #[inline]
    pub(super) fn cut_val(&self, x: usize) -> i64 {
        let sb = self.sub_balance[x];
        if self.parent_dir_down[x] { sb } else { -sb }
    }

    #[inline]
    pub(super) fn refresh_neg_entry(&mut self, x: u32) {
        if x == 0 {
            return;
        }
        let xs = x as usize;
        if self.cut_val(xs) < 0 {
            if !self.in_neg[xs] {
                self.in_neg[xs] = true;
                self.neg_nodes.push(x);
            }
        } else {
            self.in_neg[xs] = false;
        }
    }

    pub(super) fn renumber_postorder(&mut self, root: u32, start_t: u32) {
        self.dfs_stack.clear();
        self.dfs_stack.push((root, self.first_child[root as usize]));
        let mut timer = start_t;
        while let Some(&mut (u, ref mut cur_c)) = self.dfs_stack.last_mut() {
            if *cur_c != u32::MAX {
                let child = *cur_c;
                *cur_c = self.next_sibling[child as usize];
                self.dfs_stack
                    .push((child, self.first_child[child as usize]));
            } else {
                self.dfs_stack.pop();
                let us = u as usize;
                let t = timer;
                timer += 1;
                self.lim[us] = t;
                self.post_to_node[t as usize] = u;
                let fc = self.first_child[us];
                self.low[us] = if fc == u32::MAX {
                    t
                } else {
                    self.low[fc as usize]
                };
            }
        }
    }

    #[inline]
    pub(super) fn is_in_subtree(&self, ancestor: u32, node: u32) -> bool {
        let l = self.lim[node as usize];
        l >= self.low[ancestor as usize] && l <= self.lim[ancestor as usize]
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_initial_tree(
    k: usize,
    edges: &[(u32, u32)],
    adj_indptr: &[u32],
    adj_to: &[u32],
    adj_eidx: &[u32],
    node_balance: &[i64],
    rank: &mut [i64],
    is_tree_edge: &mut [bool],
) -> CoreResult<TreeState> {
    let mut in_tree = vec![false; k];
    in_tree[0] = true;
    let mut tree_count = 1usize;
    let mut bfs_q = VecDeque::with_capacity(k);
    bfs_q.push_back(0u32);

    while tree_count < k {
        while let Some(u) = bfs_q.pop_front() {
            let start = adj_indptr[u as usize] as usize;
            let end = adj_indptr[u as usize + 1] as usize;
            for pos in start..end {
                let v = adj_to[pos];
                if in_tree[v as usize] {
                    continue;
                }
                let e_idx = adj_eidx[pos] as usize;
                let (ea, eb) = edges[e_idx];
                if rank[eb as usize] - rank[ea as usize] == 1 {
                    in_tree[v as usize] = true;
                    is_tree_edge[e_idx] = true;
                    tree_count += 1;
                    bfs_q.push_back(v);
                }
            }
        }

        if tree_count >= k {
            break;
        }

        let mut best_slack = i64::MAX;
        let mut best_delta = 0i64;
        let mut best_seed = 0u32;

        for &(ea, eb) in edges {
            let a_in = in_tree[ea as usize];
            let b_in = in_tree[eb as usize];
            if a_in == b_in {
                continue;
            }
            let slack = rank[eb as usize] - rank[ea as usize] - 1;
            if slack < best_slack {
                best_slack = slack;
                if a_in {
                    best_delta = slack;
                    best_seed = ea;
                } else {
                    best_delta = -slack;
                    best_seed = eb;
                }
            }
        }

        if best_slack == i64::MAX {
            break;
        }
        if best_delta != 0 {
            for (x, in_t) in in_tree.iter().enumerate() {
                if *in_t {
                    rank[x] += best_delta;
                }
            }
        }
        bfs_q.push_back(best_seed);
    }

    let mut tree = TreeState::new(k, node_balance);
    let mut init_stack: Vec<(u32, usize)> = Vec::with_capacity(k);
    let mut visited_count = 0usize;
    let mut visited_tree = vec![false; k];
    visited_tree[0] = true;
    init_stack.push((0, adj_indptr[0] as usize));
    while let Some(&mut (u, ref mut pos)) = init_stack.last_mut() {
        let end = adj_indptr[u as usize + 1] as usize;
        if *pos < end {
            let cur_pos = *pos;
            *pos += 1;
            let e_idx = adj_eidx[cur_pos] as usize;
            if !is_tree_edge[e_idx] {
                continue;
            }
            let v = adj_to[cur_pos];
            if visited_tree[v as usize] {
                continue;
            }
            visited_tree[v as usize] = true;
            tree.parent[v as usize] = u;
            tree.parent_eidx[v as usize] = e_idx as u32;
            tree.parent_dir_down[v as usize] = edges[e_idx].0 == u;
            tree.attach_child(u, v);
            init_stack.push((v, adj_indptr[v as usize] as usize));
        } else {
            init_stack.pop();
            visited_count += 1;
        }
    }
    if visited_count != k {
        return Err(CoreError::invalid_input(
            "network_simplex component spanning tree failed to span all nodes",
        ));
    }

    tree.renumber_postorder(0, 0);
    for t in 0..(k - 1) {
        let x = tree.post_to_node[t] as usize;
        let p = tree.parent[x] as usize;
        tree.sub_balance[p] += tree.sub_balance[x];
        tree.refresh_neg_entry(x as u32);
    }

    Ok(tree)
}

//! Hierarchical compound-graph tree representation and cluster-parent augmentation.

use egraph_core::{CoreError, CoreResult, Graph};

/// Validated arbitrary-depth compound-graph inclusion hierarchy over `0..num_nodes`.
///
/// Represents the rooted nesting forest $F$ of a compound graph $C = (V, E, F)$:
/// - `parents[u] == None` denotes a root-level vertex.
/// - `parents[u] == Some(p)` denotes `u` is a direct child of compound node `p`.
/// - Empty (childless) compound nodes are supported via [`CompoundHierarchy::with_compound_flags`].
/// - Ancestor-descendant adjacency edges in `E` are rejected fail-fast.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompoundHierarchy {
    num_nodes: usize,
    parents: Vec<Option<u32>>,
    is_compound: Vec<bool>,
    depths: Vec<u32>,
    root_children: Vec<u32>,
    children: Vec<Vec<u32>>,
    pre_order: Vec<u32>,
    post_order: Vec<u32>,
    non_empty_compounds_post_order: Vec<u32>,
    tin: Vec<u32>,
    tout: Vec<u32>,
}

impl CompoundHierarchy {
    /// Builds a [`CompoundHierarchy`] from `parents`, inferring `is_compound[p] = true` iff
    /// node `p` is referenced as the parent of at least one child.
    pub fn new<W>(graph: &Graph<W>, parents: &[Option<u32>]) -> CoreResult<Self> {
        let n = graph.num_nodes();
        if parents.len() != n {
            return Err(CoreError::dimension_mismatch(
                n,
                parents.len(),
                "CompoundHierarchy::parents",
            ));
        }
        let mut is_compound = vec![false; n];
        for (v, &p_opt) in parents.iter().enumerate() {
            if let Some(p) = p_opt {
                let pi = p as usize;
                if pi >= n {
                    return Err(CoreError::index_out_of_bounds(
                        pi,
                        n,
                        "CompoundHierarchy::parents",
                    ));
                }
                if pi == v {
                    return Err(CoreError::invalid_input(format!("self-parent on node {v}")));
                }
                is_compound[pi] = true;
            }
        }
        Self::with_compound_flags(graph, parents, &is_compound)
    }

    /// Builds a [`CompoundHierarchy`] with explicit `is_compound` flags, enabling childless
    /// (empty) compound nodes while rejecting any parent node whose `is_compound` flag is `false`.
    pub fn with_compound_flags<W>(
        graph: &Graph<W>,
        parents: &[Option<u32>],
        is_compound: &[bool],
    ) -> CoreResult<Self> {
        let n = graph.num_nodes();
        if parents.len() != n {
            return Err(CoreError::dimension_mismatch(
                n,
                parents.len(),
                "CompoundHierarchy::parents",
            ));
        }
        if is_compound.len() != n {
            return Err(CoreError::dimension_mismatch(
                n,
                is_compound.len(),
                "CompoundHierarchy::is_compound",
            ));
        }

        let mut root_children = Vec::new();
        let mut children = vec![Vec::new(); n];
        for (v, &p_opt) in parents.iter().enumerate() {
            let v_u32 = v as u32;
            match p_opt {
                None => root_children.push(v_u32),
                Some(p) => {
                    let pi = p as usize;
                    if pi >= n {
                        return Err(CoreError::index_out_of_bounds(
                            pi,
                            n,
                            "CompoundHierarchy::parents",
                        ));
                    }
                    if pi == v {
                        return Err(CoreError::invalid_input(format!("self-parent on node {v}")));
                    }
                    if !is_compound[pi] {
                        return Err(CoreError::invalid_input(format!(
                            "parent node {p} of node {v} is not marked as compound"
                        )));
                    }
                    children[pi].push(v_u32);
                }
            }
        }

        // Detect cycles iteratively and verify every node is reachable from a root.
        let mut state = vec![0u8; n]; // 0 = unvisited, 1 = on path, 2 = verified
        let mut path = Vec::new();
        for start in 0..n {
            if state[start] != 0 {
                continue;
            }
            path.clear();
            let mut cur = Some(start as u32);
            while let Some(u) = cur {
                let ui = u as usize;
                match state[ui] {
                    0 => {
                        state[ui] = 1;
                        path.push(ui);
                        cur = parents[ui];
                    }
                    1 => {
                        return Err(CoreError::invalid_input(
                            "cycle detected in compound parent hierarchy",
                        ));
                    }
                    _ => break,
                }
            }
            for &node_idx in &path {
                state[node_idx] = 2;
            }
        }

        // Iterative DFS across root forest to compute depths, Euler tour times, pre/post orders.
        let mut depths = vec![0u32; n];
        let mut pre_order = Vec::with_capacity(n);
        let mut post_order = Vec::with_capacity(n);
        let mut non_empty_compounds_post_order = Vec::new();
        let mut tin = vec![0u32; n];
        let mut tout = vec![0u32; n];
        let mut timer = 0u32;

        // Stack stores (node, next_child_idx, entered).
        let mut stack: Vec<(u32, usize, bool)> = Vec::with_capacity(n);
        for &r in &root_children {
            stack.push((r, 0, false));
            while let Some((u, child_idx, entered)) = stack.last_mut() {
                let ui = *u as usize;
                if !*entered {
                    *entered = true;
                    tin[ui] = timer;
                    timer += 1;
                    depths[ui] = match parents[ui] {
                        None => 0,
                        Some(p) => depths[p as usize] + 1,
                    };
                    pre_order.push(*u);
                }
                if *child_idx < children[ui].len() {
                    let c = children[ui][*child_idx];
                    *child_idx += 1;
                    stack.push((c, 0, false));
                } else {
                    let u_val = *u;
                    stack.pop();
                    tout[ui] = timer;
                    timer += 1;
                    post_order.push(u_val);
                    if !children[ui].is_empty() {
                        non_empty_compounds_post_order.push(u_val);
                    }
                }
            }
        }

        debug_assert_eq!(pre_order.len(), n);
        debug_assert_eq!(post_order.len(), n);

        let hierarchy = Self {
            num_nodes: n,
            parents: parents.to_vec(),
            is_compound: is_compound.to_vec(),
            depths,
            root_children,
            children,
            pre_order,
            post_order,
            non_empty_compounds_post_order,
            tin,
            tout,
        };

        // Reject any non-self-loop edge connecting an ancestor and descendant.
        for u in 0..n {
            let u32_u = u as u32;
            for &v in graph.neighbors(u) {
                if (v as usize) >= n || v == u32_u {
                    continue;
                }
                if hierarchy.is_ancestor(u32_u, v) || hierarchy.is_ancestor(v, u32_u) {
                    return Err(CoreError::invalid_input(format!(
                        "ancestor-descendant edge ({u32_u}, {v}) is not permitted in a compound graph"
                    )));
                }
            }
        }

        Ok(hierarchy)
    }

    /// Builds a [`CompoundHierarchy`] from a sentinel slice where `u32::MAX` denotes a root node.
    pub fn from_sentinel_slice<W>(graph: &Graph<W>, parents: &[u32]) -> CoreResult<Self> {
        let mapped: Vec<Option<u32>> = parents
            .iter()
            .map(|&p| if p == u32::MAX { None } else { Some(p) })
            .collect();
        Self::new(graph, &mapped)
    }

    /// Builds a flat [`CompoundHierarchy`] where every node is a simple root-level vertex.
    pub fn flat<W>(graph: &Graph<W>) -> Self {
        let n = graph.num_nodes();
        let parents = vec![None; n];
        let is_compound = vec![false; n];
        let depths = vec![0u32; n];
        let root_children: Vec<u32> = (0..n).map(|i| i as u32).collect();
        let children = vec![Vec::new(); n];
        let pre_order = root_children.clone();
        let post_order = root_children.clone();
        let tin: Vec<u32> = (0..n).map(|i| (2 * i) as u32).collect();
        let tout: Vec<u32> = (0..n).map(|i| (2 * i + 1) as u32).collect();
        Self {
            num_nodes: n,
            parents,
            is_compound,
            depths,
            root_children,
            children,
            pre_order,
            post_order,
            non_empty_compounds_post_order: Vec::new(),
            tin,
            tout,
        }
    }

    /// Returns the total number of vertices (simple and compound) covered by this hierarchy.
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    /// Returns the parent slice (`None` for root-level nodes).
    #[inline]
    pub fn parents(&self) -> &[Option<u32>] {
        &self.parents
    }

    /// Returns the direct children of `owner` (`None` returns root-level nodes).
    ///
    /// Returns an empty slice if `owner` is out of bounds or has no children.
    #[inline]
    pub fn children(&self, owner: Option<u32>) -> &[u32] {
        match owner {
            None => &self.root_children,
            Some(p) => self.children.get(p as usize).map_or(&[], Vec::as_slice),
        }
    }

    /// Returns `true` if `node` is a compound node (`false` if simple or out of bounds).
    #[inline]
    pub fn is_compound(&self, node: u32) -> bool {
        self.is_compound
            .get(node as usize)
            .copied()
            .unwrap_or(false)
    }

    /// Returns the slice of per-node compound flags.
    #[inline]
    pub fn is_compound_flags(&self) -> &[bool] {
        &self.is_compound
    }

    /// Returns the nesting depth of `node` (`0` for root-level nodes).
    #[inline]
    pub fn depth(&self, node: u32) -> u32 {
        self.depths.get(node as usize).copied().unwrap_or(0)
    }

    #[inline]
    pub(crate) fn pre_order(&self) -> &[u32] {
        &self.pre_order
    }

    #[inline]
    pub(crate) fn post_order(&self) -> &[u32] {
        &self.post_order
    }

    #[inline]
    pub(crate) fn non_empty_compounds_post_order(&self) -> &[u32] {
        &self.non_empty_compounds_post_order
    }

    #[inline]
    pub(crate) fn is_ancestor(&self, ancestor: u32, descendant: u32) -> bool {
        let a = ancestor as usize;
        let d = descendant as usize;
        if a >= self.num_nodes || d >= self.num_nodes || a == d {
            return false;
        }
        self.tin[a] <= self.tin[d] && self.tout[d] <= self.tout[a]
    }
}

/// Appends one root-level compound parent node per distinct cluster ID in `cluster_ids`
/// (in canonical first-appearance order) and returns `(augmented_graph, parents)`.
///
/// The resulting graph contains `graph.num_nodes() + num_clusters` vertices: vertices `0..n`
/// retain the topology of `graph` with `parents[i] = Some(n + canonical_cluster_id)`, and
/// vertices `n..n + num_clusters` are isolated root compound nodes with `parents[p] = None`.
pub fn augment_graph_with_cluster_parents<W: Clone + Default>(
    graph: &Graph<W>,
    cluster_ids: &[u32],
) -> CoreResult<(Graph<W>, Vec<Option<u32>>)> {
    let n = graph.num_nodes();
    if cluster_ids.len() != n {
        return Err(CoreError::dimension_mismatch(
            n,
            cluster_ids.len(),
            "augment_graph_with_cluster_parents::cluster_ids",
        ));
    }
    if n == 0 {
        return Ok((graph.clone(), Vec::new()));
    }

    let canon_of_node = canonical_cluster_indices(cluster_ids);
    let num_clusters = canon_of_node
        .iter()
        .copied()
        .max()
        .map_or(0, |m| m as usize + 1);
    let total_nodes = n
        .checked_add(num_clusters)
        .ok_or_else(|| CoreError::invalid_csr("augmented node count overflow"))?;
    if u32::try_from(total_nodes).is_err() {
        return Err(CoreError::invalid_csr(
            "augmented node count exceeds u32::MAX",
        ));
    }

    let mut parents = Vec::with_capacity(total_nodes);
    for &cid in &canon_of_node {
        parents.push(Some((n + cid as usize) as u32));
    }
    parents.resize(total_nodes, None);

    let mut new_indptr = Vec::with_capacity(total_nodes + 1);
    new_indptr.extend_from_slice(graph.indptr());
    let nnz_ptr = *graph.indptr().last().unwrap_or(&0);
    new_indptr.resize(total_nodes + 1, nnz_ptr);

    let out_graph =
        Graph::<W>::from_unweighted_csr(&new_indptr, graph.indices(), graph.is_directed(), false)?;
    Ok((out_graph, parents))
}

fn canonical_cluster_indices(labels: &[u32]) -> Vec<u32> {
    let n = labels.len();
    let max_label = labels.iter().copied().max().unwrap_or(0) as usize;
    let mut canon_of_node = vec![0u32; n];
    let fast_limit = n.max(64).saturating_mul(4).min(1_000_000);
    if max_label < fast_limit {
        let mut remap = vec![u32::MAX; max_label + 1];
        let mut next_id = 0u32;
        for (i, &lbl) in labels.iter().enumerate() {
            let idx = lbl as usize;
            if remap[idx] == u32::MAX {
                remap[idx] = next_id;
                next_id += 1;
            }
            canon_of_node[i] = remap[idx];
        }
        return canon_of_node;
    }

    let mut pairs: Vec<(u32, u32)> = labels
        .iter()
        .enumerate()
        .map(|(i, &lbl)| (lbl, i as u32))
        .collect();
    pairs.sort_unstable();

    let mut groups: Vec<(u32, usize, usize)> = Vec::new();
    let mut start = 0usize;
    while start < n {
        let orig = pairs[start].0;
        let mut end = start + 1;
        while end < n && pairs[end].0 == orig {
            end += 1;
        }
        groups.push((pairs[start].1, start, end));
        start = end;
    }
    groups.sort_unstable_by_key(|&(first_node, _, _)| first_node);

    for (cid, &(_, g_start, g_end)) in groups.iter().enumerate() {
        let cid_u32 = cid as u32;
        for &(_, node_idx) in &pairs[g_start..g_end] {
            canon_of_node[node_idx as usize] = cid_u32;
        }
    }
    canon_of_node
}

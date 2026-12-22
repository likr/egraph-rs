use std::collections::VecDeque;

use egraph_core::{CoreResult, EdgeWeight, Graph};

pub(super) struct NontrivialComponents {
    pub(super) adj: Vec<Vec<(u32, f64)>>,
    pub(super) comps: Vec<Vec<u32>>,
}

pub(super) fn extract_nontrivial_components<W: EdgeWeight>(
    graph: &Graph<W>,
) -> NontrivialComponents {
    let n = graph.num_nodes();
    let mut adj = vec![Vec::<(u32, f64)>::new(); n];
    let weights_opt = graph.weights();
    let directed = graph.is_directed();

    for u in 0..n {
        let start = graph.indptr()[u] as usize;
        let end = graph.indptr()[u + 1] as usize;
        for pos in start..end {
            let v = graph.indices()[pos] as usize;
            if v == u || v >= n {
                continue;
            }
            let w = match weights_opt {
                Some(ws) => {
                    let wf = ws[pos].weight_to_f64();
                    if !wf.is_finite() || wf <= 0.0 {
                        continue;
                    }
                    wf
                }
                None => 1.0,
            };
            adj[u].push((v as u32, w));
            if directed {
                adj[v].push((u as u32, w));
            }
        }
    }

    for row in &mut adj {
        row.sort_unstable_by_key(|&(v, _)| v);
        let mut write = 0usize;
        for read in 0..row.len() {
            let (v, w) = row[read];
            if write > 0 && row[write - 1].0 == v {
                row[write - 1].1 = row[write - 1].1.max(w);
            } else {
                row[write] = (v, w);
                write += 1;
            }
        }
        row.truncate(write);
    }

    let mut visited = vec![false; n];
    let mut queue = VecDeque::new();
    let mut comps = Vec::new();
    for start in 0..n {
        if visited[start] || adj[start].is_empty() {
            continue;
        }
        visited[start] = true;
        queue.push_back(start);
        let mut comp = Vec::new();
        while let Some(u) = queue.pop_front() {
            comp.push(u as u32);
            for &(v_u32, _) in &adj[u] {
                let v = v_u32 as usize;
                if !visited[v] {
                    visited[v] = true;
                    queue.push_back(v);
                }
            }
        }
        comp.sort_unstable();
        if comp.len() >= 2 {
            comps.push(comp);
        }
    }

    NontrivialComponents { adj, comps }
}

pub(super) fn build_component_subgraph(
    n_global: usize,
    adj: &[Vec<(u32, f64)>],
    comp: &[u32],
    is_weighted: bool,
) -> CoreResult<Graph<f64>> {
    let m = comp.len();
    let mut global_to_local = vec![u32::MAX; n_global];
    for (loc, &g) in comp.iter().enumerate() {
        global_to_local[g as usize] = loc as u32;
    }
    let mut edges = Vec::new();
    let mut weights = if is_weighted { Some(Vec::new()) } else { None };
    for (loc_u, &g_u) in comp.iter().enumerate() {
        for &(g_v, w) in &adj[g_u as usize] {
            let loc_v = global_to_local[g_v as usize];
            if loc_v != u32::MAX && (loc_u as u32) < loc_v {
                edges.push((loc_u as u32, loc_v));
                if let Some(ws) = weights.as_mut() {
                    ws.push(w);
                }
            }
        }
    }
    Graph::from_edges(m, &edges, weights.as_deref(), false, true)
}

use egraph_core::{CoreResult, EdgeWeight, Graph};

use super::simmelian::{
    SimpleUndirectedGraph, build_simple_undirected_graph, build_simple_undirected_graph_unweighted,
    compute_simmelian_scores_with_weights, count_quadrangles,
};
use super::{BackboneConfig, BackboneResult};

struct DisjointSet {
    parent: Vec<u32>,
    size: Vec<u32>,
}

impl DisjointSet {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n as u32).collect(),
            size: vec![1u32; n],
        }
    }

    fn find(&mut self, mut x: u32) -> u32 {
        let mut root = x;
        while self.parent[root as usize] != root {
            root = self.parent[root as usize];
        }
        while self.parent[x as usize] != root {
            let next = self.parent[x as usize];
            self.parent[x as usize] = root;
            x = next;
        }
        root
    }

    fn union(&mut self, a: u32, b: u32) {
        let mut ra = self.find(a);
        let mut rb = self.find(b);
        if ra == rb {
            return;
        }
        if self.size[ra as usize] < self.size[rb as usize] {
            std::mem::swap(&mut ra, &mut rb);
        }
        self.parent[rb as usize] = ra;
        self.size[ra as usize] += self.size[rb as usize];
    }
}

/// Extracts the Quadrilateral Simmelian Backbone (Nocaj et al. 2015) from `graph`.
///
/// Counts edge quadrangles via Chiba–Nishizeki $O(m\,\alpha(G))$, normalizes $Q(u, v)$,
/// applies tie-invariant Simmelian prefix-Jaccard reweighting $w(u, v)$, computes the
/// bucketed Union of Maximum Spanning Trees (`UMST`), and merges `E_UMST` with the top
/// `config.retain_ratio` fraction of edges.
pub fn extract_quadrilateral_backbone<W: EdgeWeight>(
    graph: &Graph<W>,
    config: &BackboneConfig,
) -> CoreResult<BackboneResult> {
    config.validate()?;
    let simple = build_simple_undirected_graph(graph)?;
    extract_backbone_from_simple(simple, config)
}

/// Extracts the Quadrilateral Simmelian Backbone from an unweighted [`Graph<W>`] (or
/// ignoring stored edge weights), without requiring `W: Scalar`.
pub fn extract_quadrilateral_backbone_unweighted<W>(
    graph: &Graph<W>,
    config: &BackboneConfig,
) -> CoreResult<BackboneResult> {
    config.validate()?;
    let simple = build_simple_undirected_graph_unweighted(graph)?;
    extract_backbone_from_simple(simple, config)
}

fn extract_backbone_from_simple(
    simple: SimpleUndirectedGraph,
    config: &BackboneConfig,
) -> CoreResult<BackboneResult> {
    let n = simple.num_nodes;
    let m = simple.edges.len();

    if m == 0 {
        let backbone_csr = Graph::<f64>::from_unweighted_edges(n, &[], false, false)?;
        return Ok(BackboneResult {
            simmelian_weights: Vec::new(),
            umst_edges: Vec::new(),
            backbone_edges: Vec::new(),
            edge_weights: Vec::new(),
            backbone_csr,
        });
    }

    let tie_eps = config.weight_tie_eps;
    let q_edge = count_quadrangles(&simple);
    let simmelian_weights = compute_simmelian_scores_with_weights(
        &simple,
        &q_edge,
        config.use_weights,
        tie_eps,
        config.simmelian_policy,
    );

    let priority_weights: Vec<f64> = if config.use_weights
        && let Some(ref iw) = simple.input_weights
    {
        let max_iw = iw.iter().copied().fold(0.0_f64, f64::max);
        let has_sim = simmelian_weights.iter().any(|&w| w > tie_eps);
        if max_iw > 0.0 {
            (0..m)
                .map(|e_idx| {
                    let iw_norm = iw[e_idx] / max_iw;
                    if has_sim {
                        simmelian_weights[e_idx] * iw_norm
                    } else {
                        iw_norm
                    }
                })
                .collect()
        } else {
            simmelian_weights.clone()
        }
    } else {
        simmelian_weights.clone()
    };

    // Sort edge indices descending by ranking priority (tie-break deterministically by edge ID).
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_unstable_by(|&a, &b| {
        priority_weights[b]
            .total_cmp(&priority_weights[a])
            .then_with(|| a.cmp(&b))
    });

    // Bucketed Kruskal UMST (Nocaj et al. 2015 Algorithm 2).
    let mut dsu = DisjointSet::new(n);
    let mut in_umst = vec![false; m];
    let mut to_union: Vec<(u32, u32)> = Vec::new();
    let mut b_start = 0usize;
    while b_start < m {
        let mut b_end = b_start + 1;
        while b_end < m
            && (priority_weights[order[b_end - 1]] - priority_weights[order[b_end]]).abs()
                <= tie_eps
        {
            b_end += 1;
        }
        to_union.clear();
        for &e_idx in &order[b_start..b_end] {
            let (u, v) = simple.edges[e_idx];
            if dsu.find(u) != dsu.find(v) {
                in_umst[e_idx] = true;
                to_union.push((u, v));
            }
        }
        for &(u, v) in &to_union {
            dsu.union(u, v);
        }
        b_start = b_end;
    }

    let mut in_backbone = in_umst.clone();
    if config.retain_ratio > 0.0 {
        let k = ((config.retain_ratio * (m as f64)).ceil() as usize).clamp(1, m);
        let mut cutoff = k;
        while cutoff < m
            && (priority_weights[order[cutoff - 1]] - priority_weights[order[cutoff]]).abs()
                <= tie_eps
        {
            cutoff += 1;
        }
        for &e_idx in &order[..cutoff] {
            in_backbone[e_idx] = true;
        }
    }

    let mut umst_edges = Vec::new();
    let mut backbone_edges = Vec::new();
    let mut edge_weights = Vec::with_capacity(m);
    let mut csr_edges = Vec::new();
    let mut csr_weights = Vec::new();
    let mut all_unit_weight = true;

    for (e_idx, &pair) in simple.edges.iter().enumerate() {
        if in_umst[e_idx] {
            umst_edges.push(pair);
        }
        if in_backbone[e_idx] {
            backbone_edges.push(pair);
        }
        let base_scale = if in_umst[e_idx] {
            config.umst_weight_scale
        } else if in_backbone[e_idx] {
            1.0
        } else {
            config.non_backbone_weight_scale
        };
        let w = if config.use_weights
            && let Some(ref iw) = simple.input_weights
        {
            base_scale * iw[e_idx]
        } else {
            base_scale
        };
        edge_weights.push(w);

        let include_in_csr =
            (in_backbone[e_idx] || config.non_backbone_weight_scale > 0.0) && w > 0.0;
        if include_in_csr {
            csr_edges.push(pair);
            csr_weights.push(w);
            if w != 1.0 {
                all_unit_weight = false;
            }
        }
    }

    let backbone_csr = if all_unit_weight {
        Graph::<f64>::from_unweighted_edges(n, &csr_edges, false, false)?
    } else {
        Graph::from_edges(n, &csr_edges, Some(&csr_weights), false, false)?
    };

    Ok(BackboneResult {
        simmelian_weights,
        umst_edges,
        backbone_edges,
        edge_weights,
        backbone_csr,
    })
}

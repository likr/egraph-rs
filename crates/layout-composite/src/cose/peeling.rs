//! Root-graph degree-1 BFS tree peeling and deterministic initial coordinate placement.

use egraph_core::{CoreResult, DeterministicRng, Scalar};

use crate::compound::{
    CompoundHierarchy, CompoundNodeBounds, CompoundRect, update_compound_bounds_bottom_up,
};

/// Peels degree-1 leaf trees in the root graph strictly layer-by-layer (BFS frontier).
///
/// Each `peel_layers[k]` contains `(leaf, anchor)` pairs whose `anchor` is guaranteed to remain
/// active until after layer `k` is peeled (so `anchor` belongs either to the cyclic skeleton or
/// to a strictly higher layer `peel_layers[> k]`).
pub(crate) fn peel_root_degree_one_trees(
    n: usize,
    edges: &[(u32, u32)],
    hierarchy: &CompoundHierarchy,
) -> (Vec<Vec<(u32, u32)>>, Vec<bool>) {
    let parents = hierarchy.parents();
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n];
    for &(u, v) in edges {
        adj[u as usize].push(v);
        adj[v as usize].push(u);
    }

    let mut active = vec![true; n];
    let mut deg: Vec<usize> = adj.iter().map(Vec::len).collect();
    let mut will_peel = vec![false; n];
    let mut layers = Vec::new();

    loop {
        let mut layer = Vec::new();
        // Snapshot the current frontier before applying any degree decrements so newly
        // exposed degree-1 parents feed only subsequent BFS layers.
        for u in 0..n {
            if !active[u] || parents[u].is_some() || hierarchy.is_compound(u as u32) {
                continue;
            }
            if deg[u] != 1 {
                continue;
            }
            let Some(&parent) = adj[u].iter().find(|&&nbr| active[nbr as usize]) else {
                continue;
            };
            let pi = parent as usize;
            if parents[pi].is_some() || will_peel[pi] {
                continue;
            }
            will_peel[u] = true;
            layer.push((u as u32, parent));
        }
        if layer.is_empty() {
            break;
        }
        for &(u, parent) in &layer {
            let ui = u as usize;
            let pi = parent as usize;
            active[ui] = false;
            deg[ui] = 0;
            deg[pi] = deg[pi].saturating_sub(1);
            will_peel[ui] = false;
        }
        layers.push(layer);
    }

    (layers, active)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn initialize_cose_coordinates<S: Scalar>(
    hierarchy: &CompoundHierarchy,
    bounds: &CompoundNodeBounds<S>,
    active: &[bool],
    peel_layers: &[Vec<(u32, u32)>],
    ideal_edge_length: f64,
    rng: &mut DeterministicRng,
    x: &mut [S],
    y: &mut [S],
    rects: &mut [CompoundRect<S>],
) -> CoreResult<()> {
    let n_active = active.iter().filter(|&&a| a).count().max(1);
    let root_span = ideal_edge_length * (n_active as f64).sqrt().max(1.0);
    let parents = hierarchy.parents();

    for &u in hierarchy.pre_order() {
        let ui = u as usize;
        if !active[ui] {
            continue;
        }
        let (px, py, local_span) = match parents[ui] {
            None => (0.0, 0.0, root_span),
            Some(p) => (
                x[p as usize].to_f64(),
                y[p as usize].to_f64(),
                ideal_edge_length * 1.5,
            ),
        };
        x[ui] = S::from_f64(px + (rng.next_f64() - 0.5) * local_span);
        y[ui] = S::from_f64(py + (rng.next_f64() - 0.5) * local_span);
    }

    // Deterministically place peeled degree-1 leaves around their anchors from iteration 0.
    for layer in peel_layers.iter().rev() {
        for &(leaf, anchor) in layer {
            let li = leaf as usize;
            let ai = anchor as usize;
            let angle = rng.next_f64() * std::f64::consts::TAU;
            let (s, c) = angle.sin_cos();
            x[li] = S::from_f64(x[ai].to_f64() + ideal_edge_length * c);
            y[li] = S::from_f64(y[ai].to_f64() + ideal_edge_length * s);
        }
    }

    update_compound_bounds_bottom_up(hierarchy, bounds, x, y, rects)
}

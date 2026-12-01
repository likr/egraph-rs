//! Phase I compound-aware graph reduction, connectivity bridging, `PivotMds` draft, and
//! `ideal_edge_length` isotropic scale normalization.

use std::collections::VecDeque;

use egraph_core::{CoreResult, Graph, Layout2d, LayoutGenerator, Scalar};
use egraph_linalg_mds::PivotMds;

use crate::compound::{
    CompoundHierarchy, CompoundNodeBounds, CompoundRect, update_compound_bounds_bottom_up,
};

pub(crate) type SpectralDraft = (Vec<f64>, Vec<f64>, Vec<CompoundRect<f64>>);

/// Computes the Phase I spectral draft layout for `fCoSE`, returning `(x, y, rects)` in `f64`
/// scaled isotropically so mean real-edge length matches `ideal_edge_length`.
pub(crate) fn compute_spectral_draft<W, S: Scalar>(
    graph: &Graph<W>,
    hierarchy: &CompoundHierarchy,
    bounds: &CompoundNodeBounds<S>,
    ideal_edge_length: f64,
    sampling_size: usize,
    seed: u64,
) -> CoreResult<SpectralDraft> {
    let n = hierarchy.num_nodes();
    let mut x = vec![0.0_f64; n];
    let mut y = vec![0.0_f64; n];
    let mut rects = vec![CompoundRect::zero(); n];

    if n == 0 {
        return Ok((x, y, rects));
    }

    let canonical_edges = graph.canonical_undirected_edges();
    let mut simple_deg = vec![0usize; n];
    for &(u, v) in &canonical_edges {
        simple_deg[u as usize] += 1;
        simple_deg[v as usize] += 1;
    }

    // Vertices in G_simple = all simple nodes + all childless compound nodes.
    let mut orig_to_simple = vec![u32::MAX; n];
    let mut simple_to_orig = Vec::new();
    for (u, slot) in orig_to_simple.iter_mut().enumerate() {
        let u32_u = u as u32;
        if !hierarchy.is_compound(u32_u) || hierarchy.children(Some(u32_u)).is_empty() {
            *slot = simple_to_orig.len() as u32;
            simple_to_orig.push(u32_u);
        }
    }

    let num_simple = simple_to_orig.len();
    if num_simple <= 1 {
        let mut sx: Vec<S> = x.iter().map(|&v| S::from_f64(v)).collect();
        let mut sy: Vec<S> = y.iter().map(|&v| S::from_f64(v)).collect();
        let mut s_rects = vec![CompoundRect::<S>::zero(); n];
        update_compound_bounds_bottom_up(hierarchy, bounds, &mut sx, &mut sy, &mut s_rects)?;
        for i in 0..n {
            x[i] = sx[i].to_f64();
            y[i] = sy[i].to_f64();
            rects[i] = CompoundRect::new(
                s_rects[i].center_x().to_f64(),
                s_rects[i].center_y().to_f64(),
                s_rects[i].width().to_f64(),
                s_rects[i].height().to_f64(),
            );
        }
        return Ok((x, y, rects));
    }

    // Bottom-up representative leaf delegation for non-empty compound nodes.
    let mut rep_orig = vec![0u32; n];
    let mut rep_deg = vec![0usize; n];
    for &u in hierarchy.post_order() {
        let ui = u as usize;
        let children = hierarchy.children(Some(u));
        if children.is_empty() {
            rep_orig[ui] = u;
            rep_deg[ui] = simple_deg[ui];
        } else {
            let mut best = children[0];
            let mut best_key = (rep_deg[best as usize], rep_orig[best as usize]);
            for &c in &children[1..] {
                let key = (rep_deg[c as usize], rep_orig[c as usize]);
                if key < best_key {
                    best = c;
                    best_key = key;
                }
            }
            rep_orig[ui] = rep_orig[best as usize];
            rep_deg[ui] = best_key.0;
        }
    }

    // Delegate every original edge to representative simple nodes and deduplicate.
    let mut real_edges = Vec::with_capacity(canonical_edges.len());
    for &(u, v) in &canonical_edges {
        let su = orig_to_simple[rep_orig[u as usize] as usize];
        let sv = orig_to_simple[rep_orig[v as usize] as usize];
        if su != sv {
            let pair = if su < sv { (su, sv) } else { (sv, su) };
            real_edges.push(pair);
        }
    }
    real_edges.sort_unstable();
    real_edges.dedup();

    // Build working adjacency for compound-aware dummy bridging.
    let mut work_edges = real_edges.clone();
    let mut work_adj = vec![Vec::<u32>::new(); num_simple];
    for &(u, v) in &work_edges {
        work_adj[u as usize].push(v);
        work_adj[v as usize].push(u);
    }

    // Collect simple-vertex descendant lists for each non-empty compound bottom-up.
    let mut simple_descendants: Vec<Vec<u32>> = vec![Vec::new(); n];
    for &u in hierarchy.post_order() {
        let ui = u as usize;
        let children = hierarchy.children(Some(u));
        if children.is_empty() {
            simple_descendants[ui].push(orig_to_simple[ui]);
        } else {
            let mut list = Vec::new();
            for &c in children {
                list.extend_from_slice(&simple_descendants[c as usize]);
            }
            simple_descendants[ui] = list;
        }
    }

    let mut num_mds_nodes = num_simple;
    let mut in_subset = vec![false; num_simple];
    let mut visited = vec![false; num_simple];
    let mut queue = VecDeque::new();

    for &p in hierarchy.non_empty_compounds_post_order() {
        bridge_subset(
            &simple_descendants[p as usize],
            &mut num_mds_nodes,
            &mut work_adj,
            &mut work_edges,
            &mut in_subset,
            &mut visited,
            &mut queue,
        );
    }
    let all_simple: Vec<u32> = (0..num_simple as u32).collect();
    bridge_subset(
        &all_simple,
        &mut num_mds_nodes,
        &mut work_adj,
        &mut work_edges,
        &mut in_subset,
        &mut visited,
        &mut queue,
    );

    let mds_graph = Graph::<()>::from_unweighted_edges(num_mds_nodes, &work_edges, false, true)?;
    let num_pivots = sampling_size.min(num_mds_nodes).max(2);
    let draft = PivotMds::<Layout2d<f64>, ()>::new(&mds_graph)
        .with_num_pivots(num_pivots)
        .with_seed(seed)
        .with_target_std(Some(1.0))
        .generate()?;

    let dx = draft.x();
    let dy = draft.y();

    // Scale isotropically so mean Euclidean length across real_edges equals ideal_edge_length.
    let scale = if !real_edges.is_empty() {
        let mut sum_len = 0.0_f64;
        for &(su, sv) in &real_edges {
            let ux = dx[su as usize];
            let uy = dy[su as usize];
            let vx = dx[sv as usize];
            let vy = dy[sv as usize];
            sum_len += (vx - ux).hypot(vy - uy);
        }
        let mean_len = sum_len / (real_edges.len() as f64);
        if mean_len > 1e-12 {
            ideal_edge_length / mean_len
        } else {
            ideal_edge_length
        }
    } else {
        ideal_edge_length
    };

    for (si, &orig) in simple_to_orig.iter().enumerate() {
        x[orig as usize] = dx[si] * scale;
        y[orig as usize] = dy[si] * scale;
    }

    let mut sx: Vec<S> = x.iter().map(|&v| S::from_f64(v)).collect();
    let mut sy: Vec<S> = y.iter().map(|&v| S::from_f64(v)).collect();
    let mut s_rects = vec![CompoundRect::<S>::zero(); n];
    update_compound_bounds_bottom_up(hierarchy, bounds, &mut sx, &mut sy, &mut s_rects)?;
    for i in 0..n {
        x[i] = sx[i].to_f64();
        y[i] = sy[i].to_f64();
        rects[i] = CompoundRect::new(
            s_rects[i].center_x().to_f64(),
            s_rects[i].center_y().to_f64(),
            s_rects[i].width().to_f64(),
            s_rects[i].height().to_f64(),
        );
    }

    Ok((x, y, rects))
}

fn bridge_subset(
    subset: &[u32],
    num_mds_nodes: &mut usize,
    work_adj: &mut Vec<Vec<u32>>,
    work_edges: &mut Vec<(u32, u32)>,
    in_subset: &mut [bool],
    visited: &mut [bool],
    queue: &mut VecDeque<u32>,
) {
    if subset.len() <= 1 {
        return;
    }
    let cap = in_subset.len();
    for &s in subset {
        in_subset[s as usize] = true;
        visited[s as usize] = false;
    }

    let mut reps = Vec::new();
    for &start in subset {
        if visited[start as usize] {
            continue;
        }
        visited[start as usize] = true;
        queue.push_back(start);
        let mut best = start;
        let mut best_key = (work_adj[start as usize].len(), start);

        while let Some(u) = queue.pop_front() {
            for &v in &work_adj[u as usize] {
                let vi = v as usize;
                if vi < cap && in_subset[vi] && !visited[vi] {
                    visited[vi] = true;
                    queue.push_back(v);
                    let key = (work_adj[vi].len(), v);
                    if key < best_key {
                        best = v;
                        best_key = key;
                    }
                }
            }
        }
        reps.push(best);
    }

    for &s in subset {
        in_subset[s as usize] = false;
    }

    if reps.len() >= 2 {
        let dummy = *num_mds_nodes as u32;
        *num_mds_nodes += 1;
        work_adj.push(Vec::with_capacity(reps.len()));
        for &r in &reps {
            work_edges.push((r, dummy));
            work_adj[r as usize].push(dummy);
            work_adj[dummy as usize].push(r);
        }
    }
}

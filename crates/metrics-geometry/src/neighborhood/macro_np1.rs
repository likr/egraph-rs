use egraph_core::{CoreError, CoreResult, EuclideanLayout, Graph, MetricSpace, VisitStamp};
use egraph_spatial_trees::{KdQueryScratch, NearestNeighborIndex};

use crate::build_undirected_adjacency;
use crate::spatial_index::{try_build_spatial_index, validate_graph_layout, validate_index_layout};

use super::k_nearest_metric_excluding_self_into;
use super::sampled::sample_distinct_vertices;

/// Computes macro-averaged 1-hop neighborhood preservation (`NP1_macro`) in `[0.0, 1.0]` across
/// any [`MetricSpace`].
///
/// Averages per-vertex Jaccard similarity $\frac{|N_G(u) \cap N_D(u)|}{|N_G(u) \cup N_D(u)|}$
/// uniformly across all vertices with $d_u = |N_G(u)| > 0$ (as opposed to the micro-averaged
/// directed-pair ratio computed by [`super::neighborhood_preservation_1hop`]). Returns `0.0` for
/// empty, singleton, or edgeless graphs.
pub fn neighborhood_preservation_1hop_macro<W, L: MetricSpace + 'static>(
    graph: &Graph<W>,
    layout: &L,
) -> CoreResult<f64> {
    validate_graph_layout(graph, layout, "neighborhood_preservation_1hop_macro")?;
    let n = layout.len();
    if n <= 1 || graph.num_edges() == 0 {
        return Ok(0.0);
    }
    if let Some(index) = try_build_spatial_index(layout)? {
        return np1_macro_with_index_inner(graph, n, index.as_ref(), None);
    }
    np1_macro_metric_inner(graph, layout, None)
}

/// Computes [`neighborhood_preservation_1hop_macro`] reusing a prebuilt [`NearestNeighborIndex`].
pub fn neighborhood_preservation_1hop_macro_with_index<
    W,
    L: EuclideanLayout + ?Sized,
    I: NearestNeighborIndex + ?Sized,
>(
    graph: &Graph<W>,
    layout: &L,
    index: &I,
) -> CoreResult<f64> {
    validate_graph_layout(
        graph,
        layout,
        "neighborhood_preservation_1hop_macro_with_index",
    )?;
    validate_index_layout(
        index,
        layout,
        "neighborhood_preservation_1hop_macro_with_index",
    )?;
    let n = layout.len();
    if n <= 1 || graph.num_edges() == 0 {
        return Ok(0.0);
    }
    np1_macro_with_index_inner(graph, n, index, None)
}

/// Computes deterministic sampled macro-averaged 1-hop neighborhood preservation
/// (`Sampled NP1_macro`) in `[0.0, 1.0]` across any [`MetricSpace`].
///
/// Samples `min(num_samples, n)` distinct vertices without replacement using `seed` and averages
/// per-vertex Jaccard similarity over sampled vertices with $d_u > 0$. When `num_samples >= n`,
/// evaluates all `0..n` vertices in order for bit-exact parity with
/// [`neighborhood_preservation_1hop_macro`].
pub fn sampled_neighborhood_preservation_1hop_macro<W, L: MetricSpace + 'static>(
    graph: &Graph<W>,
    layout: &L,
    num_samples: usize,
    seed: u64,
) -> CoreResult<f64> {
    if num_samples == 0 {
        return Err(CoreError::invalid_input("num_samples must be >= 1"));
    }
    validate_graph_layout(
        graph,
        layout,
        "sampled_neighborhood_preservation_1hop_macro",
    )?;
    let n = layout.len();
    if n <= 1 || graph.num_edges() == 0 {
        return Ok(0.0);
    }
    let sampled = (num_samples < n).then(|| sample_distinct_vertices(n, num_samples, seed));
    if let Some(index) = try_build_spatial_index(layout)? {
        return np1_macro_with_index_inner(graph, n, index.as_ref(), sampled.as_deref());
    }
    np1_macro_metric_inner(graph, layout, sampled.as_deref())
}

/// Computes [`sampled_neighborhood_preservation_1hop_macro`] reusing a prebuilt
/// [`NearestNeighborIndex`].
pub fn sampled_neighborhood_preservation_1hop_macro_with_index<
    W,
    L: EuclideanLayout + ?Sized,
    I: NearestNeighborIndex + ?Sized,
>(
    graph: &Graph<W>,
    layout: &L,
    index: &I,
    num_samples: usize,
    seed: u64,
) -> CoreResult<f64> {
    if num_samples == 0 {
        return Err(CoreError::invalid_input("num_samples must be >= 1"));
    }
    validate_graph_layout(
        graph,
        layout,
        "sampled_neighborhood_preservation_1hop_macro_with_index",
    )?;
    validate_index_layout(
        index,
        layout,
        "sampled_neighborhood_preservation_1hop_macro_with_index",
    )?;
    let n = layout.len();
    if n <= 1 || graph.num_edges() == 0 {
        return Ok(0.0);
    }
    let sampled = (num_samples < n).then(|| sample_distinct_vertices(n, num_samples, seed));
    np1_macro_with_index_inner(graph, n, index, sampled.as_deref())
}

fn np1_macro_with_index_inner<W, I: NearestNeighborIndex + ?Sized>(
    graph: &Graph<W>,
    n: usize,
    index: &I,
    sampled: Option<&[usize]>,
) -> CoreResult<f64> {
    let directed_adj = if graph.is_directed() {
        Some(build_undirected_adjacency(graph))
    } else {
        None
    };

    let mut in_ng = VisitStamp::new(n);
    let mut kd_scratch = KdQueryScratch::with_capacity(64);
    let mut knn_buf: Vec<(usize, f64)> = Vec::new();
    let mut sum_j = 0.0_f64;
    let mut valid = 0usize;

    let mut eval_vertex = |i: usize| -> CoreResult<()> {
        let row: &[u32] = match &directed_adj {
            Some(adj) => &adj[i],
            None => graph.neighbors(i),
        };
        in_ng.clear();
        in_ng.mark(i);
        let mut deg = 0usize;
        for &v in row {
            if in_ng.visit(v as usize) {
                deg += 1;
            }
        }
        if deg == 0 {
            return Ok(());
        }
        index.query_knn_excluding_self_with_scratch(i, deg, &mut kd_scratch, &mut knn_buf)?;
        let mut inter = 0usize;
        for &(j, _) in &knn_buf {
            if in_ng.is_visited(j) {
                inter += 1;
            }
        }
        let union = deg + knn_buf.len() - inter;
        if union > 0 {
            sum_j += (inter as f64) / (union as f64);
            valid += 1;
        }
        Ok(())
    };

    match sampled {
        Some(indices) => {
            for &i in indices {
                eval_vertex(i)?;
            }
        }
        None => {
            for i in 0..n {
                eval_vertex(i)?;
            }
        }
    }

    if valid == 0 {
        Ok(0.0)
    } else {
        Ok(sum_j / (valid as f64))
    }
}

fn np1_macro_metric_inner<W, L: MetricSpace + ?Sized>(
    graph: &Graph<W>,
    layout: &L,
    sampled: Option<&[usize]>,
) -> CoreResult<f64> {
    let n = layout.len();
    let directed_adj = if graph.is_directed() {
        Some(build_undirected_adjacency(graph))
    } else {
        None
    };

    let mut in_ng = VisitStamp::new(n);
    let mut knn_buf: Vec<(usize, f64)> = Vec::new();
    let mut sum_j = 0.0_f64;
    let mut valid = 0usize;

    let mut eval_vertex = |i: usize| {
        let row: &[u32] = match &directed_adj {
            Some(adj) => &adj[i],
            None => graph.neighbors(i),
        };
        in_ng.clear();
        in_ng.mark(i);
        let mut deg = 0usize;
        for &v in row {
            if in_ng.visit(v as usize) {
                deg += 1;
            }
        }
        if deg == 0 {
            return;
        }
        k_nearest_metric_excluding_self_into(layout, i, deg, &mut knn_buf);
        let mut inter = 0usize;
        for &(j, _) in &knn_buf {
            if in_ng.is_visited(j) {
                inter += 1;
            }
        }
        let union = deg + knn_buf.len() - inter;
        if union > 0 {
            sum_j += (inter as f64) / (union as f64);
            valid += 1;
        }
    };

    match sampled {
        Some(indices) => {
            for &i in indices {
                eval_vertex(i);
            }
        }
        None => {
            for i in 0..n {
                eval_vertex(i);
            }
        }
    }

    if valid == 0 {
        Ok(0.0)
    } else {
        Ok(sum_j / (valid as f64))
    }
}

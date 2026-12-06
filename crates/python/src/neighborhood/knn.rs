//! k-NN graph extraction, adaptive perplexity, and distance-floor bindings.

use egraph::neighborhood::{self as nb, HybridKnnConfig, PerplexityConfig, RerankSearchMode};
use numpy::PyArray1;
use pyo3::prelude::*;

use super::types::{PyKnnBuildResult, PyKnnGraph, PySparse12HopPairs};
use crate::array_extract::{extract_f64_1d, extract_perplexities};
use crate::csr_graph::PyGraph;
use crate::enums::PyTwoHopSamplingMode;
use crate::errors::dimension_mismatch_err;
use crate::ffi_convert::{
    StrictF64, StrictU64, StrictUsize, core_error_to_py, extract_coords_any, extract_u32_1d,
};
use crate::pluggable_policies::PyRerankSearchMode;

/// Extract disjoint, sorted, self-loop-free unweighted 1-hop and pure 2-hop ``Graph`` instances.
///
/// Releases the Python GIL during computation.
#[pyfunction]
#[pyo3(signature = (graph), text_signature = "(graph)")]
fn extract_1hop_2hop_csr(py: Python<'_>, graph: &PyGraph) -> PyResult<(PyGraph, PyGraph)> {
    let g = graph.inner();
    let (adj1, adj2) = py
        .detach(|| nb::extract_1hop_2hop_csr(&*g))
        .map_err(core_error_to_py)?;
    Ok((PyGraph::from_graph(adj1), PyGraph::from_graph(adj2)))
}

/// Extract canonical undirected 1-hop and hub-safe capped 2-hop vertex pairs ``Sparse12HopPairs``.
///
/// Defaults ``mode`` to ``TwoHopSamplingMode.TwoStepRandomWalk`` with ``max_bridge_degree=None``.
#[pyfunction]
#[pyo3(
    signature = (graph, *, max_2hop_per_node = StrictUsize(32), seed = StrictU64(42), mode = None, max_bridge_degree = None),
    text_signature = "(graph, *, max_2hop_per_node=32, seed=42, mode=None, max_bridge_degree=None)"
)]
fn extract_sparse_1hop_2hop_pairs(
    py: Python<'_>,
    graph: &PyGraph,
    max_2hop_per_node: StrictUsize,
    seed: StrictU64,
    mode: Option<PyTwoHopSamplingMode>,
    max_bridge_degree: Option<StrictUsize>,
) -> PyResult<PySparse12HopPairs> {
    let sampling_mode = mode
        .unwrap_or(PyTwoHopSamplingMode::TwoStepRandomWalk)
        .to_core();
    let g = graph.inner();
    let cap = max_2hop_per_node.0;
    let bridge_cap = max_bridge_degree.map(|v| v.0);
    let seed_val = seed.0;
    let inner = py
        .detach(|| {
            nb::extract_sparse_1hop_2hop_pairs_with_mode(
                &*g,
                cap,
                sampling_mode,
                bridge_cap,
                seed_val,
            )
        })
        .map_err(core_error_to_py)?;
    Ok(PySparse12HopPairs::from_inner(inner))
}

/// Build a pure 1+2-hop `KnnGraph` with `{1.0, 2.0}` distances, `k2_deg`, and summary `stats`.
#[pyfunction]
#[pyo3(signature = (graph), text_signature = "(graph)")]
fn build_pure_2hop_knn(py: Python<'_>, graph: &PyGraph) -> PyResult<PyKnnBuildResult> {
    let g = graph.inner();
    let (knn, k2_deg, stats) = py
        .detach(|| nb::build_pure_2hop_knn(&*g))
        .map_err(core_error_to_py)?;
    Ok(PyKnnBuildResult::new(knn, Some(k2_deg), stats))
}

/// Build a hub-safe capped 1+2-hop ``KnnGraph`` with ``{1.0, 2.0}`` distances, ``k2_deg``, and summary ``stats`` using ``TwoHopSamplingMode.TwoStepRandomWalk`` sampling.
#[pyfunction]
#[pyo3(
    signature = (graph, *, max_2hop_per_node = StrictUsize(32), seed = StrictU64(42)),
    text_signature = "(graph, *, max_2hop_per_node=32, seed=42)"
)]
fn build_capped_12hop_knn(
    py: Python<'_>,
    graph: &PyGraph,
    max_2hop_per_node: StrictUsize,
    seed: StrictU64,
) -> PyResult<PyKnnBuildResult> {
    let g = graph.inner();
    let cap = max_2hop_per_node.0;
    let seed_val = seed.0;
    let (knn, k2_deg, stats) = py
        .detach(|| nb::build_capped_12hop_knn(&*g, cap, seed_val))
        .map_err(core_error_to_py)?;
    Ok(PyKnnBuildResult::new(knn, Some(k2_deg), stats))
}

/// Compute exact distinct 1-hop + 2-hop neighborhood sizes for every vertex in `graph`.
#[pyfunction]
#[pyo3(signature = (graph), text_signature = "(graph)")]
fn compute_2hop_neighborhood_sizes<'py>(
    py: Python<'py>,
    graph: &PyGraph,
) -> Bound<'py, PyArray1<u32>> {
    let g = graph.inner();
    let sizes = py.detach(|| nb::compute_2hop_neighborhood_sizes(&*g));
    PyArray1::from_vec(py, sizes)
}

/// Compute per-node 2-hop adaptive perplexities `clip(c * k2_i, min_perp, upper)`.
#[pyfunction]
#[pyo3(
    signature = (graph, *, c = StrictF64(PerplexityConfig::default().nodewise_c), min_perplexity = StrictF64(PerplexityConfig::default().nodewise_min_perplexity), max_perplexity = StrictF64(PerplexityConfig::default().max_perplexity)),
    text_signature = "(graph, *, c=0.9, min_perplexity=5.0, max_perplexity=1200.0)"
)]
fn compute_nodewise_2hop_perplexities<'py>(
    py: Python<'py>,
    graph: &PyGraph,
    c: StrictF64,
    min_perplexity: StrictF64,
    max_perplexity: StrictF64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let cfg = PerplexityConfig::default()
        .with_nodewise_c(c.0)
        .with_nodewise_min_perplexity(min_perplexity.0)
        .with_max_perplexity(max_perplexity.0);
    let g = graph.inner();
    let out = py
        .detach(|| cfg.compute_nodewise_2hop_perplexities(&*g))
        .map_err(core_error_to_py)?;
    Ok(PyArray1::from_vec(py, out))
}

/// Compute scalar median 2-hop adaptive perplexity `clip(c * median(k2), min_perp, upper)`.
#[pyfunction]
#[pyo3(
    signature = (graph, *, c = StrictF64(PerplexityConfig::default().median_c), min_perplexity = StrictF64(PerplexityConfig::default().median_min_perplexity), max_perplexity = StrictF64(PerplexityConfig::default().max_perplexity)),
    text_signature = "(graph, *, c=1.5, min_perplexity=15.0, max_perplexity=1200.0)"
)]
fn compute_median_2hop_perplexity(
    py: Python<'_>,
    graph: &PyGraph,
    c: StrictF64,
    min_perplexity: StrictF64,
    max_perplexity: StrictF64,
) -> PyResult<f64> {
    let cfg = PerplexityConfig::default()
        .with_median_c(c.0)
        .with_median_min_perplexity(min_perplexity.0)
        .with_max_perplexity(max_perplexity.0);
    let g = graph.inner();
    py.detach(|| cfg.compute_median_2hop_perplexity(&*g))
        .map_err(core_error_to_py)
}

/// Pure application-side helper returning the default hub-bridge degree cap for `num_nodes`.
#[pyfunction]
#[pyo3(signature = (num_nodes), text_signature = "(num_nodes)")]
fn default_hub_bridge_degree_cap(num_nodes: StrictUsize) -> usize {
    nb::default_hub_bridge_degree_cap(num_nodes.0)
}

/// Build a hybrid 1+2-hop + spectral rerank `KnnGraph` and summary `stats`.
///
/// Releases the Python GIL during computation.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(
    signature = (graph, coords, perplexities, *, k_factor = StrictF64(3.0), k = None, margin_gap = StrictF64(0.1), search_mode = None, max_row_k = None),
    text_signature = "(graph, coords, perplexities, *, k_factor=3.0, k=None, margin_gap=0.1, search_mode=None, max_row_k=None)"
)]
fn build_hybrid_adaptive_knn(
    py: Python<'_>,
    graph: &PyGraph,
    coords: &Bound<'_, PyAny>,
    perplexities: &Bound<'_, PyAny>,
    k_factor: StrictF64,
    k: Option<StrictUsize>,
    margin_gap: StrictF64,
    search_mode: Option<PyRerankSearchMode>,
    max_row_k: Option<StrictUsize>,
) -> PyResult<PyKnnBuildResult> {
    let g = graph.inner();
    let n = g.num_nodes();
    let (coords_flat, nrows, dim) = extract_coords_any(coords, "coords")?;
    if nrows != n {
        return Err(dimension_mismatch_err(format!(
            "coords row count {nrows} does not match graph.num_nodes ({n})"
        )));
    }
    let perps_vec = extract_perplexities(perplexities, n)?;
    let cfg = HybridKnnConfig::new()
        .with_k_factor(k_factor.0)
        .with_k_override(k.map(|v| v.0))
        .with_margin_gap(margin_gap.0)
        .with_search_mode(search_mode.map_or_else(RerankSearchMode::default, |m| m.inner))
        .with_max_row_k(max_row_k.map(|v| v.0));
    let (knn, stats) = py
        .detach(|| nb::build_hybrid_adaptive_knn(&*g, &coords_flat, dim, &perps_vec, &cfg))
        .map_err(core_error_to_py)?;
    Ok(PyKnnBuildResult::new(knn, None, stats))
}

/// Build an unweighted hop-shell `KnnGraph` via Partial BFS with deterministic tie-breaking.
#[pyfunction]
#[pyo3(
    signature = (graph, k = StrictUsize(30), *, seed = StrictU64(42)),
    text_signature = "(graph, k=30, *, seed=42)"
)]
fn partial_bfs_knn(
    py: Python<'_>,
    graph: &PyGraph,
    k: StrictUsize,
    seed: StrictU64,
) -> PyResult<PyKnnGraph> {
    let g = graph.inner();
    let knn = py
        .detach(|| nb::partial_bfs_knn(&*g, k.0, seed.0))
        .map_err(core_error_to_py)?;
    Ok(PyKnnGraph::from_inner(knn))
}

/// Construct a Euclidean `KnnGraph` using an explicit `RerankSearchMode` (`Exact` or `KdTree`).
#[pyfunction]
#[pyo3(
    signature = (coords, k = StrictUsize(15), *, search_mode = None),
    text_signature = "(coords, k=15, *, search_mode=None)"
)]
fn build_rerank_knn(
    py: Python<'_>,
    coords: &Bound<'_, PyAny>,
    k: StrictUsize,
    search_mode: Option<PyRerankSearchMode>,
) -> PyResult<PyKnnGraph> {
    let (flat, n_nodes, dim) = extract_coords_any(coords, "coords")?;
    let mode = search_mode.map_or_else(RerankSearchMode::default, |m| m.inner);
    let knn = py
        .detach(|| nb::build_rerank_knn(&flat, n_nodes, dim, k.0, mode))
        .map_err(core_error_to_py)?;
    Ok(PyKnnGraph::from_inner(knn))
}

/// Build a sorted symmetric CSR `KnnGraph` from 1-hop and 2-hop pair distances enforcing `d1 < tier2_margin * d2`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(
    signature = (num_nodes, u1, v1, d1, u2, v2, d2, *, tier2_margin = StrictF64(1.1)),
    text_signature = "(num_nodes, u1, v1, d1, u2, v2, d2, *, tier2_margin=1.1)"
)]
fn build_gumap_12hop_priority_csr(
    py: Python<'_>,
    num_nodes: StrictUsize,
    u1: &Bound<'_, PyAny>,
    v1: &Bound<'_, PyAny>,
    d1: &Bound<'_, PyAny>,
    u2: &Bound<'_, PyAny>,
    v2: &Bound<'_, PyAny>,
    d2: &Bound<'_, PyAny>,
    tier2_margin: StrictF64,
) -> PyResult<PyKnnGraph> {
    let u1_v = extract_u32_1d(u1, "u1")?;
    let v1_v = extract_u32_1d(v1, "v1")?;
    let d1_v = extract_f64_1d(d1, "d1")?;
    let u2_v = extract_u32_1d(u2, "u2")?;
    let v2_v = extract_u32_1d(v2, "v2")?;
    let d2_v = extract_f64_1d(d2, "d2")?;
    let margin = tier2_margin.0;
    let knn = py
        .detach(|| {
            nb::build_gumap_12hop_priority_csr(
                num_nodes.0,
                &u1_v,
                &v1_v,
                &d1_v,
                &u2_v,
                &v2_v,
                &d2_v,
                margin,
            )
        })
        .map_err(core_error_to_py)?;
    Ok(PyKnnGraph::from_inner(knn))
}

type DistanceFloorReturn<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    f64,
);

/// Apply relative distance floor `max(eps_dist, min_ratio * median_pos(d1))` to `(d1, d2, d3)`.
///
/// Returns `(d1_clamped, d2_clamped, d3_clamped, d_floor)`.
#[pyfunction]
#[pyo3(
    signature = (d1, d2, d3, *, eps_dist = StrictF64(1e-6), min_ratio = StrictF64(0.5)),
    text_signature = "(d1, d2, d3, *, eps_dist=1e-6, min_ratio=0.5)"
)]
fn apply_relative_distance_floor<'py>(
    py: Python<'py>,
    d1: &Bound<'_, PyAny>,
    d2: &Bound<'_, PyAny>,
    d3: &Bound<'_, PyAny>,
    eps_dist: StrictF64,
    min_ratio: StrictF64,
) -> PyResult<DistanceFloorReturn<'py>> {
    let mut d1_v = extract_f64_1d(d1, "d1")?;
    let mut d2_v = extract_f64_1d(d2, "d2")?;
    let mut d3_v = extract_f64_1d(d3, "d3")?;
    let eps = eps_dist.0;
    let ratio = min_ratio.0;
    let d_floor = py
        .detach(|| nb::apply_relative_distance_floor(&mut d1_v, &mut d2_v, &mut d3_v, eps, ratio))
        .map_err(core_error_to_py)?;
    Ok((
        PyArray1::from_vec(py, d1_v),
        PyArray1::from_vec(py, d2_v),
        PyArray1::from_vec(py, d3_v),
        d_floor,
    ))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(extract_1hop_2hop_csr, m)?)?;
    m.add_function(wrap_pyfunction!(default_hub_bridge_degree_cap, m)?)?;
    m.add_function(wrap_pyfunction!(extract_sparse_1hop_2hop_pairs, m)?)?;
    m.add_function(wrap_pyfunction!(build_pure_2hop_knn, m)?)?;
    m.add_function(wrap_pyfunction!(build_capped_12hop_knn, m)?)?;
    m.add_function(wrap_pyfunction!(build_rerank_knn, m)?)?;
    m.add_function(wrap_pyfunction!(compute_2hop_neighborhood_sizes, m)?)?;
    m.add_function(wrap_pyfunction!(compute_nodewise_2hop_perplexities, m)?)?;
    m.add_function(wrap_pyfunction!(compute_median_2hop_perplexity, m)?)?;
    m.add_function(wrap_pyfunction!(build_hybrid_adaptive_knn, m)?)?;
    m.add_function(wrap_pyfunction!(partial_bfs_knn, m)?)?;
    m.add_function(wrap_pyfunction!(build_gumap_12hop_priority_csr, m)?)?;
    m.add_function(wrap_pyfunction!(apply_relative_distance_floor, m)?)?;
    Ok(())
}

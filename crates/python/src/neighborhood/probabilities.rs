//! High-dimensional probability, symmetrization, UMAP curve, and repulsion scaling bindings.

use egraph::neighborhood::{
    self as nb, ChebyshevDogReweightConfig, Hop2Budget, OneHopWeightingMode, PerplexityConfig,
    RowNormalized12HopConfig, RowNormalized123HopConfig, SymmetrizationMode, TwoHopScoringMode,
    TwoHopWeightingMode,
};
use pyo3::prelude::*;

use super::types::{PyKnnGraph, PySparseProbabilities};
use crate::array_extract::{extract_f64_1d, extract_perplexities};
use crate::csr_graph::PyGraph;
use crate::enums::{PyTwoHopSamplingMode, PyTwoHopScoringMode, PyTwoHopWeightingMode};
use crate::ffi_convert::{StrictF64, StrictU64, StrictUsize, core_error_to_py, extract_u32_1d};
use crate::pluggable_policies::{PyHop2Budget, PyOneHopWeightingMode};

/// Compute symmetric high-dimensional joint probabilities `P` from a `KnnGraph` and target perplexities.
///
/// Accepts either a 1D array of length `knn.num_nodes` or a scalar float perplexity broadcast to all vertices.
/// Releases the Python GIL during computation.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(
    signature = (knn, perplexities, *, power = StrictF64(PerplexityConfig::default().power), sigma_iters = StrictUsize(PerplexityConfig::default().sigma_iters), sigma_tolerance = StrictF64(PerplexityConfig::default().sigma_tolerance), row_normalize = false, min_prob_sum = StrictF64(PerplexityConfig::default().min_prob_sum), perplexity_margin = StrictF64(PerplexityConfig::default().perplexity_margin)),
    text_signature = "(knn, perplexities, *, power=2.0, sigma_iters=50, sigma_tolerance=1e-5, row_normalize=False, min_prob_sum=1e-12, perplexity_margin=0.01)"
)]
fn compute_knn_probabilities(
    py: Python<'_>,
    knn: &PyKnnGraph,
    perplexities: &Bound<'_, PyAny>,
    power: StrictF64,
    sigma_iters: StrictUsize,
    sigma_tolerance: StrictF64,
    row_normalize: bool,
    min_prob_sum: StrictF64,
    perplexity_margin: StrictF64,
) -> PyResult<PySparseProbabilities> {
    let perps_vec = extract_perplexities(perplexities, knn.inner().num_nodes())?;
    let sym = if row_normalize {
        SymmetrizationMode::RowNormalized
    } else {
        SymmetrizationMode::StandardTsne
    };
    let cfg = PerplexityConfig::new()
        .with_power(power.0)
        .with_sigma_iters(sigma_iters.0)
        .with_sigma_tolerance(sigma_tolerance.0)
        .with_symmetrization(sym)
        .with_min_prob_sum(min_prob_sum.0)
        .with_perplexity_margin(perplexity_margin.0);
    let probs = py
        .detach(|| nb::compute_knn_probabilities(knn.inner(), &perps_vec, &cfg))
        .map_err(core_error_to_py)?;
    Ok(PySparseProbabilities::from_inner(probs))
}

/// Compute row-normalized symmetrized graph probabilities `P = (D^{-1} A + A^T D^{-1}) / (2N)`.
#[pyfunction]
#[pyo3(signature = (graph), text_signature = "(graph)")]
fn graph_row_normalized_probabilities(
    py: Python<'_>,
    graph: &PyGraph,
) -> PyResult<PySparseProbabilities> {
    let g = graph.inner();
    let probs = py
        .detach(|| nb::graph_row_normalized_probabilities(&*g))
        .map_err(core_error_to_py)?;
    Ok(PySparseProbabilities::from_inner(probs))
}

/// Compute row-normalized symmetrized 1+2-hop joint probabilities with optional capping and `(d_i d_j)^(-degree_beta)` decay.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(
    signature = (graph, *, w2 = StrictF64(0.5), max_2hop_per_node = Some(StrictUsize(256)), degree_beta = StrictF64(0.0), mode = None, max_bridge_degree = None, two_hop_weighting = None, seed = StrictU64(42)),
    text_signature = "(graph, *, w2=0.5, max_2hop_per_node=256, degree_beta=0.0, mode=None, max_bridge_degree=None, two_hop_weighting=None, seed=42)"
)]
fn graph_12hop_row_normalized_probabilities(
    py: Python<'_>,
    graph: &PyGraph,
    w2: StrictF64,
    max_2hop_per_node: Option<StrictUsize>,
    degree_beta: StrictF64,
    mode: Option<PyTwoHopSamplingMode>,
    max_bridge_degree: Option<StrictUsize>,
    two_hop_weighting: Option<PyTwoHopWeightingMode>,
    seed: StrictU64,
) -> PyResult<PySparseProbabilities> {
    let sampling_mode = mode
        .unwrap_or(PyTwoHopSamplingMode::TwoStepRandomWalk)
        .to_core();
    let weighting_mode = two_hop_weighting
        .unwrap_or(PyTwoHopWeightingMode::Uniform)
        .to_core();
    let g = graph.inner();
    let w2_val = w2.0;
    let cap_opt = max_2hop_per_node.map(|v| v.0);
    let beta_val = degree_beta.0;
    let bridge_cap = max_bridge_degree.map(|v| v.0);
    let seed_val = seed.0;
    let probs = py
        .detach(|| {
            if weighting_mode == TwoHopWeightingMode::Uniform {
                nb::graph_12hop_row_normalized_probabilities_with_options(
                    &*g,
                    w2_val,
                    cap_opt,
                    beta_val,
                    sampling_mode,
                    bridge_cap,
                    seed_val,
                )
            } else {
                let cfg = RowNormalized12HopConfig::new()
                    .with_w2(w2_val)
                    .with_max_2hop_per_node(cap_opt)
                    .with_degree_beta(beta_val)
                    .with_sampling_mode(sampling_mode)
                    .with_max_bridge_degree(bridge_cap)
                    .with_twohop_weighting(weighting_mode)
                    .with_seed(seed_val);
                nb::build_row_normalized_12hop_probabilities(&*g, &cfg)
            }
        })
        .map_err(core_error_to_py)?;
    Ok(PySparseProbabilities::from_inner(probs))
}

/// Compute row-normalized symmetrized joint probabilities from raw directed CSR affinities.
#[pyfunction]
#[pyo3(
    signature = (num_nodes, indptr, indices, weights),
    text_signature = "(num_nodes, indptr, indices, weights)"
)]
fn symmetrize_row_normalized(
    py: Python<'_>,
    num_nodes: StrictUsize,
    indptr: &Bound<'_, PyAny>,
    indices: &Bound<'_, PyAny>,
    weights: &Bound<'_, PyAny>,
) -> PyResult<PySparseProbabilities> {
    let indptr_vec = extract_u32_1d(indptr, "indptr")?;
    let indices_vec = extract_u32_1d(indices, "indices")?;
    let weights_vec = extract_f64_1d(weights, "weights")?;
    let probs = py
        .detach(|| {
            nb::symmetrize_row_normalized(num_nodes.0, &indptr_vec, &indices_vec, &weights_vec)
        })
        .map_err(core_error_to_py)?;
    Ok(PySparseProbabilities::from_inner(probs))
}

/// Compute the UMAP / GuMap fuzzy simplicial set probability matrix from a `KnnGraph`.
///
/// Releases the Python GIL during computation.
#[pyfunction]
#[pyo3(
    signature = (knn, *, sigma_iters = StrictUsize(64), sigma_tolerance = StrictF64(PerplexityConfig::default().sigma_tolerance), fuzzy_threshold = StrictF64(PerplexityConfig::default().fuzzy_threshold)),
    text_signature = "(knn, *, sigma_iters=64, sigma_tolerance=1e-5, fuzzy_threshold=1e-7)"
)]
fn compute_fuzzy_simplicial_set(
    py: Python<'_>,
    knn: &PyKnnGraph,
    sigma_iters: StrictUsize,
    sigma_tolerance: StrictF64,
    fuzzy_threshold: StrictF64,
) -> PyResult<PySparseProbabilities> {
    let cfg = PerplexityConfig::default()
        .with_sigma_iters(sigma_iters.0)
        .with_sigma_tolerance(sigma_tolerance.0)
        .with_fuzzy_threshold(fuzzy_threshold.0);
    let probs = py
        .detach(|| nb::compute_fuzzy_simplicial_set_with_config(knn.inner(), &cfg))
        .map_err(core_error_to_py)?;
    Ok(PySparseProbabilities::from_inner(probs))
}

/// Fit low-dimensional UMAP curve parameters `(a, b)` from `min_dist` and `spread`.
///
/// Releases the Python GIL during computation.
#[pyfunction]
#[pyo3(
    signature = (min_dist = StrictF64(0.1), spread = StrictF64(1.0), *, ab_fit_num_samples = StrictUsize(PerplexityConfig::default().ab_fit_num_samples)),
    text_signature = "(min_dist=0.1, spread=1.0, *, ab_fit_num_samples=300)"
)]
fn find_ab_params(
    py: Python<'_>,
    min_dist: StrictF64,
    spread: StrictF64,
    ab_fit_num_samples: StrictUsize,
) -> PyResult<(f64, f64)> {
    let cfg = PerplexityConfig::default().with_ab_fit_num_samples(ab_fit_num_samples.0);
    py.detach(|| nb::find_ab_params_with_config(min_dist.0, spread.0, &cfg))
        .map_err(core_error_to_py)
}

/// Compute Horvitz-Thompson repulsion density scaling `gamma_non2 * sqrt(N / max(k_neg, 1))`.
///
/// Releases the Python GIL during computation.
#[pyfunction]
#[pyo3(
    signature = (gamma_non2, num_nodes, neg_per_node),
    text_signature = "(gamma_non2, num_nodes, neg_per_node)"
)]
fn compute_horvitz_thompson_gamma(
    py: Python<'_>,
    gamma_non2: StrictF64,
    num_nodes: StrictUsize,
    neg_per_node: StrictUsize,
) -> PyResult<f64> {
    py.detach(|| nb::compute_horvitz_thompson_gamma(gamma_non2.0, num_nodes.0, neg_per_node.0))
        .map_err(core_error_to_py)
}

/// Build pluggable scored/budgeted row-normalized 1+2-hop joint probabilities (`RowNormalized12HopConfig`).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(
    signature = (
        graph,
        *,
        w2 = StrictF64(RowNormalized12HopConfig::default().w2),
        max_2hop_per_node = Some(StrictUsize(256)),
        sampling_mode = None,
        max_bridge_degree = None,
        degree_beta = StrictF64(0.0),
        deg_decay = StrictF64(0.0),
        hop2_budget = None,
        one_hop_weighting = None,
        two_hop_scoring = None,
        two_hop_weighting = None,
        use_2hop_path_scores = false,
        seed = StrictU64(42)
    ),
    text_signature = "(graph, *, w2=0.5, max_2hop_per_node=256, sampling_mode=None, max_bridge_degree=None, degree_beta=0.0, deg_decay=0.0, hop2_budget=None, one_hop_weighting=None, two_hop_scoring=None, two_hop_weighting=None, use_2hop_path_scores=False, seed=42)"
)]
fn build_row_normalized_12hop_probabilities(
    py: Python<'_>,
    graph: &PyGraph,
    w2: StrictF64,
    max_2hop_per_node: Option<StrictUsize>,
    sampling_mode: Option<PyTwoHopSamplingMode>,
    max_bridge_degree: Option<StrictUsize>,
    degree_beta: StrictF64,
    deg_decay: StrictF64,
    hop2_budget: Option<PyHop2Budget>,
    one_hop_weighting: Option<PyOneHopWeightingMode>,
    two_hop_scoring: Option<PyTwoHopScoringMode>,
    two_hop_weighting: Option<PyTwoHopWeightingMode>,
    use_2hop_path_scores: bool,
    seed: StrictU64,
) -> PyResult<PySparseProbabilities> {
    let cfg = RowNormalized12HopConfig::new()
        .with_w2(w2.0)
        .with_max_2hop_per_node(max_2hop_per_node.map(|v| v.0))
        .with_sampling_mode(
            sampling_mode
                .unwrap_or(PyTwoHopSamplingMode::TwoStepRandomWalk)
                .to_core(),
        )
        .with_max_bridge_degree(max_bridge_degree.map(|v| v.0))
        .with_degree_beta(degree_beta.0)
        .with_deg_decay(deg_decay.0)
        .with_hop2_budget(hop2_budget.map_or(Hop2Budget::Uncapped, |b| b.inner))
        .with_onehop_weighting(one_hop_weighting.map_or(OneHopWeightingMode::Uniform, |m| m.inner))
        .with_twohop_scoring(
            two_hop_scoring.map_or(TwoHopScoringMode::UnnormalizedLogDegree, |m| m.to_core()),
        )
        .with_twohop_weighting(
            two_hop_weighting.map_or(TwoHopWeightingMode::Uniform, |m| m.to_core()),
        )
        .with_use_2hop_path_scores(use_2hop_path_scores)
        .with_seed(seed.0);
    let g = graph.inner();
    let probs = py
        .detach(|| nb::build_row_normalized_12hop_probabilities(&*g, &cfg))
        .map_err(core_error_to_py)?;
    Ok(PySparseProbabilities::from_inner(probs))
}

/// Build bounded 1+2+3-hop row-normalized joint probabilities (`A_1 + w_2 A_2 + w_3 A_3`).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(
    signature = (
        graph,
        *,
        w2 = StrictF64(RowNormalized123HopConfig::default().w2),
        w3 = StrictF64(RowNormalized123HopConfig::default().w3),
        max_2hop_per_node = StrictUsize(RowNormalized123HopConfig::default().max_2hop_per_node),
        max_3hop_per_node = StrictUsize(RowNormalized123HopConfig::default().max_3hop_per_node),
        max_bridge_degree = None,
        seed = StrictU64(RowNormalized123HopConfig::default().seed)
    ),
    text_signature = "(graph, *, w2=0.5, w3=0.157, max_2hop_per_node=64, max_3hop_per_node=32, max_bridge_degree=None, seed=42)"
)]
fn graph_123hop_row_normalized_probabilities(
    py: Python<'_>,
    graph: &PyGraph,
    w2: StrictF64,
    w3: StrictF64,
    max_2hop_per_node: StrictUsize,
    max_3hop_per_node: StrictUsize,
    max_bridge_degree: Option<StrictUsize>,
    seed: StrictU64,
) -> PyResult<PySparseProbabilities> {
    let cfg = RowNormalized123HopConfig::new()
        .with_w2(w2.0)
        .with_w3(w3.0)
        .with_max_2hop_per_node(max_2hop_per_node.0)
        .with_max_3hop_per_node(max_3hop_per_node.0)
        .with_max_bridge_degree(max_bridge_degree.map(|v| v.0))
        .with_seed(seed.0);
    let g = graph.inner();
    let probs = py
        .detach(|| nb::graph_123hop_row_normalized_probabilities(&*g, &cfg))
        .map_err(core_error_to_py)?;
    Ok(PySparseProbabilities::from_inner(probs))
}

/// Apply $O(K \cdot R \cdot |E|)$ Chebyshev Band-Pass DoG structural affinity reweighting to `probs`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(
    signature = (
        graph,
        probs,
        *,
        degree = StrictUsize(ChebyshevDogReweightConfig::default().degree),
        num_probes = StrictUsize(ChebyshevDogReweightConfig::default().num_probes),
        t_short = StrictF64(ChebyshevDogReweightConfig::default().t_short),
        t_long = StrictF64(ChebyshevDogReweightConfig::default().t_long),
        reweight_beta = StrictF64(ChebyshevDogReweightConfig::default().reweight_beta),
        seed = StrictU64(ChebyshevDogReweightConfig::default().seed)
    ),
    text_signature = "(graph, probs, *, degree=16, num_probes=16, t_short=0.4, t_long=3.5, reweight_beta=0.5, seed=42)"
)]
fn apply_chebyshev_dog_reweighting(
    py: Python<'_>,
    graph: &PyGraph,
    probs: &PySparseProbabilities,
    degree: StrictUsize,
    num_probes: StrictUsize,
    t_short: StrictF64,
    t_long: StrictF64,
    reweight_beta: StrictF64,
    seed: StrictU64,
) -> PyResult<PySparseProbabilities> {
    let cfg = ChebyshevDogReweightConfig::new()
        .with_degree(degree.0)
        .with_num_probes(num_probes.0)
        .with_t_short(t_short.0)
        .with_t_long(t_long.0)
        .with_reweight_beta(reweight_beta.0)
        .with_seed(seed.0);
    let g = graph.inner();
    let p_in = probs.inner();
    let out = py
        .detach(|| nb::apply_chebyshev_dog_reweighting(&*g, p_in, &cfg))
        .map_err(core_error_to_py)?;
    Ok(PySparseProbabilities::from_inner(out))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(compute_knn_probabilities, m)?)?;
    m.add_function(wrap_pyfunction!(graph_row_normalized_probabilities, m)?)?;
    m.add_function(wrap_pyfunction!(
        graph_12hop_row_normalized_probabilities,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        build_row_normalized_12hop_probabilities,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        graph_123hop_row_normalized_probabilities,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(apply_chebyshev_dog_reweighting, m)?)?;
    m.add_function(wrap_pyfunction!(symmetrize_row_normalized, m)?)?;
    m.add_function(wrap_pyfunction!(compute_fuzzy_simplicial_set, m)?)?;
    m.add_function(wrap_pyfunction!(find_ab_params, m)?)?;
    m.add_function(wrap_pyfunction!(compute_horvitz_thompson_gamma, m)?)?;
    Ok(())
}

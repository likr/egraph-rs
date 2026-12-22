//! Single-threaded, pure-Rust neighborhood graph, adaptive perplexity, and fuzzy simplicial set
//! primitives for `egraph-rs`.
//!
//! `egraph-neighborhood` builds on `egraph-core`, `egraph-spatial-trees`, and `egraph-linalg` to provide
//! deterministic neighborhood construction across Native Rust, Python (PyO3), and WebAssembly targets:
//! - `knn`: Validated CSR [`KnnGraph`], single-pass `VisitStamp` 1+2-hop extraction,
//!   hub-safe 2-hop pair sampling ([`Sparse12HopPairs`]), and GuMap 1+2-hop priority CSR construction.
//! - `perplexity`: 2-hop adaptive perplexity sizing, `f64` $\lambda$-rescaling binary search,
//!   row-normalized symmetrization ([`SparseProbabilities`]), and `VisitStamp`-backed Partial BFS.
//! - `rerank`: Spectral resistance/diffusion embeddings, 2-stage coarse `StaticKdTree` +
//!   full-$D$ Euclidean reranking, and hybrid adaptive $k$-NN with strict margin separation.
//! - `fuzzy`: UMAP / GuMap fuzzy simplicial sets and `f64` Levenberg-Marquardt `(a, b)` fitting.
//! - `varadhan`: R1/R2 regularized DoG Varadhan landmarks ([`DogVaradhanLandmarks`]), coarse heat
//!   scaffolds, R3 Horvitz-Thompson repulsion scaling, ALT lower-bound queries, and relative distance floors.

mod fuzzy;
mod knn;
mod perplexity;
mod rerank;
mod varadhan;

pub use fuzzy::{
    compute_fuzzy_simplicial_set, compute_fuzzy_simplicial_set_with_config, find_ab_params,
    find_ab_params_with_config,
};
pub use knn::{
    ExactFirstProbePolicy, KnnGraph, KnnStats, Sparse12HopPairs, TwoHopEarlyStopPolicy,
    TwoHopSamplingMode, build_capped_12hop_knn, build_gumap_12hop_priority_csr,
    build_pure_2hop_knn, default_hub_bridge_degree_cap, extract_1hop_2hop_csr,
    extract_sparse_1hop_2hop_pairs, extract_sparse_1hop_2hop_pairs_with_mode,
    extract_sparse_1hop_2hop_pairs_with_policies,
};
pub use perplexity::{
    BridgeCompConfig, BridgeCompReport, ChebyshevDogReweightConfig, Hop2Budget,
    OneHopWeightingMode, PerplexityConfig, RowNormalized12HopAffinities, RowNormalized12HopConfig,
    RowNormalized123HopConfig, SparseProbabilities, SymmetrizationMode, TarjanBridge,
    TwoHopScoringMode, TwoHopWeightingMode, apply_chebyshev_dog_reweighting,
    apply_escape_gated_bridge_compensation, apply_escape_gated_bridge_compensation_factorized,
    apply_escape_gated_bridge_compensation_factorized_with_config,
    apply_escape_gated_bridge_compensation_with_config, build_escape_tether_weights,
    build_row_normalized_12hop_probabilities, compute_2hop_neighborhood_sizes,
    compute_knn_probabilities, compute_median_2hop_perplexity, compute_nodewise_2hop_perplexities,
    find_tarjan_bridges, graph_12hop_row_normalized_probabilities,
    graph_12hop_row_normalized_probabilities_with_degree_decay,
    graph_12hop_row_normalized_probabilities_with_options,
    graph_123hop_row_normalized_probabilities, graph_row_normalized_probabilities, partial_bfs_knn,
    symmetrize_row_normalized,
};
pub use rerank::{
    HybridKnnConfig, RerankSearchMode, build_hybrid_adaptive_knn, build_rerank_knn,
    compute_diffusion_embedding, compute_resistance_embedding, estimate_diffusion_time,
};
pub use varadhan::{
    DogVaradhanConfig, DogVaradhanLandmarks, DogVaradhanParamEstimate, DogVaradhanStats,
    RhghLandmarkConfig, RhghLandmarkStats, RhghLandmarks, RhghTopologyEstimate,
    apply_relative_distance_floor, compute_horvitz_thompson_gamma, compute_pivoted_rhgh_landmarks,
    compute_pivoted_rhgh_landmarks_result, compute_regularized_dog_varadhan_landmarks,
    compute_regularized_dog_varadhan_landmarks_from_matrix, estimate_dog_varadhan_params,
    estimate_dog_varadhan_params_from_matrix, estimate_rhgh_topology_params,
};

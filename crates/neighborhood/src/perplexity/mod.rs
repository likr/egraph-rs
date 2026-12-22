//! 2-hop adaptive perplexity sizing, `f64` $\lambda$-rescaling binary search for sparse joint
//! probabilities, row-normalized symmetrization, and `VisitStamp`-backed Partial BFS.

mod bridge_comp;
mod bridge_comp_factorized;
mod bridge_comp_reff;
mod chebyshev_reweight;
mod coarse_partition;
mod config;
mod config_accessors;
mod factorized_12hop;
mod factorized_12hop_csr;
mod hop123;
mod hop_budget;
mod knn_prob;
mod pair_csr;
mod probabilities;
mod row_normalized_12hop;
mod scored_12hop;
mod scored_12hop_builder;
mod symmetrize;
mod two_hop;

#[cfg(test)]
mod tests;

pub use bridge_comp::{
    BridgeCompConfig, BridgeCompReport, TarjanBridge, apply_escape_gated_bridge_compensation,
    build_escape_tether_weights, find_tarjan_bridges,
};
pub use bridge_comp_factorized::apply_escape_gated_bridge_compensation_factorized;
pub use bridge_comp_reff::{
    apply_escape_gated_bridge_compensation_factorized_with_config,
    apply_escape_gated_bridge_compensation_with_config,
};
pub use chebyshev_reweight::{ChebyshevDogReweightConfig, apply_chebyshev_dog_reweighting};
pub use config::{PerplexityConfig, SymmetrizationMode};
pub use factorized_12hop::RowNormalized12HopAffinities;
pub use hop_budget::{Hop2Budget, TwoHopWeightingMode};
pub use hop123::{RowNormalized123HopConfig, graph_123hop_row_normalized_probabilities};
pub use knn_prob::{compute_knn_probabilities, partial_bfs_knn};
pub use probabilities::SparseProbabilities;
pub use row_normalized_12hop::{
    graph_12hop_row_normalized_probabilities,
    graph_12hop_row_normalized_probabilities_with_degree_decay,
    graph_12hop_row_normalized_probabilities_with_options,
};
pub use scored_12hop::{OneHopWeightingMode, RowNormalized12HopConfig, TwoHopScoringMode};
pub use scored_12hop_builder::build_row_normalized_12hop_probabilities;
pub use symmetrize::{graph_row_normalized_probabilities, symmetrize_row_normalized};
pub use two_hop::{
    compute_2hop_neighborhood_sizes, compute_median_2hop_perplexity,
    compute_nodewise_2hop_perplexities,
};

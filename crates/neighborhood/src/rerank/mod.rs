//! Spectral resistance/diffusion embeddings, 2-stage coarse `StaticKdTree` + full-$D$ Euclidean
//! reranking $k$-NN, and hybrid 1+2-hop + adaptive residual $k$-NN construction.

mod config;
mod embeddings;
mod hybrid;
mod kdtree_rerank;

#[cfg(test)]
mod tests;

pub use config::HybridKnnConfig;
pub use embeddings::{
    compute_diffusion_embedding, compute_resistance_embedding, estimate_diffusion_time,
};
pub use hybrid::build_hybrid_adaptive_knn;
pub use kdtree_rerank::{RerankSearchMode, build_rerank_knn};

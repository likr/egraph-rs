use std::sync::Arc;

use egraph_core::{CoreResult, Graph, RiemannianLayout};
use egraph_neighborhood::{
    Hop2Budget, KnnGraph, RowNormalized12HopConfig, SparseProbabilities, TwoHopSamplingMode,
};

use super::config::TsNetConfig;
use super::metric_anchor::UnifiedMetricAnchor;
use super::repulsion::{DefaultTsNetBackend, TsNetRepulsion, TsNetStepKernels};
use super::solver::TsNetSolver;

impl<L, R, K> TsNetSolver<L, R, K>
where
    L: RiemannianLayout + DefaultTsNetBackend,
    R: TsNetRepulsion<L>,
    K: TsNetStepKernels<L> + Default,
{
    /// Constructs a [`TsNetSolver`] directly from a [`Graph`] using Pure 1+2-Hop adaptive
    /// perplexity, an explicit repulsion `backend`, and `K::default()`.
    #[inline]
    pub fn new_with_backend<W>(
        graph: &Graph<W>,
        config: TsNetConfig,
        backend: R,
    ) -> CoreResult<Self> {
        Self::new_with_backend_and_kernels(graph, config, backend, K::default())
    }

    /// Alias for [`from_graph_pure_2hop_with_backend`](Self::from_graph_pure_2hop_with_backend).
    #[inline]
    pub fn pure_2hop_with_backend<W>(
        graph: &Graph<W>,
        config: TsNetConfig,
        backend: R,
    ) -> CoreResult<Self> {
        Self::from_graph_pure_2hop_with_backend_and_kernels(graph, config, backend, K::default())
    }

    /// Constructs a [`TsNetSolver`] from precomputed sparse symmetric joint probabilities `probs`,
    /// `config`, an explicit repulsion `backend`, and `K::default()`.
    #[inline]
    pub fn from_probabilities_with_backend(
        probs: SparseProbabilities,
        config: TsNetConfig,
        backend: R,
    ) -> CoreResult<Self> {
        Self::from_probabilities_with_backend_and_kernels(probs, config, backend, K::default())
    }

    /// Constructs a conformal [`TsNetSolver`] from precomputed `probs`, optional 1-hop slack-tether
    /// weights, optional [`UnifiedMetricAnchor`], `config`, `backend`, and `K::default()`.
    #[inline]
    pub fn from_probabilities_with_conformal_and_backend(
        probs: SparseProbabilities,
        edge_tether: Option<Vec<f32>>,
        metric_anchor: Option<UnifiedMetricAnchor>,
        config: TsNetConfig,
        backend: R,
    ) -> CoreResult<Self> {
        Self::from_probabilities_with_conformal_and_backend_and_kernels(
            probs,
            edge_tether,
            metric_anchor,
            config,
            backend,
            K::default(),
        )
    }

    /// Constructs a conformal [`TsNetSolver`] from precomputed `probs`, optional 1-hop slack-tether
    /// weights, optional shared `Arc<UnifiedMetricAnchor>`, `config`, `backend`, and `K::default()`.
    #[inline]
    pub fn from_probabilities_with_shared_conformal_and_backend(
        probs: SparseProbabilities,
        edge_tether: Option<Vec<f32>>,
        metric_anchor: Option<Arc<UnifiedMetricAnchor>>,
        config: TsNetConfig,
        backend: R,
    ) -> CoreResult<Self> {
        Self::from_probabilities_with_shared_conformal_and_backend_and_kernels(
            probs,
            edge_tether,
            metric_anchor,
            config,
            backend,
            K::default(),
        )
    }

    /// Constructs a [`TsNetSolver`] from a validated [`KnnGraph`], optional per-node
    /// perplexities, `config`, `backend`, and `K::default()`.
    #[inline]
    pub fn from_knn_with_backend(
        knn: &KnnGraph,
        perplexities: Option<&[f64]>,
        uniform_perplexity: f64,
        config: TsNetConfig,
        backend: R,
    ) -> CoreResult<Self> {
        Self::from_knn_with_backend_and_kernels(
            knn,
            perplexities,
            uniform_perplexity,
            config,
            backend,
            K::default(),
        )
    }

    /// Constructs a [`TsNetSolver`] directly from a graph using Pure 1+2-Hop CSR (`{1.0, 2.0}`),
    /// node-wise 2-hop adaptive perplexities, `backend`, and `K::default()`.
    #[inline]
    pub fn from_graph_pure_2hop_with_backend<W>(
        graph: &Graph<W>,
        config: TsNetConfig,
        backend: R,
    ) -> CoreResult<Self> {
        Self::from_graph_pure_2hop_with_backend_and_kernels(graph, config, backend, K::default())
    }

    /// Constructs a [`TsNetSolver`] directly from a graph using row-normalized 1+2-hop
    /// affinities, `backend`, and `K::default()`.
    #[inline]
    pub fn from_graph_row_normalized_with_backend<W>(
        graph: &Graph<W>,
        w2: f64,
        max_2hop_per_node: Option<usize>,
        config: TsNetConfig,
        backend: R,
    ) -> CoreResult<Self> {
        Self::from_graph_row_normalized_with_backend_and_kernels(
            graph,
            w2,
            max_2hop_per_node,
            config,
            backend,
            K::default(),
        )
    }

    /// Constructs a [`TsNetSolver`] directly from a graph using row-normalized 1+2-hop
    /// affinities with symmetric degree decay, `backend`, and `K::default()`.
    #[inline]
    pub fn from_graph_row_normalized_with_degree_decay_with_backend<W>(
        graph: &Graph<W>,
        w2: f64,
        max_2hop_per_node: Option<usize>,
        degree_beta: f64,
        config: TsNetConfig,
        backend: R,
    ) -> CoreResult<Self> {
        Self::from_graph_row_normalized_with_degree_decay_with_backend_and_kernels(
            graph,
            w2,
            max_2hop_per_node,
            degree_beta,
            config,
            backend,
            K::default(),
        )
    }

    /// Constructs a [`TsNetSolver`] directly from a graph using factorized undirected
    /// row-normalized 1+2-hop affinities with configurable options, `backend`, and `K::default()`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn from_graph_row_normalized_with_options_with_backend<W>(
        graph: &Graph<W>,
        w2: f64,
        max_2hop_per_node: Option<usize>,
        degree_beta: f64,
        sampling_mode: TwoHopSamplingMode,
        max_bridge_degree: Option<usize>,
        config: TsNetConfig,
        backend: R,
    ) -> CoreResult<Self> {
        Self::from_graph_row_normalized_with_options_with_backend_and_kernels(
            graph,
            w2,
            max_2hop_per_node,
            degree_beta,
            sampling_mode,
            max_bridge_degree,
            config,
            backend,
            K::default(),
        )
    }

    /// Constructs a [`TsNetSolver`] directly from a graph using factorized undirected
    /// row-normalized 1+2-hop affinities with explicit [`Hop2Budget`], `backend`, and `K::default()`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn from_graph_row_normalized_with_hop_budget_with_backend<W>(
        graph: &Graph<W>,
        w2: f64,
        max_2hop_per_node: Option<usize>,
        degree_beta: f64,
        sampling_mode: TwoHopSamplingMode,
        max_bridge_degree: Option<usize>,
        hop2_budget: Hop2Budget,
        config: TsNetConfig,
        backend: R,
    ) -> CoreResult<Self> {
        Self::from_graph_row_normalized_with_hop_budget_with_backend_and_kernels(
            graph,
            w2,
            max_2hop_per_node,
            degree_beta,
            sampling_mode,
            max_bridge_degree,
            hop2_budget,
            config,
            backend,
            K::default(),
        )
    }

    /// Constructs a [`TsNetSolver`] directly from a graph using a unified pluggable
    /// [`RowNormalized12HopConfig`], `backend`, and `K::default()`.
    #[inline]
    pub fn from_graph_row_normalized_with_config_and_backend<W>(
        graph: &Graph<W>,
        affinity_config: &RowNormalized12HopConfig,
        config: TsNetConfig,
        backend: R,
    ) -> CoreResult<Self> {
        Self::from_graph_row_normalized_with_config_and_backend_and_kernels(
            graph,
            affinity_config,
            config,
            backend,
            K::default(),
        )
    }

    /// Constructs a [`TsNetSolver`] from a graph using Partial BFS $k$-NN (`config.seed`), a
    /// uniform perplexity, `backend`, and `K::default()`.
    #[inline]
    pub fn from_graph_partial_bfs_with_backend<W>(
        graph: &Graph<W>,
        k: usize,
        uniform_perplexity: f64,
        config: TsNetConfig,
        backend: R,
    ) -> CoreResult<Self> {
        Self::from_graph_partial_bfs_with_backend_and_kernels(
            graph,
            k,
            uniform_perplexity,
            config,
            backend,
            K::default(),
        )
    }
}

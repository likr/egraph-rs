use egraph_core::{CoreResult, Graph, RiemannianLayout};
use egraph_neighborhood::{
    Hop2Budget, KnnGraph, RowNormalized12HopConfig, SparseProbabilities, TwoHopSamplingMode,
};

use super::config::TsNetConfig;
use super::metric_anchor::UnifiedMetricAnchor;
use super::repulsion::{DefaultTsNetBackend, TsNetRepulsion};
use super::solver::TsNetSolver;

impl<L, B> TsNetSolver<L, B>
where
    L: RiemannianLayout + DefaultTsNetBackend,
    B: TsNetRepulsion<L> + Default,
{
    /// Constructs a [`TsNetSolver`] directly from a [`Graph`] using the Pure 1+2-Hop
    /// adaptive perplexity preset and `B::default()`.
    #[inline]
    pub fn new<W>(graph: &Graph<W>, config: TsNetConfig) -> CoreResult<Self> {
        Self::new_with_backend(graph, config, B::default())
    }

    /// Alias for [`from_graph_pure_2hop`](Self::from_graph_pure_2hop) using `B::default()`.
    #[inline]
    pub fn pure_2hop<W>(graph: &Graph<W>, config: TsNetConfig) -> CoreResult<Self> {
        Self::from_graph_pure_2hop(graph, config)
    }

    /// Constructs a [`TsNetSolver`] from precomputed sparse symmetric joint probabilities `probs`,
    /// `config`, and `B::default()`.
    #[inline]
    pub fn from_probabilities(probs: SparseProbabilities, config: TsNetConfig) -> CoreResult<Self> {
        Self::from_probabilities_with_backend(probs, config, B::default())
    }

    /// Constructs a conformal [`TsNetSolver`] from precomputed `probs`, optional 1-hop slack-tether
    /// weights (length `probs.nnz()`), optional persistent [`UnifiedMetricAnchor`], `config`, and
    /// `B::default()`.
    #[inline]
    pub fn from_probabilities_with_conformal(
        probs: SparseProbabilities,
        edge_tether: Option<Vec<f32>>,
        metric_anchor: Option<UnifiedMetricAnchor>,
        config: TsNetConfig,
    ) -> CoreResult<Self> {
        Self::from_probabilities_with_conformal_and_backend(
            probs,
            edge_tether,
            metric_anchor,
            config,
            B::default(),
        )
    }

    /// Constructs a [`TsNetSolver`] from a validated [`KnnGraph`] and optional per-node
    /// perplexities using `B::default()`.
    #[inline]
    pub fn from_knn(
        knn: &KnnGraph,
        perplexities: Option<&[f64]>,
        uniform_perplexity: f64,
        config: TsNetConfig,
    ) -> CoreResult<Self> {
        Self::from_knn_with_backend(knn, perplexities, uniform_perplexity, config, B::default())
    }

    /// Constructs a [`TsNetSolver`] directly from a graph using Pure 1+2-Hop CSR (`{1.0, 2.0}`),
    /// node-wise 2-hop adaptive perplexities (`clip(c * k2, min_p, max_p)`), and `B::default()`.
    #[inline]
    pub fn from_graph_pure_2hop<W>(graph: &Graph<W>, config: TsNetConfig) -> CoreResult<Self> {
        Self::from_graph_pure_2hop_with_backend(graph, config, B::default())
    }

    /// Constructs a [`TsNetSolver`] directly from a graph using row-normalized 1+2-hop
    /// affinities $P = (D_{\mathrm{row}}^{-1} A + A^T D_{\mathrm{row}}^{-1}) / (2 N)$ and `B::default()`.
    #[inline]
    pub fn from_graph_row_normalized<W>(
        graph: &Graph<W>,
        w2: f64,
        max_2hop_per_node: Option<usize>,
        config: TsNetConfig,
    ) -> CoreResult<Self> {
        Self::from_graph_row_normalized_with_backend(
            graph,
            w2,
            max_2hop_per_node,
            config,
            B::default(),
        )
    }

    /// Constructs a [`TsNetSolver`] directly from a graph using row-normalized 1+2-hop
    /// affinities with symmetric degree decay $(d_i d_j)^{-\mathrm{degree\_beta}}$ and `B::default()`.
    #[inline]
    pub fn from_graph_row_normalized_with_degree_decay<W>(
        graph: &Graph<W>,
        w2: f64,
        max_2hop_per_node: Option<usize>,
        degree_beta: f64,
        config: TsNetConfig,
    ) -> CoreResult<Self> {
        Self::from_graph_row_normalized_with_degree_decay_with_backend(
            graph,
            w2,
            max_2hop_per_node,
            degree_beta,
            config,
            B::default(),
        )
    }

    /// Constructs a [`TsNetSolver`] directly from a graph using row-normalized 1+2-hop
    /// affinities with configurable [`TwoHopSamplingMode`], optional `max_bridge_degree`,
    /// symmetric degree decay, and `B::default()`.
    #[inline]
    pub fn from_graph_row_normalized_with_options<W>(
        graph: &Graph<W>,
        w2: f64,
        max_2hop_per_node: Option<usize>,
        degree_beta: f64,
        sampling_mode: TwoHopSamplingMode,
        max_bridge_degree: Option<usize>,
        config: TsNetConfig,
    ) -> CoreResult<Self> {
        Self::from_graph_row_normalized_with_options_with_backend(
            graph,
            w2,
            max_2hop_per_node,
            degree_beta,
            sampling_mode,
            max_bridge_degree,
            config,
            B::default(),
        )
    }

    /// Constructs a [`TsNetSolver`] directly from a graph using row-normalized 1+2-hop
    /// affinities with explicit [`Hop2Budget`] normalization and `B::default()`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn from_graph_row_normalized_with_hop_budget<W>(
        graph: &Graph<W>,
        w2: f64,
        max_2hop_per_node: Option<usize>,
        degree_beta: f64,
        sampling_mode: TwoHopSamplingMode,
        max_bridge_degree: Option<usize>,
        hop2_budget: Hop2Budget,
        config: TsNetConfig,
    ) -> CoreResult<Self> {
        Self::from_graph_row_normalized_with_hop_budget_with_backend(
            graph,
            w2,
            max_2hop_per_node,
            degree_beta,
            sampling_mode,
            max_bridge_degree,
            hop2_budget,
            config,
            B::default(),
        )
    }

    /// Constructs a [`TsNetSolver`] directly from a graph using a unified pluggable
    /// [`RowNormalized12HopConfig`] and `B::default()`.
    #[inline]
    pub fn from_graph_row_normalized_with_config<W>(
        graph: &Graph<W>,
        affinity_config: &RowNormalized12HopConfig,
        config: TsNetConfig,
    ) -> CoreResult<Self> {
        Self::from_graph_row_normalized_with_config_and_backend(
            graph,
            affinity_config,
            config,
            B::default(),
        )
    }

    /// Constructs a [`TsNetSolver`] from a graph using Partial BFS $k$-NN (`config.seed`), a
    /// uniform perplexity, and `B::default()`.
    #[inline]
    pub fn from_graph_partial_bfs<W>(
        graph: &Graph<W>,
        k: usize,
        uniform_perplexity: f64,
        config: TsNetConfig,
    ) -> CoreResult<Self> {
        Self::from_graph_partial_bfs_with_backend(
            graph,
            k,
            uniform_perplexity,
            config,
            B::default(),
        )
    }
}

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
    R: TsNetRepulsion<L> + Default,
    K: TsNetStepKernels<L> + Default,
{
    /// Constructs a [`TsNetSolver`] directly from a [`Graph`] using the Pure 1+2-Hop
    /// adaptive perplexity preset, `R::default()`, and `K::default()`.
    #[inline]
    pub fn new<W>(graph: &Graph<W>, config: TsNetConfig) -> CoreResult<Self> {
        Self::new_with_backend_and_kernels(graph, config, R::default(), K::default())
    }

    /// Alias for [`from_graph_pure_2hop`](Self::from_graph_pure_2hop) using `R::default()` and `K::default()`.
    #[inline]
    pub fn pure_2hop<W>(graph: &Graph<W>, config: TsNetConfig) -> CoreResult<Self> {
        Self::from_graph_pure_2hop(graph, config)
    }

    /// Constructs a [`TsNetSolver`] from precomputed sparse symmetric joint probabilities `probs`,
    /// `config`, `R::default()`, and `K::default()`.
    #[inline]
    pub fn from_probabilities(probs: SparseProbabilities, config: TsNetConfig) -> CoreResult<Self> {
        Self::from_probabilities_with_backend_and_kernels(probs, config, R::default(), K::default())
    }

    /// Constructs a conformal [`TsNetSolver`] from precomputed `probs`, optional 1-hop slack-tether
    /// weights (length `probs.nnz()`), optional persistent [`UnifiedMetricAnchor`], `config`,
    /// `R::default()`, and `K::default()`.
    #[inline]
    pub fn from_probabilities_with_conformal(
        probs: SparseProbabilities,
        edge_tether: Option<Vec<f32>>,
        metric_anchor: Option<UnifiedMetricAnchor>,
        config: TsNetConfig,
    ) -> CoreResult<Self> {
        Self::from_probabilities_with_conformal_and_backend_and_kernels(
            probs,
            edge_tether,
            metric_anchor,
            config,
            R::default(),
            K::default(),
        )
    }

    /// Constructs a [`TsNetSolver`] from a validated [`KnnGraph`] and optional per-node
    /// perplexities using `R::default()` and `K::default()`.
    #[inline]
    pub fn from_knn(
        knn: &KnnGraph,
        perplexities: Option<&[f64]>,
        uniform_perplexity: f64,
        config: TsNetConfig,
    ) -> CoreResult<Self> {
        Self::from_knn_with_backend_and_kernels(
            knn,
            perplexities,
            uniform_perplexity,
            config,
            R::default(),
            K::default(),
        )
    }

    /// Constructs a [`TsNetSolver`] directly from a graph using Pure 1+2-Hop CSR (`{1.0, 2.0}`),
    /// node-wise 2-hop adaptive perplexities (`clip(c * k2, min_p, max_p)`), `R::default()`, and `K::default()`.
    #[inline]
    pub fn from_graph_pure_2hop<W>(graph: &Graph<W>, config: TsNetConfig) -> CoreResult<Self> {
        Self::from_graph_pure_2hop_with_backend_and_kernels(
            graph,
            config,
            R::default(),
            K::default(),
        )
    }

    /// Constructs a [`TsNetSolver`] directly from a graph using row-normalized 1+2-hop
    /// affinities $P = (D_{\mathrm{row}}^{-1} A + A^T D_{\mathrm{row}}^{-1}) / (2 N)$,
    /// `R::default()`, and `K::default()`.
    #[inline]
    pub fn from_graph_row_normalized<W>(
        graph: &Graph<W>,
        w2: f64,
        max_2hop_per_node: Option<usize>,
        config: TsNetConfig,
    ) -> CoreResult<Self> {
        Self::from_graph_row_normalized_with_backend_and_kernels(
            graph,
            w2,
            max_2hop_per_node,
            config,
            R::default(),
            K::default(),
        )
    }

    /// Constructs a [`TsNetSolver`] directly from a graph using row-normalized 1+2-hop
    /// affinities with symmetric degree decay $(d_i d_j)^{-\mathrm{degree\_beta}}$,
    /// `R::default()`, and `K::default()`.
    #[inline]
    pub fn from_graph_row_normalized_with_degree_decay<W>(
        graph: &Graph<W>,
        w2: f64,
        max_2hop_per_node: Option<usize>,
        degree_beta: f64,
        config: TsNetConfig,
    ) -> CoreResult<Self> {
        Self::from_graph_row_normalized_with_degree_decay_with_backend_and_kernels(
            graph,
            w2,
            max_2hop_per_node,
            degree_beta,
            config,
            R::default(),
            K::default(),
        )
    }

    /// Constructs a [`TsNetSolver`] directly from a graph using row-normalized 1+2-hop
    /// affinities with configurable [`TwoHopSamplingMode`], optional `max_bridge_degree`,
    /// symmetric degree decay, `R::default()`, and `K::default()`.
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
        Self::from_graph_row_normalized_with_options_with_backend_and_kernels(
            graph,
            w2,
            max_2hop_per_node,
            degree_beta,
            sampling_mode,
            max_bridge_degree,
            config,
            R::default(),
            K::default(),
        )
    }

    /// Constructs a [`TsNetSolver`] directly from a graph using row-normalized 1+2-hop
    /// affinities with explicit [`Hop2Budget`] normalization, `R::default()`, and `K::default()`.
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
        Self::from_graph_row_normalized_with_hop_budget_with_backend_and_kernels(
            graph,
            w2,
            max_2hop_per_node,
            degree_beta,
            sampling_mode,
            max_bridge_degree,
            hop2_budget,
            config,
            R::default(),
            K::default(),
        )
    }

    /// Constructs a [`TsNetSolver`] directly from a graph using a unified pluggable
    /// [`RowNormalized12HopConfig`], `R::default()`, and `K::default()`.
    #[inline]
    pub fn from_graph_row_normalized_with_config<W>(
        graph: &Graph<W>,
        affinity_config: &RowNormalized12HopConfig,
        config: TsNetConfig,
    ) -> CoreResult<Self> {
        Self::from_graph_row_normalized_with_config_and_backend_and_kernels(
            graph,
            affinity_config,
            config,
            R::default(),
            K::default(),
        )
    }

    /// Constructs a [`TsNetSolver`] from a graph using Partial BFS $k$-NN (`config.seed`), a
    /// uniform perplexity, `R::default()`, and `K::default()`.
    #[inline]
    pub fn from_graph_partial_bfs<W>(
        graph: &Graph<W>,
        k: usize,
        uniform_perplexity: f64,
        config: TsNetConfig,
    ) -> CoreResult<Self> {
        Self::from_graph_partial_bfs_with_backend_and_kernels(
            graph,
            k,
            uniform_perplexity,
            config,
            R::default(),
            K::default(),
        )
    }
}

impl<L, R, K> TsNetSolver<L, R, K>
where
    L: RiemannianLayout + DefaultTsNetBackend,
    R: TsNetRepulsion<L> + Default,
    K: TsNetStepKernels<L>,
{
    /// Constructs a [`TsNetSolver`] directly from a [`Graph`] using Pure 1+2-Hop adaptive
    /// perplexity, `R::default()`, and explicit `kernels`.
    #[inline]
    pub fn new_with_kernels<W>(
        graph: &Graph<W>,
        config: TsNetConfig,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::new_with_backend_and_kernels(graph, config, R::default(), kernels)
    }

    /// Constructs a [`TsNetSolver`] from `probs`, `config`, `R::default()`, and explicit `kernels`.
    #[inline]
    pub fn from_probabilities_with_kernels(
        probs: SparseProbabilities,
        config: TsNetConfig,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::from_probabilities_with_backend_and_kernels(probs, config, R::default(), kernels)
    }

    /// Constructs a conformal [`TsNetSolver`] from `probs`, `edge_tether`, `metric_anchor`,
    /// `config`, `R::default()`, and explicit `kernels`.
    #[inline]
    pub fn from_probabilities_with_conformal_and_kernels(
        probs: SparseProbabilities,
        edge_tether: Option<Vec<f32>>,
        metric_anchor: Option<UnifiedMetricAnchor>,
        config: TsNetConfig,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::from_probabilities_with_conformal_and_backend_and_kernels(
            probs,
            edge_tether,
            metric_anchor,
            config,
            R::default(),
            kernels,
        )
    }

    /// Constructs a [`TsNetSolver`] from `knn`, `config`, `R::default()`, and explicit `kernels`.
    #[inline]
    pub fn from_knn_with_kernels(
        knn: &KnnGraph,
        perplexities: Option<&[f64]>,
        uniform_perplexity: f64,
        config: TsNetConfig,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::from_knn_with_backend_and_kernels(
            knn,
            perplexities,
            uniform_perplexity,
            config,
            R::default(),
            kernels,
        )
    }

    /// Constructs a [`TsNetSolver`] directly from a graph using Pure 1+2-Hop CSR,
    /// `R::default()`, and explicit `kernels`.
    #[inline]
    pub fn from_graph_pure_2hop_with_kernels<W>(
        graph: &Graph<W>,
        config: TsNetConfig,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::from_graph_pure_2hop_with_backend_and_kernels(graph, config, R::default(), kernels)
    }

    /// Constructs a [`TsNetSolver`] directly from a graph using row-normalized 1+2-hop
    /// affinities, `R::default()`, and explicit `kernels`.
    #[inline]
    pub fn from_graph_row_normalized_with_kernels<W>(
        graph: &Graph<W>,
        w2: f64,
        max_2hop_per_node: Option<usize>,
        config: TsNetConfig,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::from_graph_row_normalized_with_backend_and_kernels(
            graph,
            w2,
            max_2hop_per_node,
            config,
            R::default(),
            kernels,
        )
    }

    /// Constructs a [`TsNetSolver`] directly from a graph using [`RowNormalized12HopConfig`],
    /// `R::default()`, and explicit `kernels`.
    #[inline]
    pub fn from_graph_row_normalized_with_config_and_kernels<W>(
        graph: &Graph<W>,
        affinity_config: &RowNormalized12HopConfig,
        config: TsNetConfig,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::from_graph_row_normalized_with_config_and_backend_and_kernels(
            graph,
            affinity_config,
            config,
            R::default(),
            kernels,
        )
    }

    /// Constructs a [`TsNetSolver`] from a graph using Partial BFS $k$-NN, `R::default()`, and
    /// explicit `kernels`.
    #[inline]
    pub fn from_graph_partial_bfs_with_kernels<W>(
        graph: &Graph<W>,
        k: usize,
        uniform_perplexity: f64,
        config: TsNetConfig,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::from_graph_partial_bfs_with_backend_and_kernels(
            graph,
            k,
            uniform_perplexity,
            config,
            R::default(),
            kernels,
        )
    }
}

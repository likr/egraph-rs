use egraph_core::{CoreResult, Graph, RiemannianLayout};
use egraph_neighborhood::{SparseProbabilities, TwoHopSamplingMode};

use super::config::TsNetConfig;
use super::repulsion::{DefaultTsNetBackend, TsNetRepulsion};
use super::solver::TsNetSolver;

impl<L, B> TsNetSolver<L, B>
where
    L: RiemannianLayout + DefaultTsNetBackend,
    B: TsNetRepulsion<L> + Default,
{
    /// Constructs a [`TsNetSolver`] directly from a [`Graph`] using the canonical `RN-tsNET`
    /// row-normalized 1+2-hop pipeline (`w2 = 0.5`, `max_2hop_per_node = Some(256)`,
    /// [`TwoHopSamplingMode::TwoStepRandomWalk`]) and `B::default()`.
    #[inline]
    pub fn rn_tsnet<W>(graph: &Graph<W>, config: TsNetConfig) -> CoreResult<Self> {
        Self::rn_tsnet_with_backend(graph, config, B::default())
    }

    /// Constructs a [`TsNetSolver`] directly from a [`Graph`] using the fast coarse-to-fine
    /// `RN-tsNET` pipeline (`w2 = 0.5`, fine `max_2hop_per_node = Some(256)`, and coarse cap
    /// from `config.coarse_max_2hop_per_node`) with `B::default()`.
    #[inline]
    pub fn rn_tsnet_fast<W>(graph: &Graph<W>, config: TsNetConfig) -> CoreResult<Self> {
        Self::rn_tsnet_fast_with_backend(graph, config, B::default())
    }

    /// Constructs a [`TsNetSolver`] directly from a [`Graph`] using the `RN-tsNET`
    /// row-normalized 1+2-hop pipeline with explicit `w2` and `max_2hop_per_node` overrides,
    /// [`TwoHopSamplingMode::TwoStepRandomWalk`], and `B::default()`.
    #[inline]
    pub fn rn_tsnet_with_options<W>(
        graph: &Graph<W>,
        w2: f64,
        max_2hop_per_node: Option<usize>,
        config: TsNetConfig,
    ) -> CoreResult<Self> {
        Self::rn_tsnet_with_options_and_backend(graph, w2, max_2hop_per_node, config, B::default())
    }

    /// Constructs a [`TsNetSolver`] directly from a [`Graph`] using exact 1-hop row-normalized
    /// affinities (`w2 = 0.0`, `max_2hop = Some(0)`) for `graph t-SNE` and `B::default()`.
    #[inline]
    pub fn graph_tsne<W>(graph: &Graph<W>, config: TsNetConfig) -> CoreResult<Self> {
        Self::graph_tsne_with_backend(graph, config, B::default())
    }

    /// Constructs a classic `L-tsNET` [`TsNetSolver`] directly from a [`Graph`] using Partial BFS
    /// $k$-NN (`k = min(120, n - 1)`, `uniform_perplexity = min(40.0, 0.5 * (n - 1))`) and
    /// `B::default()`.
    #[inline]
    pub fn l_tsnet<W>(graph: &Graph<W>, config: TsNetConfig) -> CoreResult<Self> {
        Self::l_tsnet_with_backend(graph, config, B::default())
    }
}

impl<L, B> TsNetSolver<L, B>
where
    L: RiemannianLayout + DefaultTsNetBackend,
    B: TsNetRepulsion<L>,
{
    /// Constructs a [`TsNetSolver`] directly from a [`Graph`] using the canonical `RN-tsNET`
    /// row-normalized 1+2-hop pipeline (`w2 = 0.5`, `max_2hop_per_node = Some(256)`,
    /// [`TwoHopSamplingMode::TwoStepRandomWalk`]) and an explicit repulsion `backend`.
    pub fn rn_tsnet_with_backend<W>(
        graph: &Graph<W>,
        config: TsNetConfig,
        backend: B,
    ) -> CoreResult<Self> {
        Self::rn_tsnet_with_options_and_backend(graph, 0.5, Some(256), config, backend)
    }

    /// Constructs a [`TsNetSolver`] directly from a [`Graph`] using the fast coarse-to-fine
    /// `RN-tsNET` pipeline (`w2 = 0.5`, fine `max_2hop_per_node = Some(256)`, and coarse cap
    /// from `config.coarse_max_2hop_per_node`) with an explicit repulsion `backend`.
    pub fn rn_tsnet_fast_with_backend<W>(
        graph: &Graph<W>,
        config: TsNetConfig,
        backend: B,
    ) -> CoreResult<Self> {
        Self::rn_tsnet_with_options_and_backend(graph, 0.5, Some(256), config, backend)
    }

    /// Constructs a [`TsNetSolver`] directly from a [`Graph`] using the `RN-tsNET`
    /// row-normalized 1+2-hop pipeline with explicit `w2` and `max_2hop_per_node` overrides,
    /// [`TwoHopSamplingMode::TwoStepRandomWalk`], and an explicit repulsion `backend`.
    pub fn rn_tsnet_with_options_and_backend<W>(
        graph: &Graph<W>,
        w2: f64,
        max_2hop_per_node: Option<usize>,
        config: TsNetConfig,
        backend: B,
    ) -> CoreResult<Self> {
        Self::from_graph_row_normalized_with_options_with_backend(
            graph,
            w2,
            max_2hop_per_node,
            0.0,
            TwoHopSamplingMode::TwoStepRandomWalk,
            None,
            config,
            backend,
        )
    }

    /// Constructs a [`TsNetSolver`] directly from a [`Graph`] using exact 1-hop row-normalized
    /// affinities (`w2 = 0.0`, `max_2hop = Some(0)`) for `graph t-SNE` and an explicit repulsion
    /// `backend`.
    pub fn graph_tsne_with_backend<W>(
        graph: &Graph<W>,
        config: TsNetConfig,
        backend: B,
    ) -> CoreResult<Self> {
        config.validate()?;
        Self::from_graph_row_normalized_with_options_with_backend(
            graph,
            0.0,
            Some(0),
            0.0,
            TwoHopSamplingMode::TwoStepRandomWalk,
            None,
            config,
            backend,
        )
    }

    /// Constructs a classic `L-tsNET` [`TsNetSolver`] directly from a [`Graph`] using Partial BFS
    /// $k$-NN (`k = min(120, n - 1)`, `uniform_perplexity = min(40.0, 0.5 * (n - 1))`) and an
    /// explicit repulsion `backend`.
    ///
    /// Graphs with `n <= 1` delegate directly to [`Self::from_probabilities_with_backend`] with
    /// [`SparseProbabilities::empty`], avoiding empty-graph $k = 0$ errors.
    pub fn l_tsnet_with_backend<W>(
        graph: &Graph<W>,
        config: TsNetConfig,
        backend: B,
    ) -> CoreResult<Self> {
        config.validate()?;
        backend.validate_config()?;
        let n = graph.num_nodes();
        if n <= 1 {
            return Self::from_probabilities_with_backend(
                SparseProbabilities::empty(n),
                config,
                backend,
            );
        }
        let k = 120.min(n - 1).max(1);
        let uniform_perplexity = 40.0_f64.min(((n - 1) as f64) * 0.5).max(1.0);
        Self::from_graph_partial_bfs_with_backend(graph, k, uniform_perplexity, config, backend)
    }

    /// Returns the effective step learning rate for the next step (after stage capping,
    /// Stage-1 linear warmup, and final-stage cosine annealing), or `0.0` once finished.
    #[inline]
    pub fn current_effective_lr(&self) -> f64 {
        if self.core.status.is_finished() || self.core.stage_idx >= self.core.config.stages.len() {
            return 0.0;
        }
        let stage = &self.core.config.stages[self.core.stage_idx];
        let stage_lr = if self.core.stage_entered {
            self.core.active_stage_lr
        } else {
            self.core
                .config
                .compute_stage_lr(stage, self.core.num_nodes)
        };
        self.core.effective_step_lr_with_base(stage, stage_lr)
    }
}

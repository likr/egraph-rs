use egraph_core::{CoreError, CoreResult, Graph, RiemannianLayout};
use egraph_neighborhood::{Hop2Budget, SparseProbabilities, TwoHopSamplingMode};

use super::config::TsNetConfig;
use super::repulsion::{DefaultTsNetBackend, TsNetRepulsion, TsNetStepKernels};
use super::solver::TsNetSolver;
use super::solver_init::validate_backend_and_kernels;

/// Pure application-side helper returning conventional classic `L-tsNET` Partial BFS parameters
/// `(k = min(120, n - 1), uniform_perplexity = min(40.0, 0.5 * (n - 1)).max(1.0))` for a graph
/// with `num_nodes >= 2` vertices.
///
/// Fails fast when `num_nodes < 2`. Never invoked silently by [`TsNetSolver::l_tsnet_with_backend`].
pub fn l_tsnet_knn_params(num_nodes: usize) -> CoreResult<(usize, f64)> {
    if num_nodes < 2 {
        return Err(CoreError::invalid_input(format!(
            "l_tsnet_knn_params requires num_nodes >= 2, got {num_nodes}"
        )));
    }
    let k = 120usize.min(num_nodes - 1).max(1);
    let uniform_perplexity = 40.0_f64.min(((num_nodes - 1) as f64) * 0.5).max(1.0);
    Ok((k, uniform_perplexity))
}

impl<L, R, K> TsNetSolver<L, R, K>
where
    L: RiemannianLayout + DefaultTsNetBackend,
    R: TsNetRepulsion<L> + Default,
    K: TsNetStepKernels<L> + Default,
{
    /// Constructs a [`TsNetSolver`] using the canonical `RN-tsNET` preset, `R::default()`, and
    /// `K::default()`.
    #[inline]
    pub fn rn_tsnet<W>(graph: &Graph<W>, config: TsNetConfig) -> CoreResult<Self> {
        Self::rn_tsnet_with_backend_and_kernels(graph, config, R::default(), K::default())
    }

    /// Constructs a [`TsNetSolver`] using the fast coarse-to-fine `RN-tsNET` preset,
    /// `R::default()`, and `K::default()`.
    #[inline]
    pub fn rn_tsnet_fast<W>(graph: &Graph<W>, config: TsNetConfig) -> CoreResult<Self> {
        Self::rn_tsnet_fast_with_backend_and_kernels(graph, config, R::default(), K::default())
    }

    /// Constructs a [`TsNetSolver`] using the entropy-free fast coarse-to-fine `RN-tsNET` preset,
    /// `R::default()`, and `K::default()`.
    #[inline]
    pub fn rn_tsnet_fast_entropy_free<W>(
        graph: &Graph<W>,
        config: TsNetConfig,
    ) -> CoreResult<Self> {
        Self::rn_tsnet_fast_entropy_free_with_backend_and_kernels(
            graph,
            config,
            R::default(),
            K::default(),
        )
    }

    /// Constructs a [`TsNetSolver`] using the balanced `RN-tsNET` preset (`alpha = 0.75`),
    /// `R::default()`, and `K::default()`.
    #[inline]
    pub fn rn_tsnet_balanced<W>(graph: &Graph<W>, config: TsNetConfig) -> CoreResult<Self> {
        Self::rn_tsnet_balanced_with_backend_and_kernels(graph, config, R::default(), K::default())
    }

    /// Constructs a [`TsNetSolver`] using the `dRNG`-oriented `RN-tsNET` preset (`alpha = 0.50`),
    /// `R::default()`, and `K::default()`.
    #[inline]
    pub fn rn_tsnet_drng<W>(graph: &Graph<W>, config: TsNetConfig) -> CoreResult<Self> {
        Self::rn_tsnet_drng_with_backend_and_kernels(graph, config, R::default(), K::default())
    }

    /// Constructs a [`TsNetSolver`] using `RN-tsNET` with explicit `w2` and `max_2hop_per_node`
    /// overrides, `R::default()`, and `K::default()`.
    #[inline]
    pub fn rn_tsnet_with_options<W>(
        graph: &Graph<W>,
        w2: f64,
        max_2hop_per_node: Option<usize>,
        config: TsNetConfig,
    ) -> CoreResult<Self> {
        Self::rn_tsnet_with_options_and_backend_and_kernels(
            graph,
            w2,
            max_2hop_per_node,
            config,
            R::default(),
            K::default(),
        )
    }

    /// Constructs a [`TsNetSolver`] using exact 1-hop row-normalized affinities (`graph t-SNE`),
    /// `R::default()`, and `K::default()`.
    #[inline]
    pub fn graph_tsne<W>(graph: &Graph<W>, config: TsNetConfig) -> CoreResult<Self> {
        Self::graph_tsne_with_backend_and_kernels(graph, config, R::default(), K::default())
    }

    /// Constructs a classic `L-tsNET` [`TsNetSolver`] with explicit `(k, uniform_perplexity)`,
    /// `R::default()`, and `K::default()`.
    #[inline]
    pub fn l_tsnet<W>(
        graph: &Graph<W>,
        k: usize,
        uniform_perplexity: f64,
        config: TsNetConfig,
    ) -> CoreResult<Self> {
        Self::l_tsnet_with_backend_and_kernels(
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
    R: TsNetRepulsion<L>,
    K: TsNetStepKernels<L> + Default,
{
    /// Constructs a canonical `RN-tsNET` [`TsNetSolver`] with explicit `backend` and `K::default()`.
    #[inline]
    pub fn rn_tsnet_with_backend<W>(
        graph: &Graph<W>,
        config: TsNetConfig,
        backend: R,
    ) -> CoreResult<Self> {
        Self::rn_tsnet_with_backend_and_kernels(graph, config, backend, K::default())
    }

    /// Constructs a fast coarse-to-fine `RN-tsNET` [`TsNetSolver`] with explicit `backend` and
    /// `K::default()`.
    #[inline]
    pub fn rn_tsnet_fast_with_backend<W>(
        graph: &Graph<W>,
        config: TsNetConfig,
        backend: R,
    ) -> CoreResult<Self> {
        Self::rn_tsnet_fast_with_backend_and_kernels(graph, config, backend, K::default())
    }

    /// Constructs an entropy-free fast coarse-to-fine `RN-tsNET` [`TsNetSolver`] with explicit
    /// `backend` and `K::default()`.
    #[inline]
    pub fn rn_tsnet_fast_entropy_free_with_backend<W>(
        graph: &Graph<W>,
        config: TsNetConfig,
        backend: R,
    ) -> CoreResult<Self> {
        Self::rn_tsnet_fast_entropy_free_with_backend_and_kernels(
            graph,
            config,
            backend,
            K::default(),
        )
    }

    /// Constructs a balanced `RN-tsNET` [`TsNetSolver`] with explicit `backend` and `K::default()`.
    #[inline]
    pub fn rn_tsnet_balanced_with_backend<W>(
        graph: &Graph<W>,
        config: TsNetConfig,
        backend: R,
    ) -> CoreResult<Self> {
        Self::rn_tsnet_balanced_with_backend_and_kernels(graph, config, backend, K::default())
    }

    /// Constructs a `dRNG`-oriented `RN-tsNET` [`TsNetSolver`] with explicit `backend` and
    /// `K::default()`.
    #[inline]
    pub fn rn_tsnet_drng_with_backend<W>(
        graph: &Graph<W>,
        config: TsNetConfig,
        backend: R,
    ) -> CoreResult<Self> {
        Self::rn_tsnet_drng_with_backend_and_kernels(graph, config, backend, K::default())
    }

    /// Constructs an `RN-tsNET` [`TsNetSolver`] with explicit `w2`, `max_2hop_per_node`,
    /// `backend`, and `K::default()`.
    #[inline]
    pub fn rn_tsnet_with_options_and_backend<W>(
        graph: &Graph<W>,
        w2: f64,
        max_2hop_per_node: Option<usize>,
        config: TsNetConfig,
        backend: R,
    ) -> CoreResult<Self> {
        Self::rn_tsnet_with_options_and_backend_and_kernels(
            graph,
            w2,
            max_2hop_per_node,
            config,
            backend,
            K::default(),
        )
    }

    /// Constructs a `graph t-SNE` [`TsNetSolver`] with explicit `backend` and `K::default()`.
    #[inline]
    pub fn graph_tsne_with_backend<W>(
        graph: &Graph<W>,
        config: TsNetConfig,
        backend: R,
    ) -> CoreResult<Self> {
        Self::graph_tsne_with_backend_and_kernels(graph, config, backend, K::default())
    }

    /// Constructs an `L-tsNET` [`TsNetSolver`] with explicit `(k, uniform_perplexity)`, `backend`,
    /// and `K::default()`.
    #[inline]
    pub fn l_tsnet_with_backend<W>(
        graph: &Graph<W>,
        k: usize,
        uniform_perplexity: f64,
        config: TsNetConfig,
        backend: R,
    ) -> CoreResult<Self> {
        Self::l_tsnet_with_backend_and_kernels(
            graph,
            k,
            uniform_perplexity,
            config,
            backend,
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
    /// Constructs a canonical `RN-tsNET` [`TsNetSolver`] with `R::default()` and explicit `kernels`.
    #[inline]
    pub fn rn_tsnet_with_kernels<W>(
        graph: &Graph<W>,
        config: TsNetConfig,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::rn_tsnet_with_backend_and_kernels(graph, config, R::default(), kernels)
    }

    /// Constructs a `graph t-SNE` [`TsNetSolver`] with `R::default()` and explicit `kernels`.
    #[inline]
    pub fn graph_tsne_with_kernels<W>(
        graph: &Graph<W>,
        config: TsNetConfig,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::graph_tsne_with_backend_and_kernels(graph, config, R::default(), kernels)
    }

    /// Constructs an `L-tsNET` [`TsNetSolver`] with `R::default()` and explicit `kernels`.
    #[inline]
    pub fn l_tsnet_with_kernels<W>(
        graph: &Graph<W>,
        k: usize,
        uniform_perplexity: f64,
        config: TsNetConfig,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::l_tsnet_with_backend_and_kernels(
            graph,
            k,
            uniform_perplexity,
            config,
            R::default(),
            kernels,
        )
    }
}

impl<L, R, K> TsNetSolver<L, R, K>
where
    L: RiemannianLayout + DefaultTsNetBackend,
    R: TsNetRepulsion<L>,
    K: TsNetStepKernels<L>,
{
    /// Constructs a canonical `RN-tsNET` [`TsNetSolver`] with explicit `backend` and `kernels`.
    pub fn rn_tsnet_with_backend_and_kernels<W>(
        graph: &Graph<W>,
        config: TsNetConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::rn_tsnet_with_options_and_backend_and_kernels(
            graph,
            0.5,
            Some(256),
            config,
            backend,
            kernels,
        )
    }

    /// Constructs a fast coarse-to-fine `RN-tsNET` [`TsNetSolver`] with explicit `backend` and
    /// `kernels`.
    pub fn rn_tsnet_fast_with_backend_and_kernels<W>(
        graph: &Graph<W>,
        config: TsNetConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::rn_tsnet_with_options_and_backend_and_kernels(
            graph,
            0.5,
            Some(256),
            config,
            backend,
            kernels,
        )
    }

    /// Constructs an entropy-free fast coarse-to-fine `RN-tsNET` [`TsNetSolver`] with explicit
    /// `backend` and `kernels`.
    pub fn rn_tsnet_fast_entropy_free_with_backend_and_kernels<W>(
        graph: &Graph<W>,
        config: TsNetConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::rn_tsnet_with_options_and_backend_and_kernels(
            graph,
            0.5,
            Some(256),
            config,
            backend,
            kernels,
        )
    }

    /// Constructs a balanced `RN-tsNET` [`TsNetSolver`] with explicit `backend` and `kernels`.
    pub fn rn_tsnet_balanced_with_backend_and_kernels<W>(
        graph: &Graph<W>,
        config: TsNetConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::from_graph_row_normalized_with_hop_budget_with_backend_and_kernels(
            graph,
            0.5,
            Some(256),
            0.0,
            TwoHopSamplingMode::TwoStepRandomWalk,
            None,
            Hop2Budget::Capped { alpha: 0.75 },
            config,
            backend,
            kernels,
        )
    }

    /// Constructs a `dRNG`-oriented `RN-tsNET` [`TsNetSolver`] with explicit `backend` and
    /// `kernels`.
    pub fn rn_tsnet_drng_with_backend_and_kernels<W>(
        graph: &Graph<W>,
        config: TsNetConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::from_graph_row_normalized_with_hop_budget_with_backend_and_kernels(
            graph,
            0.5,
            Some(256),
            0.0,
            TwoHopSamplingMode::TwoStepRandomWalk,
            None,
            Hop2Budget::Capped { alpha: 0.50 },
            config,
            backend,
            kernels,
        )
    }

    /// Constructs an `RN-tsNET` [`TsNetSolver`] with explicit `w2`, `max_2hop_per_node`,
    /// `backend`, and `kernels`.
    pub fn rn_tsnet_with_options_and_backend_and_kernels<W>(
        graph: &Graph<W>,
        w2: f64,
        max_2hop_per_node: Option<usize>,
        config: TsNetConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::from_graph_row_normalized_with_hop_budget_with_backend_and_kernels(
            graph,
            w2,
            max_2hop_per_node,
            0.0,
            TwoHopSamplingMode::TwoStepRandomWalk,
            None,
            Hop2Budget::Uncapped,
            config,
            backend,
            kernels,
        )
    }

    /// Constructs a `graph t-SNE` [`TsNetSolver`] with explicit `backend` and `kernels`.
    pub fn graph_tsne_with_backend_and_kernels<W>(
        graph: &Graph<W>,
        config: TsNetConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        config.validate()?;
        Self::from_graph_row_normalized_with_hop_budget_with_backend_and_kernels(
            graph,
            0.0,
            Some(0),
            0.0,
            TwoHopSamplingMode::TwoStepRandomWalk,
            None,
            Hop2Budget::Uncapped,
            config,
            backend,
            kernels,
        )
    }

    /// Constructs an `L-tsNET` [`TsNetSolver`] with explicit `(k, uniform_perplexity)`,
    /// `backend`, and `kernels`.
    pub fn l_tsnet_with_backend_and_kernels<W>(
        graph: &Graph<W>,
        k: usize,
        uniform_perplexity: f64,
        config: TsNetConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        config.validate()?;
        validate_backend_and_kernels(&config, &backend, &kernels)?;
        if !uniform_perplexity.is_finite() {
            return Err(CoreError::non_finite(
                "TsNetSolver::l_tsnet_with_backend::uniform_perplexity",
            ));
        }
        if uniform_perplexity <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "uniform_perplexity must be > 0.0, got {uniform_perplexity}"
            )));
        }
        let n = graph.num_nodes();
        if n <= 1 {
            return Self::from_probabilities_with_backend_and_kernels(
                SparseProbabilities::empty(n),
                config,
                backend,
                kernels,
            );
        }
        if k == 0 || k >= n {
            return Err(CoreError::invalid_input(format!(
                "L-tsNET k must satisfy 1 <= k < num_nodes ({n}), got {k}"
            )));
        }
        Self::from_graph_partial_bfs_with_backend_and_kernels(
            graph,
            k,
            uniform_perplexity,
            config,
            backend,
            kernels,
        )
    }

    /// Returns the effective step learning rate for the next step (after Stage-1 linear warmup
    /// and final-stage cosine annealing), or `0.0` once finished.
    #[inline]
    pub fn current_effective_lr(&self) -> f64 {
        if self.core.status.is_finished() || self.core.stage_idx >= self.core.config.stages.len() {
            return 0.0;
        }
        let stage = &self.core.config.stages[self.core.stage_idx];
        let stage_lr = if self.core.stage_entered {
            self.core.active_stage_lr
        } else {
            self.core.config.stage_lr(stage)
        };
        self.core.effective_step_lr_with_base(stage, stage_lr)
    }
}

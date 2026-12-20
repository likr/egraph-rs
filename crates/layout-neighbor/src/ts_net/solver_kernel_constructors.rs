use egraph_core::{CoreError, CoreResult, Graph, RiemannianLayout};
use egraph_neighborhood::{
    Hop2Budget, KnnGraph, RowNormalized12HopAffinities, RowNormalized12HopConfig,
    TwoHopSamplingMode, build_pure_2hop_knn, build_row_normalized_12hop_probabilities,
    compute_knn_probabilities, compute_nodewise_2hop_perplexities, partial_bfs_knn,
};

use super::config::TsNetConfig;
use super::repulsion::{DefaultTsNetBackend, TsNetRepulsion, TsNetStepKernels};
use super::solver::TsNetSolver;
use super::solver_init::validate_backend_and_kernels;
use super::space::TsNetAffinityBacking;
use super::stage_affinities::{
    init_factorized_stage_state, validate_factorized_sharding,
    validate_no_factorized_stage_overrides, validate_skipped_2hop_stage_overrides,
};

impl<L, R, K> TsNetSolver<L, R, K>
where
    L: RiemannianLayout + DefaultTsNetBackend,
    R: TsNetRepulsion<L>,
    K: TsNetStepKernels<L>,
{
    /// Constructs a [`TsNetSolver`] directly from a [`Graph`] using Pure 1+2-Hop adaptive
    /// perplexity and explicit `backend` and `kernels`.
    #[inline]
    pub fn new_with_backend_and_kernels<W>(
        graph: &Graph<W>,
        config: TsNetConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::from_graph_pure_2hop_with_backend_and_kernels(graph, config, backend, kernels)
    }

    /// Constructs a [`TsNetSolver`] from a validated [`KnnGraph`], optional per-node
    /// perplexities, `config`, `backend`, and `kernels`.
    pub fn from_knn_with_backend_and_kernels(
        knn: &KnnGraph,
        perplexities: Option<&[f64]>,
        uniform_perplexity: f64,
        config: TsNetConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        config.validate()?;
        validate_backend_and_kernels(&config, &backend, &kernels)?;
        validate_no_factorized_stage_overrides(&config)?;
        let n = knn.num_nodes();
        let perp_cfg = config.perplexity_config();
        let probs = match perplexities {
            Some(perps) => compute_knn_probabilities(knn, perps, &perp_cfg)?,
            None => {
                if !uniform_perplexity.is_finite() {
                    return Err(CoreError::non_finite(
                        "TsNetSolver::from_knn_with_backend::uniform_perplexity",
                    ));
                }
                if uniform_perplexity <= 0.0 {
                    return Err(CoreError::invalid_input(format!(
                        "uniform_perplexity must be > 0.0, got {uniform_perplexity}"
                    )));
                }
                let perps = vec![uniform_perplexity; n];
                compute_knn_probabilities(knn, &perps, &perp_cfg)?
            }
        };
        Self::from_probabilities_with_backend_and_kernels(probs, config, backend, kernels)
    }

    /// Constructs a [`TsNetSolver`] directly from a graph using Pure 1+2-Hop CSR (`{1.0, 2.0}`),
    /// node-wise 2-hop adaptive perplexities, `backend`, and `kernels`.
    pub fn from_graph_pure_2hop_with_backend_and_kernels<W>(
        graph: &Graph<W>,
        config: TsNetConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        config.validate()?;
        validate_backend_and_kernels(&config, &backend, &kernels)?;
        validate_no_factorized_stage_overrides(&config)?;
        let (knn, _k2_deg, _stats) = build_pure_2hop_knn(graph)?;
        let perplexities = compute_nodewise_2hop_perplexities(
            graph,
            config.perplexity_c,
            config.min_perplexity,
            config.max_perplexity,
        )?;
        Self::from_knn_with_backend_and_kernels(
            &knn,
            Some(&perplexities),
            1.0,
            config,
            backend,
            kernels,
        )
    }

    /// Constructs a [`TsNetSolver`] directly from a graph using row-normalized 1+2-hop
    /// affinities, `backend`, and `kernels`.
    #[inline]
    pub fn from_graph_row_normalized_with_backend_and_kernels<W>(
        graph: &Graph<W>,
        w2: f64,
        max_2hop_per_node: Option<usize>,
        config: TsNetConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::from_graph_row_normalized_with_degree_decay_with_backend_and_kernels(
            graph,
            w2,
            max_2hop_per_node,
            0.0,
            config,
            backend,
            kernels,
        )
    }

    /// Constructs a [`TsNetSolver`] directly from a graph using row-normalized 1+2-hop
    /// affinities with symmetric degree decay, `backend`, and `kernels`.
    #[inline]
    pub fn from_graph_row_normalized_with_degree_decay_with_backend_and_kernels<W>(
        graph: &Graph<W>,
        w2: f64,
        max_2hop_per_node: Option<usize>,
        degree_beta: f64,
        config: TsNetConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::from_graph_row_normalized_with_options_with_backend_and_kernels(
            graph,
            w2,
            max_2hop_per_node,
            degree_beta,
            TwoHopSamplingMode::TwoStepRandomWalk,
            None,
            config,
            backend,
            kernels,
        )
    }

    /// Constructs a [`TsNetSolver`] directly from a graph using factorized undirected
    /// row-normalized 1+2-hop affinities with configurable options, `backend`, and `kernels`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn from_graph_row_normalized_with_options_with_backend_and_kernels<W>(
        graph: &Graph<W>,
        w2: f64,
        max_2hop_per_node: Option<usize>,
        degree_beta: f64,
        sampling_mode: TwoHopSamplingMode,
        max_bridge_degree: Option<usize>,
        config: TsNetConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::from_graph_row_normalized_with_hop_budget_with_backend_and_kernels(
            graph,
            w2,
            max_2hop_per_node,
            degree_beta,
            sampling_mode,
            max_bridge_degree,
            Hop2Budget::Uncapped,
            config,
            backend,
            kernels,
        )
    }

    /// Constructs a [`TsNetSolver`] directly from a graph using factorized undirected
    /// row-normalized 1+2-hop affinities with explicit [`Hop2Budget`], `backend`, and `kernels`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_graph_row_normalized_with_hop_budget_with_backend_and_kernels<W>(
        graph: &Graph<W>,
        w2: f64,
        max_2hop_per_node: Option<usize>,
        degree_beta: f64,
        sampling_mode: TwoHopSamplingMode,
        max_bridge_degree: Option<usize>,
        hop2_budget: Hop2Budget,
        config: TsNetConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        config.validate()?;
        validate_backend_and_kernels(&config, &backend, &kernels)?;
        let skipped_2hop = w2 == 0.0 || max_2hop_per_node == Some(0);
        validate_skipped_2hop_stage_overrides(&config, skipped_2hop)?;
        if config.stages.iter().any(|s| s.use_coarse_2hop)
            && config.coarse_max_2hop_per_node.is_none()
        {
            return Err(CoreError::invalid_input(
                "stage.use_coarse_2hop=true requires config.coarse_max_2hop_per_node to be Some(...)",
            ));
        }

        let affinities = RowNormalized12HopAffinities::from_graph_with_hop_budget(
            graph,
            w2,
            max_2hop_per_node,
            degree_beta,
            sampling_mode,
            max_bridge_degree,
            config.coarse_max_2hop_per_node,
            hop2_budget,
            config.seed,
        )?;
        validate_factorized_sharding(&config, &affinities)?;
        let n = affinities.num_nodes();
        let first_active = config.stages.iter().position(|s| s.iterations > 0);
        let init = init_factorized_stage_state(&affinities, &config, first_active)?;

        Self::finish_init(
            n,
            TsNetAffinityBacking::Factorized12Hop(Box::new(affinities)),
            None,
            None,
            init.inv_jacobi,
            init.active_w2,
            init.active_hop2_budget,
            init.active_use_coarse,
            init.r1,
            init.r2,
            config,
            backend,
            kernels,
        )
    }

    /// Constructs a [`TsNetSolver`] directly from a graph using a unified pluggable
    /// [`RowNormalized12HopConfig`], `backend`, and `kernels`.
    pub fn from_graph_row_normalized_with_config_and_backend_and_kernels<W>(
        graph: &Graph<W>,
        affinity_config: &RowNormalized12HopConfig,
        config: TsNetConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        affinity_config.validate()?;
        config.validate()?;
        validate_backend_and_kernels(&config, &backend, &kernels)?;
        if affinity_config.is_factorizable() {
            let mut eff_cfg = config;
            let mut eff_rn = affinity_config.clone();
            if eff_rn.coarse_max_2hop_per_node.is_some()
                && eff_cfg.coarse_max_2hop_per_node.is_none()
            {
                eff_cfg.coarse_max_2hop_per_node = eff_rn.coarse_max_2hop_per_node;
            } else if eff_cfg.coarse_max_2hop_per_node.is_some()
                && eff_rn.coarse_max_2hop_per_node.is_none()
            {
                eff_rn.coarse_max_2hop_per_node = eff_cfg.coarse_max_2hop_per_node;
            }
            let skipped_2hop = eff_rn.w2 == 0.0 || eff_rn.max_2hop_per_node == Some(0);
            validate_skipped_2hop_stage_overrides(&eff_cfg, skipped_2hop)?;
            if eff_cfg.stages.iter().any(|s| s.use_coarse_2hop)
                && eff_cfg.coarse_max_2hop_per_node.is_none()
            {
                return Err(CoreError::invalid_input(
                    "stage.use_coarse_2hop=true requires config.coarse_max_2hop_per_node to be Some(...)",
                ));
            }
            let affinities = RowNormalized12HopAffinities::from_graph_with_config(graph, &eff_rn)?;
            validate_factorized_sharding(&eff_cfg, &affinities)?;
            let n = affinities.num_nodes();
            let first_active = eff_cfg.stages.iter().position(|s| s.iterations > 0);
            let init = init_factorized_stage_state(&affinities, &eff_cfg, first_active)?;
            return Self::finish_init(
                n,
                TsNetAffinityBacking::Factorized12Hop(Box::new(affinities)),
                None,
                None,
                init.inv_jacobi,
                init.active_w2,
                init.active_hop2_budget,
                init.active_use_coarse,
                init.r1,
                init.r2,
                eff_cfg,
                backend,
                kernels,
            );
        }
        let probs = build_row_normalized_12hop_probabilities(graph, affinity_config)?;
        Self::from_probabilities_with_backend_and_kernels(probs, config, backend, kernels)
    }

    /// Constructs a [`TsNetSolver`] from a graph using Partial BFS $k$-NN (`config.seed`), a
    /// uniform perplexity, `backend`, and `kernels`.
    pub fn from_graph_partial_bfs_with_backend_and_kernels<W>(
        graph: &Graph<W>,
        k: usize,
        uniform_perplexity: f64,
        config: TsNetConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        config.validate()?;
        validate_backend_and_kernels(&config, &backend, &kernels)?;
        validate_no_factorized_stage_overrides(&config)?;
        if k == 0 {
            return Err(CoreError::invalid_input("k must be >= 1"));
        }
        let knn = partial_bfs_knn(graph, k, config.seed)?;
        Self::from_knn_with_backend_and_kernels(
            &knn,
            None,
            uniform_perplexity,
            config,
            backend,
            kernels,
        )
    }
}

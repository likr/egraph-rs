use std::marker::PhantomData;

use egraph_core::{CoreError, CoreResult, Graph, RiemannianLayout, SolverStatus};
use egraph_neighborhood::{
    Hop2Budget, KnnGraph, RowNormalized12HopAffinities, RowNormalized12HopConfig,
    SparseProbabilities, TwoHopSamplingMode, build_pure_2hop_knn,
    build_row_normalized_12hop_probabilities, compute_knn_probabilities,
    compute_nodewise_2hop_perplexities, partial_bfs_knn,
};

use crate::validation::validate_sparse_probabilities;

use super::config::TsNetConfig;
use super::metric_anchor::UnifiedMetricAnchor;
use super::repulsion::{DefaultTsNetBackend, TsNetCore, TsNetRepulsion};
use super::solver::TsNetSolver;
use super::space::TsNetAffinityBacking;
use super::stage_affinities::{
    init_factorized_stage_state, validate_no_factorized_stage_overrides,
    validate_skipped_2hop_stage_overrides,
};

fn validate_backend_kernels<L: RiemannianLayout + DefaultTsNetBackend, B: TsNetRepulsion<L>>(
    config: &TsNetConfig,
    backend: &B,
) -> CoreResult<()> {
    if !backend.supports_repulsion_kernel(config.repulsion_kernel) {
        return Err(CoreError::unsupported(format!(
            "TsNet repulsion backend does not support repulsion_kernel {:?}",
            config.repulsion_kernel
        )));
    }
    if !backend.supports_entropy_kernel(config.entropy_kernel) {
        return Err(CoreError::unsupported(format!(
            "TsNet repulsion backend does not support entropy_kernel {:?}",
            config.entropy_kernel
        )));
    }
    Ok(())
}

impl<L, B> TsNetSolver<L, B>
where
    L: RiemannianLayout + DefaultTsNetBackend,
    B: TsNetRepulsion<L>,
{
    /// Constructs a [`TsNetSolver`] directly from a [`Graph`] using Pure 1+2-Hop adaptive
    /// perplexity and an explicit repulsion `backend`.
    #[inline]
    pub fn new_with_backend<W>(
        graph: &Graph<W>,
        config: TsNetConfig,
        backend: B,
    ) -> CoreResult<Self> {
        Self::from_graph_pure_2hop_with_backend(graph, config, backend)
    }

    /// Alias for [`from_graph_pure_2hop_with_backend`](Self::from_graph_pure_2hop_with_backend).
    #[inline]
    pub fn pure_2hop_with_backend<W>(
        graph: &Graph<W>,
        config: TsNetConfig,
        backend: B,
    ) -> CoreResult<Self> {
        Self::from_graph_pure_2hop_with_backend(graph, config, backend)
    }

    /// Constructs a [`TsNetSolver`] from precomputed sparse symmetric joint probabilities `probs`,
    /// `config`, and an explicit repulsion `backend`.
    pub fn from_probabilities_with_backend(
        probs: SparseProbabilities,
        config: TsNetConfig,
        backend: B,
    ) -> CoreResult<Self> {
        Self::from_probabilities_with_conformal_and_backend(probs, None, None, config, backend)
    }

    /// Constructs a conformal [`TsNetSolver`] from precomputed `probs`, optional per-edge 1-hop
    /// slack-tether weights (aligned with `probs.indices()`), optional persistent
    /// [`UnifiedMetricAnchor`], `config`, and an explicit repulsion `backend`.
    ///
    /// Fails fast without silent fallback when:
    /// - `backend` does not support `config.repulsion_kernel` or `config.entropy_kernel`
    ///   ([`CoreError::UnsupportedOperation`]),
    /// - `config` enables `coarse_max_2hop_per_node`, `stage.use_coarse_2hop`, `stage.w2`, or
    ///   `stage.hop2_budget` on CSR/conformal solvers ([`CoreError::InvalidInput`]),
    /// - any active stage enables `coercive_1hop > 0` or `spring_1hop > 0` without a valid
    ///   `edge_tether` vector (when `probs` has edges), or
    /// - any active stage enables `lambda_metric > 0` without a `metric_anchor` matching `num_nodes`.
    pub fn from_probabilities_with_conformal_and_backend(
        probs: SparseProbabilities,
        edge_tether: Option<Vec<f32>>,
        metric_anchor: Option<UnifiedMetricAnchor>,
        config: TsNetConfig,
        backend: B,
    ) -> CoreResult<Self> {
        config.validate()?;
        backend.validate_config()?;
        validate_backend_kernels(&config, &backend)?;
        validate_no_factorized_stage_overrides(&config)?;
        if config.coarse_max_2hop_per_node.is_some()
            || config.stages.iter().any(|s| s.use_coarse_2hop)
        {
            return Err(CoreError::invalid_input(
                "coarse_max_2hop_per_node and stage.use_coarse_2hop cannot be combined with CSR or conformal solvers",
            ));
        }
        validate_sparse_probabilities(&probs)?;

        let n = probs.num_nodes();
        let nnz = probs.indices().len();
        let has_active_tether = config
            .stages
            .iter()
            .any(|s| s.iterations > 0 && (s.coercive_1hop > 0.0 || s.spring_1hop > 0.0));
        if let Some(ref tether) = edge_tether {
            if tether.len() != nnz {
                return Err(CoreError::dimension_mismatch(
                    nnz,
                    tether.len(),
                    "TsNetSolver::from_probabilities_with_conformal::edge_tether",
                ));
            }
            if let Some((idx, &w)) = tether
                .iter()
                .enumerate()
                .find(|&(_, &w)| !w.is_finite() || w < 0.0)
            {
                return Err(CoreError::invalid_input(format!(
                    "edge_tether[{idx}]={w} must be finite and >= 0.0"
                )));
            }
        } else if has_active_tether && nnz > 0 {
            return Err(CoreError::invalid_input(
                "edge_tether must be provided when any active stage enables coercive_1hop or spring_1hop",
            ));
        }

        let has_active_metric = config
            .stages
            .iter()
            .any(|s| s.iterations > 0 && s.lambda_metric > 0.0);
        if let Some(ref anchor) = metric_anchor {
            if anchor.num_nodes() != n {
                return Err(CoreError::dimension_mismatch(
                    n,
                    anchor.num_nodes(),
                    "TsNetSolver::from_probabilities_with_conformal::metric_anchor",
                ));
            }
        } else if has_active_metric && n >= 2 {
            return Err(CoreError::invalid_input(
                "metric_anchor must be provided when any active stage enables lambda_metric > 0.0",
            ));
        }

        let (_n, indptr, indices, values) = probs.into_parts();
        let inv_jacobi = if config.jacobi_precondition {
            let n_f64 = n as f64;
            let mut diag = vec![1.0_f64; n];
            for i in 0..n {
                let start = indptr[i] as usize;
                let end = indptr[i + 1] as usize;
                let mut row_sum = 0.0_f64;
                for pos in start..end {
                    if indices[pos] as usize != i {
                        row_sum += values[pos];
                    }
                }
                let scale = (n_f64 * row_sum).max(1.0);
                if scale.is_finite() {
                    diag[i] = 1.0 / scale;
                }
            }
            diag
        } else {
            Vec::new()
        };

        Self::finish_init(
            n,
            TsNetAffinityBacking::WeightedCsr {
                indptr,
                indices,
                p_vals: values,
            },
            edge_tether,
            metric_anchor,
            inv_jacobi,
            0.0,
            Hop2Budget::Uncapped,
            false,
            Vec::new(),
            Vec::new(),
            config,
            backend,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_init(
        n: usize,
        affinity: TsNetAffinityBacking,
        edge_tether: Option<Vec<f32>>,
        metric_anchor: Option<UnifiedMetricAnchor>,
        inv_jacobi: Vec<f64>,
        active_w2: f64,
        active_hop2_budget: Hop2Budget,
        active_use_coarse: bool,
        active_row_scale_1hop: Vec<f64>,
        active_row_scale_2hop: Vec<f64>,
        config: TsNetConfig,
        backend: B,
    ) -> CoreResult<Self> {
        let total_iterations: usize = config
            .stages
            .iter()
            .try_fold(0usize, |acc, s| acc.checked_add(s.iterations))
            .ok_or_else(|| CoreError::invalid_input("total stage iterations overflow usize"))?;

        let first_active = config.stages.iter().position(|s| s.iterations > 0);
        let last_nonzero_stage = config
            .stages
            .iter()
            .rposition(|s| s.iterations > 0)
            .unwrap_or(0);
        let stage_idx = first_active.unwrap_or(0);
        let status = if total_iterations == 0 {
            SolverStatus::Completed
        } else {
            SolverStatus::Initialized
        };

        let any_entropy = config
            .stages
            .iter()
            .any(|s| s.iterations > 0 && s.lambda_r > 0.0);
        let init_entropy = first_active.is_some_and(|idx| config.stages[idx].lambda_r > 0.0);

        let backend_state = backend.init_state_with_config(
            n,
            config.epsilon_r,
            any_entropy,
            init_entropy,
            config.entropy_kernel,
        )?;
        let space = L::init_tsnet_workspace(n, any_entropy);

        let base_lr = config.learning_rate;
        let initial_stage_lr = first_active
            .map(|idx| config.stage_lr(&config.stages[idx]))
            .unwrap_or(base_lr);

        let core = TsNetCore {
            config,
            num_nodes: n,
            affinity,
            edge_tether,
            metric_anchor,
            inv_jacobi,
            status,
            iteration: 0,
            total_iterations,
            stage_idx,
            stage_iter: 0,
            last_nonzero_stage,
            stage_entered: false,
            prev_stage_lr: initial_stage_lr,
            active_stage_lr: initial_stage_lr,
            active_w2,
            active_hop2_budget,
            active_use_coarse,
            active_row_scale_1hop,
            active_row_scale_2hop,
        };

        Ok(Self {
            core,
            space,
            backend,
            backend_state,
            _target: PhantomData,
        })
    }

    /// Constructs a [`TsNetSolver`] from a validated [`KnnGraph`], optional per-node
    /// perplexities, `config`, and an explicit repulsion `backend`.
    pub fn from_knn_with_backend(
        knn: &KnnGraph,
        perplexities: Option<&[f64]>,
        uniform_perplexity: f64,
        config: TsNetConfig,
        backend: B,
    ) -> CoreResult<Self> {
        config.validate()?;
        backend.validate_config()?;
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
        Self::from_probabilities_with_backend(probs, config, backend)
    }

    /// Constructs a [`TsNetSolver`] directly from a graph using Pure 1+2-Hop CSR (`{1.0, 2.0}`),
    /// node-wise 2-hop adaptive perplexities, and an explicit repulsion `backend`.
    pub fn from_graph_pure_2hop_with_backend<W>(
        graph: &Graph<W>,
        config: TsNetConfig,
        backend: B,
    ) -> CoreResult<Self> {
        config.validate()?;
        backend.validate_config()?;
        validate_no_factorized_stage_overrides(&config)?;
        let (knn, _k2_deg, _stats) = build_pure_2hop_knn(graph)?;
        let perplexities = compute_nodewise_2hop_perplexities(
            graph,
            config.perplexity_c,
            config.min_perplexity,
            config.max_perplexity,
        )?;
        Self::from_knn_with_backend(&knn, Some(&perplexities), 1.0, config, backend)
    }

    /// Constructs a [`TsNetSolver`] directly from a graph using row-normalized 1+2-hop
    /// affinities and an explicit repulsion `backend`.
    pub fn from_graph_row_normalized_with_backend<W>(
        graph: &Graph<W>,
        w2: f64,
        max_2hop_per_node: Option<usize>,
        config: TsNetConfig,
        backend: B,
    ) -> CoreResult<Self> {
        Self::from_graph_row_normalized_with_degree_decay_with_backend(
            graph,
            w2,
            max_2hop_per_node,
            0.0,
            config,
            backend,
        )
    }

    /// Constructs a [`TsNetSolver`] directly from a graph using row-normalized 1+2-hop
    /// affinities with symmetric degree decay and an explicit repulsion `backend`.
    pub fn from_graph_row_normalized_with_degree_decay_with_backend<W>(
        graph: &Graph<W>,
        w2: f64,
        max_2hop_per_node: Option<usize>,
        degree_beta: f64,
        config: TsNetConfig,
        backend: B,
    ) -> CoreResult<Self> {
        Self::from_graph_row_normalized_with_options_with_backend(
            graph,
            w2,
            max_2hop_per_node,
            degree_beta,
            TwoHopSamplingMode::TwoStepRandomWalk,
            None,
            config,
            backend,
        )
    }

    /// Constructs a [`TsNetSolver`] directly from a graph using factorized undirected
    /// row-normalized 1+2-hop affinities with configurable [`TwoHopSamplingMode`], optional
    /// `max_bridge_degree`, symmetric degree decay, and an explicit repulsion `backend`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_graph_row_normalized_with_options_with_backend<W>(
        graph: &Graph<W>,
        w2: f64,
        max_2hop_per_node: Option<usize>,
        degree_beta: f64,
        sampling_mode: TwoHopSamplingMode,
        max_bridge_degree: Option<usize>,
        config: TsNetConfig,
        backend: B,
    ) -> CoreResult<Self> {
        Self::from_graph_row_normalized_with_hop_budget_with_backend(
            graph,
            w2,
            max_2hop_per_node,
            degree_beta,
            sampling_mode,
            max_bridge_degree,
            Hop2Budget::Uncapped,
            config,
            backend,
        )
    }

    /// Constructs a [`TsNetSolver`] directly from a graph using factorized undirected
    /// row-normalized 1+2-hop affinities with explicit [`Hop2Budget`] normalization and an
    /// explicit repulsion `backend`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_graph_row_normalized_with_hop_budget_with_backend<W>(
        graph: &Graph<W>,
        w2: f64,
        max_2hop_per_node: Option<usize>,
        degree_beta: f64,
        sampling_mode: TwoHopSamplingMode,
        max_bridge_degree: Option<usize>,
        hop2_budget: Hop2Budget,
        config: TsNetConfig,
        backend: B,
    ) -> CoreResult<Self> {
        config.validate()?;
        backend.validate_config()?;
        validate_backend_kernels(&config, &backend)?;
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
        )
    }

    /// Constructs a [`TsNetSolver`] directly from a graph using a unified pluggable
    /// [`RowNormalized12HopConfig`] and an explicit repulsion `backend`.
    ///
    /// When `affinity_config.is_factorizable()`, builds compact factorized half-storage supporting
    /// stage-wise `w2`, `hop2_budget`, and `use_coarse_2hop` schedules. When `affinity_config`
    /// selects per-edge 1-hop/2-hop scoring (`EndpointSymNorm`, `AdamicAdar`, `Jaccard`, or
    /// `deg_decay > 0.0`), builds exact symmetric CSR probabilities via
    /// [`build_row_normalized_12hop_probabilities`] (failing fast if stage-wise factorized
    /// overrides are also enabled).
    pub fn from_graph_row_normalized_with_config_and_backend<W>(
        graph: &Graph<W>,
        affinity_config: &RowNormalized12HopConfig,
        config: TsNetConfig,
        backend: B,
    ) -> CoreResult<Self> {
        affinity_config.validate()?;
        if affinity_config.is_factorizable() {
            let mut eff_cfg = config;
            if affinity_config.coarse_max_2hop_per_node.is_some()
                && eff_cfg.coarse_max_2hop_per_node.is_none()
            {
                eff_cfg.coarse_max_2hop_per_node = affinity_config.coarse_max_2hop_per_node;
            }
            return Self::from_graph_row_normalized_with_hop_budget_with_backend(
                graph,
                affinity_config.w2,
                affinity_config.max_2hop_per_node,
                affinity_config.degree_beta,
                affinity_config.sampling_mode,
                affinity_config.max_bridge_degree,
                affinity_config.hop2_budget,
                eff_cfg,
                backend,
            );
        }
        let probs = build_row_normalized_12hop_probabilities(graph, affinity_config)?;
        Self::from_probabilities_with_backend(probs, config, backend)
    }

    /// Constructs a [`TsNetSolver`] from a graph using Partial BFS $k$-NN (`config.seed`), a
    /// uniform perplexity, and an explicit repulsion `backend`.
    pub fn from_graph_partial_bfs_with_backend<W>(
        graph: &Graph<W>,
        k: usize,
        uniform_perplexity: f64,
        config: TsNetConfig,
        backend: B,
    ) -> CoreResult<Self> {
        config.validate()?;
        backend.validate_config()?;
        validate_no_factorized_stage_overrides(&config)?;
        if k == 0 {
            return Err(CoreError::invalid_input("k must be >= 1"));
        }
        let knn = partial_bfs_knn(graph, k, config.seed)?;
        Self::from_knn_with_backend(&knn, None, uniform_perplexity, config, backend)
    }
}

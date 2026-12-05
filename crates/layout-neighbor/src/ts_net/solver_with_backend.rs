use std::marker::PhantomData;

use egraph_core::{CoreError, CoreResult, Graph, RiemannianLayout, SolverStatus};
use egraph_neighborhood::{
    KnnGraph, RowNormalized12HopAffinities, SparseProbabilities, TwoHopSamplingMode,
    build_pure_2hop_knn, compute_knn_probabilities, compute_nodewise_2hop_perplexities,
    partial_bfs_knn,
};

use crate::validation::validate_sparse_probabilities;

use super::config::TsNetConfig;
use super::metric_anchor::UnifiedMetricAnchor;
use super::repulsion::{DefaultTsNetBackend, TsNetCore, TsNetRepulsion};
use super::solver::TsNetSolver;
use super::space::TsNetAffinityBacking;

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
    if let Some(ek) = config.entropy_kernel
        && !backend.supports_entropy_kernel(ek)
    {
        return Err(CoreError::unsupported(format!(
            "TsNet repulsion backend does not support entropy_kernel {ek:?}"
        )));
    }
    Ok(())
}

fn compute_factorized_inv_jacobi(aff: &RowNormalized12HopAffinities) -> Vec<f64> {
    let n = aff.num_nodes();
    let mut row_sum = vec![0.0_f64; n];
    let row_scale = aff.row_scale();
    let deg_scale = aff.deg_scale();
    let has_deg = !deg_scale.is_empty();
    let w2 = aff.w2();

    if !has_deg {
        assert!(row_scale.len() >= n && row_sum.len() >= n);
        // SAFETY: `aff.u1()`/`v1()`/`u2()`/`v2()` are validated `< n`, and slice bounds are checked above.
        unsafe {
            for (&u, &v) in aff.u1().iter().zip(aff.v1().iter()) {
                let (ui, vi) = (u as usize, v as usize);
                let p = *row_scale.get_unchecked(ui) + *row_scale.get_unchecked(vi);
                *row_sum.get_unchecked_mut(ui) += p;
                *row_sum.get_unchecked_mut(vi) += p;
            }
            if w2 > 0.0 {
                let mut sum2 = vec![0.0_f64; n];
                let (u2, v2) = (aff.u2(), aff.v2());
                let (mut idx, u2_len) = (0usize, u2.len());
                while idx < u2_len {
                    let ui = *u2.get_unchecked(idx) as usize;
                    let rsu = *row_scale.get_unchecked(ui);
                    let (mut acc_u, mut cnt) = (0.0_f64, 0usize);
                    while idx < u2_len && *u2.get_unchecked(idx) as usize == ui {
                        let vi = *v2.get_unchecked(idx) as usize;
                        let rsv = *row_scale.get_unchecked(vi);
                        acc_u += rsv;
                        *sum2.get_unchecked_mut(vi) += rsu + rsv;
                        cnt += 1;
                        idx += 1;
                    }
                    *sum2.get_unchecked_mut(ui) += (cnt as f64) * rsu + acc_u;
                }
                for (dst, &s) in row_sum.iter_mut().zip(sum2.iter()) {
                    *dst += w2 * s;
                }
            }
        }
    } else {
        for (&u, &v) in aff.u1().iter().zip(aff.v1().iter()) {
            let ui = u as usize;
            let vi = v as usize;
            let p = (deg_scale[ui] * deg_scale[vi]) * (row_scale[ui] + row_scale[vi]);
            row_sum[ui] += p;
            row_sum[vi] += p;
        }
        if w2 > 0.0 {
            for (&u, &v) in aff.u2().iter().zip(aff.v2().iter()) {
                let ui = u as usize;
                let vi = v as usize;
                let p = w2 * (deg_scale[ui] * deg_scale[vi]) * (row_scale[ui] + row_scale[vi]);
                row_sum[ui] += p;
                row_sum[vi] += p;
            }
        }
    }

    let n_f64 = n as f64;
    let mut diag = vec![1.0_f64; n];
    for (i, &rs) in row_sum.iter().enumerate() {
        let scale = (n_f64 * rs).max(1.0);
        if scale.is_finite() {
            diag[i] = 1.0 / scale;
        }
    }
    diag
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
    /// - `config` enables `coarse_max_2hop_per_node` or `use_coarse_2hop` on CSR/conformal solvers
    ///   ([`CoreError::InvalidInput`]),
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
            config,
            backend,
        )
    }

    fn finish_init(
        n: usize,
        affinity: TsNetAffinityBacking,
        edge_tether: Option<Vec<f32>>,
        metric_anchor: Option<UnifiedMetricAnchor>,
        inv_jacobi: Vec<f64>,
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
            config.kernel_cache_tolerance,
        )?;
        let space = L::init_tsnet_workspace(n, any_entropy);

        let base_lr = config.resolve_learning_rate(n);
        let initial_stage_lr = first_active
            .map(|idx| config.compute_stage_lr(&config.stages[idx], n))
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
            prev_stage_lr: base_lr,
            active_stage_lr: initial_stage_lr,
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
        config.validate()?;
        backend.validate_config()?;
        validate_backend_kernels(&config, &backend)?;
        if config.stages.iter().any(|s| s.use_coarse_2hop)
            && config.coarse_max_2hop_per_node.is_none()
        {
            return Err(CoreError::invalid_input(
                "stage.use_coarse_2hop=true requires config.coarse_max_2hop_per_node to be Some(...)",
            ));
        }

        let affinities = RowNormalized12HopAffinities::from_graph_with_options(
            graph,
            w2,
            max_2hop_per_node,
            degree_beta,
            sampling_mode,
            max_bridge_degree,
            config.coarse_max_2hop_per_node,
            config.seed,
        )?;
        let n = affinities.num_nodes();
        let inv_jacobi = if config.jacobi_precondition {
            compute_factorized_inv_jacobi(&affinities)
        } else {
            Vec::new()
        };

        Self::finish_init(
            n,
            TsNetAffinityBacking::Factorized12Hop(affinities),
            None,
            None,
            inv_jacobi,
            config,
            backend,
        )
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
        if k == 0 {
            return Err(CoreError::invalid_input("k must be >= 1"));
        }
        let knn = partial_bfs_knn(graph, k, config.seed)?;
        Self::from_knn_with_backend(&knn, None, uniform_perplexity, config, backend)
    }
}

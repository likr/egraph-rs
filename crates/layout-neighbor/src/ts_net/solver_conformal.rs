use std::sync::Arc;

use egraph_core::{CoreError, CoreResult, Graph, RiemannianLayout};
use egraph_neighborhood::{
    RowNormalized12HopAffinities, RowNormalized12HopConfig,
    build_row_normalized_12hop_probabilities,
};

use super::config::TsNetConfig;
use super::metric_anchor::UnifiedMetricAnchor;
use super::repulsion::{DefaultTsNetBackend, TsNetRepulsion, TsNetStepKernels};
use super::solver::TsNetSolver;
use super::solver_init::validate_backend_and_kernels;
use super::space::TsNetAffinityBacking;
use super::stage_affinities::{
    init_factorized_stage_state, validate_factorized_sharding,
    validate_skipped_2hop_stage_overrides,
};

impl<L, R, K> TsNetSolver<L, R, K>
where
    L: RiemannianLayout + DefaultTsNetBackend,
    R: TsNetRepulsion<L> + Default,
    K: TsNetStepKernels<L> + Default,
{
    /// Constructs a conformal factorized row-normalized 1+2-hop [`TsNetSolver`] with
    /// a persistent [`UnifiedMetricAnchor`], `R::default()`, and `K::default()`.
    #[inline]
    pub fn from_graph_row_normalized_with_conformal<W>(
        graph: &Graph<W>,
        w2: f64,
        max_2hop_per_node: Option<usize>,
        metric_anchor: UnifiedMetricAnchor,
        config: TsNetConfig,
    ) -> CoreResult<Self> {
        Self::from_graph_row_normalized_with_conformal_and_backend_and_kernels(
            graph,
            w2,
            max_2hop_per_node,
            metric_anchor,
            config,
            R::default(),
            K::default(),
        )
    }

    /// Constructs a conformal [`TsNetSolver`] directly from a graph using a unified pluggable
    /// [`RowNormalized12HopConfig`], a persistent [`UnifiedMetricAnchor`], `R::default()`, and
    /// `K::default()`.
    #[inline]
    pub fn from_graph_row_normalized_with_config_conformal<W>(
        graph: &Graph<W>,
        rn_config: &RowNormalized12HopConfig,
        config: TsNetConfig,
        metric_anchor: UnifiedMetricAnchor,
    ) -> CoreResult<Self> {
        Self::from_graph_row_normalized_with_config_conformal_and_backend_and_kernels(
            graph,
            rn_config,
            config,
            metric_anchor,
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
    /// Constructs a conformal factorized row-normalized 1+2-hop [`TsNetSolver`] with
    /// [`UnifiedMetricAnchor`], explicit `backend`, and `K::default()`.
    #[inline]
    pub fn from_graph_row_normalized_with_conformal_and_backend<W>(
        graph: &Graph<W>,
        w2: f64,
        max_2hop_per_node: Option<usize>,
        metric_anchor: UnifiedMetricAnchor,
        config: TsNetConfig,
        backend: R,
    ) -> CoreResult<Self> {
        Self::from_graph_row_normalized_with_conformal_and_backend_and_kernels(
            graph,
            w2,
            max_2hop_per_node,
            metric_anchor,
            config,
            backend,
            K::default(),
        )
    }

    /// Constructs a conformal [`TsNetSolver`] from [`RowNormalized12HopConfig`],
    /// [`UnifiedMetricAnchor`], explicit `backend`, and `K::default()`.
    #[inline]
    pub fn from_graph_row_normalized_with_config_conformal_and_backend<W>(
        graph: &Graph<W>,
        rn_config: &RowNormalized12HopConfig,
        config: TsNetConfig,
        metric_anchor: UnifiedMetricAnchor,
        backend: R,
    ) -> CoreResult<Self> {
        Self::from_graph_row_normalized_with_config_conformal_and_backend_and_kernels(
            graph,
            rn_config,
            config,
            metric_anchor,
            backend,
            K::default(),
        )
    }

    /// Constructs a conformal [`TsNetSolver`] from [`RowNormalized12HopConfig`],
    /// shared `Arc<UnifiedMetricAnchor>`, explicit `backend`, and `K::default()`.
    #[inline]
    pub fn from_graph_row_normalized_with_config_shared_conformal_and_backend<W>(
        graph: &Graph<W>,
        rn_config: &RowNormalized12HopConfig,
        config: TsNetConfig,
        metric_anchor: Arc<UnifiedMetricAnchor>,
        backend: R,
    ) -> CoreResult<Self> {
        Self::from_graph_row_normalized_with_config_shared_conformal_and_backend_and_kernels(
            graph,
            rn_config,
            config,
            metric_anchor,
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
    /// Constructs a conformal factorized row-normalized 1+2-hop [`TsNetSolver`] with
    /// [`UnifiedMetricAnchor`], `R::default()`, and explicit `kernels`.
    #[inline]
    pub fn from_graph_row_normalized_with_conformal_and_kernels<W>(
        graph: &Graph<W>,
        w2: f64,
        max_2hop_per_node: Option<usize>,
        metric_anchor: UnifiedMetricAnchor,
        config: TsNetConfig,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::from_graph_row_normalized_with_conformal_and_backend_and_kernels(
            graph,
            w2,
            max_2hop_per_node,
            metric_anchor,
            config,
            R::default(),
            kernels,
        )
    }

    /// Constructs a conformal [`TsNetSolver`] from [`RowNormalized12HopConfig`],
    /// [`UnifiedMetricAnchor`], `R::default()`, and explicit `kernels`.
    #[inline]
    pub fn from_graph_row_normalized_with_config_conformal_and_kernels<W>(
        graph: &Graph<W>,
        rn_config: &RowNormalized12HopConfig,
        config: TsNetConfig,
        metric_anchor: UnifiedMetricAnchor,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::from_graph_row_normalized_with_config_conformal_and_backend_and_kernels(
            graph,
            rn_config,
            config,
            metric_anchor,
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
    /// Constructs a conformal factorized row-normalized 1+2-hop [`TsNetSolver`] with
    /// [`UnifiedMetricAnchor`], explicit `backend`, and explicit `kernels`.
    ///
    /// Fails fast without silent fallback if any active stage sets `coercive_1hop > 0.0` or
    /// `spring_1hop > 0.0` (1-hop slack tethers require CSR conformal construction via
    /// [`from_probabilities_with_conformal_and_backend_and_kernels`](Self::from_probabilities_with_conformal_and_backend_and_kernels)),
    /// or if `metric_anchor.num_nodes() != graph.num_nodes()`.
    pub fn from_graph_row_normalized_with_conformal_and_backend_and_kernels<W>(
        graph: &Graph<W>,
        w2: f64,
        max_2hop_per_node: Option<usize>,
        metric_anchor: UnifiedMetricAnchor,
        config: TsNetConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        let rn_config = RowNormalized12HopConfig::new()
            .with_w2(w2)
            .with_max_2hop_per_node(max_2hop_per_node)
            .with_seed(config.seed);
        Self::from_graph_row_normalized_with_config_conformal_and_backend_and_kernels(
            graph,
            &rn_config,
            config,
            metric_anchor,
            backend,
            kernels,
        )
    }

    /// Constructs a conformal [`TsNetSolver`] from [`RowNormalized12HopConfig`],
    /// [`UnifiedMetricAnchor`], explicit `backend`, and explicit `kernels`.
    ///
    /// When `rn_config.is_factorizable()`, constructs compact factorized 1+2-hop half-storage
    /// with the attached metric anchor (zero CSR expansion); otherwise builds scored CSR
    /// affinities via [`build_row_normalized_12hop_probabilities`]. Fails fast if any active
    /// stage enables 1-hop slack tethers (`coercive_1hop > 0.0 || spring_1hop > 0.0`) or if
    /// `metric_anchor.num_nodes() != graph.num_nodes()`.
    pub fn from_graph_row_normalized_with_config_conformal_and_backend_and_kernels<W>(
        graph: &Graph<W>,
        rn_config: &RowNormalized12HopConfig,
        config: TsNetConfig,
        metric_anchor: UnifiedMetricAnchor,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::from_graph_row_normalized_with_config_shared_conformal_and_backend_and_kernels(
            graph,
            rn_config,
            config,
            Arc::new(metric_anchor),
            backend,
            kernels,
        )
    }

    /// Constructs a conformal [`TsNetSolver`] from [`RowNormalized12HopConfig`],
    /// shared `Arc<UnifiedMetricAnchor>`, explicit `backend`, and explicit `kernels`.
    pub fn from_graph_row_normalized_with_config_shared_conformal_and_backend_and_kernels<W>(
        graph: &Graph<W>,
        rn_config: &RowNormalized12HopConfig,
        config: TsNetConfig,
        metric_anchor: Arc<UnifiedMetricAnchor>,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        rn_config.validate()?;
        config.validate()?;
        validate_backend_and_kernels(&config, &backend, &kernels)?;

        let n = graph.num_nodes();
        if metric_anchor.num_nodes() != n {
            return Err(CoreError::dimension_mismatch(
                n,
                metric_anchor.num_nodes(),
                "TsNetSolver::from_graph_row_normalized_with_config_conformal::metric_anchor",
            ));
        }

        let has_active_tether = config
            .stages
            .iter()
            .any(|s| s.iterations > 0 && (s.coercive_1hop > 0.0 || s.spring_1hop > 0.0));
        if has_active_tether {
            return Err(CoreError::invalid_input(
                "coercive_1hop and spring_1hop 1-hop edge tethers cannot be used with graph conformal constructors without edge_tether weights; use from_probabilities_with_conformal*",
            ));
        }

        if rn_config.is_factorizable() {
            let mut eff_cfg = config;
            let mut eff_rn = rn_config.clone();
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
            let first_active = eff_cfg.stages.iter().position(|s| s.iterations > 0);
            let init = init_factorized_stage_state(&affinities, &eff_cfg, first_active)?;
            return Self::finish_init(
                n,
                TsNetAffinityBacking::Factorized12Hop(Box::new(affinities)),
                None,
                Some(metric_anchor),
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

        let probs = build_row_normalized_12hop_probabilities(graph, rn_config)?;
        Self::from_probabilities_with_shared_conformal_and_backend_and_kernels(
            probs,
            None,
            Some(metric_anchor),
            config,
            backend,
            kernels,
        )
    }
}

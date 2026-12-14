//! Execution engine for [`TsNetPipelineSpec`] supporting both one-shot and cooperative stepping.

use egraph_core::{
    CoreError, CoreResult, EdgeWeight, Graph, IterativeSolver, Layout2d, LayoutGenerator,
    LayoutTransform, Scalar, SolverStatus,
};
use egraph_layout_constraints::TwinDeclutterer;
use egraph_layout_multilevel::CoarseBackbone;
use egraph_layout_neighbor::{
    TsNetBackend2d, TsNetSolver, UnifiedMetricAnchor, extract_1hop_tether_weights,
};
use egraph_layout_refine::{ScreenedPoissonRefiner, SpatialIntruderRefiner};
use egraph_linalg::{BfsWorkspace, select_maxmin_sp_pivots};
use egraph_linalg_mds::{
    Hde, KorenSpectral, LayoutNormalizer, PivotMds, reweight_edges_degree_penalty,
};
use egraph_neighborhood::{
    apply_chebyshev_dog_reweighting, build_pure_2hop_knn, build_row_normalized_12hop_probabilities,
    compute_knn_probabilities, compute_nodewise_2hop_perplexities,
    graph_123hop_row_normalized_probabilities, partial_bfs_knn,
};

use super::spec::{
    AffinityStage, InitialLayoutStage, MetricAnchorStage, PostTransformStage, TsNetPipelineSpec,
};

/// Cooperative execution handle built from a [`TsNetPipelineSpec`].
///
/// Exposes [`step`](Self::step) and [`run_steps`](Self::run_steps) for non-blocking single-thread
/// loops, plus [`finish`](Self::finish) to run remaining iterations and apply configured
/// post-layout transforms.
pub struct TsNetPipelineRun<S: Scalar> {
    solver: TsNetSolver<Layout2d<S>, TsNetBackend2d>,
    layout: Layout2d<S>,
    post_transforms: Vec<PostTransformStage>,
    seed: u64,
    post_applied: bool,
}

impl<S: Scalar> TsNetPipelineRun<S> {
    /// Returns a shared reference to the current 2D layout coordinates.
    #[inline]
    pub fn layout(&self) -> &Layout2d<S> {
        &self.layout
    }

    /// Returns a mutable reference to the current 2D layout coordinates.
    #[inline]
    pub fn layout_mut(&mut self) -> &mut Layout2d<S> {
        &mut self.layout
    }

    /// Returns a shared reference to the underlying [`TsNetSolver`].
    #[inline]
    pub fn solver(&self) -> &TsNetSolver<Layout2d<S>, TsNetBackend2d> {
        &self.solver
    }

    /// Executes a single cooperative iteration of the primary `tsNET` solver.
    pub fn step(&mut self) -> CoreResult<SolverStatus> {
        self.solver.step(&mut self.layout)
    }

    /// Executes up to `steps` cooperative iterations of the primary `tsNET` solver.
    pub fn run_steps(&mut self, steps: usize) -> CoreResult<SolverStatus> {
        self.solver.run_steps(&mut self.layout, steps)
    }

    /// Runs any remaining solver iterations, applies all configured [`PostTransformStage`]s in
    /// order, and returns the final [`Layout2d`].
    pub fn finish<W>(mut self, graph: &Graph<W>) -> CoreResult<Layout2d<S>> {
        if !self.solver.status().is_finished() {
            self.solver.run(&mut self.layout)?;
        }
        if !self.post_applied {
            apply_post_transforms(graph, &mut self.layout, &self.post_transforms, self.seed)?;
            self.post_applied = true;
        }
        Ok(self.layout)
    }
}

/// Validates `spec`, generates and normalizes the initial 2D layout, builds the configured
/// affinities and optional metric anchor, and returns a cooperative [`TsNetPipelineRun`].
pub fn build_tsnet_pipeline<S: Scalar, W: EdgeWeight>(
    graph: &Graph<W>,
    spec: &TsNetPipelineSpec,
) -> CoreResult<TsNetPipelineRun<S>> {
    spec.validate()?;

    let mut layout = generate_initial_layout::<S, W>(graph, &spec.init)?;
    let mut normalizer =
        LayoutNormalizer::<Layout2d<S>>::new(spec.init_norm.clone(), spec.solver.seed)?;
    normalizer.apply(&mut layout)?;

    let solver = build_tsnet_solver::<S, W>(graph, spec)?;
    Ok(TsNetPipelineRun {
        solver,
        layout,
        post_transforms: spec.post_transforms.clone(),
        seed: spec.solver.seed,
        post_applied: false,
    })
}

/// Executes a complete [`TsNetPipelineSpec`] synchronously and returns the final [`Layout2d`].
pub fn run_tsnet_pipeline<S: Scalar, W: EdgeWeight>(
    graph: &Graph<W>,
    spec: &TsNetPipelineSpec,
) -> CoreResult<Layout2d<S>> {
    let run = build_tsnet_pipeline::<S, W>(graph, spec)?;
    run.finish(graph)
}

fn generate_initial_layout<S: Scalar, W: EdgeWeight>(
    graph: &Graph<W>,
    stage: &InitialLayoutStage,
) -> CoreResult<Layout2d<S>> {
    match stage {
        InitialLayoutStage::Random { seed, scale } => {
            Layout2d::<S>::init(graph.num_nodes(), *seed, *scale)
        }
        InitialLayoutStage::PivotMds {
            config,
            degree_penalty_exponent,
        } => {
            if *degree_penalty_exponent > 0.0 {
                let reweighted = reweight_edges_degree_penalty(graph, *degree_penalty_exponent)?;
                PivotMds::<Layout2d<S>, f64>::from_config(&reweighted, config.clone()).generate()
            } else {
                PivotMds::<Layout2d<S>, W>::from_config(graph, config.clone()).generate()
            }
        }
        InitialLayoutStage::Hde { config } => {
            Hde::<Layout2d<S>, W>::from_config(graph, config.clone()).generate()
        }
        InitialLayoutStage::KorenSpectral { config } => {
            KorenSpectral::<Layout2d<S>, W>::from_config(graph, config.clone()).generate()
        }
        InitialLayoutStage::CoarseBackbone { config } => {
            let res = CoarseBackbone::<S, W>::from_config(graph, config.clone()).generate()?;
            Ok(res.fine_layout)
        }
    }
}

fn build_unified_metric_anchor<W: EdgeWeight>(
    graph: &Graph<W>,
    stage: &MetricAnchorStage,
) -> CoreResult<UnifiedMetricAnchor> {
    let n = graph.num_nodes();
    match stage {
        MetricAnchorStage::HopPivots {
            num_pivots,
            num_anchor_pivots,
            weighting,
            min_dist_clamp,
            seed,
            ..
        } => {
            if n == 0 {
                return UnifiedMetricAnchor::from_hop_pivots(
                    0,
                    &[],
                    &[],
                    0,
                    *weighting,
                    *min_dist_clamp,
                );
            }
            if *num_pivots == 0 || *num_pivots > n {
                return Err(CoreError::invalid_input(format!(
                    "MetricAnchorStage::HopPivots num_pivots must be in 1..={n}, got {num_pivots}"
                )));
            }
            if *num_anchor_pivots == 0 || *num_anchor_pivots > *num_pivots {
                return Err(CoreError::invalid_input(format!(
                    "MetricAnchorStage::HopPivots num_anchor_pivots must be in 1..={num_pivots}, got {num_anchor_pivots}"
                )));
            }
            let pivots = select_maxmin_sp_pivots(graph, *num_pivots, *seed, 1)?;
            let mut ws = BfsWorkspace::new(n);
            let mut row = vec![0.0_f64; n];
            let mut dists = Vec::with_capacity(pivots.len() * n);
            for &p in &pivots {
                ws.bfs_from(graph, p as usize, &mut row)?;
                dists.extend_from_slice(&row);
            }
            UnifiedMetricAnchor::from_f64_pivots(
                n,
                &pivots,
                &dists,
                *num_anchor_pivots,
                *weighting,
                *min_dist_clamp,
            )
        }
    }
}

fn build_tsnet_solver<S: Scalar, W: EdgeWeight>(
    graph: &Graph<W>,
    spec: &TsNetPipelineSpec,
) -> CoreResult<TsNetSolver<Layout2d<S>, TsNetBackend2d>> {
    let has_active_tether = spec
        .solver
        .stages
        .iter()
        .any(|s| s.iterations > 0 && (s.coercive_1hop > 0.0 || s.spring_1hop > 0.0));
    let needs_csr = spec.dog_reweight.is_some() || has_active_tether;

    // Fast path: keep factorized 1+2-hop IR when no CSR reweighting / 1-hop tether is active.
    if !needs_csr {
        match (&spec.affinity, &spec.metric_anchor) {
            (AffinityStage::RowNormalized12Hop { config }, None) => {
                return TsNetSolver::<Layout2d<S>, TsNetBackend2d>::from_graph_row_normalized_with_config_and_backend(
                    graph,
                    config,
                    spec.solver.clone(),
                    spec.backend.clone(),
                );
            }
            (AffinityStage::RowNormalized12Hop { config }, Some(anchor_stage)) => {
                let anchor = build_unified_metric_anchor(graph, anchor_stage)?;
                return TsNetSolver::<Layout2d<S>, TsNetBackend2d>::from_graph_row_normalized_with_config_conformal_and_backend(
                    graph,
                    config,
                    spec.solver.clone(),
                    anchor,
                    spec.backend.clone(),
                );
            }
            (AffinityStage::Pure2HopPerplexity, None) => {
                return TsNetSolver::<Layout2d<S>, TsNetBackend2d>::from_graph_pure_2hop_with_backend(
                    graph,
                    spec.solver.clone(),
                    spec.backend.clone(),
                );
            }
            (
                AffinityStage::PartialBfsPerplexity {
                    k,
                    uniform_perplexity,
                },
                None,
            ) => {
                return TsNetSolver::<Layout2d<S>, TsNetBackend2d>::l_tsnet_with_backend(
                    graph,
                    *k,
                    *uniform_perplexity,
                    spec.solver.clone(),
                    spec.backend.clone(),
                );
            }
            (AffinityStage::RowNormalized123Hop { config }, None) => {
                let probs = graph_123hop_row_normalized_probabilities(graph, config)?;
                return TsNetSolver::<Layout2d<S>, TsNetBackend2d>::from_probabilities_with_backend(
                    probs,
                    spec.solver.clone(),
                    spec.backend.clone(),
                );
            }
            (_, Some(_)) => {
                // Non-RowNormalized12Hop affinities with a metric anchor use the materialized CSR path.
            }
        }
    }

    // Materialized CSR path (for Chebyshev DoG spectral reweighting, 1-hop tethers, or non-factorized conformal anchors).
    let mut probs = match &spec.affinity {
        AffinityStage::RowNormalized12Hop { config } => {
            build_row_normalized_12hop_probabilities(graph, config)?
        }
        AffinityStage::RowNormalized123Hop { config } => {
            graph_123hop_row_normalized_probabilities(graph, config)?
        }
        AffinityStage::Pure2HopPerplexity => {
            let (knn, _, _) = build_pure_2hop_knn(graph)?;
            let perps = compute_nodewise_2hop_perplexities(
                graph,
                spec.solver.perplexity_c,
                spec.solver.min_perplexity,
                spec.solver.max_perplexity,
            )?;
            compute_knn_probabilities(&knn, &perps, &spec.solver.perplexity_config())?
        }
        AffinityStage::PartialBfsPerplexity {
            k,
            uniform_perplexity,
        } => {
            let knn = partial_bfs_knn(graph, *k, spec.solver.seed)?;
            let perps = vec![*uniform_perplexity; graph.num_nodes()];
            compute_knn_probabilities(&knn, &perps, &spec.solver.perplexity_config())?
        }
    };

    if let Some(ref dog_cfg) = spec.dog_reweight {
        probs = apply_chebyshev_dog_reweighting(graph, &probs, dog_cfg)?;
    }

    if let Some(ref anchor_stage) = spec.metric_anchor {
        let anchor = build_unified_metric_anchor(graph, anchor_stage)?;
        let tether = if has_active_tether {
            let MetricAnchorStage::HopPivots {
                edge_tether_degree_exp,
                ..
            } = anchor_stage;
            Some(extract_1hop_tether_weights(
                graph,
                &probs,
                *edge_tether_degree_exp,
            )?)
        } else {
            None
        };
        TsNetSolver::<Layout2d<S>, TsNetBackend2d>::from_probabilities_with_conformal_and_backend(
            probs,
            tether,
            Some(anchor),
            spec.solver.clone(),
            spec.backend.clone(),
        )
    } else {
        TsNetSolver::<Layout2d<S>, TsNetBackend2d>::from_probabilities_with_backend(
            probs,
            spec.solver.clone(),
            spec.backend.clone(),
        )
    }
}

fn apply_post_transforms<S: Scalar, W>(
    graph: &Graph<W>,
    layout: &mut Layout2d<S>,
    stages: &[PostTransformStage],
    seed: u64,
) -> CoreResult<()> {
    for stage in stages {
        match stage {
            PostTransformStage::Normalize(norm) => {
                let mut normalizer = LayoutNormalizer::<Layout2d<S>>::new(norm.clone(), seed)?;
                normalizer.apply(layout)?;
            }
            PostTransformStage::SpatialIntruderRefine(cfg) => {
                let mut refiner = SpatialIntruderRefiner::<S>::new(graph, cfg.clone())?;
                refiner.run(layout)?;
            }
            PostTransformStage::TwinDeclutter(cfg) => {
                let mut declutterer = TwinDeclutterer::<S>::new(cfg.clone())?;
                declutterer.apply(layout)?;
            }
            PostTransformStage::ScreenedPoissonRefine(cfg) => {
                let mut refiner = ScreenedPoissonRefiner::<S>::with_graph(graph, cfg.clone())?;
                refiner.run(layout)?;
            }
        }
    }
    Ok(())
}

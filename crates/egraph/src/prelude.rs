//! Curated foundational types, traits, solvers, and evaluators for `egraph`.

pub use egraph_core::{
    CoreError, CoreResult, EdgePolylines, EuclideanLayout, ForceBufferMut, ForceBufferRef, Graph,
    GraphBuilder, IterativeSolver, Layout2d, Layout3d, LayoutGenerator, LayoutNd, LayoutStorage,
    LayoutTransform, ManifoldKind, ManifoldLayout2d, ManifoldMetric, MetricSpace, NodeExtents2d,
    NodeShape2d, PinMask, RepulsionBackend, RiemannianLayout, SolverStatus,
};

#[cfg(feature = "spatial")]
#[cfg_attr(docsrs, doc(cfg(feature = "spatial")))]
pub use crate::spatial::{
    ArenaOctree3d, ArenaQuadtree2d, Fft2dEngine, FitFieldEvaluator, GridOriginPhasePolicy,
    IbFftGridPolicy, KernelCompensationPolicy, KernelSofteningPolicy, NearestNeighborIndex,
    R2cFft2dEngine, ScreenedPoissonEvaluator, SpatialIndex, TorusView, is_smooth_235,
    min_softening_sq_for_curvature_compensation, next_smooth_235,
    validate_curvature_compensation_for_virial,
};

#[cfg(feature = "edge-routing")]
#[cfg_attr(docsrs, doc(cfg(feature = "edge-routing")))]
pub use egraph_edge_routing::{FdebConfig, FdebElectrostaticPolicy, FdebSolver};

#[cfg(feature = "linalg")]
#[cfg_attr(docsrs, doc(cfg(feature = "linalg")))]
pub use crate::linalg::{
    AmgCyclePolicy, AmgPcgConfig, AmgPcgInverseOperator, AmgPcgSolver, ClassicalMds,
    ClassicalMdsConfig, Evr2FormulaPolicy, GeneralizedDavidsonEigen, Hde, HdeConfig, KorenSpectral,
    KorenSpectralConfig, LayoutNormalization, LayoutNormalizer, LinearOperator, PivotMds,
    PivotMdsConfig, PivotMdsReport, PivotMdsSpectralPolicy, RdMds, RdMdsConfig, SpectralCoords,
    SpectralCoordsConfig, SpectralCoordsReport, SpectralFilter, SpectrumEstimateConfig,
    canonicalize_eigenpair_signs, per_axis_robust_normalize_euclidean_layout,
    per_axis_robust_normalize_layout_2d, reweight_edges_degree_penalty,
    smallest_sym_laplacian_eigenpairs_with_ops,
};

#[cfg(feature = "neighborhood")]
#[cfg_attr(docsrs, doc(cfg(feature = "neighborhood")))]
pub use egraph_neighborhood::{
    BridgeCompConfig, BridgeCompReport, ChebyshevDogReweightConfig, ExactFirstProbePolicy,
    Hop2Budget, KnnGraph, OneHopWeightingMode, PerplexityConfig, RerankSearchMode,
    RowNormalized12HopAffinities, RowNormalized12HopConfig, RowNormalized123HopConfig,
    Sparse12HopPairs, SparseProbabilities, SymmetrizationMode, TarjanBridge, TwoHopEarlyStopPolicy,
    TwoHopSamplingMode, TwoHopScoringMode, TwoHopWeightingMode,
    apply_escape_gated_bridge_compensation, apply_escape_gated_bridge_compensation_factorized,
    apply_escape_gated_bridge_compensation_factorized_with_config,
    apply_escape_gated_bridge_compensation_with_config, build_escape_tether_weights,
    find_tarjan_bridges,
};

#[cfg(feature = "clustering")]
#[cfg_attr(docsrs, doc(cfg(feature = "clustering")))]
pub use egraph_clustering::{
    ClusterResult, Clusterer, CommunityDetector, KMeansConfig, KMeansPlusPlus, Leiden,
    LeidenConfig, Louvain, LouvainConfig,
};

#[cfg(feature = "layout")]
#[cfg_attr(docsrs, doc(cfg(feature = "layout")))]
pub use crate::layout::{
    ClearanceIndexKind, ClearanceMarginPolicy, ClusterPlacementPolicy, CoarseBackbone,
    CoarseBackboneConfig, ConstraintProjector, DefaultForceBackend, DefaultIbUmapBackend,
    DefaultStressStrategy, DefaultTFdpBackend, DefaultTsNetBackend, DrGraphConfig, DrGraphSolver,
    EntropyKernel, EuclideanPcg, Evr2GatedBsmSchedule, ExaggerationReleasePolicy,
    ExaggerationSchedulePolicy, FieldAccelPolicy, FieldRepulsionKernel, FitFft, ForceAtlas2Config,
    ForceAtlas2Solver, ForceBackend, ForceRepulsion, GeodesicGradient, GraphCneConfig,
    GraphCneSolver, GuMapConfig, GuMapSolver, IbFft, IbUmapBackend2d, IbUmapConfig,
    IbUmapHubDamping, IbUmapRepulsion, IbUmapSolver, KamadaKawaiConfig, KamadaKawaiSolver,
    LargeVisConfig, LargeVisSolver, LinearFft, MetricAnchorWeighting, PacmapGraphConfig,
    PacmapGraphSolver, PlateauHyperbolicSchedule, PrismConfig, PrismOverlapRemoval,
    RepulsionRefreshPolicy, ScaleNormalizedPolishConfig, ScreenedPoissonRefiner,
    ScreenedPoissonRefinerConfig, SeparationConstraint, Sgd2Config, Sgd2Solver, SgdPairBuffer,
    SgdScheduleConfig, SgdSolver, SnapTFdpConfig, SnapTFdpSolver, SparseBarrierConfig,
    SpatialIntruderRefiner, SpatialRefinerConfig, StageContinuationPolicy,
    StressMajorizationConfig, StressMajorizationSolver, StressMajorizationStrategy,
    StressSparsificationPolicy, TFdpBackend2d, TFdpBackend3d, TFdpConfig, TFdpRepulsion,
    TFdpSolver, TsNetAffinityIr, TsNetBackend2d, TsNetBackend3d, TsNetConfig, TsNetRepulsion,
    TsNetSolver, TsNetStage, TwinDeclutterConfig, TwinDeclutterer, TwoHopRefinerStrategy,
    TwoHopShardOrdering, TwoHopShardPolicy, TwoHopShardStageScope, UnifiedMetricAnchor,
    VirialScaleInitConfig, VirialScaleInitReport, VirialScaleJumpPolicy, YifanHuConfig,
    YifanHuRepulsion, YifanHuSolver, compute_critical_exaggeration, critically_damped_release_step,
    declutter_twins_2d_with_graph, evr2_gamma_target, evr2_gated_bsm_schedule,
    evr2_gated_bsm_schedule_with_params, l_tsnet_knn_params, pacmap_graph_with_backbone,
    run_scale_normalized_polish_2d, scale_normalized_attr_factor, tsnet_linear_lr,
    tsnet_stability_capped_stage_lr, tsnet_stability_capped_stage_lr_with_exaggeration,
    virial_scale_init_2d,
};

#[cfg(feature = "layout")]
#[cfg_attr(docsrs, doc(cfg(feature = "layout")))]
pub use crate::pipeline::{
    AffinityStage, InitialLayoutStage, LayoutPipeline, MetricAnchorStage, PostTransformStage,
    TsNetPipelineRun, TsNetPipelineSpec, build_tsnet_pipeline, run_tsnet_pipeline,
};

#[cfg(all(feature = "layout", feature = "baselines"))]
#[cfg_attr(docsrs, doc(cfg(all(feature = "layout", feature = "baselines"))))]
pub use crate::layout::{
    BackboneConfig, BackboneSolver, ClusterRefineConfig, ClusterRefineSolver, CompoundHierarchy,
    CompoundNodeBounds, CompoundRect, CoseConfig, CosePhase, CoseRepulsionBackend, CoseSolver,
    DefaultFrBackend, DefaultMaxentBackend, FcoseConfig, FcoseConstraints, FcoseDraftGenerator,
    FcoseQuality, FcoseSolver, ForbidConfig, ForbidOverlapRemoval, FrBackend, FrRepulsion,
    FruchtermanReingoldConfig, FruchtermanReingoldSolver, GTreeConfig, GTreeOverlapRemoval,
    GemConfig, GemSolver, Grid, GripConfig, GripSolver, GroupInABoxConfig, GroupInABoxSolver,
    LinLogConfig, LinLogRepulsionBackend, LinLogSolver, MaxentRepulsion, MaxentStressConfig,
    MaxentStressSolver, PfsPrimeConfig, PfsPrimeOverlapRemoval, SelConfig, SelLayoutSolver,
    SfcConfig, SfcLayout, SimmelianBackbonePolicy, augment_graph_with_cluster_parents,
};

#[cfg(feature = "metrics")]
#[cfg_attr(docsrs, doc(cfg(feature = "metrics")))]
pub use egraph_metrics::{
    ClusterBaselineConfig, ClusterBaselineReport, MetricConfig, MetricInputs, MetricReport,
    MetricTarget, evaluate_metrics, evaluate_metrics_with_communities,
    evaluate_metrics_with_community_weights, evaluate_metrics_with_inputs,
};

#[cfg(feature = "dataset")]
#[cfg_attr(docsrs, doc(cfg(feature = "dataset")))]
pub use egraph_dataset::{DatasetInfo, dataset_catalog, dataset_info, list_datasets};

#[cfg(feature = "dataset-embedded")]
#[cfg_attr(docsrs, doc(cfg(feature = "dataset-embedded")))]
pub use egraph_dataset::load_dataset;

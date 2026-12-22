//! Single-threaded, pure-Rust graph layout solvers, constraints, and spatial refiners.
//!
//! Each domain crate is exposed as a submodule (`sgd`, `embedding`, `neighbor`, `stress`,
//! `force`, `constraints`, `multilevel`, `refine`, `composite`) alongside non-colliding
//! flat re-exports. Solvers with typed repulsion backends (`TsNetSolver`, `TFdpSolver`,
//! `IbUmapSolver`, `ForceAtlas2Solver`, `LinLogSolver`, `YifanHuSolver`,
//! `FruchtermanReingoldSolver`, `MaxentStressSolver`, `StressMajorizationSolver`) resolve their
//! default backend per space automatically and reject incompatible `(L, B)` pairings at compile
//! time:
//!
//! ```
//! use egraph::core::{Graph, IterativeSolver, Layout3d, LayoutNd};
//! use egraph::layout::{
//!     ForceAtlas2Config, ForceAtlas2Solver, TsNetConfig, TsNetSolver,
//!     neighbor::BarnesHut as NeighborBarnesHut,
//! };
//!
//! let g = Graph::<()>::from_unweighted_edges(3, &[(0, 1), (1, 2)], false, false).unwrap();
//! let mut fa2 =
//!     ForceAtlas2Solver::<LayoutNd<f64>>::new_unweighted(&g, ForceAtlas2Config::new()).unwrap();
//! let mut l_nd = LayoutNd::<f64>::init(3, 4, 42, 1.0).unwrap();
//! assert!(fa2.run(&mut l_nd).unwrap().is_finished());
//!
//! let mut tsnet = TsNetSolver::<Layout3d<f64>, NeighborBarnesHut>::new_with_backend(
//!     &g,
//!     TsNetConfig::pure_2hop(),
//!     NeighborBarnesHut::default(),
//! )
//! .unwrap();
//! let mut l_3d = Layout3d::<f64>::init(3, 42, 1.0).unwrap();
//! assert!(tsnet.run(&mut l_3d).unwrap().is_finished());
//! ```
//!
//! Incompatible `(L, B)` backend combinations are rejected at compile time:
//!
//! ```compile_fail
//! use egraph::core::{Graph, LayoutNd};
//! use egraph::layout::{ForceAtlas2Config, ForceAtlas2Solver, force::BarnesHut};
//!
//! let g = Graph::<()>::from_unweighted_edges(3, &[(0, 1), (1, 2)], false, false).unwrap();
//! let _solver = ForceAtlas2Solver::<LayoutNd<f64>, BarnesHut>::new_unweighted(
//!     &g,
//!     ForceAtlas2Config::new(),
//! );
//! ```
//!
//! ```compile_fail
//! use egraph::core::{Graph, Layout3d};
//! use egraph::layout::{FitFft, TsNetConfig, TsNetSolver};
//!
//! let g = Graph::<()>::from_unweighted_edges(3, &[(0, 1), (1, 2)], false, false).unwrap();
//! let _solver = TsNetSolver::<Layout3d<f64>, FitFft>::new(&g, TsNetConfig::pure_2hop());
//! ```

use egraph_core::{CoreResult, EdgeWeight, Graph, Layout2d, LayoutGenerator, Scalar};

/// Composite multi-solver layout baselines (`BackboneSolver`, `SelLayoutSolver`, `GroupInABoxSolver`, `CoseSolver`, `FcoseSolver`).
pub use egraph_layout_composite as composite;
/// Separation constraints, DAG layering, transitive reduction, and overlap removal.
pub use egraph_layout_constraints as constraints;
/// Sampling-based neighborhood graph embedding solvers (`PaCMAP-Graph`, `LargeVis`, `DRGraph`, `GraphCNE`, `SNAP-tFDP`).
pub use egraph_layout_embedding as embedding;
/// Force-directed graph layout solvers (`ForceAtlas2`, `YifanHu`, `LinLog`, `FruchtermanReingold`, `GEM`).
pub use egraph_layout_force as force;
/// Multilevel coarse backbone, `GRIP`, and space-filling curve layout generators.
pub use egraph_layout_multilevel as multilevel;
/// Neighborhood-preserving `tsNET`, `GuMap`, `t-FDP`, and `ibUMAP` solvers and typed repulsion backends.
pub use egraph_layout_neighbor as neighbor;
/// Post-layout spatial intruder, screened-Poisson, and cluster-faithful refinement solvers.
pub use egraph_layout_refine as refine;
/// Stochastic gradient descent stress and sparse barrier solvers (`SgdSolver`, `Sgd2Solver`, `SgdPairBuffer`).
pub use egraph_layout_sgd as sgd;
/// Stress majorization, Kamada-Kawai, and Maxent-Stress layout solvers.
pub use egraph_layout_stress as stress;

#[cfg(feature = "baselines")]
#[cfg_attr(docsrs, doc(cfg(feature = "baselines")))]
pub use egraph_layout_composite::{
    BackboneConfig, BackboneLayoutMode, BackboneResult, BackboneSolver, CompoundHierarchy,
    CompoundNodeBounds, CompoundRect, CoseConfig, CosePhase, CoseRepulsionBackend, CoseSolver,
    FcoseConfig, FcoseConstraints, FcoseDraftGenerator, FcoseQuality, FcoseSolver, GibBox,
    GibBoxLayoutMode, GibIntraLayoutMode, GroupInABoxConfig, GroupInABoxSolver, SelConfig,
    SelLayoutBackend, SelLayoutSolver, SelWeightMapping, SimmelianBackbonePolicy,
    augment_graph_with_cluster_parents, extract_quadrilateral_backbone,
    extract_quadrilateral_backbone_unweighted, squarified_treemap,
};
pub use egraph_layout_constraints::{
    ClearanceIndexKind, ClearanceMarginPolicy, ClusterPlacementPolicy, ConstraintProjector,
    LayeringMethod, PrismConfig, PrismOverlapRemoval, SeparationConstraint, SparsePcgWorkspace,
    TwinDeclutterConfig, TwinDeclutterer, assign_layers, cycle_edges, declutter_twins_2d,
    declutter_twins_2d_with_graph, generate_layered_constraints,
    project_clustered_rectangle_no_overlap_2d, project_rectangle_no_overlap_2d, remove_cycles,
    transitive_reduction, transitive_reduction_weighted,
};
#[cfg(feature = "baselines")]
#[cfg_attr(docsrs, doc(cfg(feature = "baselines")))]
pub use egraph_layout_constraints::{
    ForbidConfig, ForbidOverlapRemoval, ForbidVariant, GTreeConfig, GTreeOverlapRemoval,
    PfsPrimeConfig, PfsPrimeOverlapRemoval,
};
pub use egraph_layout_embedding::{
    DrGraphConfig, DrGraphSolver, GraphCneConfig, GraphCneObjective, GraphCneSolver,
    LargeVisConfig, LargeVisSolver, PacmapGraphConfig, PacmapGraphSolver, SnapTFdpConfig,
    SnapTFdpSolver,
};
pub use egraph_layout_force::{
    BasicForceAtlas2Kernels, BasicYifanHuKernels, DefaultForceBackend, ForceAtlas2AttractionParams,
    ForceAtlas2Config, ForceAtlas2Solver, ForceAtlas2StepKernels, ForceAtlas2UpdateParams,
    ForceBackend, ForceRepulsion, ForceRepulsionParams, YifanHuAttractionParams, YifanHuConfig,
    YifanHuLevelCoords, YifanHuLevelStepOutcome, YifanHuLevelStepParams, YifanHuRepulsion,
    YifanHuSolver, YifanHuStepKernels,
};
#[cfg(feature = "baselines")]
#[cfg_attr(docsrs, doc(cfg(feature = "baselines")))]
pub use egraph_layout_force::{
    BasicFrKernels, BasicLinLogKernels, DefaultFrBackend, FrAttractionParams, FrBackend,
    FrRepulsion, FrStepKernels, FruchtermanReingoldConfig, FruchtermanReingoldSolver, GemConfig,
    GemSolver, Grid, LinLogAttractionParams, LinLogConfig, LinLogRepulsion, LinLogRepulsionBackend,
    LinLogSolver, LinLogStepKernels, LinLogUpdateParams,
};
pub use egraph_layout_multilevel::{
    CoarseBackbone, CoarseBackboneConfig, CoarseBackboneResult, CoarseBackboneStats,
    CoarseDistanceBackend, CoarseEdgeLengthMode,
};
#[cfg(feature = "baselines")]
#[cfg_attr(docsrs, doc(cfg(feature = "baselines")))]
pub use egraph_layout_multilevel::{GripConfig, GripSolver, SfcConfig, SfcCurveKind, SfcLayout};
pub use egraph_layout_neighbor::{
    ArnLookaheadState, BasicIbUmapKernels, BasicTFdpKernels, BasicTsNetKernels,
    DEFAULT_ARN_BETA_MAX, DEFAULT_ARN_STEP_SCALE, DEFAULT_ARN_TRUST_MIN,
    DEFAULT_ARN_TRUST_RMS_FRAC, DEFAULT_CSAFE_C_CLUST, DEFAULT_CSAFE_C_MESH, DefaultIbUmapBackend,
    DefaultTFdpBackend, DefaultTsNetBackend, EntropyKernel, Evr2GatedBsmSchedule,
    ExaggerationReleasePolicy, ExaggerationSchedulePolicy, FieldAccelPolicy, FieldFftStats,
    FieldRepulsionKernel, FitFft, GuMapConfig, GuMapSolver, GuMapTarget, IbFft,
    IbUmapAttractionParams, IbUmapBackend2d, IbUmapConfig, IbUmapHubDamping, IbUmapRepulsion,
    IbUmapSolver, IbUmapStepKernels, IbUmapUpdateParams, KernelCompensationPolicy,
    LaplacianMajorizerScratch, LinearFft, MetricAnchorWeighting, PlateauHyperbolicSchedule,
    RepulsionRefreshPolicy, RhoSchedule, RiemannianTsNetKernels, RowNormalized12HopAffinities,
    ScaleNormalizedPolishConfig, StageContinuationPolicy, TFdpAttractionParams, TFdpBackend2d,
    TFdpBackend3d, TFdpConfig, TFdpRepulsion, TFdpSolver, TFdpStepKernels, TFdpUpdateParams,
    TsNetAffinityIr, TsNetAttractionGraph, TsNetAttractionParams, TsNetBackend2d, TsNetBackend3d,
    TsNetConfig, TsNetKernelInit, TsNetMetricAnchorParams, TsNetRepulsion, TsNetSolver, TsNetStage,
    TsNetStepKernels, TsNetUpdateParams, TwoHopShardOrdering, TwoHopShardPolicy,
    TwoHopShardStageScope, UnifiedMetricAnchor, VirialScaleInitConfig, VirialScaleInitReport,
    VirialScaleJumpPolicy, apply_arn_trust_region_step_2d, apply_bounded_chebyshev_2rhs,
    assemble_secant_laplacian_2d, bounded_chebyshev_norm_factor,
    compute_bochner_diagonal_majorizer, compute_cluster_safe_damping,
    compute_critical_exaggeration, compute_median_row_sum_hub_eta, critically_damped_release_step,
    evr2_gamma_target, evr2_gated_bsm_schedule, evr2_gated_bsm_schedule_with_params,
    extract_1hop_tether_weights, l_tsnet_knn_params, median_positive_row_sum,
    run_scale_normalized_polish_2d, scale_normalized_attr_factor, solve_lap_pcg_2rhs,
    spmv_secant_laplacian_2rhs, tsnet_linear_lr, tsnet_stability_capped_stage_lr,
    tsnet_stability_capped_stage_lr_with_exaggeration, virial_scale_init_2d,
};
pub use egraph_layout_refine::{
    BasicSpatialIntruderBackend, ScreenedPoissonRefiner, ScreenedPoissonRefinerConfig,
    SpatialIntruderBackend, SpatialIntruderRefiner, SpatialRefinerConfig,
    SpatialRefinerRoundParams, SpatialRefinerRoundStats, SpatialRefinerStats,
    TwoHopRefinerStrategy, default_non_hub_degree_threshold, estimate_two_hop_work,
};
#[cfg(feature = "baselines")]
#[cfg_attr(docsrs, doc(cfg(feature = "baselines")))]
pub use egraph_layout_refine::{
    ClusterRefineConfig, ClusterRefineMethod, ClusterRefineSolver, refine_cluster_layout,
};
pub use egraph_layout_sgd::{
    BarrierSymmetry, OrtmannPivotStrategy, OrtmannSparseProblem, OrtmannSparseStressConfig,
    Sgd2Config, Sgd2Solver, SgdPairBuffer, SgdPairKind, SgdPairRecord, SgdScheduleConfig,
    SgdScheduleKind, SgdSolver, SparseBarrierConfig, SparseBarrierStats, StreamingNegativeConfig,
    build_ortmann_sparse_problem,
};
#[cfg(feature = "baselines")]
#[cfg_attr(docsrs, doc(cfg(feature = "baselines")))]
pub use egraph_layout_stress::{
    DefaultMaxentBackend, MaxentRepulsion, MaxentStressConfig, MaxentStressSolver,
};
pub use egraph_layout_stress::{
    DefaultStressStrategy, EuclideanPcg, GeodesicGradient, KamadaKawaiConfig, KamadaKawaiSolver,
    PcgWorkspace, StressMajorizationConfig, StressMajorizationSolver, StressMajorizationStrategy,
    StressSparsificationPolicy,
};

/// Constructs a 3-tier `PaCMAP-Graph` solver ([`PacmapGraphSolver`]) coupled with a coarse
/// Louvain area-reserved backbone initialization ([`CoarseBackbone`]), returning
/// `(solver, initial_layout, backbone_result)`.
///
/// Validates `pacmap_cfg`, `backbone_cfg`, and graph weights before generating the coarse
/// backbone layout and building the `PaCMAP-Graph` tier pairs.
#[allow(clippy::type_complexity)]
pub fn pacmap_graph_with_backbone<S: Scalar, W: EdgeWeight>(
    graph: &Graph<W>,
    pacmap_cfg: PacmapGraphConfig,
    backbone_cfg: &CoarseBackboneConfig,
) -> CoreResult<(
    PacmapGraphSolver<Layout2d<S>>,
    Layout2d<S>,
    CoarseBackboneResult<S>,
)> {
    pacmap_cfg.validate()?;
    backbone_cfg.validate()?;
    let solver = PacmapGraphSolver::<Layout2d<S>>::new(graph, pacmap_cfg)?;
    let mut generator = CoarseBackbone::<S, W>::from_config(graph, backbone_cfg.clone());
    let backbone = generator.generate()?;
    let init_layout = backbone.fine_layout.clone();
    Ok((solver, init_layout, backbone))
}

//! Neighborhood-preserving tsNET, GuMap, t-FDP, and ibUMAP graph layout solvers for `egraph-rs`.

mod backends;
mod field_layout;
mod gumap;
mod manifold_utils;
mod ts_net;
mod validation;

pub use backends::{
    BarnesHut, Exact, FitFft, IbFft, IbUmapBackend2d, LinearFft, RepulsionRefreshPolicy,
    TFdpBackend2d, TFdpBackend3d, TsNetBackend2d, TsNetBackend3d,
};
pub use egraph_neighborhood::{
    ChebyshevDogReweightConfig, ExactFirstProbePolicy, Hop2Budget, OneHopWeightingMode,
    RowNormalized12HopAffinities, RowNormalized12HopConfig, RowNormalized123HopConfig,
    TwoHopEarlyStopPolicy, TwoHopScoringMode,
};
pub use egraph_spatial_fft::{
    EntropyKernel, FieldRepulsionKernel, GridOriginPhasePolicy, IbFftGridPolicy,
    KernelCompensationPolicy, KernelSofteningPolicy,
};
pub use field_layout::{
    BasicIbUmapKernels, BasicTFdpKernels, DefaultIbUmapBackend, DefaultTFdpBackend, FieldFftStats,
    IbUmapAttractionParams, IbUmapConfig, IbUmapHubDamping, IbUmapRepulsion, IbUmapSolver,
    IbUmapStepKernels, IbUmapUpdateParams, RhoSchedule, TFdpAttractionParams, TFdpConfig,
    TFdpRepulsion, TFdpSolver, TFdpStepKernels, TFdpUpdateParams, compute_median_row_sum_hub_eta,
    median_positive_row_sum,
};
#[doc(hidden)]
pub use field_layout::{
    ExactIbUmapState, ExactTFdpState, IbUmapBackend2dState, IbUmapBarnesHut2dState, IbUmapCore,
    IbUmapIbFft2dState, IbUmapWorkspace, TFdpBackend2dState, TFdpBackend3dState,
    TFdpBarnesHut2dState, TFdpBarnesHut3dState, TFdpCore, TFdpIbFft2dState, TFdpWorkspace,
};
pub use gumap::{GuMapConfig, GuMapSolver, GuMapTarget};
#[doc(hidden)]
pub use gumap::{GuMapCore, GuMapWorkspace};
pub use ts_net::{
    ArnLookaheadState, BasicTsNetKernels, DEFAULT_ARN_BETA_MAX, DEFAULT_ARN_STEP_SCALE,
    DEFAULT_ARN_TRUST_MIN, DEFAULT_ARN_TRUST_RMS_FRAC, DEFAULT_CSAFE_C_CLUST, DEFAULT_CSAFE_C_MESH,
    DefaultTsNetBackend, Evr2GatedBsmSchedule, ExaggerationReleasePolicy,
    ExaggerationSchedulePolicy, FieldAccelPolicy, LaplacianMajorizerScratch, MetricAnchorWeighting,
    PlateauHyperbolicSchedule, RiemannianTsNetKernels, ScaleNormalizedPolishConfig,
    StageContinuationPolicy, TsNetAffinityIr, TsNetAttractionGraph, TsNetAttractionParams,
    TsNetConfig, TsNetKernelInit, TsNetMetricAnchorParams, TsNetRepulsion, TsNetSolver, TsNetStage,
    TsNetStepKernels, TsNetUpdateParams, TwoHopShardOrdering, TwoHopShardPolicy,
    TwoHopShardStageScope, UnifiedMetricAnchor, VirialScaleInitConfig, VirialScaleInitReport,
    VirialScaleJumpPolicy, apply_arn_trust_region_step_2d, apply_bounded_chebyshev_2rhs,
    assemble_secant_laplacian_2d, bounded_chebyshev_norm_factor,
    compute_bochner_diagonal_majorizer, compute_cluster_safe_damping,
    compute_critical_exaggeration, critically_damped_release_step, evr2_gamma_target,
    evr2_gated_bsm_schedule, evr2_gated_bsm_schedule_with_params, extract_1hop_tether_weights,
    l_tsnet_knn_params, run_scale_normalized_polish_2d, scale_normalized_attr_factor,
    solve_lap_pcg_2rhs, spmv_secant_laplacian_2rhs, tsnet_linear_lr,
    tsnet_stability_capped_stage_lr, tsnet_stability_capped_stage_lr_with_exaggeration,
    virial_scale_init_2d,
};
#[doc(hidden)]
pub use ts_net::{
    Backend2dState, Backend3dState, BarnesHut2dState, BarnesHut3dState, ExactTsNetState,
    FitFft2dState, TsNetCore, TsNetWorkspace,
};

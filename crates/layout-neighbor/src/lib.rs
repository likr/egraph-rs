//! Neighborhood-preserving tsNET, GuMap, t-FDP, and ibUMAP graph layout solvers for `egraph-rs`.

mod backends;
mod field_layout;
mod gumap;
mod manifold_utils;
mod ts_net;
mod validation;

pub use backends::{
    BarnesHut, Exact, FitFft, IbFft, IbUmapBackend2d, LinearFft, TFdpBackend2d, TFdpBackend3d,
    TsNetBackend2d, TsNetBackend3d,
};
pub use egraph_neighborhood::{
    ChebyshevDogReweightConfig, Hop2Budget, OneHopWeightingMode, RowNormalized12HopAffinities,
    RowNormalized12HopConfig, RowNormalized123HopConfig, TwoHopScoringMode,
};
pub use egraph_spatial_fft::{
    EntropyKernel, FieldRepulsionKernel, IbFftGridPolicy, KernelSofteningPolicy,
};
pub use field_layout::{
    DefaultIbUmapBackend, DefaultTFdpBackend, FieldFftStats, IbUmapAttractionParams, IbUmapConfig,
    IbUmapHubDamping, IbUmapRepulsion, IbUmapSolver, IbUmapUpdateParams, RhoSchedule,
    TFdpAttractionParams, TFdpConfig, TFdpRepulsion, TFdpSolver, TFdpUpdateParams,
    compute_median_row_sum_hub_eta, median_positive_row_sum,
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
#[doc(hidden)]
pub use ts_net::{
    Backend2dState, Backend3dState, BarnesHut2dState, BarnesHut3dState, ExactTsNetState,
    FitFft2dState, TsNetCore, TsNetWorkspace,
};
pub use ts_net::{
    DefaultTsNetBackend, MetricAnchorWeighting, TsNetAffinityIr, TsNetAttractionGraph,
    TsNetAttractionParams, TsNetConfig, TsNetForceLayout, TsNetMetricAnchorParams, TsNetRepulsion,
    TsNetRepulsion2dView, TsNetSolver, TsNetStage, TsNetUpdateParams, UnifiedMetricAnchor,
    extract_1hop_tether_weights, l_tsnet_knn_params, tsnet_linear_lr,
    tsnet_stability_capped_stage_lr,
};

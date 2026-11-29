//! Neighborhood-preserving tsNET, GuMap, t-FDP, and ibUMAP graph layout solvers for `egraph-rs`.

mod backends;
mod field_layout;
mod gumap;
mod manifold_utils;
mod ts_net;
mod validation;

pub use backends::{
    Auto2d, Auto3d, BarnesHut, DEFAULT_AUTO_EXACT_THRESHOLD, Exact, FitFft, IbFft, IbUmapBackend2d,
    LinearFft, TFdpBackend2d, TFdpBackend3d, TsNetBackend2d, TsNetBackend3d,
};
pub use egraph_spatial_fft::FieldRepulsionKernel;
pub use field_layout::{
    DEFAULT_IB_UMAP_REPULSIVE_EPS, DEFAULT_MAX_2HOP_PER_NODE, DefaultIbUmapBackend,
    DefaultTFdpBackend, FieldFftStats, IbUmapAttractionParams, IbUmapConfig, IbUmapHubDamping,
    IbUmapRepulsion, IbUmapSolver, IbUmapUpdateParams, RhoSchedule, TFdpAttractionParams,
    TFdpConfig, TFdpRepulsion, TFdpSolver, TFdpUpdateParams, compute_median_row_sum_hub_eta,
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
#[doc(hidden)]
pub use ts_net::{
    Auto2dState, Auto3dState, Backend2dState, Backend3dState, BarnesHut2dState, BarnesHut3dState,
    ExactTsNetState, FitFft2dState, TsNetCore, TsNetWorkspace,
};
pub use ts_net::{
    DefaultTsNetBackend, MetricAnchorWeighting, TsNetAttractionParams, TsNetConfig, TsNetRepulsion,
    TsNetSolver, TsNetStage, TsNetUpdateParams, UnifiedMetricAnchor, extract_1hop_tether_weights,
};

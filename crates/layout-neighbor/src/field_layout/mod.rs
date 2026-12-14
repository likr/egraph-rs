//! Field-based graph layout solvers (`t-FDP` and `ibUMAP`) built on interpolation FFT,
//! Barnes-Hut spatial trees, and exact $O(N^2)$ repulsion references.

mod config;
mod ib_umap;
mod ib_umap_config;
mod ib_umap_config_accessors;
mod ib_umap_constructors;
mod ib_umap_kernel_constructors;
mod ib_umap_repulsion;
mod ib_umap_repulsion_impls;
mod ib_umap_step;
mod quadtree;
mod quadtree_eval;
mod repulsion;
mod repulsion_exact;
mod repulsion_impls;
mod repulsion_wrappers;
mod t_fdp;
mod t_fdp_edges;
mod t_fdp_kernels;
mod t_fdp_kernels_hd;
mod t_fdp_step;
mod t_fdp_step3d;
#[cfg(test)]
mod tests;

pub use config::{FieldFftStats, RhoSchedule, TFdpConfig};
pub use ib_umap::IbUmapSolver;
pub use ib_umap_config::{
    IbUmapConfig, IbUmapHubDamping, compute_median_row_sum_hub_eta, median_positive_row_sum,
};
pub use ib_umap_repulsion::{
    BasicIbUmapKernels, DefaultIbUmapBackend, IbUmapAttractionParams, IbUmapRepulsion,
    IbUmapStepKernels, IbUmapUpdateParams,
};
#[doc(hidden)]
pub use ib_umap_repulsion::{IbUmapCore, IbUmapWorkspace};
#[doc(hidden)]
pub use ib_umap_repulsion_impls::{
    ExactIbUmapState, IbUmapBackend2dState, IbUmapBarnesHut2dState, IbUmapIbFft2dState,
};
pub use repulsion::{
    BasicTFdpKernels, DefaultTFdpBackend, TFdpAttractionParams, TFdpRepulsion, TFdpStepKernels,
    TFdpUpdateParams,
};
#[doc(hidden)]
pub use repulsion::{TFdpCore, TFdpWorkspace};
#[doc(hidden)]
pub use repulsion_impls::{
    ExactTFdpState, TFdpBarnesHut2dState, TFdpBarnesHut3dState, TFdpIbFft2dState,
};
#[doc(hidden)]
pub use repulsion_wrappers::{TFdpBackend2dState, TFdpBackend3dState};
pub use t_fdp::TFdpSolver;

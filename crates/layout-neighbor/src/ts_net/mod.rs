//! Pure-Rust unified tsNET / BH-tsNET / FIt-tsNET / L-tsNET layout solver.
//!
//! Consolidates exact $O(N^2)$ tsNET, Barnes-Hut spatial tree repulsion, and fused 2D FFT
//! interpolation (`FitField2d`) into a single allocation-free cooperative
//! [`IterativeSolver`](egraph_core::IterativeSolver) with a validated Pure 1+2-Hop adaptive
//! perplexity preset ([`TsNetConfig::pure_2hop`]) and compile-time typed repulsion backends.

mod config;
mod config_accessors;
mod config_setters;
mod dim3;
mod manifold;
mod manifold_center;
mod metric_anchor;
mod metric_anchor_forces;
mod metric_anchor_weighting;
mod nd;
mod repulsion;
mod repulsion_barnes_hut;
mod repulsion_fft;
mod repulsion_impls;
mod repulsion_params;
mod repulsion_wrappers;
mod repulsion_wrappers_3d;
mod riemannian;
mod solver;
mod solver_constructors;
mod solver_presets;
mod solver_with_backend;
mod space;
mod stage;
mod stage_affinities;
mod step2d;
mod step2d_attraction;
mod step2d_attraction_perm;
mod step2d_attraction_tiled;
mod step2d_attraction_tiled_build;
mod step2d_attraction_tiled_cache;
mod step2d_attraction_tiled_kernels;
mod step2d_attraction_tiled_kernels_f64;
#[cfg(not(target_arch = "aarch64"))]
mod step2d_attraction_tiled_scalar;
mod step2d_custom;
#[cfg(target_arch = "aarch64")]
mod step2d_update_neon;
#[cfg(target_arch = "aarch64")]
mod step2d_update_scalar;
#[cfg(test)]
mod tests;
mod tether;

pub use config::{TsNetConfig, TsNetStage, tsnet_linear_lr, tsnet_stability_capped_stage_lr};
pub use metric_anchor::{MetricAnchorWeighting, UnifiedMetricAnchor};
pub use repulsion::{
    DefaultTsNetBackend, TsNetAttractionGraph, TsNetAttractionParams, TsNetForceLayout,
    TsNetMetricAnchorParams, TsNetRepulsion, TsNetRepulsion2dView, TsNetUpdateParams,
};
#[doc(hidden)]
pub use repulsion::{TsNetCore, TsNetWorkspace};
#[doc(hidden)]
pub use repulsion_barnes_hut::{BarnesHut2dState, BarnesHut3dState};
#[doc(hidden)]
pub use repulsion_fft::FitFft2dState;
#[doc(hidden)]
pub use repulsion_impls::ExactTsNetState;
#[doc(hidden)]
pub use repulsion_wrappers::Backend2dState;
#[doc(hidden)]
pub use repulsion_wrappers_3d::Backend3dState;
pub use solver::TsNetSolver;
pub use solver_presets::l_tsnet_knn_params;
pub use space::TsNetAffinityIr;
pub use tether::extract_1hop_tether_weights;

//! Pure-Rust unified tsNET / BH-tsNET / FIt-tsNET / L-tsNET layout solver.
//!
//! Consolidates exact $O(N^2)$ tsNET, Barnes-Hut spatial tree repulsion, and fused 2D FFT
//! interpolation (`FitField2d`) into a single allocation-free cooperative
//! [`IterativeSolver`](egraph_core::IterativeSolver) with a validated Pure 1+2-Hop adaptive
//! perplexity preset ([`TsNetConfig::pure_2hop`]) and compile-time typed repulsion backends.

mod arn_state;
mod config;
mod config_accessors;
mod config_exag;
mod config_presets;
mod config_setters;
mod continuation;
mod dim3;
mod dim3_kernels;
mod edge_shard;
mod manifold;
mod manifold_center;
mod manifold_kernels;
mod metric_anchor;
mod metric_anchor_forces;
mod metric_anchor_weighting;
mod nd;
mod nd_kernels;
mod repulsion;
mod repulsion_barnes_hut;
mod repulsion_fft;
mod repulsion_fft_refresh;
mod repulsion_impls;
mod repulsion_params;
mod repulsion_wrappers;
mod repulsion_wrappers_3d;
mod riemannian;
mod riemannian_kernels;
mod scale_polish;
mod secant_precond;
mod secant_precond_assemble;
mod secant_precond_ops;
mod secant_vtile;
mod secant_vtile_assemble;
mod secant_vtile_polish;
mod secant_vtile_spmv;
mod solver;
mod solver_conformal;
mod solver_constructors;
mod solver_init;
mod solver_kernel_constructors;
mod solver_presets;
mod solver_with_backend;
mod space;
mod space_backend;
mod stage;
mod stage_affinities;
mod step2d;
mod step2d_attraction;
mod step2d_attraction_factorized;
mod step2d_attraction_perm;
mod step2d_attraction_tiled;
mod step2d_attraction_tiled_build;
mod step2d_attraction_tiled_cache;
mod step2d_attraction_tiled_kernels;
mod step2d_attraction_tiled_kernels_f64;
mod step2d_kernels;
mod step2d_polish;
mod step2d_precond;
#[cfg(test)]
mod tests;
mod tether;
mod virial_jump;
mod virial_scale;
mod virial_scale_eval;

pub use arn_state::{ArnLookaheadState, LaplacianMajorizerScratch};
pub use config::{
    ExaggerationReleasePolicy, ExaggerationSchedulePolicy, TsNetConfig, TsNetStage,
    VirialScaleJumpPolicy, compute_critical_exaggeration, critically_damped_release_step,
    tsnet_linear_lr, tsnet_stability_capped_stage_lr,
    tsnet_stability_capped_stage_lr_with_exaggeration,
};
pub use continuation::{PlateauHyperbolicSchedule, StageContinuationPolicy};
pub use edge_shard::{TwoHopShardOrdering, TwoHopShardPolicy, TwoHopShardStageScope};
pub use metric_anchor::{MetricAnchorWeighting, UnifiedMetricAnchor};
pub use repulsion::{
    BasicTsNetKernels, DefaultTsNetBackend, RiemannianTsNetKernels, TsNetAttractionGraph,
    TsNetAttractionParams, TsNetKernelInit, TsNetMetricAnchorParams, TsNetRepulsion,
    TsNetStepKernels, TsNetUpdateParams,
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
pub use scale_polish::{
    Evr2GatedBsmSchedule, ScaleNormalizedPolishConfig, evr2_gamma_target, evr2_gated_bsm_schedule,
    evr2_gated_bsm_schedule_with_params, run_scale_normalized_polish_2d,
    scale_normalized_attr_factor,
};
pub use secant_precond::{
    DEFAULT_ARN_BETA_MAX, DEFAULT_ARN_STEP_SCALE, DEFAULT_ARN_TRUST_MIN,
    DEFAULT_ARN_TRUST_RMS_FRAC, DEFAULT_CSAFE_C_CLUST, DEFAULT_CSAFE_C_MESH, FieldAccelPolicy,
    apply_arn_trust_region_step_2d, assemble_secant_laplacian_2d, bounded_chebyshev_norm_factor,
    compute_bochner_diagonal_majorizer, compute_cluster_safe_damping,
};
pub use secant_precond_ops::{
    apply_bounded_chebyshev_2rhs, solve_lap_pcg_2rhs, spmv_secant_laplacian_2rhs,
};
pub use solver::TsNetSolver;
pub use solver_presets::l_tsnet_knn_params;
pub use space::TsNetAffinityIr;
pub use tether::extract_1hop_tether_weights;
pub use virial_scale::{VirialScaleInitConfig, VirialScaleInitReport, virial_scale_init_2d};

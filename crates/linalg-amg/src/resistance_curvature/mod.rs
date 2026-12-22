//! Devriendt-Lambiotte effective resistance curvature and resistance curvature flow.
//!
//! Implements single-threaded, deterministic effective resistance estimation via
//! Spielman-Srivastava Johnson-Lindenstrauss projection solved with [`AmgPcgSolver`](crate::AmgPcgSolver)
//! (or exact Moore-Penrose pseudoinverse via [`symmetric_eigen_jacobi`](egraph_linalg::symmetric_eigen_jacobi) on small graphs),
//! Foster's theorem diagnostics, vertex and link resistance curvatures, geometry regime
//! classification, and multi-step resistance curvature flow.

mod classify;
mod curvature_config;
mod evaluation;
mod flow;
mod graph_ops;
mod operator_eval;
mod resistance_config;
mod results;

pub use classify::{
    classify_geometry_from_curvature, classify_geometry_from_curvature_with_sampling,
};
pub use curvature_config::ResistanceCurvatureConfig;
pub use evaluation::compute_effective_resistances;
pub use flow::resistance_curvature_flow;
pub use operator_eval::compute_effective_resistances_with_operator;
pub use resistance_config::EffectiveResistanceConfig;
pub use results::{
    EffectiveResistanceResult, ResistanceCurvatureFlowResult, ResistanceCurvatureStep,
    SuggestedGeometry,
};

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_asymmetric_cv;
#[cfg(test)]
mod tests_classification;
#[cfg(test)]
mod tests_config;
#[cfg(test)]
mod tests_hyperbolic_jl;

//! Giovannangeli et al. (2023) FORBID node overlap removal solver.
//!
//! Implements FORBID ("FORBID: Fast Overlap Removal By stochastic gradIent Descent for Graph
//! Drawing", Giovannangeli, Lalanne, Giot, & Bourqui, *Graph Drawing and Network Visualization
//! (GD 2022)*, LNCS 13764, 152–166, 2023) with three selectable variants:
//! - [`ForbidVariant::Forbid`]: Cumulative layout scaling across binary-search passes.
//! - [`ForbidVariant::ForbidPrime`]: Resets each binary-search pass from uniformly scaled initial layout.
//! - [`ForbidVariant::SparseForbid`]: Uses `StaticKdTree` `sparse_k`-NN pairs plus active
//!   overlapping pairs $\mathcal{O}(X')$ for sub-quadratic scaling.

mod config;
mod config_accessors;
mod init;
mod sgd;
mod solver;
#[cfg(test)]
mod tests;

pub use config::{ForbidConfig, ForbidVariant};
pub use solver::ForbidOverlapRemoval;

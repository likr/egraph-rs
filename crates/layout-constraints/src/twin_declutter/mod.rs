//! Coincident and near-twin node decluttering via spatial hashing and golden-angle Vogel spirals.

mod adaptive;
mod aug_kdtree;
mod clearance;
mod config;
mod fast_kdtree;
mod polytope;
mod solver;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_adaptive;
#[cfg(test)]
mod tests_polytope;

pub use config::{
    ClearanceIndexKind, ClearanceMarginPolicy, ClusterPlacementPolicy,
    DEFAULT_HYBRID_RING_MAX_SIZE, TwinDeclutterConfig,
};
pub use solver::{TwinDeclutterer, declutter_twins_2d, declutter_twins_2d_with_graph};

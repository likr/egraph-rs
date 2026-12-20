//! Coincident and near-twin node decluttering via spatial hashing and golden-angle Vogel spirals.

mod adaptive;
mod clearance;
mod config;
mod fast_kdtree;
mod solver;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_adaptive;

pub use config::{
    ClearanceIndexKind, ClearanceMarginPolicy, ClusterPlacementPolicy, TwinDeclutterConfig,
};
pub use solver::{TwinDeclutterer, declutter_twins_2d, declutter_twins_2d_with_graph};

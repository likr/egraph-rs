//! Coincident and near-twin node decluttering via spatial hashing and golden-angle Vogel spirals.

mod clearance;
mod config;
mod fast_kdtree;
mod solver;
#[cfg(test)]
mod tests;

pub use config::{ClearanceIndexKind, TwinDeclutterConfig};
pub use solver::{TwinDeclutterer, declutter_twins_2d};

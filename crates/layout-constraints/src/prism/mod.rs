//! PRISM proximity-stress overlap removal using Delaunay triangulation.
//!
//! Implements Gansner & Hu (2010), "Efficient, Proximity-Preserving Node Overlap Removal"
//! (*JGAA*, 14(1), 53–74), using [`Delaunay2d`](egraph_spatial_trees::Delaunay2d) combined with an
//! allocation-free Sweep-and-Prune (SAP) overlap detector to guarantee `0` overlaps at
//! convergence, and a zero-dense-allocation split `L+D+U` sparse CSR fused 2-RHS
//! Symmetric SSOR-PCG solver.

mod config;
mod config_accessors;
mod pcg;
mod pcg_ssor;
mod proximity;
mod sap;
mod solver;

pub use config::PrismConfig;
pub use pcg::SparsePcgWorkspace;
pub use solver::PrismOverlapRemoval;

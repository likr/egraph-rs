//! Read-only state and edge accessors for [`ForceAtlas2Solver`].

use egraph_core::{EuclideanLayout, SolverStatus};

use crate::backend::DefaultForceBackend;

use super::config::ForceAtlas2Config;
use super::kernels::ForceAtlas2StepKernels;
use super::repulsion::ForceRepulsion;
use super::solver::ForceAtlas2Solver;

impl<L, R, K> ForceAtlas2Solver<L, R, K>
where
    L: EuclideanLayout + DefaultForceBackend,
    R: ForceRepulsion<L>,
    K: ForceAtlas2StepKernels<L>,
{
    /// Returns the solver configuration.
    #[inline]
    pub fn config(&self) -> &ForceAtlas2Config {
        &self.state.config
    }

    /// Returns the configured repulsion backend.
    #[inline]
    pub fn backend(&self) -> &R {
        &self.backend
    }

    /// Returns the configured step kernels.
    #[inline]
    pub fn kernels(&self) -> &K {
        &self.kernels
    }

    /// Returns the expected number of vertices in the target layout.
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.state.num_nodes
    }

    /// Returns the number of canonical undirected edges.
    #[inline]
    pub fn num_edges(&self) -> usize {
        self.state.edges_u.len()
    }

    /// Returns the current global adaptive speed scalar.
    #[inline]
    pub fn global_speed(&self) -> f64 {
        self.state.global_speed
    }

    /// Returns the current lifecycle status.
    #[inline]
    pub fn status(&self) -> SolverStatus {
        self.state.status
    }

    /// Returns the number of iterations executed so far.
    #[inline]
    pub fn iteration(&self) -> usize {
        self.state.iter
    }

    /// Returns the scheduled maximum number of iterations.
    #[inline]
    pub fn total_iterations(&self) -> Option<usize> {
        Some(self.state.config.iterations)
    }

    /// Returns the canonical undirected edges `(u, v, weights)` with effective weights applied.
    #[inline]
    pub fn edges(&self) -> (&[u32], &[u32], &[f64]) {
        (
            &self.state.edges_u,
            &self.state.edges_v,
            &self.state.edges_w,
        )
    }

    /// Returns the per-node ForceAtlas2 masses `deg + 1`.
    #[inline]
    pub fn masses(&self) -> &[f64] {
        &self.state.masses
    }

    /// Returns the per-node collision radii.
    #[inline]
    pub fn node_radii(&self) -> &[f64] {
        &self.state.node_radii
    }

    /// Returns the effective per-step vertex displacement cap.
    #[inline]
    pub fn max_displacement(&self) -> f64 {
        self.state.max_displacement
    }

    /// Returns `true` if ForceAtlas2 logarithmic attraction mode is enabled.
    #[inline]
    pub fn linlog_mode(&self) -> bool {
        self.state.config.linlog_mode
    }

    /// Returns `true` if strong gravity mode is enabled.
    #[inline]
    pub fn strong_gravity(&self) -> bool {
        self.state.config.strong_gravity
    }
}

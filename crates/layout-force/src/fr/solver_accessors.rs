//! Read-only state and edge accessors for [`FruchtermanReingoldSolver`].

use egraph_core::{RiemannianLayout, SolverStatus};

use crate::backend::DefaultFrBackend;

use super::config::FruchtermanReingoldConfig;
use super::kernels::FrStepKernels;
use super::repulsion::FrRepulsion;
use super::solver::FruchtermanReingoldSolver;

impl<L, R, K> FruchtermanReingoldSolver<L, R, K>
where
    L: RiemannianLayout + DefaultFrBackend,
    R: FrRepulsion<L>,
    K: FrStepKernels<L>,
{
    /// Returns the solver configuration.
    #[inline]
    pub fn config(&self) -> &FruchtermanReingoldConfig {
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

    /// Returns the canonical undirected edges `(u, v, weights)`.
    #[inline]
    pub fn edges(&self) -> (&[u32], &[u32], &[f64]) {
        (
            &self.state.edges_u,
            &self.state.edges_v,
            &self.state.edges_w,
        )
    }

    /// Returns the initial cooling temperature $T_0$.
    #[inline]
    pub fn initial_temperature(&self) -> f64 {
        self.state.initial_temperature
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

    /// Returns the effective optimal pairwise distance $k$.
    #[inline]
    pub fn optimal_distance(&self) -> f64 {
        self.state.k
    }

    /// Returns the temperature used for the upcoming (or final) iteration.
    #[inline]
    pub fn current_temperature(&self) -> f64 {
        self.state.current_temperature()
    }
}

//! Read-only state and hierarchy accessors for [`YifanHuSolver`].

use egraph_core::{EuclideanLayout, Graph, SolverStatus};

use crate::backend::DefaultForceBackend;

use super::config::YifanHuConfig;
use super::kernels::YifanHuStepKernels;
use super::repulsion::YifanHuRepulsion;
use super::solver::YifanHuSolver;

impl<L, R, K> YifanHuSolver<L, R, K>
where
    L: EuclideanLayout + DefaultForceBackend,
    R: YifanHuRepulsion<L>,
    K: YifanHuStepKernels<L>,
{
    /// Returns the solver configuration.
    #[inline]
    pub fn config(&self) -> &YifanHuConfig {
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

    /// Returns the current lifecycle status.
    #[inline]
    pub fn status(&self) -> SolverStatus {
        self.state.status
    }

    /// Returns the number of iterations executed so far.
    #[inline]
    pub fn iteration(&self) -> usize {
        self.state.total_iter_executed
    }

    /// Returns the scheduled maximum number of iterations across all levels.
    #[inline]
    pub fn total_iterations(&self) -> Option<usize> {
        Some(self.state.max_total_iterations)
    }

    /// Returns the number of levels in the `EC + MIVS` hierarchy (`>= 1`).
    #[inline]
    pub fn num_levels(&self) -> usize {
        self.state.levels.len()
    }

    /// Returns the currently active level index (`num_levels - 1` coarsest down to `0` finest).
    #[inline]
    pub fn current_level(&self) -> usize {
        self.state.current_level
    }

    /// Returns the finest-level optimal distance parameter $K_0$.
    #[inline]
    pub fn optimal_distance(&self) -> f64 {
        self.state.levels[0].optimal_distance
    }

    /// Returns the graph at hierarchy `level` (`0` is finest, `num_levels() - 1` is coarsest).
    #[inline]
    pub fn level_graph(&self, level: usize) -> Option<&Graph<f64>> {
        self.state.levels.get(level).map(|l| &l.graph)
    }

    /// Returns the optimal pairwise distance $K_\ell$ at hierarchy `level`.
    #[inline]
    pub fn level_optimal_distance(&self, level: usize) -> Option<f64> {
        self.state.levels.get(level).map(|l| l.optimal_distance)
    }

    /// Returns the mapping from nodes at `level` to coarse nodes at `level + 1`, if coarsened.
    #[inline]
    pub fn level_coarse_of_finer(&self, level: usize) -> Option<&[u32]> {
        self.state
            .levels
            .get(level)
            .and_then(|l| l.coarse_of_finer.as_deref())
    }

    /// Returns the cluster vertex counts for coarse nodes at `level + 1` produced from `level`.
    #[inline]
    pub fn level_cluster_counts_of_finer(&self, level: usize) -> Option<&[u32]> {
        self.state
            .levels
            .get(level)
            .and_then(|l| l.cluster_counts_of_finer.as_deref())
    }

    /// Returns the mapping from finest-level vertices (`0..num_nodes`) to vertices at `level`
    /// (empty slice for `level == 0`).
    #[inline]
    pub fn fine_to_level(&self, level: usize) -> Option<&[u32]> {
        self.state.fine_to_level.get(level).map(Vec::as_slice)
    }

    /// Returns the active step length at the current hierarchy level.
    #[inline]
    pub fn current_level_step_length(&self) -> f64 {
        self.state.level_step_len
    }
}

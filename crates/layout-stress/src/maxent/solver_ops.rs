use std::fmt;
use std::marker::PhantomData;

use egraph_core::{CoreError, CoreResult, EuclideanLayout, IterativeSolver, SolverStatus};
use egraph_linalg_amg::AmgPcgSolver;

use super::config::MaxentStressConfig;
use super::repulsion::{DefaultMaxentBackend, MaxentRepulsion};
use super::solver::MaxentStressSolver;
use super::step::{step_euclidean, validate_euclidean_target};

impl<L, B> Clone for MaxentStressSolver<L, B>
where
    L: EuclideanLayout + DefaultMaxentBackend,
    B: MaxentRepulsion<L> + Clone,
    B::Evaluator: Clone,
{
    fn clone(&self) -> Self {
        Self {
            core: self.core.clone(),
            backend: self.backend.clone(),
            evaluator: self.evaluator.clone(),
            _layout: PhantomData,
        }
    }
}

impl<L, B> fmt::Debug for MaxentStressSolver<L, B>
where
    L: EuclideanLayout + DefaultMaxentBackend,
    B: MaxentRepulsion<L> + fmt::Debug,
    B::Evaluator: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MaxentStressSolver")
            .field("core", &self.core)
            .field("backend", &self.backend)
            .field("evaluator", &self.evaluator)
            .finish()
    }
}

impl<L, B> MaxentStressSolver<L, B>
where
    L: EuclideanLayout + DefaultMaxentBackend,
    B: MaxentRepulsion<L>,
{
    /// Returns the solver configuration.
    #[inline]
    pub fn config(&self) -> &MaxentStressConfig {
        &self.core.config
    }

    /// Returns the configured repulsion backend.
    #[inline]
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Returns the number of vertices.
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.core.num_nodes
    }

    /// Returns the active annealing repulsion weight $\alpha$.
    #[inline]
    pub fn current_alpha(&self) -> f64 {
        self.core.alpha
    }

    /// Returns the effective repulsion exponent $q$ used by the solver.
    #[inline]
    pub fn effective_q(&self) -> f64 {
        self.core.effective_q
    }

    /// Returns the current lifecycle status of the solver.
    #[inline]
    pub fn status(&self) -> SolverStatus {
        self.core.status
    }

    /// Returns the number of iterations executed so far.
    #[inline]
    pub fn iteration(&self) -> usize {
        self.core.total_iter_executed
    }

    /// Returns the configured maximum iteration budget.
    #[inline]
    pub fn total_iterations(&self) -> Option<usize> {
        Some(self.core.total_iterations_budget)
    }

    /// Returns the number of canonical positive-weight undirected 1-hop edges.
    #[inline]
    pub fn num_edges(&self) -> usize {
        self.core.edges.len()
    }

    /// Iterates over canonical positive-weight 1-hop edges as `(u, v, target_distance, weight)`.
    #[inline]
    pub fn iter_edges(&self) -> impl Iterator<Item = (u32, u32, f64, f64)> + '_ {
        self.core.edges.iter().map(|e| (e.u, e.v, e.d, e.w))
    }

    /// Returns the per-vertex connected component index (`0..component_sizes().len()`).
    #[inline]
    pub fn component_ids(&self) -> &[u32] {
        &self.core.comp_id
    }

    /// Returns the vertex count of each connected component.
    #[inline]
    pub fn component_sizes(&self) -> &[u32] {
        &self.core.comp_sizes
    }

    /// Returns the preconditioned Algebraic Multigrid (`AmgPcgSolver`) instance for $L_w$.
    #[inline]
    pub fn amg_solver(&self) -> &AmgPcgSolver {
        &self.core.amg
    }
}

impl<L, B> IterativeSolver for MaxentStressSolver<L, B>
where
    L: EuclideanLayout + DefaultMaxentBackend,
    B: MaxentRepulsion<L>,
{
    type Target = L;

    fn validate_target(&self, target: &Self::Target) -> CoreResult<()> {
        validate_euclidean_target(&self.core, target)
    }

    fn step(&mut self, target: &mut Self::Target) -> CoreResult<SolverStatus> {
        self.validate_target(target)?;

        if self.core.status.is_finished() {
            return Ok(self.core.status);
        }

        if let Err(err) = step_euclidean(&mut self.core, &mut self.evaluator, target) {
            if matches!(
                err,
                CoreError::NumericalBreakdown(_)
                    | CoreError::NonFiniteValue { .. }
                    | CoreError::BackendUnavailable(_)
                    | CoreError::DeviceLimitExceeded(_)
            ) {
                self.core.status = SolverStatus::Failed;
            }
            return Err(err);
        }

        Ok(self.core.status)
    }

    #[inline]
    fn status(&self) -> SolverStatus {
        self.core.status
    }

    #[inline]
    fn iteration(&self) -> usize {
        self.core.total_iter_executed
    }

    #[inline]
    fn total_iterations(&self) -> Option<usize> {
        Some(self.core.total_iterations_budget)
    }
}

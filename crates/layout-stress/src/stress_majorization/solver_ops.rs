use std::fmt;
use std::marker::PhantomData;

use egraph_core::{
    CoreError, CoreResult, EdgeWeight, Graph, IterativeSolver, RiemannianLayout, SolverStatus,
};

use super::StressMajorizationSolver;
use super::config::StressMajorizationConfig;
use super::strategy::{DefaultStressStrategy, GeodesicGradient, StressMajorizationStrategy};

impl<L, B> Clone for StressMajorizationSolver<L, B>
where
    L: RiemannianLayout + DefaultStressStrategy,
    B: StressMajorizationStrategy<L> + Clone,
    B::State: Clone,
{
    fn clone(&self) -> Self {
        Self {
            config: self.config.clone(),
            num_nodes: self.num_nodes,
            dists: self.dists.clone(),
            weights: self.weights.clone(),
            strategy: self.strategy.clone(),
            strategy_state: self.strategy_state.clone(),
            prev_stress: self.prev_stress,
            iter: self.iter,
            status: self.status,
            _layout: PhantomData,
        }
    }
}

impl<L, B> fmt::Debug for StressMajorizationSolver<L, B>
where
    L: RiemannianLayout + DefaultStressStrategy,
    B: StressMajorizationStrategy<L> + fmt::Debug,
    B::State: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StressMajorizationSolver")
            .field("config", &self.config)
            .field("num_nodes", &self.num_nodes)
            .field("strategy", &self.strategy)
            .field("prev_stress", &self.prev_stress)
            .field("iter", &self.iter)
            .field("status", &self.status)
            .finish()
    }
}

impl<L> StressMajorizationSolver<L, GeodesicGradient>
where
    L: RiemannianLayout + DefaultStressStrategy,
    GeodesicGradient: StressMajorizationStrategy<L>,
{
    /// Convenience alias for [`from_graph_with_strategy`](Self::from_graph_with_strategy) with
    /// [`GeodesicGradient`].
    #[inline]
    pub fn from_graph_riemannian<W: EdgeWeight>(
        graph: &Graph<W>,
        config: StressMajorizationConfig,
    ) -> CoreResult<Self> {
        Self::from_graph_with_strategy(graph, config, GeodesicGradient::new())
    }

    /// Convenience alias for
    /// [`from_unweighted_graph_with_strategy`](Self::from_unweighted_graph_with_strategy) with
    /// [`GeodesicGradient`].
    #[inline]
    pub fn from_unweighted_graph_riemannian<W>(
        graph: &Graph<W>,
        config: StressMajorizationConfig,
    ) -> CoreResult<Self> {
        Self::from_unweighted_graph_with_strategy(graph, config, GeodesicGradient::new())
    }

    /// Convenience alias for
    /// [`from_distance_matrix_with_strategy`](Self::from_distance_matrix_with_strategy) with
    /// [`GeodesicGradient`].
    #[inline]
    pub fn from_distance_matrix_riemannian(
        n: usize,
        dists_flat: &[f64],
        config: StressMajorizationConfig,
    ) -> CoreResult<Self> {
        Self::from_distance_matrix_with_strategy(n, dists_flat, config, GeodesicGradient::new())
    }
}

impl<L, B> StressMajorizationSolver<L, B>
where
    L: RiemannianLayout + DefaultStressStrategy,
    B: StressMajorizationStrategy<L>,
{
    /// Returns the solver configuration.
    #[inline]
    pub fn config(&self) -> &StressMajorizationConfig {
        &self.config
    }

    /// Returns the active stress majorization strategy.
    #[inline]
    pub fn strategy(&self) -> &B {
        &self.strategy
    }

    /// Returns the expected number of vertices in the target layout.
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    /// Returns the stress value recorded after the most recent step, if any.
    #[inline]
    pub fn last_stress(&self) -> Option<f64> {
        self.prev_stress
    }

    /// Returns the current lifecycle status of the solver.
    #[inline]
    pub fn status(&self) -> SolverStatus {
        self.status
    }

    /// Returns the number of iterations executed so far.
    #[inline]
    pub fn iteration(&self) -> usize {
        self.iter
    }

    /// Returns the configured maximum iteration budget.
    #[inline]
    pub fn total_iterations(&self) -> Option<usize> {
        Some(self.config.max_iterations)
    }

    /// Returns the flat symmetric row-major `(num_nodes, num_nodes)` target distance matrix.
    #[inline]
    pub fn distances(&self) -> &[f64] {
        &self.dists
    }

    /// Returns the flat symmetric row-major `(num_nodes, num_nodes)` stress weight matrix
    /// ($w_{ij} = d_{ij}^{-2}$ for reachable off-diagonal pairs, `0.0` otherwise).
    #[inline]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Evaluates total weighted stress $\sum_{i < j} w_{ij} (d(x_i, x_j) - d_{ij})^2$ for `layout`.
    pub fn compute_stress(&self, layout: &L) -> CoreResult<f64> {
        self.validate_target(layout)?;
        self.strategy.compute_stress(
            &self.strategy_state,
            self.num_nodes,
            &self.dists,
            &self.weights,
            layout,
        )
    }
}

impl<L, B> IterativeSolver for StressMajorizationSolver<L, B>
where
    L: RiemannianLayout + DefaultStressStrategy,
    B: StressMajorizationStrategy<L>,
{
    type Target = L;

    fn validate_target(&self, target: &Self::Target) -> CoreResult<()> {
        self.strategy
            .validate_target(&self.strategy_state, self.num_nodes, target)
    }

    fn step(&mut self, target: &mut Self::Target) -> CoreResult<SolverStatus> {
        self.validate_target(target)?;

        if self.status.is_finished() {
            return Ok(self.status);
        }

        let s_old = match self.prev_stress {
            Some(s) => s,
            None => match self.strategy.compute_stress(
                &self.strategy_state,
                self.num_nodes,
                &self.dists,
                &self.weights,
                target,
            ) {
                Ok(s) => s,
                Err(err) => {
                    if matches!(
                        err,
                        CoreError::NumericalBreakdown(_)
                            | CoreError::NonFiniteValue { .. }
                            | CoreError::BackendUnavailable(_)
                            | CoreError::DeviceLimitExceeded(_)
                    ) {
                        self.status = SolverStatus::Failed;
                    }
                    return Err(err);
                }
            },
        };

        match self.strategy.step(
            &mut self.strategy_state,
            self.num_nodes,
            &self.dists,
            &self.weights,
            &self.config,
            s_old,
            target,
        ) {
            Ok(None) => {
                self.prev_stress = Some(0.0);
                self.status = SolverStatus::Converged;
            }
            Ok(Some(new_stress)) => {
                self.prev_stress = Some(new_stress);
                self.iter += 1;

                let converged = if s_old > 1e-30 {
                    (s_old - new_stress).abs() / s_old < self.config.epsilon
                } else {
                    new_stress <= 1e-30
                };

                self.status = if converged {
                    SolverStatus::Converged
                } else if self.iter >= self.config.max_iterations {
                    SolverStatus::Completed
                } else {
                    SolverStatus::Running
                };
            }
            Err(err) => {
                if matches!(
                    err,
                    CoreError::NumericalBreakdown(_)
                        | CoreError::NonFiniteValue { .. }
                        | CoreError::BackendUnavailable(_)
                        | CoreError::DeviceLimitExceeded(_)
                ) {
                    self.status = SolverStatus::Failed;
                }
                return Err(err);
            }
        }

        Ok(self.status)
    }

    #[inline]
    fn status(&self) -> SolverStatus {
        self.status
    }

    #[inline]
    fn iteration(&self) -> usize {
        self.iter
    }

    #[inline]
    fn total_iterations(&self) -> Option<usize> {
        Some(self.config.max_iterations)
    }
}

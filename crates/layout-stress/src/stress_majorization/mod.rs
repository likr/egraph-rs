//! Pure-Rust Gansner, Koren, & North (2005) Stress Majorization solver backed by a
//! zero-per-iteration-allocation Jacobi Preconditioned Conjugate Gradient ([`EuclideanPcg`] /
//! [`PcgWorkspace`]) on [`EuclideanLayout`](egraph_core::EuclideanLayout) targets and damped
//! geodesic SMACOF ([`GeodesicGradient`]) over any [`RiemannianLayout`] target.

mod coincident;
mod config;
mod dual_leverage;
mod euclidean;
mod graph_prep;
mod pcg;
mod riemannian;
mod solver_ops;
mod strategy;
mod stress_helpers;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_config;
#[cfg(test)]
mod tests_dual_leverage;
#[cfg(test)]
mod tests_manifold;
#[cfg(test)]
mod tests_nd;

pub use config::{StressMajorizationConfig, StressSparsificationPolicy};
pub use pcg::PcgWorkspace;
pub use strategy::{
    DefaultStressStrategy, EuclideanPcg, GeodesicGradient, StressMajorizationStrategy,
};

use std::marker::PhantomData;

use egraph_core::{CoreResult, EdgeWeight, Graph, Layout2d, RiemannianLayout, SolverStatus};

use graph_prep::{apsp_from_unweighted_graph, apsp_from_weighted_graph, build_dists_and_weights};

/// Cooperative Gansner, Koren, & North (2005) Stress Majorization layout solver implementing
/// [`IterativeSolver`](egraph_core::IterativeSolver).
///
/// The optimization strategy `B: StressMajorizationStrategy<L>` is resolved at compile time via
/// [`DefaultStressStrategy`]:
/// - [`Layout2d`](egraph_core::Layout2d), [`Layout3d`](egraph_core::Layout3d), and
///   [`LayoutNd`](egraph_core::LayoutNd) default to [`EuclideanPcg`].
/// - [`ManifoldLayout2d`](egraph_core::ManifoldLayout2d) defaults to [`GeodesicGradient`].
/// - [`GeodesicGradient`] is open for any [`RiemannianLayout`], including Euclidean layouts when
///   selected explicitly via `StressMajorizationSolver::<Layout2d<f64>, GeodesicGradient>` or
///   [`new_with_strategy`](Self::new_with_strategy).
///
/// Attempting to pair a non-Euclidean manifold layout with [`EuclideanPcg`] fails at compile time:
///
/// ```compile_fail
/// use egraph_core::{Graph, ManifoldLayout2d};
/// use egraph_layout_stress::{EuclideanPcg, StressMajorizationConfig, StressMajorizationSolver};
///
/// let g = Graph::<f64>::from_edges(2, &[(0, 1)], None, false, false).unwrap();
/// let _solver = StressMajorizationSolver::<ManifoldLayout2d<f64>, EuclideanPcg>::from_graph(
///     &g,
///     StressMajorizationConfig::default(),
/// );
/// ```
///
/// Using the default strategy on [`ManifoldLayout2d`](egraph_core::ManifoldLayout2d) automatically
/// selects [`GeodesicGradient`]:
///
/// ```
/// use egraph_core::{Graph, IterativeSolver, ManifoldKind, ManifoldLayout2d};
/// use egraph_layout_stress::{StressMajorizationConfig, StressMajorizationSolver};
///
/// let g = Graph::<f64>::from_edges(2, &[(0, 1)], None, false, false).unwrap();
/// let mut solver = StressMajorizationSolver::<ManifoldLayout2d<f64>>::from_graph(
///     &g,
///     StressMajorizationConfig::default(),
/// )
/// .unwrap();
/// let mut layout = ManifoldLayout2d::<f64>::init(ManifoldKind::Spherical, 2, 7, 1.0).unwrap();
/// assert!(solver.run(&mut layout).unwrap().is_finished());
/// ```
pub struct StressMajorizationSolver<
    L: RiemannianLayout + DefaultStressStrategy = Layout2d<f64>,
    B: StressMajorizationStrategy<L> = <L as DefaultStressStrategy>::Strategy,
> {
    pub(super) config: StressMajorizationConfig,
    pub(super) num_nodes: usize,
    pub(super) dists: Vec<f64>,
    pub(super) weights: Vec<f64>,
    pub(super) strategy: B,
    pub(super) strategy_state: B::State,
    pub(super) prev_stress: Option<f64>,
    pub(super) iter: usize,
    pub(super) status: SolverStatus,
    pub(super) _layout: PhantomData<fn() -> L>,
}

impl<L, B> StressMajorizationSolver<L, B>
where
    L: RiemannianLayout + DefaultStressStrategy,
    B: StressMajorizationStrategy<L> + Default,
{
    /// Constructs a [`StressMajorizationSolver`] using `B::default()` by computing all-pairs
    /// shortest paths via `BfsWorkspace` (unweighted) or `DijkstraWorkspace` (weighted).
    #[inline]
    pub fn new<W: EdgeWeight>(
        graph: &Graph<W>,
        config: StressMajorizationConfig,
    ) -> CoreResult<Self> {
        Self::from_graph_with_strategy(graph, config, B::default())
    }

    /// Constructs a [`StressMajorizationSolver`] using `B::default()` by computing all-pairs
    /// shortest paths via `BfsWorkspace` (unweighted) or `DijkstraWorkspace` (weighted).
    #[inline]
    pub fn from_graph<W: EdgeWeight>(
        graph: &Graph<W>,
        config: StressMajorizationConfig,
    ) -> CoreResult<Self> {
        Self::from_graph_with_strategy(graph, config, B::default())
    }

    /// Constructs a [`StressMajorizationSolver`] from an unweighted [`Graph`] (ignoring edge
    /// weights and accepting `Graph<()>` directly) using `B::default()`.
    #[inline]
    pub fn from_unweighted_graph<W>(
        graph: &Graph<W>,
        config: StressMajorizationConfig,
    ) -> CoreResult<Self> {
        Self::from_unweighted_graph_with_strategy(graph, config, B::default())
    }

    /// Constructs a [`StressMajorizationSolver`] from a flat row-major `(n, n)` distance matrix
    /// using `B::default()`.
    ///
    /// Positive `f64::INFINITY` marks unreachable pairs (weight `0.0`); `NaN` and negative
    /// distances are rejected.
    #[inline]
    pub fn from_distance_matrix(
        n: usize,
        dists_flat: &[f64],
        config: StressMajorizationConfig,
    ) -> CoreResult<Self> {
        Self::from_distance_matrix_with_strategy(n, dists_flat, config, B::default())
    }
}

impl<L, B> StressMajorizationSolver<L, B>
where
    L: RiemannianLayout + DefaultStressStrategy,
    B: StressMajorizationStrategy<L>,
{
    /// Constructs a [`StressMajorizationSolver`] with an explicit strategy `strategy` by computing
    /// all-pairs shortest paths via `BfsWorkspace` or `DijkstraWorkspace`.
    #[inline]
    pub fn new_with_strategy<W: EdgeWeight>(
        graph: &Graph<W>,
        config: StressMajorizationConfig,
        strategy: B,
    ) -> CoreResult<Self> {
        Self::from_graph_with_strategy(graph, config, strategy)
    }

    /// Constructs a [`StressMajorizationSolver`] with an explicit strategy `strategy` by computing
    /// all-pairs shortest paths via `BfsWorkspace` or `DijkstraWorkspace`.
    pub fn from_graph_with_strategy<W: EdgeWeight>(
        graph: &Graph<W>,
        config: StressMajorizationConfig,
        strategy: B,
    ) -> CoreResult<Self> {
        strategy.validate()?;
        let (n, dists_flat) = apsp_from_weighted_graph(graph, &config)?;
        Self::from_distance_matrix_with_strategy(n, &dists_flat, config, strategy)
    }

    /// Constructs a [`StressMajorizationSolver`] from an unweighted [`Graph`] with an explicit
    /// strategy `strategy`.
    pub fn from_unweighted_graph_with_strategy<W>(
        graph: &Graph<W>,
        config: StressMajorizationConfig,
        strategy: B,
    ) -> CoreResult<Self> {
        strategy.validate()?;
        let (n, dists_flat) = apsp_from_unweighted_graph(graph, &config)?;
        Self::from_distance_matrix_with_strategy(n, &dists_flat, config, strategy)
    }

    /// Constructs a [`StressMajorizationSolver`] from a flat row-major `(n, n)` distance matrix
    /// with an explicit strategy `strategy`.
    pub fn from_distance_matrix_with_strategy(
        n: usize,
        dists_flat: &[f64],
        config: StressMajorizationConfig,
        strategy: B,
    ) -> CoreResult<Self> {
        config.validate()?;
        strategy.validate()?;
        let (dists, weights) = build_dists_and_weights(n, dists_flat, config.sparsification)?;
        let strategy_state = strategy.init_state(n, &weights)?;
        let status = if config.max_iterations == 0 {
            SolverStatus::Completed
        } else {
            SolverStatus::Initialized
        };
        Ok(Self {
            config,
            num_nodes: n,
            dists,
            weights,
            strategy,
            strategy_state,
            prev_stress: None,
            iter: 0,
            status,
            _layout: PhantomData,
        })
    }
}

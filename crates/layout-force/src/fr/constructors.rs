use egraph_core::{
    CoreResult, DeterministicRng, EdgeWeight, Graph, RiemannianLayout, SolverStatus,
};

use crate::backend::DefaultFrBackend;
use crate::graph_edges::{
    extract_canonical_undirected_edges, extract_canonical_undirected_unweighted_edges,
};

use super::config::FruchtermanReingoldConfig;
use super::kernels::FrStepKernels;
use super::repulsion::FrRepulsion;
use super::solver::{FrState, FruchtermanReingoldSolver};

impl<L, R, K> FruchtermanReingoldSolver<L, R, K>
where
    L: RiemannianLayout + DefaultFrBackend,
    R: FrRepulsion<L> + Default,
    K: FrStepKernels<L> + Default,
{
    /// Constructs a [`FruchtermanReingoldSolver`] with the default backend `R::default()` and
    /// `K::default()`.
    pub fn new<W: EdgeWeight>(
        graph: &Graph<W>,
        config: FruchtermanReingoldConfig,
    ) -> CoreResult<Self> {
        Self::with_backend_and_kernels(graph, config, R::default(), K::default())
    }

    /// Constructs a [`FruchtermanReingoldSolver`] from an unweighted [`Graph<W>`] (or ignoring
    /// stored edge weights) with `R::default()` and `K::default()`, without requiring `W: Scalar`.
    pub fn new_unweighted<W>(
        graph: &Graph<W>,
        config: FruchtermanReingoldConfig,
    ) -> CoreResult<Self> {
        Self::with_backend_and_kernels_unweighted(graph, config, R::default(), K::default())
    }
}

impl<L, R, K> FruchtermanReingoldSolver<L, R, K>
where
    L: RiemannianLayout + DefaultFrBackend,
    R: FrRepulsion<L>,
    K: FrStepKernels<L> + Default,
{
    /// Constructs a [`FruchtermanReingoldSolver`] from a [`Graph`], [`FruchtermanReingoldConfig`],
    /// explicit `backend`, and `K::default()`.
    pub fn with_backend<W: EdgeWeight>(
        graph: &Graph<W>,
        config: FruchtermanReingoldConfig,
        backend: R,
    ) -> CoreResult<Self> {
        Self::with_backend_and_kernels(graph, config, backend, K::default())
    }

    /// Constructs a [`FruchtermanReingoldSolver`] from an unweighted [`Graph<W>`] (or ignoring
    /// stored edge weights), explicit `backend`, and `K::default()`, without requiring `W: Scalar`.
    pub fn with_backend_unweighted<W>(
        graph: &Graph<W>,
        config: FruchtermanReingoldConfig,
        backend: R,
    ) -> CoreResult<Self> {
        Self::with_backend_and_kernels_unweighted(graph, config, backend, K::default())
    }
}

impl<L, R, K> FruchtermanReingoldSolver<L, R, K>
where
    L: RiemannianLayout + DefaultFrBackend,
    R: FrRepulsion<L> + Default,
    K: FrStepKernels<L>,
{
    /// Constructs a [`FruchtermanReingoldSolver`] from a [`Graph`], [`FruchtermanReingoldConfig`],
    /// `R::default()`, and explicit `kernels`.
    pub fn with_kernels<W: EdgeWeight>(
        graph: &Graph<W>,
        config: FruchtermanReingoldConfig,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::with_backend_and_kernels(graph, config, R::default(), kernels)
    }

    /// Constructs a [`FruchtermanReingoldSolver`] from an unweighted [`Graph<W>`], `R::default()`,
    /// and explicit `kernels`, without requiring `W: Scalar`.
    pub fn with_kernels_unweighted<W>(
        graph: &Graph<W>,
        config: FruchtermanReingoldConfig,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::with_backend_and_kernels_unweighted(graph, config, R::default(), kernels)
    }
}

impl<L, R, K> FruchtermanReingoldSolver<L, R, K>
where
    L: RiemannianLayout + DefaultFrBackend,
    R: FrRepulsion<L>,
    K: FrStepKernels<L>,
{
    /// Constructs a [`FruchtermanReingoldSolver`] from a [`Graph`], [`FruchtermanReingoldConfig`],
    /// explicit `backend`, and explicit `kernels`.
    pub fn with_backend_and_kernels<W: EdgeWeight>(
        graph: &Graph<W>,
        config: FruchtermanReingoldConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        config.validate()?;
        backend.validate()?;
        kernels.validate()?;
        let (n, edges_u, edges_v, edges_w, _) =
            extract_canonical_undirected_edges(graph, "FruchtermanReingoldSolver::graph_weights")?;
        Self::from_canonical_edges(n, edges_u, edges_v, edges_w, config, backend, kernels)
    }

    /// Constructs a [`FruchtermanReingoldSolver`] from an unweighted [`Graph<W>`], explicit
    /// `backend`, and explicit `kernels`, without requiring `W: Scalar`.
    pub fn with_backend_and_kernels_unweighted<W>(
        graph: &Graph<W>,
        config: FruchtermanReingoldConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        config.validate()?;
        backend.validate()?;
        kernels.validate()?;
        let (n, edges_u, edges_v, edges_w, _) =
            extract_canonical_undirected_unweighted_edges(graph)?;
        Self::from_canonical_edges(n, edges_u, edges_v, edges_w, config, backend, kernels)
    }

    fn from_canonical_edges(
        n: usize,
        edges_u: Vec<u32>,
        edges_v: Vec<u32>,
        edges_w: Vec<f64>,
        config: FruchtermanReingoldConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        let mut repulsion_state = backend.init_state(n)?;
        backend.configure_numerics(
            &mut repulsion_state,
            config.coincident_dist_sq,
            config.coincident_perturb_dist,
            config.bh_eps_sq,
        )?;
        let kernels_state = kernels.init_state(n)?;
        let n_eff = n.max(1) as f64;
        let effective_area = config.area.unwrap_or(if let Some(kv) = config.k {
            kv * kv * n_eff
        } else {
            n_eff
        });
        let k = config.k.unwrap_or_else(|| (effective_area / n_eff).sqrt());
        let initial_temperature = config
            .initial_temperature
            .unwrap_or_else(|| 0.1 * effective_area.sqrt());
        let status = if config.iterations == 0 {
            SolverStatus::Completed
        } else {
            SolverStatus::Initialized
        };
        let seed = config.seed;

        let state = FrState {
            config,
            num_nodes: n,
            edges_u,
            edges_v,
            edges_w,
            k,
            initial_temperature,
            locked_tangent_dim: None,
            scratch: None,
            rng: DeterministicRng::from_seed_u64(seed),
            iter: 0,
            status,
        };

        Ok(Self::from_parts(
            state,
            backend,
            repulsion_state,
            kernels,
            kernels_state,
        ))
    }
}

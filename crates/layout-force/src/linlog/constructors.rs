use egraph_core::{CoreError, CoreResult, EdgeWeight, EuclideanLayout, Graph, SolverStatus};

use crate::backend::DefaultForceBackend;
use crate::graph_edges::{
    extract_canonical_undirected_edges, extract_canonical_undirected_unweighted_edges,
};

use super::config::{LinLogConfig, LinLogRepulsion};
use super::kernels::LinLogStepKernels;
use super::repulsion::LinLogRepulsionBackend;
use super::solver::{LinLogSolver, LinLogState};

impl<L, R, K> LinLogSolver<L, R, K>
where
    L: EuclideanLayout + DefaultForceBackend,
    R: LinLogRepulsionBackend<L> + Default,
    K: LinLogStepKernels<L> + Default,
{
    /// Constructs a [`LinLogSolver`] with the default backend `R::default()` and `K::default()`.
    pub fn new<W: EdgeWeight>(graph: &Graph<W>, config: LinLogConfig) -> CoreResult<Self> {
        Self::with_backend_and_kernels(graph, config, R::default(), K::default())
    }

    /// Constructs a [`LinLogSolver`] from an unweighted [`Graph<W>`] (or ignoring stored edge
    /// weights) with `R::default()` and `K::default()`, without requiring `W: Scalar`.
    pub fn new_unweighted<W>(graph: &Graph<W>, config: LinLogConfig) -> CoreResult<Self> {
        Self::with_backend_and_kernels_unweighted(graph, config, R::default(), K::default())
    }
}

impl<L, R, K> LinLogSolver<L, R, K>
where
    L: EuclideanLayout + DefaultForceBackend,
    R: LinLogRepulsionBackend<L>,
    K: LinLogStepKernels<L> + Default,
{
    /// Constructs a [`LinLogSolver`] from a [`Graph`], [`LinLogConfig`], explicit `backend`,
    /// and `K::default()`.
    pub fn with_backend<W: EdgeWeight>(
        graph: &Graph<W>,
        config: LinLogConfig,
        backend: R,
    ) -> CoreResult<Self> {
        Self::with_backend_and_kernels(graph, config, backend, K::default())
    }

    /// Constructs a [`LinLogSolver`] from an unweighted [`Graph<W>`] (or ignoring stored edge
    /// weights), explicit `backend`, and `K::default()`, without requiring `W: Scalar`.
    pub fn with_backend_unweighted<W>(
        graph: &Graph<W>,
        config: LinLogConfig,
        backend: R,
    ) -> CoreResult<Self> {
        Self::with_backend_and_kernels_unweighted(graph, config, backend, K::default())
    }
}

impl<L, R, K> LinLogSolver<L, R, K>
where
    L: EuclideanLayout + DefaultForceBackend,
    R: LinLogRepulsionBackend<L> + Default,
    K: LinLogStepKernels<L>,
{
    /// Constructs a [`LinLogSolver`] from a [`Graph`], [`LinLogConfig`], `R::default()`, and
    /// explicit `kernels`.
    pub fn with_kernels<W: EdgeWeight>(
        graph: &Graph<W>,
        config: LinLogConfig,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::with_backend_and_kernels(graph, config, R::default(), kernels)
    }

    /// Constructs a [`LinLogSolver`] from an unweighted [`Graph<W>`], `R::default()`, and
    /// explicit `kernels`, without requiring `W: Scalar`.
    pub fn with_kernels_unweighted<W>(
        graph: &Graph<W>,
        config: LinLogConfig,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::with_backend_and_kernels_unweighted(graph, config, R::default(), kernels)
    }
}

impl<L, R, K> LinLogSolver<L, R, K>
where
    L: EuclideanLayout + DefaultForceBackend,
    R: LinLogRepulsionBackend<L>,
    K: LinLogStepKernels<L>,
{
    /// Constructs a [`LinLogSolver`] from a [`Graph`], [`LinLogConfig`], explicit `backend`,
    /// and explicit `kernels`.
    pub fn with_backend_and_kernels<W: EdgeWeight>(
        graph: &Graph<W>,
        config: LinLogConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        config.validate()?;
        backend.validate()?;
        kernels.validate()?;
        let (n, edges_u, edges_v, raw_weights, _) =
            extract_canonical_undirected_edges(graph, "LinLogSolver::graph_weights")?;
        Self::from_canonical_edges(n, edges_u, edges_v, raw_weights, config, backend, kernels)
    }

    /// Constructs a [`LinLogSolver`] from an unweighted [`Graph<W>`], explicit `backend`, and
    /// explicit `kernels`, without requiring `W: Scalar`.
    pub fn with_backend_and_kernels_unweighted<W>(
        graph: &Graph<W>,
        config: LinLogConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        config.validate()?;
        backend.validate()?;
        kernels.validate()?;
        let (n, edges_u, edges_v, raw_weights, _) =
            extract_canonical_undirected_unweighted_edges(graph)?;
        Self::from_canonical_edges(n, edges_u, edges_v, raw_weights, config, backend, kernels)
    }

    fn from_canonical_edges(
        n: usize,
        edges_u: Vec<u32>,
        edges_v: Vec<u32>,
        raw_weights: Vec<f64>,
        config: LinLogConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        let mut repulsion_state = backend.init_state(n)?;
        backend.configure_quadtree(
            &mut repulsion_state,
            config.quadtree_max_depth,
            config.quadtree_coincident_dist_sq,
        )?;
        let kernels_state = kernels.init_state(n)?;
        let max_displacement = config.max_displacement.unwrap_or_else(|| {
            config.default_max_displacement_base * ((n as f64) / 1000.0).sqrt().max(1.0)
        });
        let influence = config.edge_weight_influence;
        let mut edges_w = Vec::with_capacity(edges_u.len());
        let mut weighted_deg = vec![0.0_f64; n];
        for idx in 0..edges_u.len() {
            let raw_w = raw_weights[idx];
            let w_eff = if influence == 0.0 {
                1.0
            } else if (influence - 1.0).abs() <= 1e-15 {
                raw_w
            } else if raw_w == 0.0 {
                0.0
            } else {
                raw_w.powf(influence)
            };
            if !w_eff.is_finite() {
                return Err(CoreError::non_finite(
                    "LinLogSolver::edge_weight_influence::powf",
                ));
            }
            edges_w.push(w_eff);
            let u = edges_u[idx] as usize;
            let v = edges_v[idx] as usize;
            weighted_deg[u] += w_eff;
            weighted_deg[v] += w_eff;
            if !weighted_deg[u].is_finite() || !weighted_deg[v].is_finite() {
                return Err(CoreError::non_finite("LinLogSolver::weighted_degree"));
            }
        }

        let mut masses = Vec::with_capacity(n);
        let mut total_mass = 0.0_f64;
        for &d in &weighted_deg {
            let m = match config.repulsion_model {
                LinLogRepulsion::NodeRepulsion => 1.0,
                LinLogRepulsion::EdgeRepulsion => {
                    if d > 0.0 {
                        d
                    } else {
                        config.isolated_node_mass
                    }
                }
            };
            masses.push(m);
            total_mass += m;
            if !total_mass.is_finite() {
                return Err(CoreError::non_finite("LinLogSolver::total_mass"));
            }
        }

        let status = if config.iterations == 0 {
            SolverStatus::Completed
        } else {
            SolverStatus::Initialized
        };

        let state = LinLogState {
            config,
            num_nodes: n,
            edges_u,
            edges_v,
            edges_w,
            masses,
            total_mass,
            swing_buf: vec![0.0; n],
            global_speed: 1.0,
            max_displacement,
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

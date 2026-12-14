use egraph_core::{CoreError, CoreResult, EdgeWeight, EuclideanLayout, Graph};

use crate::backend::DefaultForceBackend;
use crate::graph_edges::{
    extract_canonical_undirected_edges, extract_canonical_undirected_unweighted_edges,
};

use super::config::{ForceAtlas2Config, validate_node_radii};
use super::kernels::ForceAtlas2StepKernels;
use super::repulsion::ForceRepulsion;
use super::solver::ForceAtlas2Solver;

impl<L, R, K> ForceAtlas2Solver<L, R, K>
where
    L: EuclideanLayout + DefaultForceBackend,
    R: ForceRepulsion<L> + Default,
    K: ForceAtlas2StepKernels<L> + Default,
{
    /// Constructs a [`ForceAtlas2Solver`] with the default backend `R::default()` and
    /// `K::default()` using `config.default_node_radius`.
    pub fn new<W: EdgeWeight>(graph: &Graph<W>, config: ForceAtlas2Config) -> CoreResult<Self> {
        Self::with_backend_and_kernels(graph, config, R::default(), K::default())
    }

    /// Constructs a [`ForceAtlas2Solver`] from an unweighted [`Graph<W>`] (or ignoring stored
    /// edge weights) with `R::default()`, `K::default()`, and `config.default_node_radius`,
    /// without requiring `W: Scalar`.
    pub fn new_unweighted<W>(graph: &Graph<W>, config: ForceAtlas2Config) -> CoreResult<Self> {
        Self::with_backend_and_kernels_unweighted(graph, config, R::default(), K::default())
    }

    /// Constructs a [`ForceAtlas2Solver`] with explicit per-node radii, `R::default()`, and
    /// `K::default()`.
    pub fn with_node_radii<W: EdgeWeight>(
        graph: &Graph<W>,
        config: ForceAtlas2Config,
        node_radii: &[f64],
    ) -> CoreResult<Self> {
        Self::with_node_radii_and_backend_and_kernels(
            graph,
            config,
            node_radii,
            R::default(),
            K::default(),
        )
    }

    /// Constructs a [`ForceAtlas2Solver`] from an unweighted [`Graph<W>`] with explicit
    /// per-node radii, `R::default()`, and `K::default()`, without requiring `W: Scalar`.
    pub fn with_node_radii_unweighted<W>(
        graph: &Graph<W>,
        config: ForceAtlas2Config,
        node_radii: &[f64],
    ) -> CoreResult<Self> {
        Self::with_node_radii_and_backend_and_kernels_unweighted(
            graph,
            config,
            node_radii,
            R::default(),
            K::default(),
        )
    }
}

impl<L, R, K> ForceAtlas2Solver<L, R, K>
where
    L: EuclideanLayout + DefaultForceBackend,
    R: ForceRepulsion<L>,
    K: ForceAtlas2StepKernels<L> + Default,
{
    /// Constructs a [`ForceAtlas2Solver`] with an explicit repulsion `backend` and `K::default()`
    /// using `config.default_node_radius`.
    pub fn with_backend<W: EdgeWeight>(
        graph: &Graph<W>,
        config: ForceAtlas2Config,
        backend: R,
    ) -> CoreResult<Self> {
        Self::with_backend_and_kernels(graph, config, backend, K::default())
    }

    /// Constructs a [`ForceAtlas2Solver`] from an unweighted [`Graph<W>`] (or ignoring stored
    /// edge weights) with an explicit repulsion `backend` and `K::default()`, without requiring
    /// `W: Scalar`.
    pub fn with_backend_unweighted<W>(
        graph: &Graph<W>,
        config: ForceAtlas2Config,
        backend: R,
    ) -> CoreResult<Self> {
        Self::with_backend_and_kernels_unweighted(graph, config, backend, K::default())
    }

    /// Constructs a [`ForceAtlas2Solver`] with explicit per-node radii, an explicit `backend`,
    /// and `K::default()`.
    pub fn with_node_radii_and_backend<W: EdgeWeight>(
        graph: &Graph<W>,
        config: ForceAtlas2Config,
        node_radii: &[f64],
        backend: R,
    ) -> CoreResult<Self> {
        Self::with_node_radii_and_backend_and_kernels(
            graph,
            config,
            node_radii,
            backend,
            K::default(),
        )
    }

    /// Constructs a [`ForceAtlas2Solver`] from an unweighted [`Graph<W>`] with explicit
    /// per-node radii, an explicit `backend`, and `K::default()`, without requiring `W: Scalar`.
    pub fn with_node_radii_and_backend_unweighted<W>(
        graph: &Graph<W>,
        config: ForceAtlas2Config,
        node_radii: &[f64],
        backend: R,
    ) -> CoreResult<Self> {
        Self::with_node_radii_and_backend_and_kernels_unweighted(
            graph,
            config,
            node_radii,
            backend,
            K::default(),
        )
    }
}

impl<L, R, K> ForceAtlas2Solver<L, R, K>
where
    L: EuclideanLayout + DefaultForceBackend,
    R: ForceRepulsion<L> + Default,
    K: ForceAtlas2StepKernels<L>,
{
    /// Constructs a [`ForceAtlas2Solver`] with `R::default()` and explicit `kernels` using
    /// `config.default_node_radius`.
    pub fn with_kernels<W: EdgeWeight>(
        graph: &Graph<W>,
        config: ForceAtlas2Config,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::with_backend_and_kernels(graph, config, R::default(), kernels)
    }

    /// Constructs a [`ForceAtlas2Solver`] from an unweighted [`Graph<W>`] with `R::default()`
    /// and explicit `kernels`, without requiring `W: Scalar`.
    pub fn with_kernels_unweighted<W>(
        graph: &Graph<W>,
        config: ForceAtlas2Config,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::with_backend_and_kernels_unweighted(graph, config, R::default(), kernels)
    }

    /// Constructs a [`ForceAtlas2Solver`] with explicit per-node radii, `R::default()`, and
    /// explicit `kernels`.
    pub fn with_node_radii_and_kernels<W: EdgeWeight>(
        graph: &Graph<W>,
        config: ForceAtlas2Config,
        node_radii: &[f64],
        kernels: K,
    ) -> CoreResult<Self> {
        Self::with_node_radii_and_backend_and_kernels(
            graph,
            config,
            node_radii,
            R::default(),
            kernels,
        )
    }

    /// Constructs a [`ForceAtlas2Solver`] from an unweighted [`Graph<W>`] with explicit
    /// per-node radii, `R::default()`, and explicit `kernels`, without requiring `W: Scalar`.
    pub fn with_node_radii_and_kernels_unweighted<W>(
        graph: &Graph<W>,
        config: ForceAtlas2Config,
        node_radii: &[f64],
        kernels: K,
    ) -> CoreResult<Self> {
        Self::with_node_radii_and_backend_and_kernels_unweighted(
            graph,
            config,
            node_radii,
            R::default(),
            kernels,
        )
    }
}

impl<L, R, K> ForceAtlas2Solver<L, R, K>
where
    L: EuclideanLayout + DefaultForceBackend,
    R: ForceRepulsion<L>,
    K: ForceAtlas2StepKernels<L>,
{
    /// Constructs a [`ForceAtlas2Solver`] with explicit repulsion `backend` and step `kernels`
    /// using `config.default_node_radius`.
    pub fn with_backend_and_kernels<W: EdgeWeight>(
        graph: &Graph<W>,
        config: ForceAtlas2Config,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        config.validate()?;
        backend.validate()?;
        kernels.validate()?;
        let n = graph.num_nodes();
        let radii = vec![config.default_node_radius; n];
        Self::with_node_radii_and_backend_and_kernels(graph, config, &radii, backend, kernels)
    }

    /// Constructs a [`ForceAtlas2Solver`] from an unweighted [`Graph<W>`] with explicit
    /// repulsion `backend` and step `kernels`, without requiring `W: Scalar`.
    pub fn with_backend_and_kernels_unweighted<W>(
        graph: &Graph<W>,
        config: ForceAtlas2Config,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        config.validate()?;
        backend.validate()?;
        kernels.validate()?;
        let n = graph.num_nodes();
        let radii = vec![config.default_node_radius; n];
        Self::with_node_radii_and_backend_and_kernels_unweighted(
            graph, config, &radii, backend, kernels,
        )
    }

    /// Constructs a [`ForceAtlas2Solver`] with explicit per-node radii, repulsion `backend`,
    /// and step `kernels`.
    pub fn with_node_radii_and_backend_and_kernels<W: EdgeWeight>(
        graph: &Graph<W>,
        config: ForceAtlas2Config,
        node_radii: &[f64],
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        config.validate()?;
        backend.validate()?;
        kernels.validate()?;
        validate_node_radii(graph.num_nodes(), node_radii)?;
        let (n, edges_u, edges_v, raw_weights, deg) =
            extract_canonical_undirected_edges(graph, "ForceAtlas2Solver::graph_weights")?;
        Self::from_canonical_edges(
            n,
            edges_u,
            edges_v,
            raw_weights,
            deg,
            config,
            node_radii,
            backend,
            kernels,
        )
    }

    /// Constructs a [`ForceAtlas2Solver`] from an unweighted [`Graph<W>`] with explicit
    /// per-node radii, repulsion `backend`, and step `kernels`, without requiring `W: Scalar`.
    pub fn with_node_radii_and_backend_and_kernels_unweighted<W>(
        graph: &Graph<W>,
        config: ForceAtlas2Config,
        node_radii: &[f64],
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        config.validate()?;
        backend.validate()?;
        kernels.validate()?;
        validate_node_radii(graph.num_nodes(), node_radii)?;
        let (n, edges_u, edges_v, raw_weights, deg) =
            extract_canonical_undirected_unweighted_edges(graph)?;
        Self::from_canonical_edges(
            n,
            edges_u,
            edges_v,
            raw_weights,
            deg,
            config,
            node_radii,
            backend,
            kernels,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_canonical_edges(
        n: usize,
        edges_u: Vec<u32>,
        edges_v: Vec<u32>,
        raw_weights: Vec<f64>,
        deg: Vec<usize>,
        config: ForceAtlas2Config,
        node_radii: &[f64],
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        let repulsion_state = backend.init_state(n)?;
        let kernels_state = kernels.init_state(n)?;
        let max_displacement = config.max_displacement.unwrap_or_else(|| {
            config.default_max_displacement_base * ((n as f64) / 1000.0).sqrt().max(1.0)
        });

        let mut masses = Vec::with_capacity(n);
        let mut total_mass = 0.0_f64;
        for &d in &deg {
            let m = (d as f64) + 1.0;
            masses.push(m);
            total_mass += m;
        }
        let mean_mass = if n > 0 { total_mass / (n as f64) } else { 1.0 };

        let influence = config.edge_weight_influence;
        let mut edges_w = Vec::with_capacity(edges_u.len());
        for idx in 0..edges_u.len() {
            let raw_w = raw_weights[idx];
            let w_pow = if influence == 0.0 {
                1.0
            } else if (influence - 1.0).abs() <= 1e-15 {
                raw_w
            } else if raw_w == 0.0 {
                0.0
            } else {
                raw_w.powf(influence)
            };
            if !w_pow.is_finite() {
                return Err(CoreError::non_finite(
                    "ForceAtlas2Solver::edge_weight_influence::powf",
                ));
            }
            let eff_w = if config.outbound_attraction_distribution {
                let mu = masses[edges_u[idx] as usize];
                let mv = masses[edges_v[idx] as usize];
                w_pow * mean_mass * 0.5 * (1.0 / mu + 1.0 / mv)
            } else {
                w_pow
            };
            if !eff_w.is_finite() {
                return Err(CoreError::non_finite(
                    "ForceAtlas2Solver::outbound_attraction_distribution::eff_w",
                ));
            }
            edges_w.push(eff_w);
        }

        let status = if config.iterations == 0 {
            SolverStatus::Completed
        } else {
            SolverStatus::Initialized
        };

        let state = super::solver::ForceAtlas2State {
            config,
            num_nodes: n,
            edges_u,
            edges_v,
            edges_w,
            masses,
            node_radii: node_radii.to_vec(),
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

use egraph_core::SolverStatus;

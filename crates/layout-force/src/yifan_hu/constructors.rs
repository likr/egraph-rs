use egraph_core::{
    CoreError, CoreResult, DeterministicRng, EdgeWeight, EuclideanLayout, Graph, SolverStatus,
    VisitStamp,
};

use crate::backend::DefaultForceBackend;
use crate::coarsening::{build_coarse_csr, ec_coarsen, mivs_coarsen};
use crate::graph_edges::{
    extract_canonical_undirected_edges, extract_canonical_undirected_unweighted_edges,
};

use super::config::YifanHuConfig;
use super::kernels::YifanHuStepKernels;
use super::repulsion::YifanHuRepulsion;
use super::solver::{MultilevelGraphLevel, YifanHuSolver, YifanHuState};

impl<L, R, K> YifanHuSolver<L, R, K>
where
    L: EuclideanLayout + DefaultForceBackend,
    R: YifanHuRepulsion<L> + Default,
    K: YifanHuStepKernels<L> + Default,
{
    /// Constructs a [`YifanHuSolver`] with the default backend `R::default()`, `K::default()`,
    /// and builds its `EC + MIVS` coarsening hierarchy.
    pub fn new<W: EdgeWeight>(graph: &Graph<W>, config: YifanHuConfig) -> CoreResult<Self> {
        Self::with_backend_and_kernels(graph, config, R::default(), K::default())
    }

    /// Constructs a [`YifanHuSolver`] from an unweighted [`Graph<W>`] (or ignoring stored
    /// edge weights) with `R::default()` and `K::default()`, without requiring `W: Scalar`.
    pub fn new_unweighted<W>(graph: &Graph<W>, config: YifanHuConfig) -> CoreResult<Self> {
        Self::with_backend_and_kernels_unweighted(graph, config, R::default(), K::default())
    }
}

impl<L, R, K> YifanHuSolver<L, R, K>
where
    L: EuclideanLayout + DefaultForceBackend,
    R: YifanHuRepulsion<L>,
    K: YifanHuStepKernels<L> + Default,
{
    /// Constructs a [`YifanHuSolver`] with an explicit repulsion `backend` and `K::default()`
    /// and builds its `EC + MIVS` coarsening hierarchy.
    pub fn with_backend<W: EdgeWeight>(
        graph: &Graph<W>,
        config: YifanHuConfig,
        backend: R,
    ) -> CoreResult<Self> {
        Self::with_backend_and_kernels(graph, config, backend, K::default())
    }

    /// Constructs a [`YifanHuSolver`] from an unweighted [`Graph<W>`] (or ignoring stored
    /// edge weights), explicit `backend`, and `K::default()`, without requiring `W: Scalar`.
    pub fn with_backend_unweighted<W>(
        graph: &Graph<W>,
        config: YifanHuConfig,
        backend: R,
    ) -> CoreResult<Self> {
        Self::with_backend_and_kernels_unweighted(graph, config, backend, K::default())
    }
}

impl<L, R, K> YifanHuSolver<L, R, K>
where
    L: EuclideanLayout + DefaultForceBackend,
    R: YifanHuRepulsion<L> + Default,
    K: YifanHuStepKernels<L>,
{
    /// Constructs a [`YifanHuSolver`] with `R::default()` and explicit `kernels`, building its
    /// `EC + MIVS` coarsening hierarchy.
    pub fn with_kernels<W: EdgeWeight>(
        graph: &Graph<W>,
        config: YifanHuConfig,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::with_backend_and_kernels(graph, config, R::default(), kernels)
    }

    /// Constructs a [`YifanHuSolver`] from an unweighted [`Graph<W>`], `R::default()`, and
    /// explicit `kernels`, without requiring `W: Scalar`.
    pub fn with_kernels_unweighted<W>(
        graph: &Graph<W>,
        config: YifanHuConfig,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::with_backend_and_kernels_unweighted(graph, config, R::default(), kernels)
    }
}

impl<L, R, K> YifanHuSolver<L, R, K>
where
    L: EuclideanLayout + DefaultForceBackend,
    R: YifanHuRepulsion<L>,
    K: YifanHuStepKernels<L>,
{
    /// Constructs a [`YifanHuSolver`] with explicit repulsion `backend` and step `kernels`,
    /// building its `EC + MIVS` coarsening hierarchy.
    pub fn with_backend_and_kernels<W: EdgeWeight>(
        graph: &Graph<W>,
        config: YifanHuConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        config.validate()?;
        backend.validate()?;
        kernels.validate()?;
        let has_explicit_weights = graph.is_weighted();
        let (n, edges_u, edges_v, edge_weights, _) =
            extract_canonical_undirected_edges(graph, "YifanHuSolver::graph_weights")?;
        Self::from_canonical_edges(
            n,
            edges_u,
            edges_v,
            edge_weights,
            has_explicit_weights,
            config,
            backend,
            kernels,
        )
    }

    /// Constructs a [`YifanHuSolver`] from an unweighted [`Graph<W>`], explicit repulsion
    /// `backend`, and step `kernels`, without requiring `W: Scalar`.
    pub fn with_backend_and_kernels_unweighted<W>(
        graph: &Graph<W>,
        config: YifanHuConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        config.validate()?;
        backend.validate()?;
        kernels.validate()?;
        let (n, edges_u, edges_v, edge_weights, _) =
            extract_canonical_undirected_unweighted_edges(graph)?;
        Self::from_canonical_edges(
            n,
            edges_u,
            edges_v,
            edge_weights,
            false,
            config,
            backend,
            kernels,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_canonical_edges(
        n: usize,
        edges_u: Vec<u32>,
        edges_v: Vec<u32>,
        edge_weights: Vec<f64>,
        has_explicit_weights: bool,
        config: YifanHuConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        let repulsion_state = backend.init_state(n)?;
        let kernels_state = kernels.init_state(n)?;
        let edge_pairs: Vec<(u32, u32)> = edges_u.into_iter().zip(edges_v).collect();
        let level0_graph = Graph::from_edges(n, &edge_pairs, Some(&edge_weights), false, false)?;

        let k0 = config.optimal_distance.unwrap_or(1.0);
        let mut levels = vec![MultilevelGraphLevel {
            graph: level0_graph,
            optimal_distance: k0,
            coarse_of_finer: None,
            cluster_counts_of_finer: None,
        }];

        let mut coarsen_step = 0usize;
        let mut stamp = VisitStamp::new(n);
        while levels.len() < config.max_coarsen_levels {
            let cur_len = levels.len();
            let cur_graph = &levels[cur_len - 1].graph;
            let cur_n = cur_graph.num_nodes();
            if cur_n <= config.min_coarsen_size || cur_graph.num_edges() == 0 {
                break;
            }

            let primary_is_ec = coarsen_step.is_multiple_of(2);
            let mut candidate = if primary_is_ec {
                ec_coarsen(cur_graph)
            } else {
                mivs_coarsen(cur_graph)
            };

            let mut ratio_ok = (candidate.coarse_n as f64)
                < config.min_coarsen_ratio * (cur_n as f64)
                && candidate.coarse_n < cur_n;
            if !ratio_ok {
                let alt = if primary_is_ec {
                    mivs_coarsen(cur_graph)
                } else {
                    ec_coarsen(cur_graph)
                };
                if alt.coarse_n < cur_n
                    && (alt.coarse_n as f64) < config.min_coarsen_ratio * (cur_n as f64)
                {
                    candidate = alt;
                    ratio_ok = true;
                }
            }
            if !ratio_ok || candidate.coarse_n == 0 {
                break;
            }

            let coarse_graph = build_coarse_csr(
                cur_graph,
                candidate.coarse_n,
                &candidate.coarse_of,
                &candidate.cluster_counts,
                &mut stamp,
            )?;
            let k_next = k0 * ((n as f64) / (candidate.coarse_n as f64)).sqrt();

            levels[cur_len - 1].coarse_of_finer = Some(candidate.coarse_of);
            levels[cur_len - 1].cluster_counts_of_finer = Some(candidate.cluster_counts);
            levels.push(MultilevelGraphLevel {
                graph: coarse_graph,
                optimal_distance: k_next,
                coarse_of_finer: None,
                cluster_counts_of_finer: None,
            });
            coarsen_step += 1;
        }

        let num_levels = levels.len();
        let mut fine_to_level = Vec::with_capacity(num_levels);
        fine_to_level.push(Vec::new());
        for l in 1..num_levels {
            let mut map = Vec::with_capacity(n);
            let step_map = levels[l - 1]
                .coarse_of_finer
                .as_ref()
                .ok_or_else(|| CoreError::invalid_csr("missing coarse_of_finer mapping"))?;
            if l == 1 {
                map.extend_from_slice(step_map);
            } else {
                let prev = &fine_to_level[l - 1];
                for &idx in prev {
                    map.push(step_map[idx as usize]);
                }
            }
            fine_to_level.push(map);
        }

        let coarsest_level = num_levels - 1;
        let max_total_iterations = num_levels
            .checked_mul(config.max_iterations_per_level)
            .ok_or_else(|| CoreError::invalid_input("YifanHu total_iterations overflow"))?;
        let status = if max_total_iterations == 0 {
            SolverStatus::Completed
        } else {
            SolverStatus::Initialized
        };
        let init_step_len = config.step_size * levels[coarsest_level].optimal_distance;
        let seed = config.seed;

        let state = YifanHuState {
            config,
            num_nodes: n,
            has_explicit_weights,
            levels,
            fine_to_level,
            current_level: coarsest_level,
            level_iter: 0,
            total_iter_executed: 0,
            max_total_iterations,
            initialized_coords: false,
            level_step_len: init_step_len,
            level_progress: 0,
            prev_energy: f64::INFINITY,
            rng: DeterministicRng::from_seed_u64(seed),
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

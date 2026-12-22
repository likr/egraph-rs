mod step;

use std::marker::PhantomData;

use egraph_core::{
    CoreResult, DeterministicRng, EdgeWeight, Graph, IterativeSolver, Layout2d, RiemannianLayout,
    SolverStatus,
};

use crate::config_drgraph::DrGraphConfig;
use crate::drgraph_coarsen::{DrGraphLevel, build_drgraph_hierarchy};
use crate::sampling_utils::{AliasTable, validate_target_riemannian};

/// Multilevel negative-sampling `DRGraph` layout solver (`Zhu et al., 2021`).
#[derive(Debug, Clone)]
pub struct DrGraphSolver<L: RiemannianLayout = Layout2d<f64>> {
    config: DrGraphConfig,
    num_nodes: usize,
    pos_u: Vec<u32>,
    pos_v: Vec<u32>,
    edge_alias: Option<AliasTable>,
    levels: Vec<DrGraphLevel>,
    fine_to_level: Vec<Vec<u32>>,
    level_reps: Vec<Vec<u32>>,
    level_iters: Vec<usize>,
    current_level: usize,
    level_iter: usize,
    initialized_coords: bool,
    log_uv: Vec<f64>,
    log_vu: Vec<f64>,
    delta_u: Vec<f64>,
    delta_v: Vec<f64>,
    centroid_acc: Vec<f64>,
    centroid_cnt: Vec<usize>,
    iter: usize,
    symmetric_negative: bool,
    status: SolverStatus,
    rng: DeterministicRng,
    locked_tangent_dim: Option<usize>,
    _target: PhantomData<fn() -> L>,
}

impl<L: RiemannianLayout> DrGraphSolver<L> {
    /// Constructs a multilevel negative-sampling `DRGraph` solver with random-merge coarsening,
    /// $b$-parameterized Cauchy proximity, and cooperative coarse-to-fine stepping.
    pub fn new<W: EdgeWeight>(graph: &Graph<W>, config: DrGraphConfig) -> CoreResult<Self> {
        let built = build_drgraph_hierarchy(graph, &config)?;
        Ok(Self {
            config,
            num_nodes: built.num_nodes,
            pos_u: built.pos_u,
            pos_v: built.pos_v,
            edge_alias: built.edge_alias,
            levels: built.levels,
            fine_to_level: built.fine_to_level,
            level_reps: built.level_reps,
            level_iters: built.level_iters,
            current_level: built.current_level,
            level_iter: 0,
            initialized_coords: false,
            log_uv: Vec::new(),
            log_vu: Vec::new(),
            delta_u: Vec::new(),
            delta_v: Vec::new(),
            centroid_acc: Vec::new(),
            centroid_cnt: Vec::new(),
            iter: 0,
            symmetric_negative: false,
            status: built.status,
            rng: built.rng,
            locked_tangent_dim: None,
            _target: PhantomData,
        })
    }

    /// Returns the expected number of vertices in the target layout.
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    /// Returns the number of positive similarity pairs stored.
    #[inline]
    pub fn num_springs(&self) -> usize {
        self.pos_u.len()
    }

    /// Returns the number of levels in the multilevel coarsening hierarchy (`>= 1`).
    #[inline]
    pub fn num_levels(&self) -> usize {
        self.levels.len()
    }

    /// Returns a reference to the active [`DrGraphConfig`].
    #[inline]
    pub fn config(&self) -> &DrGraphConfig {
        &self.config
    }

    /// Enables or disables symmetric two-sided negative-sample updates (`default: false`, matching
    /// canonical one-sided negative updates in Zhu et al., 2021).
    #[inline]
    pub fn with_symmetric_negative(mut self, enabled: bool) -> Self {
        self.symmetric_negative = enabled;
        self
    }

    /// Sets whether symmetric two-sided negative-sample updates are enabled.
    #[inline]
    pub fn set_symmetric_negative(&mut self, enabled: bool) -> &mut Self {
        self.symmetric_negative = enabled;
        self
    }

    /// Returns whether negative samples update both endpoints symmetrically.
    #[inline]
    pub fn symmetric_negative(&self) -> bool {
        self.symmetric_negative
    }

    /// Returns the positive similarity pair endpoint slices `(pos_u, pos_v)`.
    #[inline]
    pub fn pos_edges(&self) -> (&[u32], &[u32]) {
        (&self.pos_u, &self.pos_v)
    }

    /// Returns the Vose edge alias table `(prob, alias)` if positive pairs exist.
    #[inline]
    pub fn edge_alias_table(&self) -> Option<(&[f64], &[u32])> {
        self.edge_alias.as_ref().map(AliasTable::as_slices)
    }

    /// Returns the index of the currently active coarsening level (`0` is finest).
    #[inline]
    pub fn current_level(&self) -> usize {
        self.current_level
    }

    /// Returns the number of vertices at coarsening `level`, or `None` if out of bounds.
    #[inline]
    pub fn level_num_nodes(&self, level: usize) -> Option<usize> {
        self.levels.get(level).map(|l| l.num_nodes)
    }

    /// Returns the iteration budget assigned to each coarsening level (finest-to-coarsest).
    #[inline]
    pub fn level_iters(&self) -> &[usize] {
        &self.level_iters
    }

    /// Returns the fine-graph representative vertex IDs for `level`, or `None` if out of bounds.
    #[inline]
    pub fn level_reps(&self, level: usize) -> Option<&[u32]> {
        self.level_reps.get(level).map(Vec::as_slice)
    }

    /// Returns the mapping from finest-level vertices to cluster IDs at `level`, or `None` if
    /// out of bounds (`level == 0` returns an empty identity sentinel slice).
    #[inline]
    pub fn fine_to_level(&self, level: usize) -> Option<&[u32]> {
        self.fine_to_level.get(level).map(Vec::as_slice)
    }

    /// Returns the mapping from `level` vertices to `level + 1` coarse cluster IDs, or `None`
    /// for the coarsest level or out-of-bounds indices.
    #[inline]
    pub fn level_coarse_of_finer(&self, level: usize) -> Option<&[u32]> {
        self.levels
            .get(level)
            .and_then(|l| l.coarse_of_finer.as_deref())
    }

    /// Returns the fine vertex counts per `level + 1` cluster, or `None` for the coarsest level
    /// or out-of-bounds indices.
    #[inline]
    pub fn level_cluster_counts_of_finer(&self, level: usize) -> Option<&[u32]> {
        self.levels
            .get(level)
            .and_then(|l| l.cluster_counts_of_finer.as_deref())
    }

    /// Returns the learning rate for the upcoming iteration (`0.0` if finished).
    #[inline]
    pub fn current_lr(&self) -> f64 {
        let total = self.config.iterations;
        if total == 0 || self.iter >= total {
            return 0.0;
        }
        (self.config.initial_lr * (1.0 - (self.iter as f64) / (total as f64)))
            .max(self.config.min_lr)
    }
}

impl<L: RiemannianLayout> IterativeSolver for DrGraphSolver<L> {
    type Target = L;

    fn validate_target(&self, target: &Self::Target) -> CoreResult<()> {
        validate_target_riemannian(
            self.num_nodes,
            self.locked_tangent_dim,
            target,
            "DrGraphSolver::validate_target",
        )?;
        Ok(())
    }

    fn step(&mut self, target: &mut Self::Target) -> CoreResult<SolverStatus> {
        let dim = validate_target_riemannian(
            self.num_nodes,
            self.locked_tangent_dim,
            target,
            "DrGraphSolver::step",
        )?;
        if self.status.is_finished() {
            return Ok(self.status);
        }
        self.locked_tangent_dim.get_or_insert(dim);
        if let Err(err) = self.step_inner(target, dim) {
            self.status = SolverStatus::Failed;
            return Err(err);
        }
        self.iter += 1;
        self.status = if self.iter >= self.config.iterations {
            SolverStatus::Completed
        } else {
            SolverStatus::Running
        };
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
        Some(self.config.iterations)
    }
}

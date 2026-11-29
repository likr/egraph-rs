//! GRIP (Graph dRawing with Intelligent Placement) multilevel force-directed layout solver.
//!
//! Implements Gajer & Kobourov (2002), "GRIP: Graph Drawing with Intelligent Placement"
//! (*JGAA* 6(3), 203–224):
//! - Maximal Independent Set (`MIS`) vertex filtration $V_0 \supset V_1 \supset \dots \supset V_{k-1}$
//!   constructed via depth-$2^{i-1}$ partial BFS ("create-then-destroy") down to $|V_{k-1}| = 3$.
//! - Triangle initialization of $V_{k-1}$ from exact pairwise graph distances.
//! - Coarse-to-fine intelligent placement of $V_i \setminus V_{i+1}$ from up to 3 nearest
//!   ancestors in $V_{i+1}$ with local refinement.
//! - Localized Kamada–Kawai forces on coarse levels ($i > 0$), localized Fruchterman–Reingold
//!   forces on the finest level ($i = 0$), and per-vertex adaptive local temperature
//!   (`updateLocalTemp`).
//! - Connected-component decomposition with [`egraph_spatial_trees::squarified_treemap`]
//!   packing for disconnected graphs, and guards for `N <= 2`.

mod config;
mod config_accessors;
mod filtration;
mod forces;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_config;

pub use config::GripConfig;

use egraph_core::{
    CoreError, CoreResult, DeterministicRng, Graph, IterativeSolver, Layout2d, Scalar, SolverStatus,
};
use egraph_spatial_trees::squarified_treemap;

use filtration::{
    GripComponent, build_grip_component, build_simple_undirected_adj, extract_connected_components,
};
use forces::{map_component_into_box, step_grip_component};

/// Cooperative GRIP (Gajer & Kobourov, 2002) multilevel layout solver implementing [`IterativeSolver`].
///
/// GRIP builds an independent-set (`MIS`) filtration of the graph and **generates/overwrites**
/// initial vertex coordinates iteratively from `config.seed` bottom-up from the coarsest level.
/// For `num_nodes >= 2`, running [`IterativeSolver::step`] or [`IterativeSolver::run`] overwrites
/// any prior coordinates in the target `Layout2d` rather than refining the caller's initial
/// coordinates incrementally. For `num_nodes <= 1`, [`GripSolver`] validates `layout`
/// length/finiteness and converges immediately without modifying it.
#[derive(Debug, Clone)]
pub struct GripSolver<S: Scalar = f64> {
    config: GripConfig,
    num_nodes: usize,
    num_levels: usize,
    total_iterations: usize,
    components: Vec<GripComponent>,
    component_boxes: Vec<[f64; 4]>,
    rng: DeterministicRng,
    iter: usize,
    status: SolverStatus,
    _marker: std::marker::PhantomData<S>,
}

impl<S: Scalar> GripSolver<S> {
    /// Constructs an unweighted [`GripSolver`] from a [`Graph`] and [`GripConfig`].
    ///
    /// Edge weights on `graph` are ignored because GRIP operates on unweighted BFS graph distances.
    pub fn new<W>(graph: &Graph<W>, config: GripConfig) -> CoreResult<Self> {
        config.validate()?;
        let n = graph.num_nodes();
        if u32::try_from(n).is_err() {
            return Err(CoreError::invalid_csr("num_nodes exceeds u32::MAX"));
        }

        let mut rng = DeterministicRng::from_seed_u64(config.seed);

        if n <= 1 {
            return Ok(Self {
                config,
                num_nodes: n,
                num_levels: n,
                total_iterations: 0,
                components: Vec::new(),
                component_boxes: Vec::new(),
                rng,
                iter: 0,
                status: SolverStatus::Initialized,
                _marker: std::marker::PhantomData,
            });
        }

        let (adj_indptr, adj_indices) = build_simple_undirected_adj(graph);
        let raw_components = extract_connected_components(n, &adj_indptr, &adj_indices);

        let mut components = Vec::with_capacity(raw_components.len());
        let mut max_levels = 0usize;
        let mut max_rounds_sum = 0usize;

        for comp_nodes in raw_components {
            let comp =
                build_grip_component(comp_nodes, &adj_indptr, &adj_indices, &config, &mut rng);
            max_levels = max_levels.max(comp.levels.len());
            let rounds_sum: usize = comp.levels.iter().map(|lvl| lvl.rounds).sum();
            max_rounds_sum = max_rounds_sum.max(rounds_sum);
            components.push(comp);
        }

        let component_boxes = if components.len() > 1 {
            let weights: Vec<f64> = components
                .iter()
                .map(|c| c.global_nodes.len() as f64)
                .collect();
            let side = (n as f64).sqrt() * config.edge_length * 2.5;
            squarified_treemap(&weights, -0.5 * side, -0.5 * side, side, side)?
        } else {
            Vec::new()
        };

        // Ensure `run()` executes at least one step for `n >= 2` so disconnected tiny
        // components or `rounds_max == 0` configs still emit valid initial/packed coordinates.
        let total_iterations = max_rounds_sum.max(1);

        Ok(Self {
            config,
            num_nodes: n,
            num_levels: max_levels,
            total_iterations,
            components,
            component_boxes,
            rng,
            iter: 0,
            status: SolverStatus::Initialized,
            _marker: std::marker::PhantomData,
        })
    }

    /// Returns the solver configuration.
    #[inline]
    pub fn config(&self) -> &GripConfig {
        &self.config
    }

    /// Returns the expected number of vertices in [`Layout2d`].
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    /// Returns the maximum number of MIS filtration levels across connected components.
    #[inline]
    pub fn num_levels(&self) -> usize {
        self.num_levels
    }

    fn write_to_layout(&self, layout: &mut Layout2d<S>) -> CoreResult<()> {
        let (out_x, out_y) = layout.xy_mut();
        if self.components.len() == 1 {
            let comp = &self.components[0];
            for (local_idx, &global_u) in comp.global_nodes.iter().enumerate() {
                let ui = global_u as usize;
                let nx = S::from_f64(comp.pos_x[local_idx]);
                let ny = S::from_f64(comp.pos_y[local_idx]);
                if !nx.is_finite() || !ny.is_finite() {
                    return Err(CoreError::numerical_breakdown(
                        "GripSolver produced non-finite coordinates",
                    ));
                }
                out_x[ui] = nx;
                out_y[ui] = ny;
            }
            return Ok(());
        }

        for (comp, &bounds) in self.components.iter().zip(self.component_boxes.iter()) {
            map_component_into_box(comp, bounds, self.config.treemap_padding, out_x, out_y);
        }
        if layout.validate_finite().is_err() {
            return Err(CoreError::numerical_breakdown(
                "GripSolver produced non-finite treemap coordinates",
            ));
        }
        Ok(())
    }
}

impl<S: Scalar> IterativeSolver for GripSolver<S> {
    type Target = Layout2d<S>;

    fn validate_target(&self, target: &Self::Target) -> CoreResult<()> {
        if target.len() != self.num_nodes {
            return Err(CoreError::dimension_mismatch(
                self.num_nodes,
                target.len(),
                "GripSolver::validate_target",
            ));
        }
        target.validate_finite()
    }

    /// Executes one scheduled GRIP placement/refinement step and writes the generated coordinates
    /// into `target` (overwriting prior coordinates when `num_nodes >= 2`).
    fn step(&mut self, target: &mut Self::Target) -> CoreResult<SolverStatus> {
        self.validate_target(target)?;

        if self.status.is_finished() {
            return Ok(self.status);
        }

        if self.num_nodes <= 1 {
            self.status = SolverStatus::Converged;
            return Ok(self.status);
        }

        let mut any_active = false;
        for comp in &mut self.components {
            if !comp.finished {
                step_grip_component(comp, &self.config, &mut self.rng);
                if !comp.finished {
                    any_active = true;
                }
            }
        }

        if let Err(err) = self.write_to_layout(target) {
            self.status = SolverStatus::Failed;
            return Err(err);
        }
        self.iter += 1;

        self.status = if !any_active || self.iter >= self.total_iterations {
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
        Some(self.total_iterations)
    }
}

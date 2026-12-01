//! Cooperative three-phase `CoSE` solver (Doğrusöz et al., 2009).

use egraph_core::{
    CoreError, CoreResult, DeterministicRng, Graph, IterativeSolver, Layout2d, Scalar, SolverStatus,
};

use crate::compound::{
    CompoundHierarchy, CompoundNodeBounds, CompoundRect, update_compound_bounds_bottom_up,
};

use super::config::{CoseConfig, CosePhase};
use super::forces::{
    CoseForceParams, CoseScratch, accumulate_cose_forces, build_cose_edge_list,
    compute_and_propagate_displacements,
};
use super::peeling::{initialize_cose_coordinates, peel_root_degree_one_trees};

/// Cooperative Compound Spring Embedder (`CoSE`) solver implementing [`IterativeSolver`].
///
/// Supports arbitrary-depth [`CompoundHierarchy`] nesting, non-uniform [`CompoundNodeBounds`],
/// border-clipped spring and intra-graph sibling repulsion forces, dynamic per-owner gravity,
/// top-down compound-cart propagation, root-graph degree-1 tree peeling/regrowth, and
/// `incremental` mode.
#[derive(Debug, Clone)]
pub struct CoseSolver<S: Scalar = f64> {
    config: CoseConfig<S>,
    hierarchy: CompoundHierarchy,
    bounds: CompoundNodeBounds<S>,
    num_nodes: usize,
    edges: Vec<(u32, u32)>,
    edge_ideal_lengths: Vec<f64>,
    peel_layers: Vec<Vec<(u32, u32)>>,
    next_regrow_layer: usize,
    active: Vec<bool>,
    init_x: Vec<S>,
    init_y: Vec<S>,
    rects: Vec<CompoundRect<S>>,
    phase: CosePhase,
    phase_iter: usize,
    phase1_budget: usize,
    tree_grow_interval: usize,
    temperature: f64,
    rng: DeterministicRng,
    scratch: CoseScratch,
    iter: usize,
    status: SolverStatus,
    needs_target_sync: bool,
}

impl<S: Scalar> CoseSolver<S> {
    /// Constructs a [`CoseSolver`] for `graph`, `hierarchy`, `bounds`, and `config`.
    ///
    /// Edge weights `W` are ignored and self-loops/directed edges are symmetrized into simple
    /// undirected edges without requiring `W: Scalar`.
    pub fn new<W>(
        graph: &Graph<W>,
        hierarchy: CompoundHierarchy,
        bounds: CompoundNodeBounds<S>,
        config: CoseConfig<S>,
    ) -> CoreResult<Self> {
        config.validate()?;
        let n = graph.num_nodes();
        if hierarchy.num_nodes() != n {
            return Err(CoreError::dimension_mismatch(
                n,
                hierarchy.num_nodes(),
                "CoseSolver::hierarchy",
            ));
        }
        bounds.validate()?;
        if bounds.num_nodes() != n {
            return Err(CoreError::dimension_mismatch(
                n,
                bounds.num_nodes(),
                "CoseSolver::bounds",
            ));
        }

        let (edges, edge_ideal_lengths) = build_cose_edge_list(
            graph,
            &hierarchy,
            config.ideal_edge_length.to_f64(),
            config.nesting_factor.to_f64(),
        );

        let mut rng = DeterministicRng::from_seed_u64(config.seed);
        let (peel_layers, active) = if config.incremental || n <= 1 {
            (Vec::new(), vec![true; n])
        } else {
            peel_root_degree_one_trees(n, &edges, &hierarchy)
        };

        let mut init_x = vec![S::ZERO; n];
        let mut init_y = vec![S::ZERO; n];
        let mut rects = vec![CompoundRect::zero(); n];

        if !config.incremental && n > 0 {
            initialize_cose_coordinates(
                &hierarchy,
                &bounds,
                &active,
                &peel_layers,
                config.ideal_edge_length.to_f64(),
                &mut rng,
                &mut init_x,
                &mut init_y,
                &mut rects,
            )?;
        } else if n > 0 {
            update_compound_bounds_bottom_up(
                &hierarchy,
                &bounds,
                &mut init_x,
                &mut init_y,
                &mut rects,
            )?;
        }

        let phase = if config.incremental || n <= 1 {
            CosePhase::Polish
        } else {
            CosePhase::Skeleton
        };
        let initial_temp = config.initial_temperature.to_f64();
        let temperature = if config.incremental {
            0.2 * initial_temp
        } else {
            initial_temp
        };

        let phase1_budget = if peel_layers.is_empty() {
            (config.max_iterations / 3)
                .max(1)
                .min(config.max_iterations)
        } else {
            (config.max_iterations * 2 / 5)
                .max(5)
                .min(config.max_iterations)
        };
        let tree_grow_interval = if peel_layers.is_empty() {
            1
        } else {
            ((config.max_iterations / 4) / peel_layers.len()).clamp(1, 5)
        };
        let next_regrow_layer = peel_layers.len();
        let needs_target_sync = !config.incremental;

        Ok(Self {
            config,
            hierarchy,
            bounds,
            num_nodes: n,
            edges,
            edge_ideal_lengths,
            peel_layers,
            next_regrow_layer,
            active,
            init_x,
            init_y,
            rects,
            phase,
            phase_iter: 0,
            phase1_budget,
            tree_grow_interval,
            temperature,
            rng,
            scratch: CoseScratch::new(n),
            iter: 0,
            status: SolverStatus::Initialized,
            needs_target_sync,
        })
    }

    /// Returns the current per-node bounding rectangles (`len == num_nodes()`).
    #[inline]
    pub fn compound_bounds(&self) -> &[CompoundRect<S>] {
        &self.rects
    }

    /// Returns the active [`CosePhase`].
    #[inline]
    pub fn phase(&self) -> CosePhase {
        self.phase
    }

    /// Returns a reference to the [`CompoundHierarchy`].
    #[inline]
    pub fn hierarchy(&self) -> &CompoundHierarchy {
        &self.hierarchy
    }

    /// Returns a reference to the [`CoseConfig`].
    #[inline]
    pub fn config(&self) -> &CoseConfig<S> {
        &self.config
    }

    /// Returns the expected number of vertices in [`Layout2d`].
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    /// Returns the current lifecycle status.
    #[inline]
    pub fn status(&self) -> SolverStatus {
        self.status
    }

    /// Returns the number of iterations executed so far.
    #[inline]
    pub fn iteration(&self) -> usize {
        self.iter
    }

    /// Returns the scheduled maximum iteration budget.
    #[inline]
    pub fn total_iterations(&self) -> Option<usize> {
        Some(self.config.max_iterations)
    }

    fn place_remaining_peeled_trees(&mut self, target: &mut Layout2d<S>) -> CoreResult<()> {
        if self.next_regrow_layer == 0 {
            return Ok(());
        }
        let ideal = self.config.ideal_edge_length.to_f64();
        let (tx, ty) = target.xy_mut();
        while self.next_regrow_layer > 0 {
            self.next_regrow_layer -= 1;
            for &(leaf, anchor) in &self.peel_layers[self.next_regrow_layer] {
                let li = leaf as usize;
                let ai = anchor as usize;
                let angle = self.rng.next_f64() * std::f64::consts::TAU;
                let (s, c) = angle.sin_cos();
                tx[li] = S::from_f64(tx[ai].to_f64() + ideal * c);
                ty[li] = S::from_f64(ty[ai].to_f64() + ideal * s);
                self.active[li] = true;
            }
        }
        update_compound_bounds_bottom_up(&self.hierarchy, &self.bounds, tx, ty, &mut self.rects)
    }

    fn regrow_next_layer(&mut self, target: &mut Layout2d<S>) {
        if self.next_regrow_layer == 0 {
            return;
        }
        self.next_regrow_layer -= 1;
        let ideal = self.config.ideal_edge_length.to_f64();
        let (tx, ty) = target.xy_mut();
        for &(leaf, anchor) in &self.peel_layers[self.next_regrow_layer] {
            let li = leaf as usize;
            let ai = anchor as usize;
            let angle = self.rng.next_f64() * std::f64::consts::TAU;
            let jitter = 0.05 * ideal;
            let (s, c) = angle.sin_cos();
            let px = tx[ai].to_f64() + (ideal + jitter * (self.rng.next_f64() - 0.5)) * c;
            let py = ty[ai].to_f64() + (ideal + jitter * (self.rng.next_f64() - 0.5)) * s;
            tx[li] = S::from_f64(px);
            ty[li] = S::from_f64(py);
            self.active[li] = true;
        }
    }

    fn force_params(&self) -> CoseForceParams {
        CoseForceParams {
            ideal_edge_length: self.config.ideal_edge_length.to_f64(),
            edge_elasticity: self.config.edge_elasticity.to_f64(),
            repulsion_strength: self.config.repulsion_strength.to_f64(),
            repulsion_range: self.config.repulsion_range.to_f64(),
            gravity_strength: self.config.gravity_strength.to_f64(),
            compound_gravity_strength: self.config.compound_gravity_strength.to_f64(),
        }
    }
}

impl<S: Scalar> IterativeSolver for CoseSolver<S> {
    type Target = Layout2d<S>;

    fn validate_target(&self, target: &Self::Target) -> CoreResult<()> {
        if target.len() != self.num_nodes {
            return Err(CoreError::dimension_mismatch(
                self.num_nodes,
                target.len(),
                "CoseSolver::validate_target",
            ));
        }
        target.validate_finite()
    }

    fn step(&mut self, target: &mut Self::Target) -> CoreResult<SolverStatus> {
        self.validate_target(target)?;
        if self.status.is_finished() {
            return Ok(self.status);
        }

        if self.num_nodes == 0 {
            self.status = SolverStatus::Converged;
            return Ok(self.status);
        }

        if self.iter == 0 {
            if self.needs_target_sync {
                let (tx, ty) = target.xy_mut();
                tx.copy_from_slice(&self.init_x);
                ty.copy_from_slice(&self.init_y);
                self.needs_target_sync = false;
            }
            let (tx, ty) = target.xy_mut();
            update_compound_bounds_bottom_up(
                &self.hierarchy,
                &self.bounds,
                tx,
                ty,
                &mut self.rects,
            )?;
        }

        if self.num_nodes == 1 {
            self.status = SolverStatus::Converged;
            return Ok(self.status);
        }

        if self.phase == CosePhase::TreeRegrowth
            && self.next_regrow_layer > 0
            && self.phase_iter.is_multiple_of(self.tree_grow_interval)
        {
            self.regrow_next_layer(target);
            let (tx, ty) = target.xy_mut();
            update_compound_bounds_bottom_up(
                &self.hierarchy,
                &self.bounds,
                tx,
                ty,
                &mut self.rects,
            )?;
        }

        let enable_gravity = self.phase != CosePhase::Skeleton;
        let active_mask = if self.next_regrow_layer > 0 {
            Some(self.active.as_slice())
        } else {
            None
        };

        let params = self.force_params();
        accumulate_cose_forces(
            &self.edges,
            &self.edge_ideal_lengths,
            &self.hierarchy,
            &self.rects,
            active_mask,
            &params,
            self.config.repulsion_backend,
            enable_gravity,
            &mut self.scratch,
        );

        let max_disp = compute_and_propagate_displacements(
            &self.hierarchy,
            active_mask,
            self.temperature,
            self.config.initial_temperature.to_f64(),
            self.config.max_displacement.to_f64(),
            &mut self.scratch,
        );

        {
            let (tx, ty) = target.xy_mut();
            for i in 0..self.num_nodes {
                if let Some(mask) = active_mask
                    && !mask[i]
                {
                    continue;
                }
                if self.hierarchy.children(Some(i as u32)).is_empty() {
                    let nx = S::from_f64(tx[i].to_f64() + self.scratch.disp_x[i]);
                    let ny = S::from_f64(ty[i].to_f64() + self.scratch.disp_y[i]);
                    if !nx.is_finite() || !ny.is_finite() {
                        self.status = SolverStatus::Failed;
                        return Err(CoreError::numerical_breakdown(
                            "CoseSolver produced non-finite coordinates",
                        ));
                    }
                    tx[i] = nx;
                    ty[i] = ny;
                }
            }
            if let Err(err) = update_compound_bounds_bottom_up(
                &self.hierarchy,
                &self.bounds,
                tx,
                ty,
                &mut self.rects,
            ) {
                self.status = SolverStatus::Failed;
                return Err(err);
            }
        }

        self.iter += 1;
        self.phase_iter += 1;
        self.temperature *= self.config.cooling_factor.to_f64();

        let conv_tol = self.config.convergence_threshold.to_f64();
        let initial_temp = self.config.initial_temperature.to_f64();

        if self.iter >= self.config.max_iterations {
            if let Err(err) = self.place_remaining_peeled_trees(target) {
                self.status = SolverStatus::Failed;
                return Err(err);
            }
            self.status = if self.phase == CosePhase::Polish && max_disp <= conv_tol {
                SolverStatus::Converged
            } else {
                SolverStatus::Completed
            };
            return Ok(self.status);
        }

        match self.phase {
            CosePhase::Skeleton => {
                if self.phase_iter >= self.phase1_budget || max_disp <= conv_tol {
                    if self.next_regrow_layer > 0 {
                        self.phase = CosePhase::TreeRegrowth;
                        self.temperature = self.temperature.max(0.5 * initial_temp);
                    } else {
                        self.phase = CosePhase::Polish;
                        self.temperature = self.temperature.max(0.3 * initial_temp);
                    }
                    self.phase_iter = 0;
                }
                self.status = SolverStatus::Running;
            }
            CosePhase::TreeRegrowth => {
                if self.next_regrow_layer == 0 {
                    self.phase = CosePhase::Polish;
                    self.phase_iter = 0;
                    self.temperature = self.temperature.max(0.3 * initial_temp);
                }
                self.status = SolverStatus::Running;
            }
            CosePhase::Polish => {
                self.status = if max_disp <= conv_tol {
                    SolverStatus::Converged
                } else {
                    SolverStatus::Running
                };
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

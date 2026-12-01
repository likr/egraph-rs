//! Cooperative `fCoSE` Phase I/II + Phase III constrained grid-CoSE solver (`FcoseSolver`).

use egraph_core::{
    CoreError, CoreResult, Graph, IterativeSolver, Layout2d, LayoutGenerator, Scalar, SolverStatus,
};

use crate::compound::{
    CompoundHierarchy, CompoundNodeBounds, CompoundRect, update_compound_bounds_bottom_up,
};
use crate::cose::forces::{
    CoseForceParams, CoseScratch, accumulate_cose_forces, build_cose_edge_list,
    compute_and_propagate_displacements,
};

use super::config::FcoseConfig;
use super::constraints::{CompiledConstraints, FcoseConstraints};
use super::draft::FcoseDraftGenerator;
use super::procrustes::{adjust_post_cart_positions, enforce_constraints_on_layout};

/// Cooperative Fast Compound Spring Embedder (`fCoSE`) solver implementing [`IterativeSolver`].
///
/// Combines Phase I (`PivotMds` spectral draft scaled to `ideal_edge_length`), Phase II
/// (3-tier Orthogonal Procrustes + `EnforceConstraints` / `EnforceAux`), and Phase III
/// (incremental constrained grid-CoSE with `AdjustDisplacements` enforcing $C^f, C^a, C^r$
/// strictly on every single `step()`).
#[derive(Debug, Clone)]
pub struct FcoseSolver<S: Scalar = f64> {
    config: FcoseConfig<S>,
    hierarchy: CompoundHierarchy,
    bounds: CompoundNodeBounds<S>,
    constraints: FcoseConstraints<S>,
    compiled: CompiledConstraints,
    num_nodes: usize,
    edges: Vec<(u32, u32)>,
    edge_ideal_lengths: Vec<f64>,
    init_x: Vec<S>,
    init_y: Vec<S>,
    rects: Vec<CompoundRect<S>>,
    scratch: CoseScratch,
    cand_x: Vec<f64>,
    cand_y: Vec<f64>,
    m_coord: Vec<f64>,
    temperature: f64,
    iter: usize,
    status: SolverStatus,
    needs_target_sync: bool,
}

impl<S: Scalar> FcoseSolver<S> {
    /// Constructs an [`FcoseSolver`] for `graph`, `hierarchy`, `bounds`, `constraints`, and
    /// `config`.
    ///
    /// Edge weights `W` are ignored and self-loops/directed edges are symmetrized into simple
    /// undirected edges without requiring `W: Scalar`.
    pub fn new<W>(
        graph: &Graph<W>,
        hierarchy: CompoundHierarchy,
        bounds: CompoundNodeBounds<S>,
        constraints: FcoseConstraints<S>,
        config: FcoseConfig<S>,
    ) -> CoreResult<Self> {
        config.validate()?;
        let n = graph.num_nodes();
        if hierarchy.num_nodes() != n {
            return Err(CoreError::dimension_mismatch(
                n,
                hierarchy.num_nodes(),
                "FcoseSolver::hierarchy",
            ));
        }
        bounds.validate()?;
        if bounds.num_nodes() != n {
            return Err(CoreError::dimension_mismatch(
                n,
                bounds.num_nodes(),
                "FcoseSolver::bounds",
            ));
        }
        let compiled = constraints.validate_and_compile(&hierarchy)?;
        let (edges, edge_ideal_lengths) = build_cose_edge_list(
            graph,
            &hierarchy,
            config.ideal_edge_length.to_f64(),
            config.nesting_factor.to_f64(),
        );

        let (init_x, init_y, rects) = if config.use_spectral_init {
            let mut draft_gen = FcoseDraftGenerator::new(
                graph,
                hierarchy.clone(),
                bounds.clone(),
                constraints.clone(),
                config.clone(),
            )?;
            let draft = draft_gen.generate()?;
            (
                draft.x().to_vec(),
                draft.y().to_vec(),
                draft_gen.compound_bounds().to_vec(),
            )
        } else {
            let mut zx = vec![S::ZERO; n];
            let mut zy = vec![S::ZERO; n];
            let mut zr = vec![CompoundRect::zero(); n];
            if n > 0 {
                update_compound_bounds_bottom_up(&hierarchy, &bounds, &mut zx, &mut zy, &mut zr)?;
            }
            (zx, zy, zr)
        };

        let temperature =
            config.initial_temperature.to_f64() * config.phase3_temperature_factor.to_f64();
        let needs_target_sync = config.use_spectral_init;
        let max_meta = compiled.dag_h.num_meta.max(compiled.dag_v.num_meta);

        Ok(Self {
            config,
            hierarchy,
            bounds,
            constraints,
            compiled,
            num_nodes: n,
            edges,
            edge_ideal_lengths,
            init_x,
            init_y,
            rects,
            scratch: CoseScratch::new(n),
            cand_x: vec![0.0_f64; n],
            cand_y: vec![0.0_f64; n],
            m_coord: vec![0.0_f64; max_meta],
            temperature,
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

    /// Returns a reference to the [`CompoundHierarchy`].
    #[inline]
    pub fn hierarchy(&self) -> &CompoundHierarchy {
        &self.hierarchy
    }

    /// Returns a reference to the [`FcoseConstraints`].
    #[inline]
    pub fn constraints(&self) -> &FcoseConstraints<S> {
        &self.constraints
    }

    /// Returns a reference to the [`FcoseConfig`].
    #[inline]
    pub fn config(&self) -> &FcoseConfig<S> {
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

impl<S: Scalar> IterativeSolver for FcoseSolver<S> {
    type Target = Layout2d<S>;

    fn validate_target(&self, target: &Self::Target) -> CoreResult<()> {
        if target.len() != self.num_nodes {
            return Err(CoreError::dimension_mismatch(
                self.num_nodes,
                target.len(),
                "FcoseSolver::validate_target",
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
            } else {
                // Incremental mode (use_spectral_init == false): enforce Phase II constraints
                // directly onto caller-supplied coordinates before Phase III forces run.
                for i in 0..self.num_nodes {
                    self.cand_x[i] = target.x()[i].to_f64();
                    self.cand_y[i] = target.y()[i].to_f64();
                }
                if let Err(err) = enforce_constraints_on_layout(
                    &self.hierarchy,
                    &self.compiled,
                    &mut self.cand_x,
                    &mut self.cand_y,
                ) {
                    self.status = SolverStatus::Failed;
                    return Err(err);
                }
                let (tx, ty) = target.xy_mut();
                for i in 0..self.num_nodes {
                    let vx = S::from_f64(self.cand_x[i]);
                    let vy = S::from_f64(self.cand_y[i]);
                    if !vx.is_finite() || !vy.is_finite() {
                        self.status = SolverStatus::Failed;
                        return Err(CoreError::numerical_breakdown(
                            "FcoseSolver incremental projection overflowed output scalar",
                        ));
                    }
                    tx[i] = vx;
                    ty[i] = vy;
                }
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

        let params = self.force_params();
        accumulate_cose_forces(
            &self.edges,
            &self.edge_ideal_lengths,
            &self.hierarchy,
            &self.rects,
            None,
            &params,
            self.config.repulsion_backend,
            true,
            &mut self.scratch,
        );

        let _raw_max_disp = compute_and_propagate_displacements(
            &self.hierarchy,
            None,
            self.temperature,
            self.config.initial_temperature.to_f64(),
            self.config.max_displacement.to_f64(),
            &mut self.scratch,
        );

        for i in 0..self.num_nodes {
            self.cand_x[i] = target.x()[i].to_f64() + self.scratch.disp_x[i];
            self.cand_y[i] = target.y()[i].to_f64() + self.scratch.disp_y[i];
        }

        adjust_post_cart_positions(
            &self.compiled,
            &mut self.cand_x,
            &mut self.cand_y,
            &mut self.m_coord,
        );

        let mut max_actual_disp = 0.0_f64;
        {
            let (tx, ty) = target.xy_mut();
            for i in 0..self.num_nodes {
                if self.hierarchy.children(Some(i as u32)).is_empty() {
                    let prev_x = tx[i].to_f64();
                    let prev_y = ty[i].to_f64();
                    let nx = S::from_f64(self.cand_x[i]);
                    let ny = S::from_f64(self.cand_y[i]);
                    if !nx.is_finite() || !ny.is_finite() {
                        self.status = SolverStatus::Failed;
                        return Err(CoreError::numerical_breakdown(
                            "FcoseSolver produced non-finite coordinates",
                        ));
                    }
                    let d = (nx.to_f64() - prev_x).hypot(ny.to_f64() - prev_y);
                    if d > max_actual_disp {
                        max_actual_disp = d;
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
        self.temperature *= self.config.cooling_factor.to_f64();

        let conv_tol = self.config.convergence_threshold.to_f64();
        self.status = if max_actual_disp <= conv_tol {
            SolverStatus::Converged
        } else if self.iter >= self.config.max_iterations {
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
        Some(self.config.max_iterations)
    }
}

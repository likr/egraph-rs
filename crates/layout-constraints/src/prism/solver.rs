use std::marker::PhantomData;

use egraph_core::{
    CoreError, CoreResult, DeterministicRng, IterativeSolver, Layout2d, NodeExtents2d, Scalar,
    SolverStatus,
};

use super::PrismConfig;
use super::pcg::SparsePcgWorkspace;
use super::proximity::PrismEdge;
use super::sap::{SapRect, sap_find_overlaps};

/// Cooperative Gansner-Hu (2010) PRISM proximity-stress overlap removal solver.
///
/// Each [`IterativeSolver::step`] performs one PRISM proximity-graph + fused 2-RHS sparse
/// Symmetric SSOR-PCG stress-majorization round and updates
/// [`PrismOverlapRemoval::last_overlap_count`].
#[derive(Debug, Clone)]
pub struct PrismOverlapRemoval<S: Scalar = f64> {
    pub(super) config: PrismConfig,
    pub(super) num_nodes: usize,
    pub(super) eff_hw_f64: Vec<f64>,
    pub(super) eff_hh_f64: Vec<f64>,
    pub(super) eff_hw_s: Vec<S>,
    pub(super) eff_hh_s: Vec<S>,
    pub(super) rng: DeterministicRng,
    pub(super) pcg: SparsePcgWorkspace,
    // Reusable per-round scratch buffers.
    pub(super) work_layout: Layout2d<f64>,
    pub(super) x_next: Vec<f64>,
    pub(super) y_next: Vec<f64>,
    pub(super) rhs_x: Vec<f64>,
    pub(super) rhs_y: Vec<f64>,
    last_out_x: Vec<f64>,
    last_out_y: Vec<f64>,
    pub(super) active_overlaps: Vec<(u32, u32)>,
    sap_bounds: Vec<SapRect>,
    sap_order: Vec<u32>,
    sap_sorted: Vec<SapRect>,
    pub(super) raw_edges: Vec<(u32, u32)>,
    pub(super) prism_edges: Vec<PrismEdge>,
    pub(super) diag: Vec<f64>,
    pub(super) diag_inv: Vec<f64>,
    pub(super) l_deg: Vec<u32>,
    pub(super) u_deg: Vec<u32>,
    pub(super) l_pos: Vec<u32>,
    pub(super) u_pos: Vec<u32>,
    pub(super) l_indptr: Vec<u32>,
    pub(super) l_indices: Vec<u32>,
    pub(super) l_values: Vec<f64>,
    pub(super) u_indptr: Vec<u32>,
    pub(super) u_indices: Vec<u32>,
    pub(super) u_values: Vec<f64>,
    pub(super) sort_pts: Vec<(f64, f64, u32)>,
    iter: usize,
    last_overlap_count: usize,
    best_overlap_count: usize,
    no_improve_streak: usize,
    status: SolverStatus,
    _marker: PhantomData<S>,
}

impl<S: Scalar> PrismOverlapRemoval<S> {
    /// Creates a [`PrismOverlapRemoval`] solver for rectangular nodes with per-node half-extents.
    pub fn new(extents: NodeExtents2d<'_, S>, config: PrismConfig) -> CoreResult<Self> {
        config.validate()?;
        extents.validate()?;
        let n = extents.len();
        if u32::try_from(n).is_err() {
            return Err(CoreError::invalid_input(
                "PrismOverlapRemoval node count exceeds u32::MAX",
            ));
        }

        let pad_half = 0.5 * config.padding;
        let mut eff_hw_f64 = Vec::with_capacity(n);
        let mut eff_hh_f64 = Vec::with_capacity(n);
        let mut eff_hw_s = Vec::with_capacity(n);
        let mut eff_hh_s = Vec::with_capacity(n);

        for i in 0..n {
            let (hw, hh) = extents.extents(i)?;
            let hw_f = hw.to_f64() + pad_half;
            let hh_f = hh.to_f64() + pad_half;
            let hw_s = S::from_f64(hw_f);
            let hh_s = S::from_f64(hh_f);
            if !hw_s.is_finite() || !hh_s.is_finite() {
                return Err(CoreError::non_finite(
                    "PrismOverlapRemoval::new::padded_extents",
                ));
            }
            eff_hw_f64.push(hw_f);
            eff_hh_f64.push(hh_f);
            eff_hw_s.push(hw_s);
            eff_hh_s.push(hh_s);
        }

        let seed = config.seed;
        let status = if config.max_iterations == 0 {
            SolverStatus::Completed
        } else {
            SolverStatus::Initialized
        };

        Ok(Self {
            config,
            num_nodes: n,
            eff_hw_f64,
            eff_hh_f64,
            eff_hw_s,
            eff_hh_s,
            rng: DeterministicRng::from_seed_u64(seed),
            pcg: SparsePcgWorkspace::new(n),
            work_layout: Layout2d::zeros(n),
            x_next: vec![0.0; n],
            y_next: vec![0.0; n],
            rhs_x: vec![0.0; n],
            rhs_y: vec![0.0; n],
            last_out_x: vec![0.0; n],
            last_out_y: vec![0.0; n],
            active_overlaps: Vec::new(),
            sap_bounds: Vec::with_capacity(n),
            sap_order: (0..n as u32).collect(),
            sap_sorted: Vec::with_capacity(n),
            raw_edges: Vec::new(),
            prism_edges: Vec::new(),
            diag: vec![0.0; n],
            diag_inv: vec![0.0; n],
            l_deg: vec![0; n],
            u_deg: vec![0; n],
            l_pos: vec![0; n],
            u_pos: vec![0; n],
            l_indptr: vec![0; n + 1],
            l_indices: Vec::new(),
            l_values: Vec::new(),
            u_indptr: vec![0; n + 1],
            u_indices: Vec::new(),
            u_values: Vec::new(),
            sort_pts: Vec::with_capacity(n),
            iter: 0,
            last_overlap_count: 0,
            best_overlap_count: usize::MAX,
            no_improve_streak: 0,
            status,
            _marker: PhantomData,
        })
    }

    /// Creates a [`PrismOverlapRemoval`] solver for circular/square nodes with equal half-width
    /// and half-height given by `radii`.
    pub fn from_radii(radii: &[S], config: PrismConfig) -> CoreResult<Self> {
        Self::new(NodeExtents2d::from_radii(radii)?, config)
    }

    /// Returns the solver configuration.
    #[inline]
    pub fn config(&self) -> &PrismConfig {
        &self.config
    }

    /// Returns the expected number of vertices.
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    /// Returns the number of overlapping rectangle pairs recorded at the most recent step.
    #[inline]
    pub fn last_overlap_count(&self) -> usize {
        self.last_overlap_count
    }
}

impl<S: Scalar> PrismOverlapRemoval<S> {
    fn execute_step_inner(&mut self, layout: &mut Layout2d<S>) -> CoreResult<SolverStatus> {
        let n = self.num_nodes;
        if n <= 1 {
            self.last_overlap_count = 0;
            self.status = SolverStatus::Converged;
            return Ok(self.status);
        }

        let cache_hit = self.iter > 0 && {
            let xs = layout.x();
            let ys = layout.y();
            xs.iter()
                .zip(self.last_out_x.iter())
                .all(|(&a, &b)| a.to_f64() == b)
                && ys
                    .iter()
                    .zip(self.last_out_y.iter())
                    .all(|(&a, &b)| a.to_f64() == b)
        };

        if !cache_hit {
            sap_find_overlaps(
                layout.x(),
                layout.y(),
                &self.eff_hw_s,
                &self.eff_hh_s,
                &mut self.sap_bounds,
                &mut self.sap_order,
                &mut self.sap_sorted,
                &mut self.active_overlaps,
            );
        }

        if self.active_overlaps.is_empty() {
            self.last_overlap_count = 0;
            self.best_overlap_count = 0;
            self.no_improve_streak = 0;
            self.status = SolverStatus::Converged;
            return Ok(self.status);
        }

        if self.iter == 0 {
            self.best_overlap_count = self.active_overlaps.len();
            self.no_improve_streak = 0;
        }

        {
            let xs = layout.x();
            let ys = layout.y();
            let (wx, wy) = self.work_layout.xy_mut();
            for i in 0..n {
                wx[i] = xs[i].to_f64();
                wy[i] = ys[i].to_f64();
            }
        }

        if self.jitter_coincident_points() {
            sap_find_overlaps(
                self.work_layout.x(),
                self.work_layout.y(),
                &self.eff_hw_f64,
                &self.eff_hh_f64,
                &mut self.sap_bounds,
                &mut self.sap_order,
                &mut self.sap_sorted,
                &mut self.active_overlaps,
            );
        }

        self.build_proximity_edges()?;
        self.build_laplacian_csr()?;
        self.run_majorization_round()?;

        {
            let (xs_mut, ys_mut) = layout.xy_mut();
            for i in 0..n {
                let nx = S::from_f64(self.x_next[i]);
                let ny = S::from_f64(self.y_next[i]);
                if !nx.is_finite() || !ny.is_finite() {
                    return Err(CoreError::numerical_breakdown(
                        "PRISM majorization produced non-finite coordinates",
                    ));
                }
                xs_mut[i] = nx;
                ys_mut[i] = ny;
                self.last_out_x[i] = xs_mut[i].to_f64();
                self.last_out_y[i] = ys_mut[i].to_f64();
            }
        }

        sap_find_overlaps(
            layout.x(),
            layout.y(),
            &self.eff_hw_s,
            &self.eff_hh_s,
            &mut self.sap_bounds,
            &mut self.sap_order,
            &mut self.sap_sorted,
            &mut self.active_overlaps,
        );
        self.last_overlap_count = self.active_overlaps.len();
        self.iter += 1;

        if self.last_overlap_count < self.best_overlap_count {
            self.best_overlap_count = self.last_overlap_count;
            self.no_improve_streak = 0;
        } else if !self.active_overlaps.is_empty() {
            self.no_improve_streak += 1;
        }

        // Fall back to deterministic 2D scanline QPSC projection if PRISM stalls/oscillates
        // (e.g. extreme aspect-ratio limit cycles) or reaches max_iterations with residual overlaps.
        if !self.active_overlaps.is_empty()
            && (self.no_improve_streak >= self.config.stall_no_improve_streak
                || self.iter >= self.config.max_iterations)
        {
            let eff_extents = NodeExtents2d::new(&self.eff_hw_s, &self.eff_hh_s)?;
            crate::constraints::project_rectangle_no_overlap_2d(layout, eff_extents)?;
            let xs = layout.x();
            let ys = layout.y();
            for i in 0..n {
                self.last_out_x[i] = xs[i].to_f64();
                self.last_out_y[i] = ys[i].to_f64();
            }
            sap_find_overlaps(
                layout.x(),
                layout.y(),
                &self.eff_hw_s,
                &self.eff_hh_s,
                &mut self.sap_bounds,
                &mut self.sap_order,
                &mut self.sap_sorted,
                &mut self.active_overlaps,
            );
            self.last_overlap_count = self.active_overlaps.len();
            self.best_overlap_count = self.best_overlap_count.min(self.last_overlap_count);
            self.no_improve_streak = 0;
        }

        self.status = if self.last_overlap_count == 0 {
            SolverStatus::Converged
        } else if self.iter >= self.config.max_iterations {
            SolverStatus::Completed
        } else {
            SolverStatus::Running
        };

        Ok(self.status)
    }
}

impl<S: Scalar> IterativeSolver for PrismOverlapRemoval<S> {
    type Target = Layout2d<S>;

    fn validate_target(&self, target: &Self::Target) -> CoreResult<()> {
        if target.len() != self.num_nodes {
            return Err(CoreError::dimension_mismatch(
                self.num_nodes,
                target.len(),
                "PrismOverlapRemoval::validate_target",
            ));
        }
        target.validate_finite()
    }

    fn step(&mut self, target: &mut Self::Target) -> CoreResult<SolverStatus> {
        self.validate_target(target)?;

        if self.status.is_finished() {
            return Ok(self.status);
        }

        match self.execute_step_inner(target) {
            Ok(status) => Ok(status),
            Err(err) => {
                if matches!(
                    err,
                    CoreError::NumericalBreakdown(_) | CoreError::NonFiniteValue { .. }
                ) {
                    self.status = SolverStatus::Failed;
                }
                Err(err)
            }
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prism_multi_cluster_tight_overlap_converges_without_stalling() {
        // 4 clusters of 6 tightly overlapping nodes placed on a wide coarse layout.
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        let centers = [(0.0, 0.0), (200.0, 0.0), (0.0, 200.0), (200.0, 200.0)];
        for (ci, &(cx, cy)) in centers.iter().enumerate() {
            for k in 0..6usize {
                let ang = (k as f64) * 1.047 + (ci as f64) * 0.2;
                xs.push(cx + 0.05 * ang.cos());
                ys.push(cy + 0.05 * ang.sin());
            }
        }
        let n = xs.len();
        let radii = vec![2.0_f64; n];
        let mut solver =
            PrismOverlapRemoval::<f64>::from_radii(&radii, PrismConfig::new()).unwrap();
        let mut layout = Layout2d::from_xy(xs, ys).unwrap();
        let status = solver.run(&mut layout).unwrap();
        assert!(status.is_finished());
        assert_eq!(solver.last_overlap_count(), 0);
        assert!(layout.is_all_finite());
    }
}

use egraph_core::{CoreError, CoreResult, IterativeSolver, Layout2d, Scalar, SolverStatus};
use egraph_spatial_trees::StaticKdTree;

use super::SpatialIntruderRefiner;
use super::backend::{SpatialIntruderBackend, SpatialRefinerRoundParams};
use super::helpers::{compute_coords_std, compute_layout_scale};

impl<S: Scalar, B: SpatialIntruderBackend<S>> SpatialIntruderRefiner<S, B> {
    fn step_round(&mut self, layout: &mut Layout2d<S>) -> CoreResult<SolverStatus> {
        let n = self.num_nodes;
        if !self.scale_initialized {
            self.sync_coords_from_layout(layout);
            self.initial_scale = compute_layout_scale(&self.coords_f64, &self.u1, &self.v1);
            self.initial_std = compute_coords_std(&self.coords_f64);
            self.d_floor = (1e-9_f64).max(1e-3 * self.initial_scale);
            self.stats.initial_scale = self.initial_scale;
            self.stats.final_scale = self.initial_scale;
            self.stats.d_floor = self.d_floor;
            self.stats.scale_ratio = 1.0;
            self.scale_initialized = true;
        }

        if n <= 2 || self.u1.is_empty() || self.config.sgd_iterations == 0 || self.k_eff_round == 0
        {
            self.status = SolverStatus::Converged;
            return Ok(self.status);
        }

        self.sync_coords_from_layout(layout);
        let tree = StaticKdTree::<2, f64>::build(&self.coords_f64)?;
        let params = SpatialRefinerRoundParams {
            round: self.round,
            config: &self.config,
            tree: &tree,
            coords_f64: &self.coords_f64,
            u1: &self.u1,
            v1: &self.v1,
            adj1: &self.adj1,
            deg: &self.deg,
            non_hub_thresh: self.non_hub_thresh,
            adj2: self.adj2.as_ref(),
            u2_hub: &self.u2_hub,
            v2_hub: &self.v2_hub,
            k_arr: &self.k_arr,
            k_eff_round: self.k_eff_round,
            initial_scale: self.initial_scale,
            d_floor: self.d_floor,
        };
        let round_stats = self
            .backend
            .run_round(&mut self.backend_state, &params, layout)?;

        if round_stats.skipped {
            self.sync_coords_from_layout(layout);
            self.stats.round_stats.push(round_stats);
            self.update_final_scale_stats();
            self.status = SolverStatus::Converged;
            return Ok(self.status);
        }

        layout.validate_finite()?;
        self.sync_coords_from_layout(layout);
        self.update_final_scale_stats();

        self.stats.rounds_executed += 1;
        self.stats.n_anchors_total += round_stats.n_anchors;
        self.stats.n_fn_total += round_stats.n_fn;
        self.stats.n_fp_total += round_stats.n_fp;
        self.stats.n_sep_total += round_stats.n_sep;
        self.stats.n_pairs_total += round_stats.n_pairs_total;
        self.stats.round_stats.push(round_stats);

        self.round += 1;
        if self.config.k_cap_decay < 1.0 {
            let decayed = ((self.current_k_cap as f64) * self.config.k_cap_decay)
                .round()
                .max(1.0) as usize;
            let min_k = self.config.k_cap_min.min(self.k_cap_capacity);
            self.current_k_cap = decayed.clamp(min_k, self.k_cap_capacity);
            self.k_eff_round = if n > 1 {
                self.current_k_cap.min(n - 1)
            } else {
                0
            };
        }
        self.status = if self.round >= self.config.iterations {
            SolverStatus::Completed
        } else {
            SolverStatus::Running
        };
        Ok(self.status)
    }
}

impl<S: Scalar, B: SpatialIntruderBackend<S>> IterativeSolver for SpatialIntruderRefiner<S, B> {
    type Target = Layout2d<S>;

    fn validate_target(&self, target: &Self::Target) -> CoreResult<()> {
        if target.len() != self.num_nodes {
            return Err(CoreError::dimension_mismatch(
                self.num_nodes,
                target.len(),
                "SpatialIntruderRefiner::validate_target",
            ));
        }
        target.validate_finite()
    }

    fn step(&mut self, target: &mut Self::Target) -> CoreResult<SolverStatus> {
        self.validate_target(target)?;
        if self.status.is_finished() {
            return Ok(self.status);
        }
        match self.step_round(target) {
            Ok(status) => Ok(status),
            Err(err) => {
                self.status = SolverStatus::Failed;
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
        self.round
    }

    #[inline]
    fn total_iterations(&self) -> Option<usize> {
        Some(self.config.iterations)
    }
}

use std::sync::Arc;

use egraph_core::{CoreResult, SolverStatus};
use egraph_neighborhood::{Hop2Budget, RowNormalized12HopAffinities};

use super::config::{TsNetConfig, TsNetStage};
use super::continuation::{PlateauHyperbolicSchedule, resolve_stage_continuation};
use super::metric_anchor::UnifiedMetricAnchor;
use super::repulsion::{TsNetAttractionGraph, TsNetAttractionParams, TsNetMetricAnchorParams};

/// Borrowed affinity intermediate representation exposed by [`TsNetSolver::affinity_ir`](super::TsNetSolver::affinity_ir).
#[non_exhaustive]
#[derive(Debug, Clone, Copy)]
pub enum TsNetAffinityIr<'a> {
    /// Explicit symmetric joint-probability CSR (`indptr`, `indices`, `p_vals`).
    SymmetricWeightedCsr {
        /// CSR row pointer slice (`len == num_nodes + 1`).
        indptr: &'a [u32],
        /// CSR neighbor index slice (`len == nnz`).
        indices: &'a [u32],
        /// CSR symmetric joint probabilities (`len == nnz`).
        p_vals: &'a [f64],
    },
    /// Undirected factorized 1+2-hop row-normalized affinities (`u < v` half-storage).
    UndirectedFactorized12Hop {
        /// Factorized 1+2-hop row-normalized affinity storage.
        affinities: &'a RowNormalized12HopAffinities,
    },
}

#[derive(Debug, Clone)]
pub(super) enum TsNetAffinityBacking {
    WeightedCsr {
        indptr: Vec<u32>,
        indices: Vec<u32>,
        p_vals: Vec<f64>,
    },
    Factorized12Hop(Box<RowNormalized12HopAffinities>),
}

/// Space-independent core state shared across all [`TsNetSolver`](super::TsNetSolver) targets.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct TsNetCore {
    pub(super) config: TsNetConfig,
    pub(super) num_nodes: usize,
    pub(super) affinity: TsNetAffinityBacking,
    pub(super) edge_tether: Option<Vec<f32>>,
    pub(super) metric_anchor: Option<Arc<UnifiedMetricAnchor>>,
    pub(super) active_scale_alpha: f64,
    pub(super) inv_jacobi: Vec<f64>,
    pub(super) status: SolverStatus,
    pub(super) iteration: usize,
    pub(super) total_iterations: usize,
    pub(super) stage_idx: usize,
    pub(super) stage_iter: usize,
    pub(super) last_nonzero_stage: usize,
    pub(super) stage_entered: bool,
    pub(super) prev_stage_lr: f64,
    pub(super) active_stage_lr: f64,
    pub(super) active_continuation: Option<PlateauHyperbolicSchedule>,
    pub(super) active_w2: f64,
    pub(super) active_hop2_budget: Hop2Budget,
    pub(super) active_use_coarse: bool,
    pub(super) active_row_scale_1hop: Vec<f64>,
    pub(super) active_row_scale_2hop: Vec<f64>,
    pub(super) affinity_epoch: u64,
    pub(super) permuted_2d: bool,
}

impl TsNetCore {
    #[inline(always)]
    pub(super) fn jacobs_gain_step(grad: f64, vel: f64, gain: f64) -> f64 {
        let has_zero = (grad == 0.0) | (vel == 0.0);
        let opp_sign = ((grad.to_bits() ^ vel.to_bits()) >> 63) != 0;
        let grown = gain + 0.2;
        let shrunk = (gain * 0.8).max(0.01);
        let next = if opp_sign { grown } else { shrunk };
        if has_zero { gain } else { next }
    }

    pub(super) fn enter_stage_continuation(
        &mut self,
        stage: &TsNetStage,
        stage_lr: f64,
    ) -> CoreResult<()> {
        self.active_continuation = resolve_stage_continuation(
            stage,
            self.num_nodes,
            stage_lr,
            self.config.momentum,
            self.config.min_lambda_sum,
        )?;
        Ok(())
    }

    #[inline]
    pub(super) fn effective_step_lr_and_momentum(
        &self,
        stage: &TsNetStage,
        stage_lr: f64,
    ) -> (f64, f64) {
        let sched = if self.stage_entered {
            self.active_continuation.as_ref().cloned()
        } else {
            resolve_stage_continuation(
                stage,
                self.num_nodes,
                stage_lr,
                self.config.momentum,
                self.config.min_lambda_sum,
            )
            .ok()
            .flatten()
        };
        if let Some(sched) = sched {
            let lambda_sum =
                (stage.lambda_kl + stage.lambda_c + stage.lambda_r).max(self.config.min_lambda_sum);
            return sched.effective_lr_and_momentum(self.stage_iter, self.num_nodes, lambda_sum);
        }
        let mut lr = stage_lr;
        if self.stage_idx == 0 && self.config.lr_warmup_steps > 0 {
            let step_num = (self.stage_iter + 1).min(self.config.lr_warmup_steps);
            lr *= (step_num as f64) / (self.config.lr_warmup_steps as f64);
        }
        if self.config.final_lr_floor < 1.0
            && stage.iterations > 1
            && self.stage_idx == self.last_nonzero_stage
        {
            let t = (self.stage_iter as f64) / ((stage.iterations - 1) as f64);
            let floor = self.config.final_lr_floor;
            let mult = floor + 0.5 * (1.0 - floor) * (1.0 + (std::f64::consts::PI * t).cos());
            lr *= mult;
        }
        (lr, stage.momentum.unwrap_or(self.config.momentum))
    }

    #[inline]
    pub(super) fn effective_step_lr_with_base(&self, stage: &TsNetStage, stage_lr: f64) -> f64 {
        self.effective_step_lr_and_momentum(stage, stage_lr).0
    }

    #[inline]
    pub(super) fn effective_step_lr(&self, stage: &TsNetStage) -> f64 {
        self.effective_step_lr_with_base(stage, self.active_stage_lr)
    }

    #[inline]
    pub(super) fn effective_momentum(&self, stage: &TsNetStage) -> f64 {
        self.effective_step_lr_and_momentum(stage, self.active_stage_lr)
            .1
    }

    #[inline]
    pub(super) fn effective_exaggeration(&self, stage: &TsNetStage) -> f64 {
        if self.config.continuous_exag_cosine
            && self.stage_idx == 0
            && stage.iterations > 1
            && stage.exaggeration > 1.0
        {
            let t = (self.stage_iter as f64) / ((stage.iterations - 1) as f64);
            1.0 + 0.5 * (stage.exaggeration - 1.0) * (1.0 + (std::f64::consts::PI * t).cos())
        } else {
            stage.exaggeration
        }
    }

    #[inline]
    pub(super) fn effective_tether_weights(&self, stage: &TsNetStage) -> (f64, f64) {
        if self.config.stage3_decay_tether_to_zero
            && self.stage_idx == self.last_nonzero_stage
            && stage.iterations > 1
        {
            let t = (self.stage_iter as f64) / ((stage.iterations - 1) as f64);
            let scale = (1.0 - t).max(0.0);
            (stage.coercive_1hop * scale, stage.spring_1hop * scale)
        } else {
            (stage.coercive_1hop, stage.spring_1hop)
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attraction_edge_mult(
        p_val: f64,
        exaggeration: f64,
        attr_gamma: f64,
        dist_sq: f64,
        tether_w: f64,
        coercive_1hop: f64,
        spring_1hop: f64,
        spring_deadzone: f64,
    ) -> f64 {
        let q_unnorm = 1.0 / (1.0 + dist_sq);
        let mut mult = if attr_gamma == 1.0 {
            (p_val * exaggeration) * q_unnorm
        } else {
            (p_val * exaggeration) * (attr_gamma * q_unnorm)
        };
        if tether_w > 0.0 {
            if coercive_1hop > 0.0 {
                mult += p_val * exaggeration * coercive_1hop * tether_w / (1.0 + dist_sq).sqrt();
            }
            if spring_1hop > 0.0 {
                if spring_deadzone == 0.0 {
                    mult += p_val * spring_1hop * tether_w;
                } else {
                    let dz_sq = spring_deadzone * spring_deadzone;
                    if dist_sq > dz_sq {
                        let r = dist_sq.sqrt();
                        mult += p_val * spring_1hop * tether_w * (1.0 - spring_deadzone / r);
                    }
                }
            }
        }
        mult
    }

    #[inline]
    pub(super) fn can_permute_2d(&self) -> bool {
        let TsNetAffinityBacking::Factorized12Hop(aff) = &self.affinity else {
            return false;
        };
        !self.config.accel_policy.is_preconditioned_arn()
            && self.config.polish_config.is_none()
            && self.num_nodes >= 4096
            && self.edge_tether.is_none()
            && self.metric_anchor.is_none()
            && aff.deg_scale().is_empty()
            && aff.weights_2hop().is_none_or(<[f32]>::is_empty)
    }

    pub(super) fn attraction_graph(&self, _stage: &TsNetStage) -> TsNetAttractionGraph<'_> {
        match &self.affinity {
            TsNetAffinityBacking::WeightedCsr {
                indptr,
                indices,
                p_vals,
            } => TsNetAttractionGraph::SymmetricWeightedCsr {
                indptr,
                indices,
                p_vals,
            },
            TsNetAffinityBacking::Factorized12Hop(aff) => {
                let (u2, v2, weights_2hop) = if self.active_w2 == 0.0 {
                    (&[][..], &[][..], &[][..])
                } else if self.active_use_coarse
                    && let Some(k) = aff.coarse_2hop_len()
                {
                    if k == 0 {
                        (&[][..], &[][..], &[][..])
                    } else {
                        let w2h = aff.weights_2hop().map_or(&[][..], |w| &w[..k]);
                        (&aff.u2()[..k], &aff.v2()[..k], w2h)
                    }
                } else {
                    (aff.u2(), aff.v2(), aff.weights_2hop().unwrap_or(&[]))
                };
                TsNetAttractionGraph::UndirectedFactorized12Hop {
                    num_nodes: aff.num_nodes(),
                    u1: aff.u1(),
                    v1: aff.v1(),
                    u2,
                    v2,
                    w2: self.active_w2,
                    row_scale: &self.active_row_scale_1hop,
                    row_scale_2hop: &self.active_row_scale_2hop,
                    deg_scale: aff.deg_scale(),
                    weights_2hop,
                }
            }
        }
    }

    pub(super) fn attraction_params(&self, stage: &TsNetStage) -> TsNetAttractionParams<'_> {
        let (coercive_1hop, spring_1hop) = self.effective_tether_weights(stage);
        TsNetAttractionParams {
            graph: self.attraction_graph(stage),
            hop2_budget: self.active_hop2_budget,
            affinity_epoch: self.affinity_epoch,
            permuted_2d: self.permuted_2d,
            twohop_shard: self
                .config
                .twohop_shard_policy
                .active_shard(self.stage_idx, self.stage_iter),
            bridge_boosts: match &self.affinity {
                TsNetAffinityBacking::WeightedCsr { .. } => &[],
                TsNetAffinityBacking::Factorized12Hop(aff) => aff.bridge_boosts(),
            },
            edge_tether: self.edge_tether.as_deref(),
            exaggeration: self.effective_exaggeration(stage),
            attr_gamma: self.config.repulsion_kernel.attr_gamma(),
            coercive_1hop,
            spring_1hop,
            spring_deadzone: stage.spring_deadzone,
        }
    }

    pub(super) fn metric_anchor_params(
        anchor: &UnifiedMetricAnchor,
        scale_alpha: f64,
        zero_mean: bool,
    ) -> TsNetMetricAnchorParams<'_> {
        TsNetMetricAnchorParams {
            anchor,
            num_nodes: anchor.num_nodes(),
            pivots: anchor.pivots(),
            piv_dists_f32: anchor.pivot_distances(),
            weights: anchor.weights(),
            scale_alpha,
            soft_eps: anchor.soft_eps(),
            zero_mean,
        }
    }

    pub(super) fn advance_stage_counters(&mut self) {
        self.iteration += 1;
        self.stage_iter += 1;
        if self.stage_iter < self.config.stages[self.stage_idx].iterations {
            self.status = SolverStatus::Running;
            return;
        }
        self.stage_iter = 0;
        self.stage_entered = false;
        if let Some(rel_next) = self.config.stages[self.stage_idx + 1..]
            .iter()
            .position(|s| s.iterations > 0)
        {
            self.stage_idx += 1 + rel_next;
            self.status = SolverStatus::Running;
        } else {
            self.status = SolverStatus::Completed;
        }
    }
}

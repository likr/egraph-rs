use egraph_core::{
    CoreResult, Layout2d, Layout3d, LayoutNd, LayoutStorage, ManifoldLayout2d, RiemannianLayout,
    Scalar, SolverStatus,
};
use egraph_neighborhood::RowNormalized12HopAffinities;

use crate::backends::{Auto2d, Auto3d, Exact};

use super::config::{TsNetConfig, TsNetStage};
use super::dim3::{TsNet3dWorkspace, step_3d, validate_3d};
use super::manifold::{TsNetManifoldWorkspace, step_manifold, validate_manifold};
use super::metric_anchor::UnifiedMetricAnchor;
use super::nd::{TsNetNdWorkspace, step_nd, validate_nd};
use super::repulsion::{
    TsNetAttractionGraph, TsNetAttractionParams, TsNetMetricAnchorParams, TsNetRepulsion,
};
use super::riemannian::{TsNetRiemannianWorkspace, step_riemannian, validate_riemannian};
use super::step2d::{TsNet2dWorkspace, step_2d, validate_2d};
use super::step2d_attraction_tiled::{enter_permuted_2d, exit_permuted_2d};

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
    Factorized12Hop(RowNormalized12HopAffinities),
}

/// Space-independent core state shared across all [`TsNetSolver`](super::TsNetSolver) targets.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct TsNetCore {
    pub(super) config: TsNetConfig,
    pub(super) num_nodes: usize,
    pub(super) affinity: TsNetAffinityBacking,
    pub(super) edge_tether: Option<Vec<f32>>,
    pub(super) metric_anchor: Option<UnifiedMetricAnchor>,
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

    #[inline]
    pub(super) fn effective_step_lr_with_base(&self, stage: &TsNetStage, stage_lr: f64) -> f64 {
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
        lr
    }

    #[inline]
    pub(super) fn effective_step_lr(&self, stage: &TsNetStage) -> f64 {
        self.effective_step_lr_with_base(stage, self.active_stage_lr)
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
                if spring_deadzone <= 0.0 {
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

    pub(super) fn attraction_graph(&self, stage: &TsNetStage) -> TsNetAttractionGraph<'_> {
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
                let (u2, v2, row_scale) = if stage.use_coarse_2hop
                    && let Some(k) = aff.coarse_2hop_len()
                {
                    let (u2_s, v2_s) = if aff.w2() == 0.0 || k == 0 {
                        (&[][..], &[][..])
                    } else {
                        (&aff.u2()[..k], &aff.v2()[..k])
                    };
                    (u2_s, v2_s, aff.coarse_row_scale())
                } else {
                    let (u2_s, v2_s) = if aff.w2() == 0.0 {
                        (&[][..], &[][..])
                    } else {
                        (aff.u2(), aff.v2())
                    };
                    (u2_s, v2_s, aff.row_scale())
                };
                TsNetAttractionGraph::UndirectedFactorized12Hop {
                    num_nodes: aff.num_nodes(),
                    u1: aff.u1(),
                    v1: aff.v1(),
                    u2,
                    v2,
                    w2: aff.w2(),
                    row_scale,
                    deg_scale: aff.deg_scale(),
                }
            }
        }
    }

    pub(super) fn attraction_params(&self, stage: &TsNetStage) -> TsNetAttractionParams<'_> {
        TsNetAttractionParams {
            graph: self.attraction_graph(stage),
            edge_tether: self.edge_tether.as_deref(),
            exaggeration: stage.exaggeration,
            attr_gamma: self.config.repulsion_kernel.attr_gamma(),
            coercive_1hop: stage.coercive_1hop,
            spring_1hop: stage.spring_1hop,
            spring_deadzone: stage.spring_deadzone,
        }
    }

    pub(super) fn metric_anchor_params(
        anchor: &UnifiedMetricAnchor,
        zero_mean: bool,
    ) -> TsNetMetricAnchorParams<'_> {
        TsNetMetricAnchorParams {
            anchor,
            num_nodes: anchor.num_nodes(),
            pivots: anchor.pivots(),
            piv_dists_f32: anchor.pivot_distances(),
            weights: anchor.weights(),
            scale_alpha: anchor.scale_alpha(),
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

#[derive(Debug, Clone)]
pub(super) enum TsNetSpaceKind {
    Euclidean2d(Box<TsNet2dWorkspace>),
    Euclidean3d(TsNet3dWorkspace),
    EuclideanNd(TsNetNdWorkspace),
    Manifold2d(TsNetManifoldWorkspace),
    Riemannian(TsNetRiemannianWorkspace),
}

/// Opaque per-space attraction/velocity/force scratch workspace for [`TsNetSolver`](super::TsNetSolver).
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct TsNetWorkspace(pub(super) TsNetSpaceKind);

impl TsNetWorkspace {
    #[cfg(test)]
    pub(super) fn vel_x_mut(&mut self) -> Option<&mut [f64]> {
        match &mut self.0 {
            TsNetSpaceKind::Euclidean2d(w) => Some(&mut w.vel_x),
            TsNetSpaceKind::Manifold2d(w) => Some(&mut w.vel),
            _ => None,
        }
    }

    #[cfg(test)]
    pub(super) fn vel_x(&self) -> Option<&[f64]> {
        match &self.0 {
            TsNetSpaceKind::Euclidean2d(w) => Some(&w.vel_x),
            TsNetSpaceKind::Manifold2d(w) => Some(&w.vel),
            _ => None,
        }
    }

    #[cfg(test)]
    pub(super) fn max_vel_2d_norm(&self) -> Option<f64> {
        match &self.0 {
            TsNetSpaceKind::Euclidean2d(w) => Some(
                w.vel_x
                    .iter()
                    .zip(w.vel_y.iter())
                    .map(|(&vx, &vy)| vx.hypot(vy))
                    .fold(0.0, f64::max),
            ),
            TsNetSpaceKind::Manifold2d(w) => Some(
                w.vel
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&[vx, vy]| vx.hypot(vy))
                    .fold(0.0, f64::max),
            ),
            _ => None,
        }
    }
}

/// Associates each target layout space with its default [`TsNetRepulsion`] backend.
///
/// This trait is open so external [`RiemannianLayout`](egraph_core::RiemannianLayout)
/// implementations can declare a default backend (such as [`Exact`] or a custom accelerator).
pub trait DefaultTsNetBackend: LayoutStorage {
    /// Default repulsion backend used when `B` is omitted on [`TsNetSolver`](super::TsNetSolver).
    type Backend: TsNetRepulsion<Self>;

    #[doc(hidden)]
    fn init_tsnet_workspace(num_nodes: usize, any_entropy: bool) -> TsNetWorkspace
    where
        Self: Sized,
    {
        TsNetWorkspace(TsNetSpaceKind::Riemannian(TsNetRiemannianWorkspace::new(
            num_nodes,
            any_entropy,
        )))
    }

    #[doc(hidden)]
    fn validate_tsnet_target(&self, core: &TsNetCore, ws: &TsNetWorkspace) -> CoreResult<()>
    where
        Self: RiemannianLayout,
    {
        validate_riemannian(core, ws, self)
    }

    #[doc(hidden)]
    fn step_tsnet_target<B: TsNetRepulsion<Self>>(
        &mut self,
        core: &mut TsNetCore,
        ws: &mut TsNetWorkspace,
        backend: &B,
        backend_state: &mut B::State,
    ) -> CoreResult<()>
    where
        Self: RiemannianLayout,
    {
        step_riemannian(self, core, ws, backend, backend_state)
    }

    #[doc(hidden)]
    #[inline]
    fn enter_permuted_tsnet_2d(&mut self, _core: &mut TsNetCore, _ws: &mut TsNetWorkspace) -> bool {
        false
    }

    #[doc(hidden)]
    #[inline]
    fn exit_permuted_tsnet_2d(&mut self, _core: &mut TsNetCore, _ws: &mut TsNetWorkspace) {}
}

impl<S: Scalar> DefaultTsNetBackend for Layout2d<S> {
    type Backend = Auto2d;

    #[inline]
    fn init_tsnet_workspace(num_nodes: usize, any_entropy: bool) -> TsNetWorkspace {
        TsNetWorkspace(TsNetSpaceKind::Euclidean2d(Box::new(
            TsNet2dWorkspace::new(num_nodes, any_entropy),
        )))
    }

    #[inline]
    fn validate_tsnet_target(&self, core: &TsNetCore, _ws: &TsNetWorkspace) -> CoreResult<()> {
        validate_2d(core, self)
    }

    #[inline]
    fn step_tsnet_target<B: TsNetRepulsion<Self>>(
        &mut self,
        core: &mut TsNetCore,
        ws: &mut TsNetWorkspace,
        backend: &B,
        backend_state: &mut B::State,
    ) -> CoreResult<()> {
        step_2d(self, core, ws, backend, backend_state)
    }

    #[inline]
    fn enter_permuted_tsnet_2d(&mut self, core: &mut TsNetCore, ws: &mut TsNetWorkspace) -> bool {
        enter_permuted_2d(self, core, ws)
    }

    #[inline]
    fn exit_permuted_tsnet_2d(&mut self, core: &mut TsNetCore, ws: &mut TsNetWorkspace) {
        exit_permuted_2d(self, core, ws);
    }
}

impl<S: Scalar> DefaultTsNetBackend for Layout3d<S> {
    type Backend = Auto3d;

    #[inline]
    fn init_tsnet_workspace(num_nodes: usize, any_entropy: bool) -> TsNetWorkspace {
        TsNetWorkspace(TsNetSpaceKind::Euclidean3d(TsNet3dWorkspace::new(
            num_nodes,
            any_entropy,
        )))
    }

    #[inline]
    fn validate_tsnet_target(&self, core: &TsNetCore, _ws: &TsNetWorkspace) -> CoreResult<()> {
        validate_3d(core, self)
    }

    #[inline]
    fn step_tsnet_target<B: TsNetRepulsion<Self>>(
        &mut self,
        core: &mut TsNetCore,
        ws: &mut TsNetWorkspace,
        backend: &B,
        backend_state: &mut B::State,
    ) -> CoreResult<()> {
        step_3d(self, core, ws, backend, backend_state)
    }
}

impl<S: Scalar> DefaultTsNetBackend for LayoutNd<S> {
    type Backend = Exact;

    #[inline]
    fn init_tsnet_workspace(num_nodes: usize, any_entropy: bool) -> TsNetWorkspace {
        let _ = num_nodes;
        TsNetWorkspace(TsNetSpaceKind::EuclideanNd(TsNetNdWorkspace::new(
            any_entropy,
        )))
    }

    #[inline]
    fn validate_tsnet_target(&self, core: &TsNetCore, ws: &TsNetWorkspace) -> CoreResult<()> {
        validate_nd(core, ws, self)
    }

    #[inline]
    fn step_tsnet_target<B: TsNetRepulsion<Self>>(
        &mut self,
        core: &mut TsNetCore,
        ws: &mut TsNetWorkspace,
        backend: &B,
        backend_state: &mut B::State,
    ) -> CoreResult<()> {
        step_nd(self, core, ws, backend, backend_state)
    }
}

impl<S: Scalar> DefaultTsNetBackend for ManifoldLayout2d<S> {
    type Backend = Exact;

    #[inline]
    fn init_tsnet_workspace(num_nodes: usize, any_entropy: bool) -> TsNetWorkspace {
        TsNetWorkspace(TsNetSpaceKind::Manifold2d(TsNetManifoldWorkspace::new(
            num_nodes,
            any_entropy,
        )))
    }

    #[inline]
    fn validate_tsnet_target(&self, core: &TsNetCore, ws: &TsNetWorkspace) -> CoreResult<()> {
        validate_manifold(core, ws, self)
    }

    #[inline]
    fn step_tsnet_target<B: TsNetRepulsion<Self>>(
        &mut self,
        core: &mut TsNetCore,
        ws: &mut TsNetWorkspace,
        backend: &B,
        backend_state: &mut B::State,
    ) -> CoreResult<()> {
        step_manifold(self, core, ws, backend, backend_state)
    }
}

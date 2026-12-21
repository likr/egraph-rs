//! Reusable Nesterov lookahead state ([`ArnLookaheadState`]) and zero-allocation
//! 2-RHS secant-Laplacian workspace ([`LaplacianMajorizerScratch`]).

use super::secant_precond::{DEFAULT_ARN_BETA_MAX, det_sum_indexed_f64_seq, det_sum_slice_f64_seq};
use super::secant_vtile::SecantVTileCache;
use super::space::TsNetAffinityBacking;

const ARN_RESTART_CASCADE_WINDOW: usize = 4;
const ARN_RECOVERY_CLEAN_STEPS: usize = 8;
const ARN_MIN_BETA_MAX: f64 = 0.05;
const ARN_MAX_COOLDOWN_STEPS: usize = 3;

/// Reusable Nesterov lookahead and pre-step velocity-gradient restart state.
#[derive(Debug, Clone)]
pub struct ArnLookaheadState {
    /// Base iterate $x_k$ (un-extrapolated).
    pub base_x: Vec<f64>,
    /// Base iterate $y_k$ (un-extrapolated).
    pub base_y: Vec<f64>,
    /// Previous step displacement $x_k - x_{k-1}$.
    pub vx_prev: Vec<f64>,
    /// Previous step displacement $y_k - y_{k-1}$.
    pub vy_prev: Vec<f64>,
    /// Nesterov lookahead $x$-coordinates where gradients and Laplacians are evaluated.
    pub lookahead_x: Vec<f64>,
    /// Nesterov lookahead $y$-coordinates where gradients and Laplacians are evaluated.
    pub lookahead_y: Vec<f64>,
    /// Nesterov momentum scalar $t_k$.
    pub t_nest: f64,
    /// Completed preconditioned steps.
    pub step_count: usize,
    /// Cumulative number of velocity-gradient restarts triggered.
    pub restarts: usize,
    /// Whether `base_*` and `lookahead_*` have been seeded from initial coordinates.
    pub initialized: bool,
    /// Whether pre-step virial scale initialization has completed.
    pub virial_done: bool,
    /// Scale factor applied by virial scale initialization (`1.0` if disabled or rejected).
    pub last_virial_scale: f64,
    last_beta: f64,
    steps_since_restart: usize,
    consecutive_restarts: usize,
    cooldown_remaining: usize,
    effective_beta_max: f64,
}

impl ArnLookaheadState {
    /// Allocates a new ARN lookahead state for `n` vertices.
    pub fn new(n: usize) -> Self {
        Self {
            base_x: vec![0.0; n],
            base_y: vec![0.0; n],
            vx_prev: vec![0.0; n],
            vy_prev: vec![0.0; n],
            lookahead_x: vec![0.0; n],
            lookahead_y: vec![0.0; n],
            t_nest: 1.0,
            step_count: 0,
            restarts: 0,
            initialized: false,
            virial_done: false,
            last_virial_scale: 1.0,
            last_beta: 0.0,
            steps_since_restart: 0,
            consecutive_restarts: 0,
            cooldown_remaining: 0,
            effective_beta_max: DEFAULT_ARN_BETA_MAX,
        }
    }

    /// Current adaptive upper bound on Nesterov extrapolation factor $\beta_k$.
    #[inline]
    pub fn effective_beta_max(&self) -> f64 {
        self.effective_beta_max
    }

    /// Number of restarts observed within the current restart-cascade window (`0` when clean).
    #[inline]
    pub fn consecutive_restarts(&self) -> usize {
        self.consecutive_restarts
    }

    /// Remaining pure-gradient cooldown steps (`beta = 0.0`) before extrapolation resumes.
    #[inline]
    pub fn cooldown_remaining(&self) -> usize {
        self.cooldown_remaining
    }

    /// Seeds `(base_x, base_y)` and `(lookahead_x, lookahead_y)` from initial layout coordinates.
    pub fn ensure_initialized(&mut self, x: &[f64], y: &[f64]) {
        if !self.initialized {
            self.base_x.copy_from_slice(x);
            self.base_y.copy_from_slice(y);
            self.lookahead_x.copy_from_slice(x);
            self.lookahead_y.copy_from_slice(y);
            self.vx_prev.fill(0.0);
            self.vy_prev.fill(0.0);
            self.t_nest = 1.0;
            self.last_beta = 0.0;
            self.steps_since_restart = 0;
            self.consecutive_restarts = 0;
            self.cooldown_remaining = 0;
            self.effective_beta_max = DEFAULT_ARN_BETA_MAX;
            self.initialized = true;
        }
    }

    /// Resets momentum and Nesterov extrapolation cleanly (for example on stage transitions).
    pub fn reset_momentum(&mut self) {
        self.vx_prev.fill(0.0);
        self.vy_prev.fill(0.0);
        self.lookahead_x.copy_from_slice(&self.base_x);
        self.lookahead_y.copy_from_slice(&self.base_y);
        self.t_nest = 1.0;
        self.last_beta = 0.0;
    }

    /// Evaluates pre-step velocity-gradient restart $\langle g_k, x_k - x_{k-1} \rangle > 0$.
    ///
    /// When triggered, resets `t_nest = 1.0`, zeros `vx_prev`/`vy_prev`, snaps `lookahead` back
    /// to `base`, and increments `restarts`. On consecutive restart cascades within
    /// `ARN_RESTART_CASCADE_WINDOW` steps, applies bounded `effective_beta_max` attenuation and
    /// cooldown; returns `true` only when extrapolation was active (`last_beta > 0.0`) so callers
    /// do not re-evaluate at an identical un-extrapolated point.
    pub fn check_and_apply_restart(&mut self, gx: &[f64], gy: &[f64]) -> bool {
        if self.step_count == 0 {
            return false;
        }
        let n = gx.len();
        let dot = det_sum_indexed_f64_seq(n, |i| gx[i] * self.vx_prev[i] + gy[i] * self.vy_prev[i]);
        if dot > 0.0 {
            if self.restarts > 0 && self.steps_since_restart <= ARN_RESTART_CASCADE_WINDOW {
                self.consecutive_restarts += 1;
                let shift = (self.consecutive_restarts - 1).min(4) as i32;
                self.effective_beta_max =
                    (DEFAULT_ARN_BETA_MAX * 0.5_f64.powi(shift)).max(ARN_MIN_BETA_MAX);
                self.cooldown_remaining = self
                    .consecutive_restarts
                    .saturating_sub(1)
                    .min(ARN_MAX_COOLDOWN_STEPS);
            } else {
                self.consecutive_restarts = 1;
                self.effective_beta_max = DEFAULT_ARN_BETA_MAX;
                self.cooldown_remaining = 0;
            }
            self.steps_since_restart = 0;
            self.restarts += 1;
            let had_extrapolation = self.last_beta > 0.0;
            self.reset_momentum();
            had_extrapolation
        } else {
            false
        }
    }

    /// Commits new iterate `(x_new, y_new)`, updates `vx_prev = x_new - base_x`, advances
    /// Nesterov $t_{k+1}$, and writes the centered lookahead point into `(lookahead_x, lookahead_y)`.
    /// Also copies `(x_new, y_new)` into `(out_x, out_y)` so callers observing the layout after
    /// any step see the true un-extrapolated iterate $x_{k+1}$.
    pub fn commit_and_extrapolate(
        &mut self,
        x_new: &[f64],
        y_new: &[f64],
        out_x: &mut [f64],
        out_y: &mut [f64],
    ) {
        let n = x_new.len();
        let nf = n.max(1) as f64;
        for i in 0..n {
            self.vx_prev[i] = x_new[i] - self.base_x[i];
            self.vy_prev[i] = y_new[i] - self.base_y[i];
            self.base_x[i] = x_new[i];
            self.base_y[i] = y_new[i];
            out_x[i] = x_new[i];
            out_y[i] = y_new[i];
        }
        let beta = if self.cooldown_remaining > 0 {
            self.cooldown_remaining -= 1;
            self.t_nest = 1.0;
            0.0
        } else {
            let t_next = 0.5 * (1.0 + (1.0 + 4.0 * self.t_nest * self.t_nest).sqrt());
            let b = ((self.t_nest - 1.0) / t_next).min(self.effective_beta_max);
            self.t_nest = t_next;
            b
        };
        self.last_beta = beta;
        for i in 0..n {
            self.lookahead_x[i] = x_new[i] + beta * self.vx_prev[i];
            self.lookahead_y[i] = y_new[i] + beta * self.vy_prev[i];
        }
        let mx = det_sum_slice_f64_seq(&self.lookahead_x) / nf;
        let my = det_sum_slice_f64_seq(&self.lookahead_y) / nf;
        for i in 0..n {
            self.lookahead_x[i] -= mx;
            self.lookahead_y[i] -= my;
        }
        self.steps_since_restart += 1;
        if self.consecutive_restarts > 0
            && self.steps_since_restart >= ARN_RESTART_CASCADE_WINDOW
            && self
                .steps_since_restart
                .is_multiple_of(ARN_RECOVERY_CLEAN_STEPS)
        {
            self.consecutive_restarts = self.consecutive_restarts.saturating_sub(1);
            if self.consecutive_restarts <= 1 {
                self.effective_beta_max = DEFAULT_ARN_BETA_MAX;
            } else {
                let shift = (self.consecutive_restarts - 1).min(4) as i32;
                self.effective_beta_max =
                    (DEFAULT_ARN_BETA_MAX * 0.5_f64.powi(shift)).max(ARN_MIN_BETA_MAX);
            }
        }
        self.step_count += 1;
    }
}

/// Reusable zero-allocation scratch workspace for 2-RHS secant-Laplacian preconditioning.
#[derive(Debug, Clone, Default)]
pub struct LaplacianMajorizerScratch {
    /// Secant-Laplacian off-diagonal weights (CSR `nnz` or factorized 1-hop `m1`).
    pub edge_w_lap: Vec<f64>,
    /// Secant-Laplacian off-diagonal weights for active factorized 2-hop pairs (`<= m2`).
    pub(super) edge_w_lap_2hop: Vec<f64>,
    /// Residual secant-Laplacian weights for factorized compensated Tarjan bridges.
    pub(super) edge_w_lap_bridge: Vec<f64>,
    /// Cached BFS-permuted `VTile` layout for factorized secant assembly, SpMV, and polish.
    pub(super) vtile_cache: Option<SecantVTileCache>,
    /// Secant-Laplacian diagonal entries.
    pub diag_lap: Vec<f64>,
    /// Spectral damping diagonal entries $\mu_i^*$.
    pub damp_diag: Vec<f64>,
    /// Combined diagonal `diag_lap + damp_diag`.
    pub diag_tot: Vec<f64>,
    /// Inverse diagonal `1 / diag_tot`.
    pub inv_d: Vec<f64>,
    /// Residual $x$-component.
    pub rx: Vec<f64>,
    /// Residual $y$-component.
    pub ry: Vec<f64>,
    /// Search direction $x$-component.
    pub px: Vec<f64>,
    /// Search direction $y$-component.
    pub py: Vec<f64>,
    /// Preconditioned residual $x$-component.
    pub zx: Vec<f64>,
    /// Preconditioned residual $y$-component.
    pub zy: Vec<f64>,
    /// Matrix-vector product $x$-component.
    pub apx: Vec<f64>,
    /// Matrix-vector product $y$-component.
    pub apy: Vec<f64>,
    /// Solution vector $x$-component.
    pub ux: Vec<f64>,
    /// Solution vector $y$-component.
    pub uy: Vec<f64>,
    /// Trust-region step buffer $x$-component.
    pub step_x: Vec<f64>,
    /// Trust-region step buffer $y$-component.
    pub step_y: Vec<f64>,
}

impl LaplacianMajorizerScratch {
    /// Allocates buffers sized for `num_nodes` vertices and `nnz` directed CSR edges.
    pub fn new(num_nodes: usize, nnz: usize) -> Self {
        let mut s = Self::default();
        s.ensure_len(num_nodes, nnz);
        s
    }

    /// Resizes node-length solver work vectors used inside SpMV loops without touching
    /// caller-borrowed edge-weight or diagonal slices.
    pub(super) fn ensure_len_spmv_work(&mut self, n: usize) {
        for buf in [
            &mut self.diag_tot,
            &mut self.inv_d,
            &mut self.rx,
            &mut self.ry,
            &mut self.px,
            &mut self.py,
            &mut self.zx,
            &mut self.zy,
            &mut self.apx,
            &mut self.apy,
            &mut self.ux,
            &mut self.uy,
        ] {
            if buf.len() != n {
                buf.resize(n, 0.0);
            }
        }
    }

    /// Resizes buffers in place without reallocating when capacities already suffice.
    pub fn ensure_len(&mut self, n: usize, nnz: usize) {
        if self.edge_w_lap.len() != nnz {
            self.edge_w_lap.resize(nnz, 0.0);
        }
        for buf in [
            &mut self.diag_lap,
            &mut self.damp_diag,
            &mut self.diag_tot,
            &mut self.inv_d,
            &mut self.rx,
            &mut self.ry,
            &mut self.px,
            &mut self.py,
            &mut self.zx,
            &mut self.zy,
            &mut self.apx,
            &mut self.apy,
            &mut self.ux,
            &mut self.uy,
            &mut self.step_x,
            &mut self.step_y,
        ] {
            if buf.len() != n {
                buf.resize(n, 0.0);
            }
        }
    }

    pub(super) fn ensure_len_backing(&mut self, n: usize, backing: &TsNetAffinityBacking) {
        match backing {
            TsNetAffinityBacking::WeightedCsr { indices, .. } => {
                self.ensure_len(n, indices.len());
                self.edge_w_lap_2hop.clear();
                self.edge_w_lap_bridge.clear();
            }
            TsNetAffinityBacking::Factorized12Hop(aff) => {
                self.ensure_len(n, aff.num_undirected_1hop());
            }
        }
    }
}

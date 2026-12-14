use egraph_core::{
    CoreResult, DeterministicRng, EuclideanLayout, ForceBufferMut, ForceBufferRef, Layout2d,
    Layout3d, LayoutNd, LayoutStorage, Scalar, SolverStatus,
};

use crate::backends::{BarnesHut, Exact, IbFft};

use super::config::{FieldFftStats, TFdpConfig};
use super::t_fdp_step::{
    TFdp2dWorkspace, TFdpNdWorkspace, step_2d, step_nd, validate_2d, validate_nd,
};
use super::t_fdp_step3d::{TFdp3dWorkspace, step_3d, validate_3d};

/// Borrowed CSR and attraction parameters passed to [`TFdpStepKernels::compute_attraction`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct TFdpAttractionParams<'a> {
    /// CSR row pointer slice (`len == num_nodes + 1`).
    pub indptr: &'a [u32],
    /// CSR neighbor index slice (`len == nnz`).
    pub indices: &'a [u32],
    /// CSR positive attraction edge weights (`len == nnz`).
    pub edge_weights: &'a [f32],
    /// Inverse-square attraction scale $1 / \alpha^2$.
    pub inv_alpha_sq: f64,
}

/// Borrowed force buffers and integration parameters passed to [`TFdpStepKernels::apply_update`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct TFdpUpdateParams<'a> {
    /// Attractive force buffer view (`len == num_nodes`).
    pub attr_forces: ForceBufferRef<'a>,
    /// Repulsive force buffer view (`len == num_nodes`).
    pub rep_forces: ForceBufferRef<'a>,
    /// Effective repulsion scale $\rho(t) \cdot \mathrm{rep\_scale}$.
    pub rho: f64,
    /// Active iteration learning rate.
    pub step_lr: f64,
    /// Heavy-ball momentum coefficient $\beta \in [0, 1)$.
    pub momentum: f64,
    /// Per-vertex maximum displacement norm clamp.
    pub max_step: f64,
}

/// Open pluggable repulsion backend trait for [`TFdpSolver`](super::TFdpSolver).
pub trait TFdpRepulsion<L: LayoutStorage + ?Sized> {
    /// Per-solver mutable workspace state owned exclusively by this backend.
    type State;

    /// Validates backend parameters before solver construction.
    fn validate(&self) -> CoreResult<()>;

    /// Allocates backend-specific workspace state for `num_nodes` vertices.
    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State>;

    /// Evaluates unnormalized Student-$t$ repulsion forces
    /// $\sum_{j \neq i} (x_i - x_j) / (1 + d_{ij}^2)^\gamma$ into `rep_out`
    /// (native SoA or row-major interleaved view).
    fn compute_repulsion(
        &self,
        state: &mut Self::State,
        layout: &L,
        gamma: f64,
        rep_out: ForceBufferMut<'_>,
    ) -> CoreResult<()>;

    /// Returns telemetry counters from the most recent `IbFft` step, if applicable.
    #[inline]
    fn last_fft_stats<'a>(&self, _state: &'a Self::State) -> Option<&'a FieldFftStats> {
        None
    }

    /// Returns the cumulative number of `fft_2d` calls executed across all steps.
    #[inline]
    fn total_fft_2d_calls(&self, _state: &Self::State) -> u64 {
        0
    }
}

/// Open attraction and momentum-update kernel trait for [`TFdpSolver`](super::TFdpSolver).
pub trait TFdpStepKernels<L: LayoutStorage + ?Sized> {
    /// Per-solver mutable scratch state owned by these step kernels.
    type State;

    /// Validates kernel configuration before solver construction.
    fn validate(&self) -> CoreResult<()>;

    /// Allocates kernel-specific workspace state for `num_nodes` vertices.
    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State>;

    /// Evaluates attractive forces from `params` into `attr_out`.
    fn compute_attraction(
        &self,
        state: &mut Self::State,
        layout: &L,
        params: &TFdpAttractionParams<'_>,
        attr_out: ForceBufferMut<'_>,
    ) -> CoreResult<()>;

    /// Updates `vel`, coordinates, and zero-mean centering on `layout` using `params`.
    fn apply_update(
        &self,
        state: &mut Self::State,
        layout: &mut L,
        vel: ForceBufferMut<'_>,
        params: &TFdpUpdateParams<'_>,
    ) -> CoreResult<()>;
}

/// Default pure-Rust `t-FDP` attraction and momentum-update step kernels.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct BasicTFdpKernels;

impl BasicTFdpKernels {
    /// Creates a new [`BasicTFdpKernels`].
    #[inline]
    pub fn new() -> Self {
        Self
    }
}

/// Space-independent core state shared across all [`TFdpSolver`](super::TFdpSolver) targets.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct TFdpCore {
    pub(super) config: TFdpConfig,
    pub(super) rep_scale: f64,
    pub(super) num_nodes: usize,
    pub(super) indptr: Vec<u32>,
    pub(super) indices: Vec<u32>,
    pub(super) edge_weights: Vec<f32>,
    pub(super) rng: DeterministicRng,
    pub(super) iteration: usize,
    pub(super) total_iterations: usize,
    pub(super) status: SolverStatus,
}

impl TFdpCore {
    #[inline]
    pub(super) fn current_rho(&self) -> f64 {
        let progress = if self.total_iterations <= 1 {
            if self.iteration >= self.total_iterations {
                1.0
            } else {
                0.0
            }
        } else {
            (self.iteration as f64) / ((self.total_iterations - 1) as f64)
        };
        self.config.rho.evaluate(progress)
    }
}

#[derive(Debug, Clone)]
pub(super) enum TFdpSpaceKind {
    Euclidean2d(TFdp2dWorkspace),
    Euclidean3d(TFdp3dWorkspace),
    EuclideanNd(TFdpNdWorkspace),
}

/// Opaque per-space attraction/velocity/force scratch workspace for [`TFdpSolver`](super::TFdpSolver).
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct TFdpWorkspace(pub(super) TFdpSpaceKind);

impl TFdpWorkspace {
    #[cfg(test)]
    pub(super) fn capacities(&self) -> (usize, usize, usize, usize) {
        match &self.0 {
            TFdpSpaceKind::Euclidean2d(w) => (
                w.attr_x.capacity(),
                w.vel_x.capacity(),
                w.attr_y.capacity(),
                w.rep_x.capacity(),
            ),
            TFdpSpaceKind::Euclidean3d(w) => (
                w.attr_x.capacity(),
                w.vel_x.capacity(),
                w.attr_y.capacity(),
                w.rep_x.capacity(),
            ),
            TFdpSpaceKind::EuclideanNd(w) => (
                w.attr.capacity(),
                w.vel.capacity(),
                w.rep.capacity(),
                w.rep.capacity(),
            ),
        }
    }
}

/// Associates each [`EuclideanLayout`] target with its default [`TFdpRepulsion`] backend
/// and [`TFdpStepKernels`].
pub trait DefaultTFdpBackend: EuclideanLayout {
    /// Default repulsion backend used when `R` is omitted on [`TFdpSolver`](super::TFdpSolver).
    type Backend: TFdpRepulsion<Self>;
    /// Default step kernels used when `K` is omitted on [`TFdpSolver`](super::TFdpSolver).
    type StepKernels: TFdpStepKernels<Self>;

    #[doc(hidden)]
    fn init_tfdp_workspace(num_nodes: usize) -> TFdpWorkspace
    where
        Self: Sized;

    #[doc(hidden)]
    fn validate_tfdp_target(&self, core: &TFdpCore, ws: &TFdpWorkspace) -> CoreResult<()>;

    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    fn step_tfdp_target<R: TFdpRepulsion<Self>, K: TFdpStepKernels<Self>>(
        &mut self,
        core: &mut TFdpCore,
        ws: &mut TFdpWorkspace,
        backend: &R,
        backend_state: &mut R::State,
        kernels: &K,
        kernel_state: &mut K::State,
    ) -> CoreResult<()>;
}

impl<S: Scalar> DefaultTFdpBackend for Layout2d<S> {
    type Backend = IbFft;
    type StepKernels = BasicTFdpKernels;

    #[inline]
    fn init_tfdp_workspace(num_nodes: usize) -> TFdpWorkspace {
        TFdpWorkspace(TFdpSpaceKind::Euclidean2d(TFdp2dWorkspace::new(num_nodes)))
    }

    #[inline]
    fn validate_tfdp_target(&self, core: &TFdpCore, _ws: &TFdpWorkspace) -> CoreResult<()> {
        validate_2d(core, self)
    }

    #[inline]
    fn step_tfdp_target<R: TFdpRepulsion<Self>, K: TFdpStepKernels<Self>>(
        &mut self,
        core: &mut TFdpCore,
        ws: &mut TFdpWorkspace,
        backend: &R,
        backend_state: &mut R::State,
        kernels: &K,
        kernel_state: &mut K::State,
    ) -> CoreResult<()> {
        step_2d(
            self,
            core,
            ws,
            backend,
            backend_state,
            kernels,
            kernel_state,
        )
    }
}

impl<S: Scalar> DefaultTFdpBackend for Layout3d<S> {
    type Backend = BarnesHut;
    type StepKernels = BasicTFdpKernels;

    #[inline]
    fn init_tfdp_workspace(num_nodes: usize) -> TFdpWorkspace {
        TFdpWorkspace(TFdpSpaceKind::Euclidean3d(TFdp3dWorkspace::new(num_nodes)))
    }

    #[inline]
    fn validate_tfdp_target(&self, core: &TFdpCore, _ws: &TFdpWorkspace) -> CoreResult<()> {
        validate_3d(core, self)
    }

    #[inline]
    fn step_tfdp_target<R: TFdpRepulsion<Self>, K: TFdpStepKernels<Self>>(
        &mut self,
        core: &mut TFdpCore,
        ws: &mut TFdpWorkspace,
        backend: &R,
        backend_state: &mut R::State,
        kernels: &K,
        kernel_state: &mut K::State,
    ) -> CoreResult<()> {
        step_3d(
            self,
            core,
            ws,
            backend,
            backend_state,
            kernels,
            kernel_state,
        )
    }
}

impl<S: Scalar> DefaultTFdpBackend for LayoutNd<S> {
    type Backend = Exact;
    type StepKernels = BasicTFdpKernels;

    #[inline]
    fn init_tfdp_workspace(_num_nodes: usize) -> TFdpWorkspace {
        TFdpWorkspace(TFdpSpaceKind::EuclideanNd(TFdpNdWorkspace::new()))
    }

    #[inline]
    fn validate_tfdp_target(&self, core: &TFdpCore, ws: &TFdpWorkspace) -> CoreResult<()> {
        validate_nd(core, ws, self)
    }

    #[inline]
    fn step_tfdp_target<R: TFdpRepulsion<Self>, K: TFdpStepKernels<Self>>(
        &mut self,
        core: &mut TFdpCore,
        ws: &mut TFdpWorkspace,
        backend: &R,
        backend_state: &mut R::State,
        kernels: &K,
        kernel_state: &mut K::State,
    ) -> CoreResult<()> {
        step_nd(
            self,
            core,
            ws,
            backend,
            backend_state,
            kernels,
            kernel_state,
        )
    }
}

use egraph_core::{
    CoreResult, DeterministicRng, EuclideanLayout, ForceBufferMut, ForceBufferRef, Layout2d,
    LayoutStorage, Scalar, SolverStatus,
};

use crate::backends::IbFft;

use super::config::FieldFftStats;
use super::ib_umap_config::IbUmapConfig;
use super::ib_umap_step::{IbUmap2dWorkspace, step_2d, validate_2d};

/// Borrowed CSR and curve parameters passed to [`IbUmapStepKernels::compute_attraction`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct IbUmapAttractionParams<'a> {
    /// CSR row pointer slice (`len == num_nodes + 1`).
    pub indptr: &'a [u32],
    /// CSR neighbor index slice (`len == nnz`).
    pub indices: &'a [u32],
    /// CSR positive attraction edge weights (`len == nnz`).
    pub edge_weights: &'a [f32],
    /// Resolved UMAP curve parameter `a > 0`.
    pub a: f64,
    /// Resolved UMAP curve parameter `b > 0`.
    pub b: f64,
    /// Multiplier applied to attractive forces (`1.0` by default, or `inv_median_row_sum` when
    /// `normalize_attraction_by_median_row_sum` is enabled).
    pub attr_scale: f64,
    /// Minimum squared-distance clamp floor inside attraction force evaluation.
    pub min_dist_sq_clamp: f64,
}

/// Borrowed force buffers and step parameters passed to [`IbUmapStepKernels::apply_update`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct IbUmapUpdateParams<'a> {
    /// Attractive force buffer view (`len == num_nodes`).
    pub attr_forces: ForceBufferRef<'a>,
    /// Repulsive force buffer view (`len == num_nodes`).
    pub rep_forces: ForceBufferRef<'a>,
    /// Per-vertex hub damping factors $\eta_i$ (`len == num_nodes`).
    pub hub_eta: &'a [f64],
    /// Active iteration learning rate $\alpha_t$.
    pub alpha_t: f64,
    /// Active per-vertex displacement clip threshold $\tau_t = \tau_{\mathrm{scale}} \alpha_t$.
    pub tau_t: f64,
    /// Repulsion normalization factor (`1.0 / num_nodes`).
    pub inv_n: f64,
}

/// Open pluggable repulsion backend trait for [`IbUmapSolver`](super::IbUmapSolver).
pub trait IbUmapRepulsion<L: LayoutStorage + ?Sized> {
    /// Per-solver mutable workspace state owned exclusively by this backend.
    type State;

    /// Validates backend parameters before solver construction.
    fn validate(&self) -> CoreResult<()>;

    /// Allocates backend-specific workspace state for `num_nodes` vertices.
    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State>;

    /// Evaluates UMAP field repulsion forces
    /// $2 b c_K \sum_{j \neq i} (x_i - x_j) / ((\varepsilon + d_{ij}^2)(1 + a d_{ij}^{2b}))$
    /// into `rep_out` (native SoA or row-major interleaved view), where $\varepsilon$ is
    /// `repulsive_eps > 0`.
    #[allow(clippy::too_many_arguments)]
    fn compute_repulsion(
        &self,
        state: &mut Self::State,
        layout: &L,
        a: f64,
        b: f64,
        c_k: f64,
        repulsive_eps: f64,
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

/// Open attraction and coordinate-update kernel trait for [`IbUmapSolver`](super::IbUmapSolver).
pub trait IbUmapStepKernels<L: LayoutStorage + ?Sized> {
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
        params: &IbUmapAttractionParams<'_>,
        attr_out: ForceBufferMut<'_>,
    ) -> CoreResult<()>;

    /// Applies coordinate updates and mean centering to `layout` using `params`.
    fn apply_update(
        &self,
        state: &mut Self::State,
        layout: &mut L,
        params: &IbUmapUpdateParams<'_>,
    ) -> CoreResult<()>;
}

/// Default pure-Rust `ibUMAP` attraction and coordinate-update step kernels.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct BasicIbUmapKernels;

impl BasicIbUmapKernels {
    /// Creates a new [`BasicIbUmapKernels`].
    #[inline]
    pub fn new() -> Self {
        Self
    }
}

/// Space-independent core state shared across all [`IbUmapSolver`](super::IbUmapSolver) targets.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct IbUmapCore {
    pub(super) config: IbUmapConfig,
    pub(super) a: f64,
    pub(super) b: f64,
    pub(super) num_nodes: usize,
    pub(super) indptr: Vec<u32>,
    pub(super) indices: Vec<u32>,
    pub(super) edge_weights: Vec<f32>,
    pub(super) hub_eta: Vec<f64>,
    pub(super) inv_median_row_sum: f64,
    pub(super) rng: DeterministicRng,
    pub(super) iteration: usize,
    pub(super) total_iterations: usize,
    pub(super) status: SolverStatus,
}

#[derive(Debug, Clone)]
pub(super) enum IbUmapSpaceKind {
    Euclidean2d(IbUmap2dWorkspace),
}

/// Opaque per-space attraction/coordinate/force scratch workspace for
/// [`IbUmapSolver`](super::IbUmapSolver).
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct IbUmapWorkspace(pub(super) IbUmapSpaceKind);

/// Associates each supported [`EuclideanLayout`] target with its default
/// [`IbUmapRepulsion`] backend and [`IbUmapStepKernels`].
pub trait DefaultIbUmapBackend: EuclideanLayout {
    /// Default repulsion backend used when `R` is omitted on [`IbUmapSolver`](super::IbUmapSolver).
    type Backend: IbUmapRepulsion<Self>;
    /// Default step kernels used when `K` is omitted on [`IbUmapSolver`](super::IbUmapSolver).
    type StepKernels: IbUmapStepKernels<Self>;

    #[doc(hidden)]
    fn init_ib_umap_workspace(num_nodes: usize) -> IbUmapWorkspace
    where
        Self: Sized;

    #[doc(hidden)]
    fn validate_ib_umap_target(&self, core: &IbUmapCore, ws: &IbUmapWorkspace) -> CoreResult<()>;

    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    fn step_ib_umap_target<R: IbUmapRepulsion<Self>, K: IbUmapStepKernels<Self>>(
        &mut self,
        core: &mut IbUmapCore,
        ws: &mut IbUmapWorkspace,
        backend: &R,
        backend_state: &mut R::State,
        kernels: &K,
        kernel_state: &mut K::State,
    ) -> CoreResult<()>;
}

impl<S: Scalar> DefaultIbUmapBackend for Layout2d<S> {
    type Backend = IbFft;
    type StepKernels = BasicIbUmapKernels;

    #[inline]
    fn init_ib_umap_workspace(num_nodes: usize) -> IbUmapWorkspace {
        IbUmapWorkspace(IbUmapSpaceKind::Euclidean2d(IbUmap2dWorkspace::new(
            num_nodes,
        )))
    }

    #[inline]
    fn validate_ib_umap_target(&self, core: &IbUmapCore, _ws: &IbUmapWorkspace) -> CoreResult<()> {
        validate_2d(core, self)
    }

    #[inline]
    fn step_ib_umap_target<R: IbUmapRepulsion<Self>, K: IbUmapStepKernels<Self>>(
        &mut self,
        core: &mut IbUmapCore,
        ws: &mut IbUmapWorkspace,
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

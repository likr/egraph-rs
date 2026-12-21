use egraph_core::{CoreResult, ForceBufferMut, LayoutStorage};
use egraph_spatial_fft::{EntropyKernel, FieldRepulsionKernel, FitFieldStats, IbFftConfig};

use super::metric_anchor::UnifiedMetricAnchor;
pub use super::repulsion_params::{
    TsNetAttractionGraph, TsNetAttractionParams, TsNetKernelInit, TsNetUpdateParams,
};
#[doc(hidden)]
pub use super::space::TsNetCore;
pub use super::space_backend::DefaultTsNetBackend;
pub(super) use super::space_backend::TsNetSpaceKind;
#[doc(hidden)]
pub use super::space_backend::TsNetWorkspace;

/// Open pluggable repulsion backend trait for [`TsNetSolver`](super::TsNetSolver).
///
/// External crates (such as custom surface or manifold layout modules) can implement
/// `TsNetRepulsion<MyLayout>` for custom accelerators (e.g., geodesic Barnes-Hut or multi-threaded
/// evaluation) without modifying `egraph-layout-neighbor`.
pub trait TsNetRepulsion<L: LayoutStorage + ?Sized> {
    /// Per-solver mutable workspace state owned exclusively by this backend.
    type State;

    /// Validates backend parameters before solver construction.
    fn validate(&self) -> CoreResult<()>;

    /// Allocates backend-specific workspace state for `num_nodes` vertices.
    fn init_state(
        &self,
        num_nodes: usize,
        epsilon_r: f64,
        any_entropy: bool,
        init_entropy: bool,
        entropy_kernel: EntropyKernel,
    ) -> CoreResult<Self::State>;

    /// Notifies the backend when entering an optimization stage whose `compute_entropy` or
    /// `entropy_kernel` configuration may have changed.
    #[inline]
    fn on_stage_enter(
        &self,
        _state: &mut Self::State,
        _epsilon_r: f64,
        _compute_entropy: bool,
        _entropy_kernel: EntropyKernel,
    ) -> CoreResult<()> {
        Ok(())
    }

    /// Returns whether this backend supports evaluating the given [`FieldRepulsionKernel`].
    ///
    /// Defaults to `matches!(kernel, FieldRepulsionKernel::Cauchy)`.
    #[inline]
    fn supports_repulsion_kernel(&self, kernel: FieldRepulsionKernel) -> bool {
        matches!(kernel, FieldRepulsionKernel::Cauchy)
    }

    /// Returns whether this backend supports evaluating the given [`EntropyKernel`].
    ///
    /// Defaults to `matches!(kernel, EntropyKernel::InverseDistanceLinear)`.
    #[inline]
    fn supports_entropy_kernel(&self, kernel: EntropyKernel) -> bool {
        matches!(kernel, EntropyKernel::InverseDistanceLinear)
    }

    /// Evaluates KL repulsion into `rep_out` and (when `compute_entropy` is true) unnormalized
    /// entropy repulsion into `ent_out` in native SoA or row-major interleaved layout.
    #[allow(clippy::too_many_arguments)]
    fn evaluate_repulsion(
        &self,
        state: &mut Self::State,
        layout: &L,
        kernel: FieldRepulsionKernel,
        entropy_kernel: EntropyKernel,
        epsilon_r: f64,
        compute_entropy: bool,
        rep_out: ForceBufferMut<'_>,
        ent_out: ForceBufferMut<'_>,
    ) -> CoreResult<()>;

    /// Returns telemetry counters from the most recent FFT field evaluation, if applicable.
    #[inline]
    fn last_fft_stats<'a>(&self, _state: &'a Self::State) -> Option<&'a FitFieldStats> {
        None
    }

    /// Returns the cumulative number of `fft_2d` calls executed across all steps.
    #[inline]
    fn total_fft_2d_calls(&self, _state: &Self::State) -> u64 {
        0
    }

    /// Returns the cumulative number of full repulsion field evaluations executed across all steps.
    #[inline]
    fn total_repulsion_refreshes(&self, _state: &Self::State) -> u64 {
        0
    }

    /// Returns the most recently evaluated repulsion virial $V_Q(1) = 1 - Z_2 / Z$, if supported
    /// and available from a prior evaluation.
    #[inline]
    fn last_virial_q(&self, _state: &Self::State) -> Option<f64> {
        None
    }

    /// Returns the most recently evaluated per-vertex repulsive potential $\phi_{1,i}$, if available.
    #[inline]
    fn last_phi_1<'a>(&self, _state: &'a Self::State) -> Option<&'a [f64]> {
        None
    }

    /// Returns the most recently evaluated global repulsive partition sum $Z$, if available.
    #[inline]
    fn last_total_z(&self, _state: &Self::State) -> Option<f64> {
        None
    }

    /// Returns the grid cell spacing $h_{\max} = \max(h_x, h_y)$ from the most recent FFT
    /// evaluation, if applicable.
    #[inline]
    fn last_grid_h_max(&self, _state: &Self::State) -> Option<f64> {
        None
    }

    /// Returns the backend's [`IbFftConfig`] for 1D Parseval virial scale initialization, if any.
    #[inline]
    fn virial_ibfft_config(&self) -> Option<IbFftConfig> {
        None
    }

    /// Validates optional late-stage polish compatibility upfront before solver construction.
    #[inline]
    fn validate_polish_config(
        &self,
        _polish: &super::scale_polish::ScaleNormalizedPolishConfig,
    ) -> CoreResult<()> {
        Ok(())
    }

    /// Notifies the backend when entering late-stage scale-normalized $(b, \gamma)$ polish.
    #[inline]
    fn on_polish_enter(&self, _state: &mut Self::State, _gamma_end: f64) -> CoreResult<()> {
        Ok(())
    }
}

/// Open attraction, metric-anchor, and momentum-update step-kernel trait for
/// [`TsNetSolver`](super::TsNetSolver).
pub trait TsNetStepKernels<L: LayoutStorage + ?Sized> {
    /// Per-solver mutable scratch state owned by these step kernels.
    type State;

    /// Validates kernel configuration before solver construction.
    fn validate(&self) -> CoreResult<()>;

    /// Allocates kernel-specific workspace state for `num_nodes` vertices.
    fn init_state(&self, num_nodes: usize, params: &TsNetKernelInit<'_>)
    -> CoreResult<Self::State>;

    /// Returns whether these kernels support entering BFS-locality node-permuted order in
    /// multi-step 2D runs (`false` by default).
    #[inline]
    fn supports_2d_node_permutation(&self) -> bool {
        false
    }

    /// Evaluates attractive forces from `params` into `attr_out`.
    fn compute_attraction(
        &self,
        state: &mut Self::State,
        layout: &L,
        params: &TsNetAttractionParams<'_>,
        attr_out: ForceBufferMut<'_>,
    ) -> CoreResult<()>;

    /// Evaluates persistent metric skeleton anchor forces from `params` into `met_out`.
    fn compute_metric_anchor(
        &self,
        state: &mut Self::State,
        layout: &L,
        params: &TsNetMetricAnchorParams<'_>,
        met_out: ForceBufferMut<'_>,
    ) -> CoreResult<()>;

    /// Updates velocity `vel`, adaptive `gains`, coordinates, and centering on `layout`.
    fn apply_update(
        &self,
        state: &mut Self::State,
        layout: &mut L,
        vel: ForceBufferMut<'_>,
        gains: ForceBufferMut<'_>,
        params: &TsNetUpdateParams<'_>,
    ) -> CoreResult<()>;
}

/// Default pure-Rust `tsNET` attraction, metric-anchor, and momentum-update step kernels for
/// built-in layout spaces (`Layout2d`, `Layout3d`, `LayoutNd`, `ManifoldLayout2d`).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct BasicTsNetKernels;

impl BasicTsNetKernels {
    /// Creates a new [`BasicTsNetKernels`].
    #[inline]
    pub fn new() -> Self {
        Self
    }
}

/// Generic pure-Rust `tsNET` step kernels for arbitrary external
/// [`RiemannianLayout`](egraph_core::RiemannianLayout) targets.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct RiemannianTsNetKernels;

impl RiemannianTsNetKernels {
    /// Creates a new [`RiemannianTsNetKernels`].
    #[inline]
    pub fn new() -> Self {
        Self
    }
}

/// Borrowed metric skeleton anchor state passed to [`TsNetStepKernels::compute_metric_anchor`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct TsNetMetricAnchorParams<'a> {
    /// Persistent scale-aligned global metric skeleton anchor.
    pub anchor: &'a UnifiedMetricAnchor,
    /// Number of vertices (`anchor.num_nodes()`).
    pub num_nodes: usize,
    /// Selected anchor pivot indices (`len == h`).
    pub pivots: &'a [u32],
    /// Flat pivot-major (`h * num_nodes`) ideal distances (`<= 0.0` inactive).
    pub piv_dists_f32: &'a [f32],
    /// Flat pivot-major (`h * num_nodes`) normalized anchor weights.
    pub weights: &'a [f32],
    /// Current dynamic least-squares scale $\alpha^*$.
    pub scale_alpha: f64,
    /// Softening constant $\epsilon > 0$.
    pub soft_eps: f64,
    /// Whether to zero-mean-center `met_out` (`true` for Euclidean spaces,
    /// `false` for non-Euclidean manifolds).
    pub zero_mean: bool,
}

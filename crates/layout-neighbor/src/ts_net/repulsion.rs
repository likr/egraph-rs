use egraph_core::{CoreError, CoreResult, LayoutStorage};
use egraph_spatial_fft::{EntropyKernel, FieldRepulsionKernel, FitFieldStats};

use super::metric_anchor::UnifiedMetricAnchor;
pub use super::repulsion_params::{
    TsNetAttractionGraph, TsNetAttractionParams, TsNetForceLayout, TsNetRepulsion2dView,
    TsNetUpdateParams,
};
pub use super::space::DefaultTsNetBackend;
pub(super) use super::space::TsNetSpaceKind;
#[doc(hidden)]
pub use super::space::{TsNetCore, TsNetWorkspace};

/// Open pluggable repulsion backend trait for [`TsNetSolver`](super::TsNetSolver).
///
/// External crates (such as custom surface or manifold layout modules) can implement
/// `TsNetRepulsion<MyLayout>` for custom accelerators (e.g., geodesic Barnes-Hut or multi-threaded
/// attraction/update hooks) without modifying `egraph-layout-neighbor`.
pub trait TsNetRepulsion<L: LayoutStorage + ?Sized> {
    /// Per-solver mutable workspace state owned exclusively by this backend.
    type State;

    /// Validates backend parameters before solver construction.
    fn validate_config(&self) -> CoreResult<()>;

    /// Allocates backend-specific workspace state for `num_nodes` vertices.
    fn init_state(
        &self,
        num_nodes: usize,
        epsilon_r: f64,
        any_entropy: bool,
        init_entropy: bool,
    ) -> CoreResult<Self::State>;

    /// Allocates backend-specific workspace state for `num_nodes` vertices with explicit
    /// entropy kernel override and kernel FFT cache tolerance configuration.
    #[doc(hidden)]
    #[inline]
    fn init_state_with_config(
        &self,
        num_nodes: usize,
        epsilon_r: f64,
        any_entropy: bool,
        init_entropy: bool,
        _entropy_kernel: Option<EntropyKernel>,
        _kernel_cache_tolerance: f64,
    ) -> CoreResult<Self::State> {
        self.init_state(num_nodes, epsilon_r, any_entropy, init_entropy)
    }

    /// Notifies the backend when entering an optimization stage whose `compute_entropy` flag
    /// may have changed.
    #[inline]
    fn on_stage_enter(
        &self,
        _state: &mut Self::State,
        _epsilon_r: f64,
        _compute_entropy: bool,
    ) -> CoreResult<()> {
        Ok(())
    }

    /// Notifies the backend when entering an optimization stage with explicit entropy kernel
    /// override and kernel cache tolerance configuration.
    #[doc(hidden)]
    #[inline]
    fn on_stage_enter_with_kernels(
        &self,
        state: &mut Self::State,
        epsilon_r: f64,
        compute_entropy: bool,
        _entropy_kernel: Option<EntropyKernel>,
        _kernel_cache_tolerance: f64,
    ) -> CoreResult<()> {
        self.on_stage_enter(state, epsilon_r, compute_entropy)
    }

    /// Returns whether built-in attraction/update loops apply without calling legacy interleaved
    /// custom hooks (skipping any SoA <-> AoS conversion in 2D).
    #[doc(hidden)]
    #[inline]
    fn has_builtin_step_kernels(&self) -> bool {
        false
    }

    /// Resolves the backend's default [`EntropyKernel`] when `TsNetConfig::entropy_kernel` is `None`.
    #[doc(hidden)]
    #[inline]
    fn default_entropy_kernel_for_state(&self, _state: &Self::State) -> EntropyKernel {
        EntropyKernel::InverseDistanceLinear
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

    /// Evaluates KL repulsion $(1/Z) \sum_{j \neq i} (x_i - x_j) / (1 + d_{ij}^2)^2$ into
    /// `rep_forces` and (when `compute_entropy` is true) unnormalized entropy repulsion
    /// $\sum_{j \neq i} (x_i - x_j) / (d_{ij} (d_{ij} + \varepsilon_r))$ into `ent_forces`.
    ///
    /// Both slices are row-major with length `layout.len() * tangent_dim`.
    fn compute_repulsion(
        &self,
        state: &mut Self::State,
        layout: &L,
        epsilon_r: f64,
        compute_entropy: bool,
        rep_forces: &mut [f64],
        ent_forces: &mut [f64],
    ) -> CoreResult<()>;

    /// Evaluates KL repulsion using an explicit [`FieldRepulsionKernel`] and (when
    /// `compute_entropy` is true) unnormalized entropy repulsion.
    ///
    /// Default implementation delegates [`FieldRepulsionKernel::Cauchy`] to
    /// [`compute_repulsion`](Self::compute_repulsion) and returns [`CoreError::UnsupportedOperation`]
    /// for other kernels.
    #[allow(clippy::too_many_arguments)]
    fn compute_repulsion_with_kernel(
        &self,
        state: &mut Self::State,
        layout: &L,
        kernel: FieldRepulsionKernel,
        epsilon_r: f64,
        compute_entropy: bool,
        rep_forces: &mut [f64],
        ent_forces: &mut [f64],
    ) -> CoreResult<()> {
        match kernel {
            FieldRepulsionKernel::Cauchy => self.compute_repulsion(
                state,
                layout,
                epsilon_r,
                compute_entropy,
                rep_forces,
                ent_forces,
            ),
            other => Err(CoreError::unsupported(format!(
                "TsNet repulsion backend does not support kernel {other:?}"
            ))),
        }
    }

    /// Evaluates KL repulsion using an explicit [`FieldRepulsionKernel`] and (when
    /// `compute_entropy` is true) entropy repulsion using an explicit [`EntropyKernel`].
    ///
    /// Default implementation delegates [`EntropyKernel::InverseDistanceLinear`] (or
    /// `compute_entropy == false`) to [`compute_repulsion_with_kernel`](Self::compute_repulsion_with_kernel)
    /// and returns [`CoreError::UnsupportedOperation`] for other entropy kernels.
    #[allow(clippy::too_many_arguments)]
    fn compute_repulsion_with_kernels(
        &self,
        state: &mut Self::State,
        layout: &L,
        kernel: FieldRepulsionKernel,
        entropy_kernel: EntropyKernel,
        epsilon_r: f64,
        compute_entropy: bool,
        rep_forces: &mut [f64],
        ent_forces: &mut [f64],
    ) -> CoreResult<()> {
        if !compute_entropy || matches!(entropy_kernel, EntropyKernel::InverseDistanceLinear) {
            return self.compute_repulsion_with_kernel(
                state,
                layout,
                kernel,
                epsilon_r,
                compute_entropy,
                rep_forces,
                ent_forces,
            );
        }
        Err(CoreError::unsupported(format!(
            "TsNet repulsion backend does not support entropy_kernel {entropy_kernel:?}"
        )))
    }

    /// Optional zero-copy planar 2D SoA repulsion hook returning borrowed slices into `state`.
    ///
    /// Returning `None` delegates to [`compute_repulsion_with_kernels`](Self::compute_repulsion_with_kernels).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn try_compute_repulsion_2d_soa<'a>(
        &self,
        _state: &'a mut Self::State,
        _layout: &L,
        _kernel: FieldRepulsionKernel,
        _entropy_kernel: EntropyKernel,
        _epsilon_r: f64,
        _compute_entropy: bool,
    ) -> Option<CoreResult<TsNetRepulsion2dView<'a>>> {
        None
    }

    /// Optional hook overriding the built-in single-threaded attraction kernel.
    ///
    /// Returning `None` delegates to the built-in single-threaded attraction loop.
    /// Returning `Some(Ok(()))` indicates `attr_forces` (row-major `layout.len() * tangent_dim`)
    /// has been populated; returning `Some(Err(e))` fails the step immediately without fallback.
    #[inline]
    fn try_compute_attraction(
        &self,
        _state: &mut Self::State,
        _layout: &L,
        _params: &TsNetAttractionParams<'_>,
        _attr_forces: &mut [f64],
    ) -> Option<CoreResult<()>> {
        None
    }

    /// Optional planar 2D SoA attraction hook writing directly into `(attr_x, attr_y)`.
    #[inline]
    fn try_compute_attraction_2d_soa(
        &self,
        _state: &mut Self::State,
        _layout: &L,
        _params: &TsNetAttractionParams<'_>,
        _attr_x: &mut [f64],
        _attr_y: &mut [f64],
    ) -> Option<CoreResult<()>> {
        None
    }

    /// Optional hook overriding the built-in single-threaded velocity update, coordinate
    /// integration, and mean-centering kernel.
    ///
    /// `vel` holds the persistent row-major velocity buffer (`len == layout.len() * tangent_dim`)
    /// updated in place. Returning `None` delegates to the built-in single-threaded update loop;
    /// returning `Some(Err(e))` fails the step immediately without fallback.
    #[inline]
    fn try_apply_update(
        &self,
        _state: &mut Self::State,
        _layout: &mut L,
        _vel: &mut [f64],
        _params: &TsNetUpdateParams<'_>,
    ) -> Option<CoreResult<()>> {
        None
    }

    /// Adaptive-gain-aware update hook receiving persistent per-coordinate `gains`.
    ///
    /// Default implementation delegates to [`try_apply_update`](Self::try_apply_update) and fails
    /// fast with [`CoreError::UnsupportedOperation`] if `params.adaptive_gains` is `true` so
    /// legacy hooks cannot silently ignore adaptive gains.
    fn try_apply_update_with_gains(
        &self,
        state: &mut Self::State,
        layout: &mut L,
        vel: &mut [f64],
        _gains: &mut [f64],
        params: &TsNetUpdateParams<'_>,
    ) -> Option<CoreResult<()>> {
        match self.try_apply_update(state, layout, vel, params) {
            None => None,
            Some(Ok(())) if params.adaptive_gains => Some(Err(CoreError::unsupported(
                "custom TsNetRepulsion::try_apply_update does not handle adaptive_gains; override try_apply_update_with_gains",
            ))),
            other => other,
        }
    }

    /// Optional planar 2D SoA velocity/gain update hook accepting `(vel_x, vel_y, gains_x, gains_y)`
    /// and [`TsNetForceLayout::Planar2d`] forces inside `params`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn try_apply_update_2d_soa(
        &self,
        _state: &mut Self::State,
        _layout: &mut L,
        _vel_x: &mut [f64],
        _vel_y: &mut [f64],
        _gains_x: &mut [f64],
        _gains_y: &mut [f64],
        _params: &TsNetUpdateParams<'_>,
    ) -> Option<CoreResult<()>> {
        None
    }

    /// Optional hook overriding the built-in metric skeleton anchor force evaluation.
    ///
    /// Returning `None` delegates to [`UnifiedMetricAnchor`].
    /// Returning `Some(Ok(()))` indicates `met_forces` (row-major `layout.len() * tangent_dim`)
    /// has been populated; returning `Some(Err(e))` fails the step immediately without fallback.
    #[inline]
    fn try_compute_metric_anchor(
        &self,
        _state: &mut Self::State,
        _layout: &L,
        _params: &TsNetMetricAnchorParams<'_>,
        _met_forces: &mut [f64],
    ) -> Option<CoreResult<()>> {
        None
    }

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
}

/// Borrowed metric skeleton anchor state passed to [`TsNetRepulsion::try_compute_metric_anchor`].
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
    /// Whether to zero-mean-center `met_forces` (`true` for Euclidean spaces,
    /// `false` for non-Euclidean manifolds).
    pub zero_mean: bool,
}

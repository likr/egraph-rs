use egraph_core::{CoreError, CoreResult, LayoutStorage};
use egraph_spatial_fft::{FieldRepulsionKernel, FitFieldStats};

use super::metric_anchor::UnifiedMetricAnchor;
pub use super::space::DefaultTsNetBackend;
pub(super) use super::space::TsNetSpaceKind;
#[doc(hidden)]
pub use super::space::{TsNetCore, TsNetWorkspace};

/// Borrowed CSR and stage parameters passed to [`TsNetRepulsion::try_compute_attraction`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct TsNetAttractionParams<'a> {
    /// CSR row pointer slice (`len == num_nodes + 1`).
    pub indptr: &'a [u32],
    /// CSR neighbor index slice (`len == nnz`).
    pub indices: &'a [u32],
    /// CSR symmetric joint probabilities (`len == nnz`).
    pub p_vals: &'a [f64],
    /// Optional per-edge 1-hop slack-tether weights (`len == nnz` when present).
    pub edge_tether: Option<&'a [f32]>,
    /// Active stage early exaggeration multiplier.
    pub exaggeration: f64,
    /// Kernel-matched attractive multiplier (`gamma` for `GeneralizedCauchy`, `1.0` otherwise).
    pub attr_gamma: f64,
    /// Active stage Pseudo-Huber coercive 1-hop attraction weight (`0.0` disables).
    pub coercive_1hop: f64,
    /// Active stage harmonic / slack-tether linear 1-hop spring weight (`0.0` disables).
    pub spring_1hop: f64,
    /// Active stage slack-tether deadzone radius $r_0 \ge 0$.
    pub spring_deadzone: f64,
}

/// Borrowed force buffers and integration parameters passed to [`TsNetRepulsion::try_apply_update`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct TsNetUpdateParams<'a> {
    /// Row-major attractive forces (`len == num_nodes * tangent_dim`).
    pub attr_forces: &'a [f64],
    /// Row-major KL repulsive forces (`len == num_nodes * tangent_dim`).
    pub rep_forces: &'a [f64],
    /// Row-major entropy repulsive forces (`len == num_nodes * tangent_dim` when active, else empty).
    pub ent_forces: &'a [f64],
    /// Optional row-major metric skeleton anchor forces (`len == num_nodes * tangent_dim` when active).
    pub metric_forces: Option<&'a [f64]>,
    /// Precomputed inverse Jacobi factors (`len == num_nodes` when `jacobi_precondition`, else empty).
    pub inv_jacobi: &'a [f64],
    /// Whether per-vertex Jacobi preconditioning is enabled.
    pub jacobi_precondition: bool,
    /// Whether entropy repulsion is active in the current stage.
    pub compute_entropy: bool,
    /// Active stage KL divergence weight.
    pub lambda_kl: f64,
    /// Active stage quadratic centering weight.
    pub lambda_c: f64,
    /// Active stage entropy repulsion weight.
    pub lambda_r: f64,
    /// Active stage persistent metric anchor weight.
    pub lambda_metric: f64,
    /// Effective step learning rate (after stage capping, Stage-1 warmup, and final-stage cosine annealing).
    pub effective_lr: f64,
    /// Momentum factor in `[0.0, 1.0)`.
    pub momentum: f64,
    /// Optional per-vertex step displacement norm ceiling `||v_i||_2 <= cap`.
    pub max_step_norm: Option<f64>,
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

    /// Returns whether this backend supports evaluating the given [`FieldRepulsionKernel`].
    ///
    /// Defaults to `matches!(kernel, FieldRepulsionKernel::Cauchy)`.
    #[inline]
    fn supports_repulsion_kernel(&self, kernel: FieldRepulsionKernel) -> bool {
        matches!(kernel, FieldRepulsionKernel::Cauchy)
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

    /// Optional hook overriding the built-in single-threaded CSR attraction kernel.
    ///
    /// Returning `None` delegates to the built-in single-threaded CSR attraction loop.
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

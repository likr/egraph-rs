use std::fmt;
use std::marker::PhantomData;

use egraph_core::{
    CoreError, CoreResult, IterativeSolver, Layout2d, RiemannianLayout, SolverStatus,
};
use egraph_neighborhood::SparseProbabilities;
use egraph_spatial_fft::FitFieldStats;

use super::config::{TsNetConfig, TsNetStage};
use super::metric_anchor::UnifiedMetricAnchor;
use super::repulsion::{
    DefaultTsNetBackend, TsNetCore, TsNetRepulsion, TsNetStepKernels, TsNetWorkspace,
};
use super::space::{TsNetAffinityBacking, TsNetAffinityIr};
use super::space_backend::TsNetSpaceKind;
use super::stage_affinities::stage_sparse_probabilities;

/// Cooperative, zero-allocation-per-step unified tsNET solver (`Kruiger et al., 2017`) with
/// FFT-accelerated repulsion (`Linderman et al., 2019`) implementing [`IterativeSolver`].
///
/// The repulsion backend `R` is bound at the type level via [`TsNetRepulsion<L>`], and the
/// attraction/metric-anchor/update step kernels `K` are bound orthogonally via
/// [`TsNetStepKernels<L>`], rejecting unsupported `(L, R)` or `(L, K)` combinations at compile
/// time:
/// - [`Layout2d`](egraph_core::Layout2d): [`Exact`](crate::Exact),
///   [`BarnesHut`](crate::BarnesHut), [`FitFft`](crate::FitFft),
///   [`LinearFft`](crate::LinearFft) (default), and
///   [`TsNetBackend2d`](crate::TsNetBackend2d), with [`BasicTsNetKernels`](crate::BasicTsNetKernels).
/// - [`Layout3d`](egraph_core::Layout3d): [`Exact`](crate::Exact),
///   [`BarnesHut`](crate::BarnesHut) (default), and
///   [`TsNetBackend3d`](crate::TsNetBackend3d), with [`BasicTsNetKernels`](crate::BasicTsNetKernels).
/// - [`LayoutNd`](egraph_core::LayoutNd) / [`ManifoldLayout2d`](egraph_core::ManifoldLayout2d):
///   [`Exact`](crate::Exact) and [`BasicTsNetKernels`](crate::BasicTsNetKernels) (default).
/// - External [`RiemannianLayout`] targets (e.g., surface layouts): [`Exact`](crate::Exact) and
///   [`RiemannianTsNetKernels`](crate::RiemannianTsNetKernels) or custom external implementations.
///
/// # Compile-time Space/Backend Guards
///
/// Unsupported `(L, R)` pairs fail to compile:
///
/// ```compile_fail
/// use egraph_core::{Graph, Layout3d};
/// use egraph_layout_neighbor::{FitFft, TsNetConfig, TsNetSolver};
///
/// let g = Graph::<()>::from_unweighted_edges(2, &[(0, 1)], false, false).unwrap();
/// let _ = TsNetSolver::<Layout3d<f64>, FitFft>::new(&g, TsNetConfig::pure_2hop());
/// ```
///
/// ```compile_fail
/// use egraph_core::{Graph, Layout3d};
/// use egraph_layout_neighbor::{LinearFft, TsNetConfig, TsNetSolver};
///
/// let g = Graph::<()>::from_unweighted_edges(2, &[(0, 1)], false, false).unwrap();
/// let _ = TsNetSolver::<Layout3d<f64>, LinearFft>::new(&g, TsNetConfig::pure_2hop());
/// ```
///
/// ```compile_fail
/// use egraph_core::{Graph, LayoutNd};
/// use egraph_layout_neighbor::{BarnesHut, TsNetConfig, TsNetSolver};
///
/// let g = Graph::<()>::from_unweighted_edges(2, &[(0, 1)], false, false).unwrap();
/// let _ = TsNetSolver::<LayoutNd<f64>, BarnesHut>::new(&g, TsNetConfig::pure_2hop());
/// ```
///
/// ```compile_fail
/// use egraph_core::{Graph, ManifoldLayout2d};
/// use egraph_layout_neighbor::{BarnesHut, TsNetConfig, TsNetSolver};
///
/// let g = Graph::<()>::from_unweighted_edges(2, &[(0, 1)], false, false).unwrap();
/// let _ = TsNetSolver::<ManifoldLayout2d<f64>, BarnesHut>::new(&g, TsNetConfig::pure_2hop());
/// ```
pub struct TsNetSolver<
    L: RiemannianLayout + DefaultTsNetBackend = Layout2d<f64>,
    R: TsNetRepulsion<L> = <L as DefaultTsNetBackend>::Backend,
    K: TsNetStepKernels<L> = <L as DefaultTsNetBackend>::StepKernels,
> {
    pub(super) core: TsNetCore,
    pub(super) space: TsNetWorkspace,
    pub(super) backend: R,
    pub(super) backend_state: R::State,
    pub(super) kernels: K,
    pub(super) kernel_state: K::State,
    pub(super) _target: PhantomData<fn() -> L>,
}

impl<L, R, K> Clone for TsNetSolver<L, R, K>
where
    L: RiemannianLayout + DefaultTsNetBackend,
    R: TsNetRepulsion<L> + Clone,
    R::State: Clone,
    K: TsNetStepKernels<L> + Clone,
    K::State: Clone,
{
    fn clone(&self) -> Self {
        Self {
            core: self.core.clone(),
            space: self.space.clone(),
            backend: self.backend.clone(),
            backend_state: self.backend_state.clone(),
            kernels: self.kernels.clone(),
            kernel_state: self.kernel_state.clone(),
            _target: PhantomData,
        }
    }
}

impl<L, R, K> fmt::Debug for TsNetSolver<L, R, K>
where
    L: RiemannianLayout + DefaultTsNetBackend,
    R: TsNetRepulsion<L> + fmt::Debug,
    R::State: fmt::Debug,
    K: TsNetStepKernels<L> + fmt::Debug,
    K::State: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TsNetSolver")
            .field("core", &self.core)
            .field("space", &self.space)
            .field("backend", &self.backend)
            .field("backend_state", &self.backend_state)
            .field("kernels", &self.kernels)
            .field("kernel_state", &self.kernel_state)
            .finish()
    }
}

impl<L, R, K> TsNetSolver<L, R, K>
where
    L: RiemannianLayout + DefaultTsNetBackend,
    R: TsNetRepulsion<L>,
    K: TsNetStepKernels<L>,
{
    /// Returns the telemetry counters from the most recent FFT field evaluation, if any.
    #[inline]
    pub fn last_fft_stats(&self) -> Option<&FitFieldStats> {
        self.backend.last_fft_stats(&self.backend_state)
    }

    /// Returns the cumulative number of `fft_2d` calls executed across all steps.
    #[inline]
    pub fn total_fft_2d_calls(&self) -> u64 {
        self.backend.total_fft_2d_calls(&self.backend_state)
    }

    /// Returns the cumulative number of full repulsion field evaluations executed across all steps.
    #[inline]
    pub fn total_repulsion_refreshes(&self) -> u64 {
        self.backend.total_repulsion_refreshes(&self.backend_state)
    }

    /// Returns the index of the active (or final completed) stage.
    #[inline]
    pub fn stage_index(&self) -> usize {
        self.core.stage_idx
    }

    /// Returns the stage definitions used by this solver.
    #[inline]
    pub fn stages(&self) -> &[TsNetStage] {
        &self.core.config.stages
    }

    /// Returns the solver configuration.
    #[inline]
    pub fn config(&self) -> &TsNetConfig {
        &self.core.config
    }

    /// Returns the repulsion backend configuration.
    #[inline]
    pub fn backend(&self) -> &R {
        &self.backend
    }

    /// Returns the attraction, metric-anchor, and momentum-update step kernels.
    #[inline]
    pub fn kernels(&self) -> &K {
        &self.kernels
    }

    /// Returns the number of vertices expected in the target layout.
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.core.num_nodes
    }

    /// Returns the number of stored directed non-zero probability entries
    /// (`indices.len()` for CSR, or `2 * (num_undirected_1hop + num_undirected_2hop)` for
    /// factorized half-storage).
    #[inline]
    pub fn num_edges(&self) -> usize {
        match &self.core.affinity {
            TsNetAffinityBacking::WeightedCsr { indices, .. } => indices.len(),
            TsNetAffinityBacking::Factorized12Hop(aff) => {
                2 * (aff.num_undirected_1hop() + aff.num_undirected_2hop())
            }
        }
    }

    /// Returns the number of undirected edge pairs represented by this solver.
    #[inline]
    pub fn num_undirected_edges(&self) -> usize {
        match &self.core.affinity {
            TsNetAffinityBacking::WeightedCsr { indices, .. } => indices.len() / 2,
            TsNetAffinityBacking::Factorized12Hop(aff) => {
                aff.num_undirected_1hop() + aff.num_undirected_2hop()
            }
        }
    }

    /// Returns the number of completed iterations within the active stage.
    #[inline]
    pub fn stage_iteration(&self) -> usize {
        self.core.stage_iter
    }

    /// Returns the borrowed affinity intermediate representation (`SymmetricWeightedCsr` or
    /// `UndirectedFactorized12Hop`).
    #[inline]
    pub fn affinity_ir(&self) -> TsNetAffinityIr<'_> {
        match &self.core.affinity {
            TsNetAffinityBacking::WeightedCsr {
                indptr,
                indices,
                p_vals,
            } => TsNetAffinityIr::SymmetricWeightedCsr {
                indptr,
                indices,
                p_vals,
            },
            TsNetAffinityBacking::Factorized12Hop(aff) => {
                TsNetAffinityIr::UndirectedFactorized12Hop { affinities: aff }
            }
        }
    }

    /// Returns the symmetric high-dimensional joint probabilities `(indptr, indices, p_vals)` in
    /// CSR format when backed by [`TsNetAffinityIr::SymmetricWeightedCsr`], or `None` for
    /// factorized 1+2-hop affinities.
    #[inline]
    pub fn probabilities_csr(&self) -> Option<(&[u32], &[u32], &[f64])> {
        match &self.core.affinity {
            TsNetAffinityBacking::WeightedCsr {
                indptr,
                indices,
                p_vals,
            } => Some((indptr, indices, p_vals)),
            TsNetAffinityBacking::Factorized12Hop(_) => None,
        }
    }

    /// Explicitly expands the solver's high-dimensional affinities into a symmetric CSR
    /// [`SparseProbabilities`] matrix (for coarse-to-fine schedules, expands the full fine matrix).
    pub fn to_sparse_probabilities(&self) -> CoreResult<SparseProbabilities> {
        match &self.core.affinity {
            TsNetAffinityBacking::WeightedCsr {
                indptr,
                indices,
                p_vals,
            } => SparseProbabilities::from_csr(
                self.core.num_nodes,
                indptr.clone(),
                indices.clone(),
                p_vals.clone(),
            ),
            TsNetAffinityBacking::Factorized12Hop(aff) => aff.to_sparse_probabilities(),
        }
    }

    /// Expands the active high-dimensional affinities for `stage_idx` into [`SparseProbabilities`].
    pub fn to_stage_sparse_probabilities(
        &self,
        stage_idx: usize,
    ) -> CoreResult<SparseProbabilities> {
        if stage_idx >= self.core.config.stages.len() {
            return Err(CoreError::index_out_of_bounds(
                stage_idx,
                self.core.config.stages.len(),
                "TsNetSolver::to_stage_sparse_probabilities",
            ));
        }
        match &self.core.affinity {
            TsNetAffinityBacking::WeightedCsr { .. } => self.to_sparse_probabilities(),
            TsNetAffinityBacking::Factorized12Hop(aff) => {
                stage_sparse_probabilities(aff, &self.core.config.stages[stage_idx])
            }
        }
    }

    /// Returns the optional per-edge 1-hop slack-tether weights aligned with `probabilities_csr()`.
    #[inline]
    pub fn edge_tether(&self) -> Option<&[f32]> {
        self.core.edge_tether.as_deref()
    }

    /// Returns the optional persistent scale-aligned metric skeleton anchor.
    #[inline]
    pub fn metric_anchor(&self) -> Option<&UnifiedMetricAnchor> {
        self.core.metric_anchor.as_deref()
    }

    /// Returns the explicit learning rate of the current stage.
    #[inline]
    pub fn current_stage_lr(&self) -> f64 {
        self.core.active_stage_lr
    }

    /// Returns the precomputed per-vertex inverse Jacobi preconditioning factors
    /// `1.0 / max(1.0, N * P_{i.})`, or an empty slice when disabled.
    #[inline]
    pub fn inv_jacobi(&self) -> &[f64] {
        &self.core.inv_jacobi
    }

    /// Returns the current lifecycle status of the solver.
    #[inline]
    pub fn status(&self) -> SolverStatus {
        self.core.status
    }

    /// Returns the number of completed optimization iterations.
    #[inline]
    pub fn iteration(&self) -> usize {
        self.core.iteration
    }

    /// Returns the total configured optimization iterations across all stages.
    #[inline]
    pub fn total_iterations(&self) -> Option<usize> {
        Some(self.core.total_iterations)
    }

    /// Returns the cumulative number of velocity-gradient adaptive restarts triggered under
    /// [`FieldAccelPolicy`](super::FieldAccelPolicy).
    #[inline]
    pub fn arn_restarts(&self) -> usize {
        match &self.space.0 {
            TsNetSpaceKind::Euclidean2d(ws) => ws.arn_state.as_ref().map_or(0, |s| s.restarts),
            _ => 0,
        }
    }

    /// Returns the optimal isotropic scale factor applied by virial scale initialization
    /// (`1.0` when disabled or rejected).
    #[inline]
    pub fn last_virial_scale(&self) -> f64 {
        match &self.space.0 {
            TsNetSpaceKind::Euclidean2d(ws) => {
                ws.arn_state.as_ref().map_or(1.0, |s| s.last_virial_scale)
            }
            _ => 1.0,
        }
    }
}

impl<L, R, K> TsNetSolver<L, R, K>
where
    L: RiemannianLayout + DefaultTsNetBackend,
    R: TsNetRepulsion<L>,
    K: TsNetStepKernels<L>,
{
    fn step_unchecked(&mut self, target: &mut L) -> CoreResult<SolverStatus> {
        if let Err(err) = target.step_tsnet_target(
            &mut self.core,
            &mut self.space,
            &self.backend,
            &mut self.backend_state,
            &self.kernels,
            &mut self.kernel_state,
        ) {
            if matches!(
                err,
                CoreError::NumericalBreakdown(_)
                    | CoreError::NonFiniteValue { .. }
                    | CoreError::BackendUnavailable(_)
                    | CoreError::DeviceLimitExceeded(_)
            ) {
                self.core.status = SolverStatus::Failed;
            }
            return Err(err);
        }

        self.core.advance_stage_counters();
        Ok(self.core.status)
    }
}

impl<L, R, K> IterativeSolver for TsNetSolver<L, R, K>
where
    L: RiemannianLayout + DefaultTsNetBackend,
    R: TsNetRepulsion<L>,
    K: TsNetStepKernels<L>,
{
    type Target = L;

    fn validate_target(&self, target: &Self::Target) -> CoreResult<()> {
        target.validate_tsnet_target(&self.core, &self.space)
    }

    fn step(&mut self, target: &mut Self::Target) -> CoreResult<SolverStatus> {
        self.validate_target(target)?;

        if self.core.status.is_finished() {
            return Ok(self.core.status);
        }

        if self.core.num_nodes < 2 {
            self.core.status = SolverStatus::Converged;
            return Ok(self.core.status);
        }

        self.step_unchecked(target)
    }

    fn run_steps(&mut self, target: &mut Self::Target, steps: usize) -> CoreResult<SolverStatus> {
        self.validate_target(target)?;
        if steps == 0 || self.core.status.is_finished() {
            return Ok(self.core.status);
        }
        if self.core.num_nodes < 2 {
            self.core.status = SolverStatus::Converged;
            return Ok(self.core.status);
        }

        if steps >= 16 && self.core.can_permute_2d() && self.kernels.supports_2d_node_permutation()
        {
            let status = self.step_unchecked(target)?;
            if steps == 1 || status.is_finished() {
                return Ok(status);
            }
            let entered = target.enter_permuted_tsnet_2d(&mut self.core, &mut self.space);
            let mut rem = steps - 1;
            let mut res = Ok(self.core.status);
            while rem > 0 {
                if self.core.status.is_finished() {
                    break;
                }
                match self.step_unchecked(target) {
                    Ok(st) => {
                        res = Ok(st);
                        if st.is_finished() {
                            break;
                        }
                    }
                    Err(e) => {
                        res = Err(e);
                        break;
                    }
                }
                rem -= 1;
            }
            if entered {
                target.exit_permuted_tsnet_2d(&mut self.core, &mut self.space);
            }
            return res;
        }

        for _ in 0..steps {
            if self.core.status.is_finished() {
                break;
            }
            let status = self.step_unchecked(target)?;
            if status.is_finished() {
                break;
            }
        }
        Ok(self.core.status)
    }

    fn run(&mut self, target: &mut Self::Target) -> CoreResult<SolverStatus> {
        self.validate_target(target)?;
        while !self.core.status.is_finished() {
            let rem = self
                .core
                .total_iterations
                .saturating_sub(self.core.iteration)
                .max(1);
            let status = self.run_steps(target, rem)?;
            if status.is_finished() {
                break;
            }
        }
        Ok(self.core.status)
    }

    #[inline]
    fn status(&self) -> SolverStatus {
        self.core.status
    }

    #[inline]
    fn iteration(&self) -> usize {
        self.core.iteration
    }

    #[inline]
    fn total_iterations(&self) -> Option<usize> {
        Some(self.core.total_iterations)
    }
}

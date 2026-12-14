use std::fmt;
use std::marker::PhantomData;

use egraph_core::{
    CoreError, CoreResult, EdgeWeight, EuclideanLayout, Graph, IterativeSolver, Layout2d,
    SolverStatus,
};
use egraph_neighborhood::{DogVaradhanConfig, DogVaradhanLandmarks, KnnGraph, SparseProbabilities};

use super::config::FieldFftStats;
use super::ib_umap_config::IbUmapConfig;
use super::ib_umap_repulsion::{
    DefaultIbUmapBackend, IbUmapCore, IbUmapRepulsion, IbUmapStepKernels, IbUmapWorkspace,
};

/// Cooperative, zero-per-step-allocation `ibUMAP` (interpolation-based batch Graph UMAP,
/// `Chen et al., 2026`, `arXiv:2610.01445v1`; cf. `McInnes, Healy, & Melville, 2018`) solver.
///
/// The repulsion backend `R` and attraction/update step kernels `K` are bound at the type level
/// via [`IbUmapRepulsion<L>`] and [`IbUmapStepKernels<L>`], rejecting unsupported `(L, R)`
/// combinations at compile time:
/// - [`Layout2d`](egraph_core::Layout2d): [`IbFft`](crate::IbFft) (default),
///   [`BarnesHut`](crate::BarnesHut), [`Exact`](crate::Exact), and
///   [`IbUmapBackend2d`](crate::IbUmapBackend2d), paired with
///   [`BasicIbUmapKernels`](crate::BasicIbUmapKernels) by default.
///
/// # Compile-time Space/Backend Guards
///
/// ```compile_fail
/// use egraph_core::{Graph, Layout3d};
/// use egraph_layout_neighbor::{IbFft, IbUmapConfig, IbUmapSolver};
///
/// let g = Graph::<f64>::from_edges(2, &[(0, 1)], None, false, false).unwrap();
/// let _ = IbUmapSolver::<Layout3d<f64>, IbFft>::new(&g, IbUmapConfig::new());
/// ```
///
/// ```compile_fail
/// use egraph_core::{Graph, Layout3d};
/// use egraph_layout_neighbor::{BarnesHut, IbUmapConfig, IbUmapSolver};
///
/// let g = Graph::<f64>::from_edges(2, &[(0, 1)], None, false, false).unwrap();
/// let _ = IbUmapSolver::<Layout3d<f64>, BarnesHut>::new(&g, IbUmapConfig::new());
/// ```
///
/// ```compile_fail
/// use egraph_core::{Graph, LayoutNd};
/// use egraph_layout_neighbor::{IbFft, IbUmapConfig, IbUmapSolver};
///
/// let g = Graph::<f64>::from_edges(2, &[(0, 1)], None, false, false).unwrap();
/// let _ = IbUmapSolver::<LayoutNd<f64>, IbFft>::new(&g, IbUmapConfig::new());
/// ```
///
/// ```compile_fail
/// use egraph_core::{Graph, LayoutNd};
/// use egraph_layout_neighbor::{BarnesHut, IbUmapConfig, IbUmapSolver};
///
/// let g = Graph::<f64>::from_edges(2, &[(0, 1)], None, false, false).unwrap();
/// let _ = IbUmapSolver::<LayoutNd<f64>, BarnesHut>::new(&g, IbUmapConfig::new());
/// ```
pub struct IbUmapSolver<
    L: EuclideanLayout + DefaultIbUmapBackend = Layout2d<f64>,
    R: IbUmapRepulsion<L> = <L as DefaultIbUmapBackend>::Backend,
    K: IbUmapStepKernels<L> = <L as DefaultIbUmapBackend>::StepKernels,
> {
    pub(super) core: IbUmapCore,
    pub(super) space: IbUmapWorkspace,
    pub(super) backend: R,
    pub(super) backend_state: R::State,
    pub(super) kernels: K,
    pub(super) kernel_state: K::State,
    pub(super) _target: PhantomData<fn() -> L>,
}

impl<L, R, K> Clone for IbUmapSolver<L, R, K>
where
    L: EuclideanLayout + DefaultIbUmapBackend,
    R: IbUmapRepulsion<L> + Clone,
    R::State: Clone,
    K: IbUmapStepKernels<L> + Clone,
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

impl<L, R, K> fmt::Debug for IbUmapSolver<L, R, K>
where
    L: EuclideanLayout + DefaultIbUmapBackend,
    R: IbUmapRepulsion<L> + fmt::Debug,
    R::State: fmt::Debug,
    K: IbUmapStepKernels<L> + fmt::Debug,
    K::State: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IbUmapSolver")
            .field("core", &self.core)
            .field("space", &self.space)
            .field("backend", &self.backend)
            .field("backend_state", &self.backend_state)
            .field("kernels", &self.kernels)
            .field("kernel_state", &self.kernel_state)
            .finish()
    }
}

impl<L, R, K> IbUmapSolver<L, R, K>
where
    L: EuclideanLayout + DefaultIbUmapBackend,
    R: IbUmapRepulsion<L> + Default,
    K: IbUmapStepKernels<L> + Default,
{
    /// Constructs an [`IbUmapSolver`] from a [`Graph`] using default regularized DoG
    /// Varadhan parameters, `config.max_2hop_per_node()`, `R::default()`, and `K::default()`.
    #[inline]
    pub fn new<W: EdgeWeight>(graph: &Graph<W>, config: IbUmapConfig) -> CoreResult<Self> {
        Self::new_with_backend_and_kernels(graph, config, R::default(), K::default())
    }

    /// Constructs an [`IbUmapSolver`] from a [`Graph`] and precomputed
    /// [`DogVaradhanLandmarks`] using `R::default()` and `K::default()`.
    #[inline]
    pub fn from_landmarks<W>(
        graph: &Graph<W>,
        landmarks: &DogVaradhanLandmarks,
        max_2hop_per_node: usize,
        config: IbUmapConfig,
    ) -> CoreResult<Self> {
        Self::from_landmarks_with_backend_and_kernels(
            graph,
            landmarks,
            max_2hop_per_node,
            config,
            R::default(),
            K::default(),
        )
    }

    /// Constructs an [`IbUmapSolver`] from a [`Graph`] using $O(|E|)$ 1+2-hop pair
    /// sampling, regularized DoG Varadhan landmark ALT distances, `R::default()`, and `K::default()`.
    #[inline]
    pub fn from_graph_dog<W: EdgeWeight>(
        graph: &Graph<W>,
        max_2hop_per_node: usize,
        dog_cfg: &DogVaradhanConfig,
        config: IbUmapConfig,
    ) -> CoreResult<Self> {
        Self::from_graph_dog_with_backend_and_kernels(
            graph,
            max_2hop_per_node,
            dog_cfg,
            config,
            R::default(),
            K::default(),
        )
    }

    /// Constructs an [`IbUmapSolver`] from a validated [`KnnGraph`] via
    /// [`compute_fuzzy_simplicial_set`](egraph_neighborhood::compute_fuzzy_simplicial_set)
    /// using `R::default()` and `K::default()`.
    #[inline]
    pub fn from_knn(
        knn: &KnnGraph,
        sigma_iters: usize,
        sigma_tolerance: f64,
        config: IbUmapConfig,
    ) -> CoreResult<Self> {
        Self::from_knn_with_backend_and_kernels(
            knn,
            sigma_iters,
            sigma_tolerance,
            config,
            R::default(),
            K::default(),
        )
    }

    /// Constructs an [`IbUmapSolver`] directly from a precomputed fuzzy simplicial set
    /// [`SparseProbabilities`] and optional per-node degrees using `R::default()` and `K::default()`.
    #[inline]
    pub fn from_fuzzy_set(
        probs: SparseProbabilities,
        degrees: Option<&[u32]>,
        config: IbUmapConfig,
    ) -> CoreResult<Self> {
        Self::from_fuzzy_set_with_backend_and_kernels(
            probs,
            degrees,
            config,
            R::default(),
            K::default(),
        )
    }

    /// Constructs an [`IbUmapSolver`] from a borrowed [`SparseProbabilities`] without cloning
    /// its `f64` values vector, using `R::default()` and `K::default()`.
    #[inline]
    pub fn from_fuzzy_set_ref(
        probs: &SparseProbabilities,
        degrees: Option<&[u32]>,
        config: IbUmapConfig,
    ) -> CoreResult<Self> {
        Self::from_fuzzy_set_ref_with_backend_and_kernels(
            probs,
            degrees,
            config,
            R::default(),
            K::default(),
        )
    }
}

impl<L, R, K> IbUmapSolver<L, R, K>
where
    L: EuclideanLayout + DefaultIbUmapBackend,
    R: IbUmapRepulsion<L>,
    K: IbUmapStepKernels<L>,
{
    /// Returns the solver configuration.
    #[inline]
    pub fn config(&self) -> &IbUmapConfig {
        &self.core.config
    }

    /// Returns the repulsion backend configuration.
    #[inline]
    pub fn backend(&self) -> &R {
        &self.backend
    }

    /// Returns the step kernels configuration.
    #[inline]
    pub fn kernels(&self) -> &K {
        &self.kernels
    }

    /// Returns the number of vertices expected in the target layout.
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.core.num_nodes
    }

    /// Returns the number of stored directed positive attraction entries.
    #[inline]
    pub fn num_edges(&self) -> usize {
        self.core.indices.len()
    }

    /// Returns the symmetrized positive attraction edges `(indptr, indices, edge_weights)` in CSR format.
    #[inline]
    pub fn edge_csr(&self) -> (&[u32], &[u32], &[f32]) {
        (
            &self.core.indptr,
            &self.core.indices,
            &self.core.edge_weights,
        )
    }

    /// Returns the per-vertex hub damping factors `eta`.
    #[inline]
    pub fn hub_eta(&self) -> &[f64] {
        &self.core.hub_eta
    }

    /// Returns `1 / median_positive_row_sum` computed from the CSR affinity rows.
    #[inline]
    pub fn inv_median_row_sum(&self) -> f64 {
        self.core.inv_median_row_sum
    }

    /// Returns the cumulative number of `fft_2d` calls executed across all steps.
    #[inline]
    pub fn total_fft_2d_calls(&self) -> u64 {
        self.backend.total_fft_2d_calls(&self.backend_state)
    }

    /// Returns telemetry counters from the most recent `IbFft` step, if any.
    #[inline]
    pub fn last_fft_stats(&self) -> Option<&FieldFftStats> {
        self.backend.last_fft_stats(&self.backend_state)
    }

    /// Returns the resolved UMAP low-dimensional curve parameters `(a, b)`.
    #[inline]
    pub fn ab(&self) -> (f64, f64) {
        (self.core.a, self.core.b)
    }

    /// Returns the resolved UMAP low-dimensional curve parameters `(a, b)`.
    #[inline]
    pub fn ab_params(&self) -> (f64, f64) {
        self.ab()
    }

    /// Returns the resolved UMAP curve parameter `a`.
    #[inline]
    pub fn a(&self) -> f64 {
        self.core.a
    }

    /// Returns the resolved UMAP curve parameter `b`.
    #[inline]
    pub fn b(&self) -> f64 {
        self.core.b
    }

    /// Returns the current lifecycle status.
    #[inline]
    pub fn status(&self) -> SolverStatus {
        self.core.status
    }

    /// Returns the number of completed iterations.
    #[inline]
    pub fn iteration(&self) -> usize {
        self.core.iteration
    }

    /// Returns the total scheduled iteration budget.
    #[inline]
    pub fn total_iterations(&self) -> Option<usize> {
        Some(self.core.total_iterations)
    }

    #[cfg(test)]
    pub(super) fn backend_state(&self) -> &R::State {
        &self.backend_state
    }
}

impl<L, R, K> IterativeSolver for IbUmapSolver<L, R, K>
where
    L: EuclideanLayout + DefaultIbUmapBackend,
    R: IbUmapRepulsion<L>,
    K: IbUmapStepKernels<L>,
{
    type Target = L;

    fn validate_target(&self, target: &Self::Target) -> CoreResult<()> {
        target.validate_ib_umap_target(&self.core, &self.space)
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

        if let Err(err) = target.step_ib_umap_target(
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

        self.core.iteration += 1;
        self.core.status = if self.core.iteration >= self.core.total_iterations {
            SolverStatus::Completed
        } else {
            SolverStatus::Running
        };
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

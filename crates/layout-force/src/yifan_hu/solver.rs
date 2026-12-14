use std::marker::PhantomData;

use egraph_core::{
    CoreError, CoreResult, DeterministicRng, EuclideanLayout, EuclideanStorageRef, Graph,
    IterativeSolver, Layout2d, SolverStatus,
};

use crate::backend::DefaultForceBackend;

use super::config::YifanHuConfig;
use super::dim3::{YhBuf3d, step_3d};
use super::kernels::{BasicYifanHuKernels, YifanHuStepKernels};
use super::nd::{YifanHuNdScratch, step_nd};
use super::repulsion::YifanHuRepulsion;
use super::step2d::{YhBuf2d, step_2d};

#[derive(Debug, Clone)]
pub(super) struct MultilevelGraphLevel {
    pub(super) graph: Graph<f64>,
    pub(super) optimal_distance: f64,
    pub(super) coarse_of_finer: Option<Vec<u32>>,
    pub(super) cluster_counts_of_finer: Option<Vec<u32>>,
}

#[derive(Debug, Clone)]
pub(super) struct YifanHuState {
    pub(super) config: YifanHuConfig,
    pub(super) num_nodes: usize,
    pub(super) has_explicit_weights: bool,
    pub(super) levels: Vec<MultilevelGraphLevel>,
    pub(super) fine_to_level: Vec<Vec<u32>>,
    pub(super) current_level: usize,
    pub(super) level_iter: usize,
    pub(super) total_iter_executed: usize,
    pub(super) max_total_iterations: usize,
    pub(super) initialized_coords: bool,
    pub(super) level_step_len: f64,
    pub(super) level_progress: usize,
    pub(super) prev_energy: f64,
    pub(super) rng: DeterministicRng,
    pub(super) status: SolverStatus,
}

#[derive(Debug, Clone)]
enum YhSpaceBuf {
    Uninit,
    Dim2(YhBuf2d),
    Dim3(YhBuf3d),
    Nd(YifanHuNdScratch),
}

/// Cooperative multilevel Yifan Hu (2005) layout solver implementing [`IterativeSolver`].
///
/// Parameterized at compile time by target layout `L`, repulsion backend `R`, and step kernels `K`:
/// - [`Layout2d`](egraph_core::Layout2d): defaults to `R =` [`BarnesHut`](crate::BarnesHut),
///   `K =` [`BasicYifanHuKernels`]; supports [`BarnesHut`](crate::BarnesHut),
///   [`Exact`](crate::Exact), and [`ForceBackend`](crate::ForceBackend).
/// - [`Layout3d`](egraph_core::Layout3d): defaults to `R =` [`BarnesHut`](crate::BarnesHut),
///   `K =` [`BasicYifanHuKernels`]; supports [`BarnesHut`](crate::BarnesHut),
///   [`Exact`](crate::Exact), and [`ForceBackend`](crate::ForceBackend).
/// - [`LayoutNd`](egraph_core::LayoutNd): defaults to `R =` [`Exact`](crate::Exact),
///   `K =` [`BasicYifanHuKernels`]; rejects [`BarnesHut`](crate::BarnesHut) and
///   [`ForceBackend`](crate::ForceBackend) at compile time:
///
/// ```compile_fail
/// use egraph_core::{Graph, LayoutNd};
/// use egraph_layout_force::{BarnesHut, YifanHuConfig, YifanHuSolver};
///
/// let g = Graph::<()>::from_unweighted_edges(3, &[(0, 1), (1, 2)], false, false).unwrap();
/// let _solver = YifanHuSolver::<LayoutNd<f64>, BarnesHut>::new(&g, YifanHuConfig::new());
/// ```
#[derive(Debug)]
pub struct YifanHuSolver<
    L: EuclideanLayout + DefaultForceBackend = Layout2d<f64>,
    R: YifanHuRepulsion<L> = <L as DefaultForceBackend>::Backend,
    K: YifanHuStepKernels<L> = BasicYifanHuKernels,
> {
    pub(super) state: YifanHuState,
    space: YhSpaceBuf,
    pub(super) backend: R,
    repulsion_state: R::State,
    pub(super) kernels: K,
    kernels_state: K::State,
    _layout: PhantomData<fn() -> L>,
}

impl<L, R, K> YifanHuSolver<L, R, K>
where
    L: EuclideanLayout + DefaultForceBackend,
    R: YifanHuRepulsion<L>,
    K: YifanHuStepKernels<L>,
{
    pub(super) fn from_parts(
        state: YifanHuState,
        backend: R,
        repulsion_state: R::State,
        kernels: K,
        kernels_state: K::State,
    ) -> Self {
        Self {
            state,
            space: YhSpaceBuf::Uninit,
            backend,
            repulsion_state,
            kernels,
            kernels_state,
            _layout: PhantomData,
        }
    }
}

impl<L, R, K> Clone for YifanHuSolver<L, R, K>
where
    L: EuclideanLayout + DefaultForceBackend,
    R: YifanHuRepulsion<L> + Clone,
    R::State: Clone,
    K: YifanHuStepKernels<L> + Clone,
    K::State: Clone,
{
    fn clone(&self) -> Self {
        Self {
            state: self.state.clone(),
            space: self.space.clone(),
            backend: self.backend.clone(),
            repulsion_state: self.repulsion_state.clone(),
            kernels: self.kernels.clone(),
            kernels_state: self.kernels_state.clone(),
            _layout: PhantomData,
        }
    }
}

impl<L, R, K> IterativeSolver for YifanHuSolver<L, R, K>
where
    L: EuclideanLayout + DefaultForceBackend,
    R: YifanHuRepulsion<L>,
    K: YifanHuStepKernels<L>,
{
    type Target = L;

    fn validate_target(&self, target: &Self::Target) -> CoreResult<()> {
        if target.len() != self.state.num_nodes {
            return Err(CoreError::dimension_mismatch(
                self.state.num_nodes,
                target.len(),
                "YifanHuSolver::validate_target",
            ));
        }
        if let EuclideanStorageRef::FlatNd { dims, .. } = target.as_euclidean_storage() {
            if dims == 0 {
                return Err(CoreError::invalid_input("LayoutNd dims must be >= 1"));
            }
            if let YhSpaceBuf::Nd(scratch) = &self.space
                && scratch.dims != dims
            {
                return Err(CoreError::dimension_mismatch(
                    scratch.dims,
                    dims,
                    "YifanHuSolver::validate_target::dims",
                ));
            }
        }
        target.validate_finite()
    }

    fn step(&mut self, target: &mut Self::Target) -> CoreResult<SolverStatus> {
        self.validate_target(target)?;

        if self.state.status.is_finished() {
            return Ok(self.state.status);
        }

        if self.state.num_nodes <= 1 {
            self.state.status = SolverStatus::Converged;
            return Ok(self.state.status);
        }

        if matches!(self.space, YhSpaceBuf::Uninit) {
            self.space = match target.as_euclidean_storage() {
                EuclideanStorageRef::Soa2d { .. } => {
                    YhSpaceBuf::Dim2(YhBuf2d::new(self.state.num_nodes))
                }
                EuclideanStorageRef::Soa3d { .. } => {
                    YhSpaceBuf::Dim3(YhBuf3d::new(self.state.num_nodes))
                }
                EuclideanStorageRef::FlatNd { dims, .. } => {
                    YhSpaceBuf::Nd(YifanHuNdScratch::new(self.state.num_nodes, dims)?)
                }
            };
        }

        let step_res = match &mut self.space {
            YhSpaceBuf::Dim2(buf) => step_2d(
                &mut self.state,
                buf,
                &self.backend,
                &mut self.repulsion_state,
                &self.kernels,
                &mut self.kernels_state,
                target,
            ),
            YhSpaceBuf::Dim3(buf) => step_3d(
                &mut self.state,
                buf,
                &self.backend,
                &mut self.repulsion_state,
                &self.kernels,
                &mut self.kernels_state,
                target,
            ),
            YhSpaceBuf::Nd(scratch) => step_nd(
                &mut self.state,
                scratch,
                &self.backend,
                &mut self.repulsion_state,
                &self.kernels,
                &mut self.kernels_state,
                target,
            ),
            YhSpaceBuf::Uninit => unreachable!("space buffer initialized above"),
        };

        match step_res {
            Ok(status) => Ok(status),
            Err(err) => {
                if matches!(
                    err,
                    CoreError::NumericalBreakdown(_)
                        | CoreError::NonFiniteValue { .. }
                        | CoreError::BackendUnavailable(_)
                        | CoreError::DeviceLimitExceeded(_)
                ) {
                    self.state.status = SolverStatus::Failed;
                }
                Err(err)
            }
        }
    }

    #[inline]
    fn status(&self) -> SolverStatus {
        self.state.status
    }

    #[inline]
    fn iteration(&self) -> usize {
        self.state.total_iter_executed
    }

    #[inline]
    fn total_iterations(&self) -> Option<usize> {
        Some(self.state.max_total_iterations)
    }
}

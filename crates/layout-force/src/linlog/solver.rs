use std::marker::PhantomData;

use egraph_core::{
    CoreError, CoreResult, EuclideanLayout, EuclideanStorageRef, IterativeSolver, Layout2d,
    SolverStatus,
};

use crate::backend::DefaultForceBackend;

use super::config::LinLogConfig;
use super::dim3::{LinLogBuf3d, step_3d};
use super::energy::compute_energy;
use super::kernels::{BasicLinLogKernels, LinLogStepKernels};
use super::nd::{LinLogNdScratch, step_nd};
use super::repulsion::LinLogRepulsionBackend;
use super::step2d::{LinLogBuf2d, step_2d};

#[derive(Debug, Clone)]
pub(super) struct LinLogState {
    pub(super) config: LinLogConfig,
    pub(super) num_nodes: usize,
    pub(super) edges_u: Vec<u32>,
    pub(super) edges_v: Vec<u32>,
    pub(super) edges_w: Vec<f64>,
    pub(super) masses: Vec<f64>,
    pub(super) total_mass: f64,
    pub(super) swing_buf: Vec<f64>,
    pub(super) global_speed: f64,
    pub(super) max_displacement: f64,
    pub(super) iter: usize,
    pub(super) status: SolverStatus,
}

#[derive(Debug, Clone)]
enum LinLogSpaceBuf {
    Uninit,
    Dim2(LinLogBuf2d),
    Dim3(LinLogBuf3d),
    Nd(LinLogNdScratch),
}

/// Cooperative true Noack (2007/2009) LinLog / $(a, r)$-PolyLog solver implementing
/// [`IterativeSolver`].
///
/// Parameterized at compile time by target layout `L`, repulsion backend `R`, and step kernels `K`:
/// - [`Layout2d`](egraph_core::Layout2d): defaults to `R =` [`BarnesHut`](crate::BarnesHut),
///   `K =` [`BasicLinLogKernels`]; supports [`BarnesHut`](crate::BarnesHut),
///   [`Exact`](crate::Exact), and [`ForceBackend`](crate::ForceBackend).
/// - [`Layout3d`](egraph_core::Layout3d): defaults to `R =` [`BarnesHut`](crate::BarnesHut),
///   `K =` [`BasicLinLogKernels`]; supports [`BarnesHut`](crate::BarnesHut),
///   [`Exact`](crate::Exact), and [`ForceBackend`](crate::ForceBackend).
/// - [`LayoutNd`](egraph_core::LayoutNd): defaults to `R =` [`Exact`](crate::Exact),
///   `K =` [`BasicLinLogKernels`]; rejects [`BarnesHut`](crate::BarnesHut) and
///   [`ForceBackend`](crate::ForceBackend) at compile time:
///
/// ```compile_fail
/// use egraph_core::{Graph, LayoutNd};
/// use egraph_layout_force::{BarnesHut, LinLogConfig, LinLogSolver};
///
/// let g = Graph::<()>::from_unweighted_edges(3, &[(0, 1), (1, 2)], false, false).unwrap();
/// let _solver = LinLogSolver::<LayoutNd<f64>, BarnesHut>::new(&g, LinLogConfig::new());
/// ```
#[derive(Debug)]
pub struct LinLogSolver<
    L: EuclideanLayout + DefaultForceBackend = Layout2d<f64>,
    R: LinLogRepulsionBackend<L> = <L as DefaultForceBackend>::Backend,
    K: LinLogStepKernels<L> = BasicLinLogKernels,
> {
    pub(super) state: LinLogState,
    space: LinLogSpaceBuf,
    pub(super) backend: R,
    repulsion_state: R::State,
    pub(super) kernels: K,
    kernels_state: K::State,
    _layout: PhantomData<fn() -> L>,
}

impl<L, R, K> LinLogSolver<L, R, K>
where
    L: EuclideanLayout + DefaultForceBackend,
    R: LinLogRepulsionBackend<L>,
    K: LinLogStepKernels<L>,
{
    pub(super) fn from_parts(
        state: LinLogState,
        backend: R,
        repulsion_state: R::State,
        kernels: K,
        kernels_state: K::State,
    ) -> Self {
        Self {
            state,
            space: LinLogSpaceBuf::Uninit,
            backend,
            repulsion_state,
            kernels,
            kernels_state,
            _layout: PhantomData,
        }
    }

    /// Evaluates the exact Noack (2009) $(a, r)$-LinLog energy $U_{(a,r)}(p)$ of `layout`.
    pub fn energy(&self, layout: &L) -> CoreResult<f64> {
        self.validate_target(layout)?;
        compute_energy(&self.state, layout)
    }
}

impl<L, R, K> Clone for LinLogSolver<L, R, K>
where
    L: EuclideanLayout + DefaultForceBackend,
    R: LinLogRepulsionBackend<L> + Clone,
    R::State: Clone,
    K: LinLogStepKernels<L> + Clone,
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

impl<L, R, K> IterativeSolver for LinLogSolver<L, R, K>
where
    L: EuclideanLayout + DefaultForceBackend,
    R: LinLogRepulsionBackend<L>,
    K: LinLogStepKernels<L>,
{
    type Target = L;

    fn validate_target(&self, target: &Self::Target) -> CoreResult<()> {
        if target.len() != self.state.num_nodes {
            return Err(CoreError::dimension_mismatch(
                self.state.num_nodes,
                target.len(),
                "LinLogSolver::validate_target",
            ));
        }
        if let EuclideanStorageRef::FlatNd { dims, .. } = target.as_euclidean_storage() {
            if dims == 0 {
                return Err(CoreError::invalid_input("LayoutNd dims must be >= 1"));
            }
            if let LinLogSpaceBuf::Nd(scratch) = &self.space
                && scratch.dims != dims
            {
                return Err(CoreError::dimension_mismatch(
                    scratch.dims,
                    dims,
                    "LinLogSolver::validate_target::dims",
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

        if matches!(self.space, LinLogSpaceBuf::Uninit) {
            self.space = match target.as_euclidean_storage() {
                EuclideanStorageRef::Soa2d { .. } => {
                    LinLogSpaceBuf::Dim2(LinLogBuf2d::new(self.state.num_nodes))
                }
                EuclideanStorageRef::Soa3d { .. } => {
                    LinLogSpaceBuf::Dim3(LinLogBuf3d::new(self.state.num_nodes))
                }
                EuclideanStorageRef::FlatNd { dims, .. } => {
                    LinLogSpaceBuf::Nd(LinLogNdScratch::new(self.state.num_nodes, dims)?)
                }
            };
        }

        let step_res = match &mut self.space {
            LinLogSpaceBuf::Dim2(buf) => step_2d(
                &mut self.state,
                buf,
                &self.backend,
                &mut self.repulsion_state,
                &self.kernels,
                &mut self.kernels_state,
                target,
            ),
            LinLogSpaceBuf::Dim3(buf) => step_3d(
                &mut self.state,
                buf,
                &self.backend,
                &mut self.repulsion_state,
                &self.kernels,
                &mut self.kernels_state,
                target,
            ),
            LinLogSpaceBuf::Nd(scratch) => step_nd(
                &mut self.state,
                scratch,
                &self.backend,
                &mut self.repulsion_state,
                &self.kernels,
                &mut self.kernels_state,
                target,
            ),
            LinLogSpaceBuf::Uninit => unreachable!("space buffer initialized above"),
        };

        if let Err(err) = step_res {
            if matches!(
                err,
                CoreError::NumericalBreakdown(_)
                    | CoreError::NonFiniteValue { .. }
                    | CoreError::BackendUnavailable(_)
                    | CoreError::DeviceLimitExceeded(_)
            ) {
                self.state.status = SolverStatus::Failed;
            }
            return Err(err);
        }

        self.state.iter += 1;
        self.state.status = if self.state.iter >= self.state.config.iterations {
            SolverStatus::Completed
        } else {
            SolverStatus::Running
        };
        Ok(self.state.status)
    }

    #[inline]
    fn status(&self) -> SolverStatus {
        self.state.status
    }

    #[inline]
    fn iteration(&self) -> usize {
        self.state.iter
    }

    #[inline]
    fn total_iterations(&self) -> Option<usize> {
        Some(self.state.config.iterations)
    }
}

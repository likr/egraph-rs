use std::marker::PhantomData;

use egraph_core::{
    CoreError, CoreResult, EuclideanLayout, EuclideanStorageRef, IterativeSolver, Layout2d,
    SolverStatus,
};

use crate::backend::DefaultForceBackend;

use super::config::ForceAtlas2Config;
use super::dim3::{Fa2Buf3d, step_3d};
use super::kernels::{BasicForceAtlas2Kernels, ForceAtlas2StepKernels};
use super::nd::{ForceAtlas2NdScratch, step_nd};
use super::repulsion::ForceRepulsion;
use super::step2d::{Fa2Buf2d, step_2d};

#[derive(Debug, Clone)]
pub(super) struct ForceAtlas2State {
    pub(super) config: ForceAtlas2Config,
    pub(super) num_nodes: usize,
    pub(super) edges_u: Vec<u32>,
    pub(super) edges_v: Vec<u32>,
    pub(super) edges_w: Vec<f64>,
    pub(super) masses: Vec<f64>,
    pub(super) node_radii: Vec<f64>,
    pub(super) swing_buf: Vec<f64>,
    pub(super) global_speed: f64,
    pub(super) max_displacement: f64,
    pub(super) iter: usize,
    pub(super) status: SolverStatus,
}

#[derive(Debug, Clone)]
enum Fa2SpaceBuf {
    Uninit,
    Dim2(Fa2Buf2d),
    Dim3(Fa2Buf3d),
    Nd(ForceAtlas2NdScratch),
}

/// Cooperative ForceAtlas2 layout solver implementing [`IterativeSolver`].
///
/// Parameterized at compile time by target layout `L`, repulsion backend `R`, and step kernels `K`:
/// - [`Layout2d`](egraph_core::Layout2d): defaults to `R =` [`BarnesHut`](crate::BarnesHut),
///   `K =` [`BasicForceAtlas2Kernels`]; supports [`BarnesHut`](crate::BarnesHut),
///   [`Exact`](crate::Exact), and [`ForceBackend`](crate::ForceBackend).
/// - [`Layout3d`](egraph_core::Layout3d): defaults to `R =` [`BarnesHut`](crate::BarnesHut),
///   `K =` [`BasicForceAtlas2Kernels`]; supports [`BarnesHut`](crate::BarnesHut),
///   [`Exact`](crate::Exact), and [`ForceBackend`](crate::ForceBackend).
/// - [`LayoutNd`](egraph_core::LayoutNd): defaults to `R =` [`Exact`](crate::Exact),
///   `K =` [`BasicForceAtlas2Kernels`]; rejects [`BarnesHut`](crate::BarnesHut) and
///   [`ForceBackend`](crate::ForceBackend) at compile time:
///
/// ```compile_fail
/// use egraph_core::{Graph, LayoutNd};
/// use egraph_layout_force::{BarnesHut, ForceAtlas2Config, ForceAtlas2Solver};
///
/// let g = Graph::<()>::from_unweighted_edges(3, &[(0, 1), (1, 2)], false, false).unwrap();
/// let _solver = ForceAtlas2Solver::<LayoutNd<f64>, BarnesHut>::new(&g, ForceAtlas2Config::new());
/// ```
#[derive(Debug)]
pub struct ForceAtlas2Solver<
    L: EuclideanLayout + DefaultForceBackend = Layout2d<f64>,
    R: ForceRepulsion<L> = <L as DefaultForceBackend>::Backend,
    K: ForceAtlas2StepKernels<L> = BasicForceAtlas2Kernels,
> {
    pub(super) state: ForceAtlas2State,
    space: Fa2SpaceBuf,
    pub(super) backend: R,
    repulsion_state: R::State,
    pub(super) kernels: K,
    kernels_state: K::State,
    _layout: PhantomData<fn() -> L>,
}

impl<L, R, K> ForceAtlas2Solver<L, R, K>
where
    L: EuclideanLayout + DefaultForceBackend,
    R: ForceRepulsion<L>,
    K: ForceAtlas2StepKernels<L>,
{
    pub(super) fn from_parts(
        state: ForceAtlas2State,
        backend: R,
        repulsion_state: R::State,
        kernels: K,
        kernels_state: K::State,
    ) -> Self {
        Self {
            state,
            space: Fa2SpaceBuf::Uninit,
            backend,
            repulsion_state,
            kernels,
            kernels_state,
            _layout: PhantomData,
        }
    }
}

impl<L, R, K> Clone for ForceAtlas2Solver<L, R, K>
where
    L: EuclideanLayout + DefaultForceBackend,
    R: ForceRepulsion<L> + Clone,
    R::State: Clone,
    K: ForceAtlas2StepKernels<L> + Clone,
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

impl<L, R, K> IterativeSolver for ForceAtlas2Solver<L, R, K>
where
    L: EuclideanLayout + DefaultForceBackend,
    R: ForceRepulsion<L>,
    K: ForceAtlas2StepKernels<L>,
{
    type Target = L;

    fn validate_target(&self, target: &Self::Target) -> CoreResult<()> {
        if target.len() != self.state.num_nodes {
            return Err(CoreError::dimension_mismatch(
                self.state.num_nodes,
                target.len(),
                "ForceAtlas2Solver::validate_target",
            ));
        }
        if let EuclideanStorageRef::FlatNd { dims, .. } = target.as_euclidean_storage() {
            if dims == 0 {
                return Err(CoreError::invalid_input("LayoutNd dims must be >= 1"));
            }
            if let Fa2SpaceBuf::Nd(scratch) = &self.space
                && scratch.dims != dims
            {
                return Err(CoreError::dimension_mismatch(
                    scratch.dims,
                    dims,
                    "ForceAtlas2Solver::validate_target::dims",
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

        if matches!(self.space, Fa2SpaceBuf::Uninit) {
            self.space = match target.as_euclidean_storage() {
                EuclideanStorageRef::Soa2d { .. } => {
                    Fa2SpaceBuf::Dim2(Fa2Buf2d::new(self.state.num_nodes))
                }
                EuclideanStorageRef::Soa3d { .. } => {
                    Fa2SpaceBuf::Dim3(Fa2Buf3d::new(self.state.num_nodes))
                }
                EuclideanStorageRef::FlatNd { dims, .. } => {
                    Fa2SpaceBuf::Nd(ForceAtlas2NdScratch::new(self.state.num_nodes, dims)?)
                }
            };
        }

        let step_res = match &mut self.space {
            Fa2SpaceBuf::Dim2(buf) => step_2d(
                &mut self.state,
                buf,
                &self.backend,
                &mut self.repulsion_state,
                &self.kernels,
                &mut self.kernels_state,
                target,
            ),
            Fa2SpaceBuf::Dim3(buf) => step_3d(
                &mut self.state,
                buf,
                &self.backend,
                &mut self.repulsion_state,
                &self.kernels,
                &mut self.kernels_state,
                target,
            ),
            Fa2SpaceBuf::Nd(scratch) => step_nd(
                &mut self.state,
                scratch,
                &self.backend,
                &mut self.repulsion_state,
                &self.kernels,
                &mut self.kernels_state,
                target,
            ),
            Fa2SpaceBuf::Uninit => unreachable!("space buffer initialized above"),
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

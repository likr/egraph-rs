use std::marker::PhantomData;

use egraph_core::{
    CoreError, CoreResult, DeterministicRng, ForceBufferMut, ForceBufferRef, IterativeSolver,
    Layout2d, RiemannianLayout, SolverStatus,
};

use crate::backend::DefaultFrBackend;

use super::config::FruchtermanReingoldConfig;
use super::kernels::{BasicFrKernels, FrAttractionParams, FrStepKernels};
use super::repulsion::FrRepulsion;

#[derive(Debug, Clone)]
pub(super) enum FrScratch {
    Soa2d {
        fx: Vec<f64>,
        fy: Vec<f64>,
    },
    Soa3d {
        fx: Vec<f64>,
        fy: Vec<f64>,
        fz: Vec<f64>,
    },
    Interleaved {
        dims: usize,
        num_nodes: usize,
        disp: Vec<f64>,
    },
}

impl FrScratch {
    fn new(num_nodes: usize, dims: usize) -> CoreResult<Self> {
        match dims {
            2 => Ok(Self::Soa2d {
                fx: vec![0.0; num_nodes],
                fy: vec![0.0; num_nodes],
            }),
            3 => Ok(Self::Soa3d {
                fx: vec![0.0; num_nodes],
                fy: vec![0.0; num_nodes],
                fz: vec![0.0; num_nodes],
            }),
            _ => {
                let total = num_nodes.checked_mul(dims).ok_or_else(|| {
                    CoreError::invalid_input("FR displacement buffer size overflow")
                })?;
                Ok(Self::Interleaved {
                    dims,
                    num_nodes,
                    disp: vec![0.0; total],
                })
            }
        }
    }

    #[inline]
    fn dims(&self) -> usize {
        match self {
            Self::Soa2d { .. } => 2,
            Self::Soa3d { .. } => 3,
            Self::Interleaved { dims, .. } => *dims,
        }
    }

    #[inline]
    fn zero_fill(&mut self) {
        match self {
            Self::Soa2d { fx, fy } => {
                fx.fill(0.0);
                fy.fill(0.0);
            }
            Self::Soa3d { fx, fy, fz } => {
                fx.fill(0.0);
                fy.fill(0.0);
                fz.fill(0.0);
            }
            Self::Interleaved { disp, .. } => disp.fill(0.0),
        }
    }

    #[inline]
    fn as_mut(&mut self) -> ForceBufferMut<'_> {
        match self {
            Self::Soa2d { fx, fy } => ForceBufferMut::Soa2d { x: fx, y: fy },
            Self::Soa3d { fx, fy, fz } => ForceBufferMut::Soa3d {
                x: fx,
                y: fy,
                z: fz,
            },
            Self::Interleaved {
                dims,
                num_nodes,
                disp,
            } => ForceBufferMut::Interleaved {
                values: disp,
                num_nodes: *num_nodes,
                dims: *dims,
            },
        }
    }

    #[inline]
    fn as_ref(&self) -> ForceBufferRef<'_> {
        match self {
            Self::Soa2d { fx, fy } => ForceBufferRef::Soa2d { x: fx, y: fy },
            Self::Soa3d { fx, fy, fz } => ForceBufferRef::Soa3d {
                x: fx,
                y: fy,
                z: fz,
            },
            Self::Interleaved {
                dims,
                num_nodes,
                disp,
            } => ForceBufferRef::Interleaved {
                values: disp,
                num_nodes: *num_nodes,
                dims: *dims,
            },
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct FrState {
    pub(super) config: FruchtermanReingoldConfig,
    pub(super) num_nodes: usize,
    pub(super) edges_u: Vec<u32>,
    pub(super) edges_v: Vec<u32>,
    pub(super) edges_w: Vec<f64>,
    pub(super) k: f64,
    pub(super) initial_temperature: f64,
    pub(super) locked_tangent_dim: Option<usize>,
    pub(super) scratch: Option<FrScratch>,
    pub(super) rng: DeterministicRng,
    pub(super) iter: usize,
    pub(super) status: SolverStatus,
}

impl FrState {
    #[inline]
    pub(super) fn current_temperature(&self) -> f64 {
        if self.config.iterations == 0 || self.iter >= self.config.iterations {
            return 0.0;
        }
        let rem = (self.config.iterations - self.iter) as f64;
        self.initial_temperature * (rem / (self.config.iterations as f64))
    }
}

/// Cooperative Fruchterman–Reingold (1991) layout solver implementing [`IterativeSolver`].
///
/// Parameterized at compile time by target [`RiemannianLayout`] `L`, repulsion backend `R`,
/// and step kernels `K`:
/// - [`Layout2d`](egraph_core::Layout2d) / [`Layout3d`](egraph_core::Layout3d):
///   supports [`Exact`](crate::Exact) (default), [`BarnesHut`](crate::BarnesHut),
///   [`Grid`](crate::Grid), and [`FrBackend`](crate::FrBackend).
/// - [`LayoutNd`](egraph_core::LayoutNd), [`ManifoldLayout2d`](egraph_core::ManifoldLayout2d),
///   and any external [`RiemannianLayout`] (e.g. `SurfaceLayout`): supports
///   [`Exact`](crate::Exact) (default) and rejects [`BarnesHut`](crate::BarnesHut) /
///   [`Grid`](crate::Grid) / [`FrBackend`](crate::FrBackend) at compile time:
///
/// ```compile_fail
/// use egraph_core::{Graph, LayoutNd};
/// use egraph_layout_force::{BarnesHut, FruchtermanReingoldConfig, FruchtermanReingoldSolver};
///
/// let g = Graph::<()>::from_unweighted_edges(3, &[(0, 1), (1, 2)], false, false).unwrap();
/// let _s = FruchtermanReingoldSolver::<LayoutNd<f64>, BarnesHut>::new(&g, FruchtermanReingoldConfig::new());
/// ```
///
/// ```compile_fail
/// use egraph_core::{Graph, ManifoldLayout2d};
/// use egraph_layout_force::{BarnesHut, FruchtermanReingoldConfig, FruchtermanReingoldSolver};
///
/// let g = Graph::<()>::from_unweighted_edges(3, &[(0, 1), (1, 2)], false, false).unwrap();
/// let _s = FruchtermanReingoldSolver::<ManifoldLayout2d<f64>, BarnesHut>::new(&g, FruchtermanReingoldConfig::new());
/// ```
///
/// ```compile_fail
/// use egraph_core::{Graph, LayoutNd};
/// use egraph_layout_force::{FruchtermanReingoldConfig, FruchtermanReingoldSolver, Grid};
///
/// let g = Graph::<()>::from_unweighted_edges(3, &[(0, 1), (1, 2)], false, false).unwrap();
/// let _s = FruchtermanReingoldSolver::<LayoutNd<f64>, Grid>::new(&g, FruchtermanReingoldConfig::new());
/// ```
#[derive(Debug)]
pub struct FruchtermanReingoldSolver<
    L: RiemannianLayout + DefaultFrBackend = Layout2d<f64>,
    R: FrRepulsion<L> = <L as DefaultFrBackend>::Backend,
    K: FrStepKernels<L> = BasicFrKernels,
> {
    pub(super) state: FrState,
    pub(super) backend: R,
    repulsion_state: R::State,
    pub(super) kernels: K,
    kernels_state: K::State,
    _layout: PhantomData<fn() -> L>,
}

impl<L, R, K> FruchtermanReingoldSolver<L, R, K>
where
    L: RiemannianLayout + DefaultFrBackend,
    R: FrRepulsion<L>,
    K: FrStepKernels<L>,
{
    pub(super) fn from_parts(
        state: FrState,
        backend: R,
        repulsion_state: R::State,
        kernels: K,
        kernels_state: K::State,
    ) -> Self {
        Self {
            state,
            backend,
            repulsion_state,
            kernels,
            kernels_state,
            _layout: PhantomData,
        }
    }
}

impl<L, R, K> Clone for FruchtermanReingoldSolver<L, R, K>
where
    L: RiemannianLayout + DefaultFrBackend,
    R: FrRepulsion<L> + Clone,
    R::State: Clone,
    K: FrStepKernels<L> + Clone,
    K::State: Clone,
{
    fn clone(&self) -> Self {
        Self {
            state: self.state.clone(),
            backend: self.backend.clone(),
            repulsion_state: self.repulsion_state.clone(),
            kernels: self.kernels.clone(),
            kernels_state: self.kernels_state.clone(),
            _layout: PhantomData,
        }
    }
}

impl<L, R, K> IterativeSolver for FruchtermanReingoldSolver<L, R, K>
where
    L: RiemannianLayout + DefaultFrBackend,
    R: FrRepulsion<L>,
    K: FrStepKernels<L>,
{
    type Target = L;

    fn validate_target(&self, target: &Self::Target) -> CoreResult<()> {
        if target.len() != self.state.num_nodes {
            return Err(CoreError::dimension_mismatch(
                self.state.num_nodes,
                target.len(),
                "FruchtermanReingoldSolver::validate_target",
            ));
        }
        let dims = target.tangent_dim();
        if dims == 0 && self.state.num_nodes > 0 {
            return Err(CoreError::invalid_input("tangent_dim must be >= 1"));
        }
        if let Some(prev) = self.state.locked_tangent_dim
            && prev != dims
        {
            return Err(CoreError::dimension_mismatch(
                prev,
                dims,
                "FruchtermanReingoldSolver::validate_target::dims",
            ));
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

        let n = self.state.num_nodes;
        let dims = target.tangent_dim();
        if self.state.locked_tangent_dim.is_none() {
            self.state.locked_tangent_dim = Some(dims);
        }

        let mut scratch = match self.state.scratch.take() {
            Some(existing) if existing.dims() == dims => existing,
            _ => FrScratch::new(n, dims)?,
        };

        let result = (|| -> CoreResult<()> {
            scratch.zero_fill();

            // 1. Repulsion via backend R specialized for space L.
            self.backend.accumulate_repulsion(
                &mut self.repulsion_state,
                target,
                self.state.k,
                self.state.iter,
                &mut self.state.rng,
                scratch.as_mut(),
            )?;

            // 2. Geodesic edge attraction & barycentric gravity via step kernels K.
            let attr_params = FrAttractionParams::new(
                &self.state.edges_u,
                &self.state.edges_v,
                &self.state.edges_w,
                self.state.k,
                self.state.config.gravity,
                self.state.config.gravity_anchor_limit,
            );
            self.kernels.compute_attraction_and_gravity(
                &mut self.kernels_state,
                target,
                &attr_params,
                scratch.as_mut(),
            )?;

            // 3. Temperature cooling and exponential map update via step kernels K.
            let temp = self.state.current_temperature();
            self.kernels
                .apply_update(&mut self.kernels_state, target, scratch.as_ref(), temp)?;
            Ok(())
        })();

        self.state.scratch = Some(scratch);
        if let Err(err) = result {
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

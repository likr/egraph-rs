use egraph_core::{
    CoreResult, Layout2d, Layout3d, LayoutNd, LayoutStorage, ManifoldLayout2d, RiemannianLayout,
    Scalar,
};

use crate::backends::{BarnesHut, Exact, LinearFft};

use super::dim3::{TsNet3dWorkspace, step_3d, validate_3d};
use super::manifold::{TsNetManifoldWorkspace, step_manifold, validate_manifold};
use super::nd::{TsNetNdWorkspace, step_nd, validate_nd};
use super::repulsion::{BasicTsNetKernels, TsNetRepulsion, TsNetStepKernels};
use super::riemannian::{TsNetRiemannianWorkspace, step_riemannian, validate_riemannian};
use super::space::TsNetCore;
use super::step2d::{TsNet2dWorkspace, step_2d, validate_2d};
use super::step2d_attraction_perm::{enter_permuted_2d, exit_permuted_2d};

#[derive(Debug, Clone)]
pub(super) enum TsNetSpaceKind {
    Euclidean2d(Box<TsNet2dWorkspace>),
    Euclidean3d(TsNet3dWorkspace),
    EuclideanNd(TsNetNdWorkspace),
    Manifold2d(TsNetManifoldWorkspace),
    Riemannian(TsNetRiemannianWorkspace),
}

/// Opaque per-space attraction/velocity/force scratch workspace for [`TsNetSolver`](super::TsNetSolver).
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct TsNetWorkspace(pub(super) TsNetSpaceKind);

impl TsNetWorkspace {
    #[cfg(test)]
    pub(super) fn vel_x_mut(&mut self) -> Option<&mut [f64]> {
        match &mut self.0 {
            TsNetSpaceKind::Euclidean2d(w) => Some(&mut w.vel_x),
            TsNetSpaceKind::Manifold2d(w) => Some(&mut w.vel),
            _ => None,
        }
    }

    #[cfg(test)]
    pub(super) fn vel_x(&self) -> Option<&[f64]> {
        match &self.0 {
            TsNetSpaceKind::Euclidean2d(w) => Some(&w.vel_x),
            TsNetSpaceKind::Manifold2d(w) => Some(&w.vel),
            _ => None,
        }
    }

    #[cfg(test)]
    pub(super) fn max_vel_2d_norm(&self) -> Option<f64> {
        match &self.0 {
            TsNetSpaceKind::Euclidean2d(w) => Some(
                w.vel_x
                    .iter()
                    .zip(w.vel_y.iter())
                    .map(|(&vx, &vy)| vx.hypot(vy))
                    .fold(0.0, f64::max),
            ),
            TsNetSpaceKind::Manifold2d(w) => Some(
                w.vel
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&[vx, vy]| vx.hypot(vy))
                    .fold(0.0, f64::max),
            ),
            _ => None,
        }
    }
}

/// Associates each target layout space with its default [`TsNetRepulsion`] backend and
/// [`TsNetStepKernels`].
///
/// External [`RiemannianLayout`](egraph_core::RiemannianLayout) types can declare a default
/// repulsion backend (e.g., [`Exact`]) and [`RiemannianTsNetKernels`](super::RiemannianTsNetKernels)
/// without modifying `egraph-layout-neighbor`.
pub trait DefaultTsNetBackend: LayoutStorage {
    /// Default repulsion backend used when `R` is omitted on [`TsNetSolver`](super::TsNetSolver).
    type Backend: TsNetRepulsion<Self>;
    /// Default step-kernel bundle used when `K` is omitted on [`TsNetSolver`](super::TsNetSolver).
    type StepKernels: TsNetStepKernels<Self>;

    #[doc(hidden)]
    #[inline]
    fn tsnet_init_dims() -> usize {
        0
    }

    #[doc(hidden)]
    fn init_tsnet_workspace(num_nodes: usize, any_entropy: bool) -> TsNetWorkspace
    where
        Self: Sized,
    {
        TsNetWorkspace(TsNetSpaceKind::Riemannian(TsNetRiemannianWorkspace::new(
            num_nodes,
            any_entropy,
        )))
    }

    #[doc(hidden)]
    fn validate_tsnet_target(&self, core: &TsNetCore, ws: &TsNetWorkspace) -> CoreResult<()>
    where
        Self: RiemannianLayout,
    {
        validate_riemannian(core, ws, self)
    }

    #[doc(hidden)]
    fn step_tsnet_target<R: TsNetRepulsion<Self>, K: TsNetStepKernels<Self>>(
        &mut self,
        core: &mut TsNetCore,
        ws: &mut TsNetWorkspace,
        backend: &R,
        backend_state: &mut R::State,
        kernels: &K,
        kernel_state: &mut K::State,
    ) -> CoreResult<()>
    where
        Self: RiemannianLayout,
    {
        step_riemannian(
            self,
            core,
            ws,
            backend,
            backend_state,
            kernels,
            kernel_state,
        )
    }

    #[doc(hidden)]
    #[inline]
    fn enter_permuted_tsnet_2d(&mut self, _core: &mut TsNetCore, _ws: &mut TsNetWorkspace) -> bool {
        false
    }

    #[doc(hidden)]
    #[inline]
    fn exit_permuted_tsnet_2d(&mut self, _core: &mut TsNetCore, _ws: &mut TsNetWorkspace) {}
}

impl<S: Scalar> DefaultTsNetBackend for Layout2d<S> {
    type Backend = LinearFft;
    type StepKernels = BasicTsNetKernels;

    #[inline]
    fn tsnet_init_dims() -> usize {
        2
    }

    #[inline]
    fn init_tsnet_workspace(num_nodes: usize, any_entropy: bool) -> TsNetWorkspace {
        TsNetWorkspace(TsNetSpaceKind::Euclidean2d(Box::new(
            TsNet2dWorkspace::new(num_nodes, any_entropy),
        )))
    }

    #[inline]
    fn validate_tsnet_target(&self, core: &TsNetCore, _ws: &TsNetWorkspace) -> CoreResult<()> {
        validate_2d(core, self)
    }

    #[inline]
    fn step_tsnet_target<R: TsNetRepulsion<Self>, K: TsNetStepKernels<Self>>(
        &mut self,
        core: &mut TsNetCore,
        ws: &mut TsNetWorkspace,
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

    #[inline]
    fn enter_permuted_tsnet_2d(&mut self, core: &mut TsNetCore, ws: &mut TsNetWorkspace) -> bool {
        enter_permuted_2d(self, core, ws)
    }

    #[inline]
    fn exit_permuted_tsnet_2d(&mut self, core: &mut TsNetCore, ws: &mut TsNetWorkspace) {
        exit_permuted_2d(self, core, ws);
    }
}

impl<S: Scalar> DefaultTsNetBackend for Layout3d<S> {
    type Backend = BarnesHut;
    type StepKernels = BasicTsNetKernels;

    #[inline]
    fn tsnet_init_dims() -> usize {
        3
    }

    #[inline]
    fn init_tsnet_workspace(num_nodes: usize, any_entropy: bool) -> TsNetWorkspace {
        TsNetWorkspace(TsNetSpaceKind::Euclidean3d(TsNet3dWorkspace::new(
            num_nodes,
            any_entropy,
        )))
    }

    #[inline]
    fn validate_tsnet_target(&self, core: &TsNetCore, _ws: &TsNetWorkspace) -> CoreResult<()> {
        validate_3d(core, self)
    }

    #[inline]
    fn step_tsnet_target<R: TsNetRepulsion<Self>, K: TsNetStepKernels<Self>>(
        &mut self,
        core: &mut TsNetCore,
        ws: &mut TsNetWorkspace,
        backend: &R,
        backend_state: &mut R::State,
        kernels: &K,
        kernel_state: &mut K::State,
    ) -> CoreResult<()> {
        step_3d(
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

impl<S: Scalar> DefaultTsNetBackend for LayoutNd<S> {
    type Backend = Exact;
    type StepKernels = BasicTsNetKernels;

    #[inline]
    fn init_tsnet_workspace(_num_nodes: usize, any_entropy: bool) -> TsNetWorkspace {
        TsNetWorkspace(TsNetSpaceKind::EuclideanNd(TsNetNdWorkspace::new(
            any_entropy,
        )))
    }

    #[inline]
    fn validate_tsnet_target(&self, core: &TsNetCore, ws: &TsNetWorkspace) -> CoreResult<()> {
        validate_nd(core, ws, self)
    }

    #[inline]
    fn step_tsnet_target<R: TsNetRepulsion<Self>, K: TsNetStepKernels<Self>>(
        &mut self,
        core: &mut TsNetCore,
        ws: &mut TsNetWorkspace,
        backend: &R,
        backend_state: &mut R::State,
        kernels: &K,
        kernel_state: &mut K::State,
    ) -> CoreResult<()> {
        step_nd(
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

impl<S: Scalar> DefaultTsNetBackend for ManifoldLayout2d<S> {
    type Backend = Exact;
    type StepKernels = BasicTsNetKernels;

    #[inline]
    fn tsnet_init_dims() -> usize {
        2
    }

    #[inline]
    fn init_tsnet_workspace(num_nodes: usize, any_entropy: bool) -> TsNetWorkspace {
        TsNetWorkspace(TsNetSpaceKind::Manifold2d(TsNetManifoldWorkspace::new(
            num_nodes,
            any_entropy,
        )))
    }

    #[inline]
    fn validate_tsnet_target(&self, core: &TsNetCore, ws: &TsNetWorkspace) -> CoreResult<()> {
        validate_manifold(core, ws, self)
    }

    #[inline]
    fn step_tsnet_target<R: TsNetRepulsion<Self>, K: TsNetStepKernels<Self>>(
        &mut self,
        core: &mut TsNetCore,
        ws: &mut TsNetWorkspace,
        backend: &R,
        backend_state: &mut R::State,
        kernels: &K,
        kernel_state: &mut K::State,
    ) -> CoreResult<()> {
        step_manifold(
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

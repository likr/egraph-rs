use egraph_core::{CoreError, CoreResult, Layout2d, Layout3d, Scalar};
use egraph_spatial_fft::{FieldRepulsionKernel, FitFieldStats};

use crate::backends::{BarnesHut, Exact, TsNetBackend2d, TsNetBackend3d};

use super::repulsion::TsNetRepulsion;
#[doc(hidden)]
pub use super::repulsion_auto::{Auto2dState, Auto3dState};
use super::repulsion_fft::FitFft2dState;
use super::repulsion_impls::{BarnesHut2dState, BarnesHut3dState, ExactTsNetState};

#[derive(Debug, Clone)]
enum Backend2dStateInner<S: Scalar> {
    Exact(ExactTsNetState),
    BarnesHut(BarnesHut2dState<S>),
    FitFft(FitFft2dState<S>),
    LinearFft(FitFft2dState<S>),
    Auto(Auto2dState<S>),
}

/// Workspace state for [`TsNetBackend2d`] repulsion in [`TsNetSolver`](super::TsNetSolver).
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct Backend2dState<S: Scalar>(Backend2dStateInner<S>);

#[derive(Debug, Clone)]
enum Backend3dStateInner<S: Scalar> {
    Exact(ExactTsNetState),
    BarnesHut(Box<BarnesHut3dState<S>>),
    Auto(Auto3dState<S>),
}

/// Workspace state for [`TsNetBackend3d`] repulsion in [`TsNetSolver`](super::TsNetSolver).
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct Backend3dState<S: Scalar>(Backend3dStateInner<S>);

impl<S: Scalar> TsNetRepulsion<Layout2d<S>> for TsNetBackend2d {
    type State = Backend2dState<S>;

    fn validate_config(&self) -> CoreResult<()> {
        self.validate()
    }

    fn init_state(
        &self,
        num_nodes: usize,
        epsilon_r: f64,
        any_entropy: bool,
        init_entropy: bool,
    ) -> CoreResult<Self::State> {
        Ok(Backend2dState(match self {
            Self::Exact(b) => {
                Backend2dStateInner::Exact(<Exact as TsNetRepulsion<Layout2d<S>>>::init_state(
                    b,
                    num_nodes,
                    epsilon_r,
                    any_entropy,
                    init_entropy,
                )?)
            }
            Self::BarnesHut(b) => Backend2dStateInner::BarnesHut(<BarnesHut as TsNetRepulsion<
                Layout2d<S>,
            >>::init_state(
                b,
                num_nodes,
                epsilon_r,
                any_entropy,
                init_entropy,
            )?),
            Self::FitFft(b) => Backend2dStateInner::FitFft(b.init_state(
                num_nodes,
                epsilon_r,
                any_entropy,
                init_entropy,
            )?),
            Self::LinearFft(b) => Backend2dStateInner::LinearFft(b.init_state(
                num_nodes,
                epsilon_r,
                any_entropy,
                init_entropy,
            )?),
            Self::Auto(b) => Backend2dStateInner::Auto(b.init_state(
                num_nodes,
                epsilon_r,
                any_entropy,
                init_entropy,
            )?),
        }))
    }

    fn on_stage_enter(
        &self,
        state: &mut Self::State,
        epsilon_r: f64,
        compute_entropy: bool,
    ) -> CoreResult<()> {
        match (self, &mut state.0) {
            (Self::FitFft(b), Backend2dStateInner::FitFft(st)) => {
                b.on_stage_enter(st, epsilon_r, compute_entropy)
            }
            (Self::LinearFft(b), Backend2dStateInner::LinearFft(st)) => {
                b.on_stage_enter(st, epsilon_r, compute_entropy)
            }
            (Self::Auto(b), Backend2dStateInner::Auto(st)) => {
                b.on_stage_enter(st, epsilon_r, compute_entropy)
            }
            _ => Ok(()),
        }
    }

    #[inline]
    fn supports_repulsion_kernel(&self, kernel: FieldRepulsionKernel) -> bool {
        match self {
            Self::Exact(_) | Self::FitFft(_) | Self::LinearFft(_) | Self::Auto(_) => true,
            Self::BarnesHut(_) => matches!(kernel, FieldRepulsionKernel::Cauchy),
        }
    }

    fn compute_repulsion(
        &self,
        state: &mut Self::State,
        layout: &Layout2d<S>,
        epsilon_r: f64,
        compute_entropy: bool,
        rep_forces: &mut [f64],
        ent_forces: &mut [f64],
    ) -> CoreResult<()> {
        self.compute_repulsion_with_kernel(
            state,
            layout,
            FieldRepulsionKernel::Cauchy,
            epsilon_r,
            compute_entropy,
            rep_forces,
            ent_forces,
        )
    }

    fn compute_repulsion_with_kernel(
        &self,
        state: &mut Self::State,
        layout: &Layout2d<S>,
        kernel: FieldRepulsionKernel,
        epsilon_r: f64,
        compute_entropy: bool,
        rep_forces: &mut [f64],
        ent_forces: &mut [f64],
    ) -> CoreResult<()> {
        match (self, &mut state.0) {
            (Self::Exact(b), Backend2dStateInner::Exact(st)) => b.compute_repulsion_with_kernel(
                st,
                layout,
                kernel,
                epsilon_r,
                compute_entropy,
                rep_forces,
                ent_forces,
            ),
            (Self::BarnesHut(b), Backend2dStateInner::BarnesHut(st)) => b
                .compute_repulsion_with_kernel(
                    st,
                    layout,
                    kernel,
                    epsilon_r,
                    compute_entropy,
                    rep_forces,
                    ent_forces,
                ),
            (Self::FitFft(b), Backend2dStateInner::FitFft(st)) => b.compute_repulsion_with_kernel(
                st,
                layout,
                kernel,
                epsilon_r,
                compute_entropy,
                rep_forces,
                ent_forces,
            ),
            (Self::LinearFft(b), Backend2dStateInner::LinearFft(st)) => b
                .compute_repulsion_with_kernel(
                    st,
                    layout,
                    kernel,
                    epsilon_r,
                    compute_entropy,
                    rep_forces,
                    ent_forces,
                ),
            (Self::Auto(b), Backend2dStateInner::Auto(st)) => b.compute_repulsion_with_kernel(
                st,
                layout,
                kernel,
                epsilon_r,
                compute_entropy,
                rep_forces,
                ent_forces,
            ),
            _ => Err(CoreError::numerical_breakdown(
                "TsNetBackend2d variant mismatch",
            )),
        }
    }

    #[inline]
    fn last_fft_stats<'a>(&self, state: &'a Self::State) -> Option<&'a FitFieldStats> {
        match (self, &state.0) {
            (Self::FitFft(b), Backend2dStateInner::FitFft(st)) => b.last_fft_stats(st),
            (Self::LinearFft(b), Backend2dStateInner::LinearFft(st)) => b.last_fft_stats(st),
            (Self::Auto(b), Backend2dStateInner::Auto(st)) => b.last_fft_stats(st),
            _ => None,
        }
    }

    #[inline]
    fn total_fft_2d_calls(&self, state: &Self::State) -> u64 {
        match (self, &state.0) {
            (Self::FitFft(b), Backend2dStateInner::FitFft(st)) => b.total_fft_2d_calls(st),
            (Self::LinearFft(b), Backend2dStateInner::LinearFft(st)) => b.total_fft_2d_calls(st),
            (Self::Auto(b), Backend2dStateInner::Auto(st)) => b.total_fft_2d_calls(st),
            _ => 0,
        }
    }
}

impl<S: Scalar> TsNetRepulsion<Layout3d<S>> for TsNetBackend3d {
    type State = Backend3dState<S>;

    fn validate_config(&self) -> CoreResult<()> {
        self.validate()
    }

    fn init_state(
        &self,
        num_nodes: usize,
        epsilon_r: f64,
        any_entropy: bool,
        init_entropy: bool,
    ) -> CoreResult<Self::State> {
        Ok(Backend3dState(match self {
            Self::Exact(b) => {
                Backend3dStateInner::Exact(<Exact as TsNetRepulsion<Layout3d<S>>>::init_state(
                    b,
                    num_nodes,
                    epsilon_r,
                    any_entropy,
                    init_entropy,
                )?)
            }
            Self::BarnesHut(b) => {
                Backend3dStateInner::BarnesHut(Box::new(<BarnesHut as TsNetRepulsion<
                    Layout3d<S>,
                >>::init_state(
                    b,
                    num_nodes,
                    epsilon_r,
                    any_entropy,
                    init_entropy,
                )?))
            }
            Self::Auto(b) => Backend3dStateInner::Auto(b.init_state(
                num_nodes,
                epsilon_r,
                any_entropy,
                init_entropy,
            )?),
        }))
    }

    #[inline]
    fn supports_repulsion_kernel(&self, kernel: FieldRepulsionKernel) -> bool {
        match self {
            Self::Exact(_) => true,
            Self::BarnesHut(_) | Self::Auto(_) => matches!(kernel, FieldRepulsionKernel::Cauchy),
        }
    }

    fn compute_repulsion(
        &self,
        state: &mut Self::State,
        layout: &Layout3d<S>,
        epsilon_r: f64,
        compute_entropy: bool,
        rep_forces: &mut [f64],
        ent_forces: &mut [f64],
    ) -> CoreResult<()> {
        self.compute_repulsion_with_kernel(
            state,
            layout,
            FieldRepulsionKernel::Cauchy,
            epsilon_r,
            compute_entropy,
            rep_forces,
            ent_forces,
        )
    }

    fn compute_repulsion_with_kernel(
        &self,
        state: &mut Self::State,
        layout: &Layout3d<S>,
        kernel: FieldRepulsionKernel,
        epsilon_r: f64,
        compute_entropy: bool,
        rep_forces: &mut [f64],
        ent_forces: &mut [f64],
    ) -> CoreResult<()> {
        match (self, &mut state.0) {
            (Self::Exact(b), Backend3dStateInner::Exact(st)) => b.compute_repulsion_with_kernel(
                st,
                layout,
                kernel,
                epsilon_r,
                compute_entropy,
                rep_forces,
                ent_forces,
            ),
            (Self::BarnesHut(b), Backend3dStateInner::BarnesHut(st)) => b
                .compute_repulsion_with_kernel(
                    st.as_mut(),
                    layout,
                    kernel,
                    epsilon_r,
                    compute_entropy,
                    rep_forces,
                    ent_forces,
                ),
            (Self::Auto(b), Backend3dStateInner::Auto(st)) => b.compute_repulsion_with_kernel(
                st,
                layout,
                kernel,
                epsilon_r,
                compute_entropy,
                rep_forces,
                ent_forces,
            ),
            _ => Err(CoreError::numerical_breakdown(
                "TsNetBackend3d variant mismatch",
            )),
        }
    }
}

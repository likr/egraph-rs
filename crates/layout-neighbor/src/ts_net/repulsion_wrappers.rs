use egraph_core::{CoreError, CoreResult, Layout2d, Scalar};
use egraph_spatial_fft::{EntropyKernel, FieldRepulsionKernel, FitFieldStats};

use crate::backends::{BarnesHut, Exact, TsNetBackend2d};

use super::repulsion::{TsNetRepulsion, TsNetRepulsion2dView};
#[doc(hidden)]
pub use super::repulsion_auto::{Auto2dState, Auto3dState};
use super::repulsion_barnes_hut::BarnesHut2dState;
use super::repulsion_fft::FitFft2dState;
use super::repulsion_impls::ExactTsNetState;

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
        self.init_state_with_config(num_nodes, epsilon_r, any_entropy, init_entropy, None, 0.005)
    }

    fn init_state_with_config(
        &self,
        num_nodes: usize,
        epsilon_r: f64,
        any_entropy: bool,
        init_entropy: bool,
        entropy_kernel: Option<EntropyKernel>,
        kernel_cache_tolerance: f64,
    ) -> CoreResult<Self::State> {
        Ok(Backend2dState(match self {
            Self::Exact(b) => Backend2dStateInner::Exact(
                <Exact as TsNetRepulsion<Layout2d<S>>>::init_state_with_config(
                    b,
                    num_nodes,
                    epsilon_r,
                    any_entropy,
                    init_entropy,
                    entropy_kernel,
                    kernel_cache_tolerance,
                )?,
            ),
            Self::BarnesHut(b) => Backend2dStateInner::BarnesHut(<BarnesHut as TsNetRepulsion<
                Layout2d<S>,
            >>::init_state_with_config(
                b,
                num_nodes,
                epsilon_r,
                any_entropy,
                init_entropy,
                entropy_kernel,
                kernel_cache_tolerance,
            )?),
            Self::FitFft(b) => Backend2dStateInner::FitFft(b.init_state_with_config(
                num_nodes,
                epsilon_r,
                any_entropy,
                init_entropy,
                entropy_kernel,
                kernel_cache_tolerance,
            )?),
            Self::LinearFft(b) => Backend2dStateInner::LinearFft(b.init_state_with_config(
                num_nodes,
                epsilon_r,
                any_entropy,
                init_entropy,
                entropy_kernel,
                kernel_cache_tolerance,
            )?),
            Self::Auto(b) => Backend2dStateInner::Auto(b.init_state_with_config(
                num_nodes,
                epsilon_r,
                any_entropy,
                init_entropy,
                entropy_kernel,
                kernel_cache_tolerance,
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

    fn on_stage_enter_with_kernels(
        &self,
        state: &mut Self::State,
        epsilon_r: f64,
        compute_entropy: bool,
        entropy_kernel: Option<EntropyKernel>,
        kernel_cache_tolerance: f64,
    ) -> CoreResult<()> {
        match (self, &mut state.0) {
            (Self::FitFft(b), Backend2dStateInner::FitFft(st)) => b.on_stage_enter_with_kernels(
                st,
                epsilon_r,
                compute_entropy,
                entropy_kernel,
                kernel_cache_tolerance,
            ),
            (Self::LinearFft(b), Backend2dStateInner::LinearFft(st)) => b
                .on_stage_enter_with_kernels(
                    st,
                    epsilon_r,
                    compute_entropy,
                    entropy_kernel,
                    kernel_cache_tolerance,
                ),
            (Self::Auto(b), Backend2dStateInner::Auto(st)) => b.on_stage_enter_with_kernels(
                st,
                epsilon_r,
                compute_entropy,
                entropy_kernel,
                kernel_cache_tolerance,
            ),
            _ => Ok(()),
        }
    }

    #[inline]
    fn has_builtin_step_kernels(&self) -> bool {
        true
    }

    #[inline]
    fn default_entropy_kernel_for_state(&self, state: &Self::State) -> EntropyKernel {
        match (self, &state.0) {
            (Self::FitFft(_), _) | (Self::LinearFft(_), _) => EntropyKernel::InverseSquaredSoftened,
            (Self::Auto(b), Backend2dStateInner::Auto(st)) => {
                b.default_entropy_kernel_for_state(st)
            }
            _ => EntropyKernel::InverseDistanceLinear,
        }
    }

    #[inline]
    fn supports_repulsion_kernel(&self, kernel: FieldRepulsionKernel) -> bool {
        match self {
            Self::Exact(_) | Self::FitFft(_) | Self::LinearFft(_) | Self::Auto(_) => true,
            Self::BarnesHut(_) => matches!(kernel, FieldRepulsionKernel::Cauchy),
        }
    }

    #[inline]
    fn supports_entropy_kernel(&self, _kernel: EntropyKernel) -> bool {
        true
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
        let ek = self.default_entropy_kernel_for_state(state);
        self.compute_repulsion_with_kernels(
            state,
            layout,
            FieldRepulsionKernel::Cauchy,
            ek,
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
        let ek = self.default_entropy_kernel_for_state(state);
        self.compute_repulsion_with_kernels(
            state,
            layout,
            kernel,
            ek,
            epsilon_r,
            compute_entropy,
            rep_forces,
            ent_forces,
        )
    }

    fn compute_repulsion_with_kernels(
        &self,
        state: &mut Self::State,
        layout: &Layout2d<S>,
        kernel: FieldRepulsionKernel,
        entropy_kernel: EntropyKernel,
        epsilon_r: f64,
        compute_entropy: bool,
        rep_forces: &mut [f64],
        ent_forces: &mut [f64],
    ) -> CoreResult<()> {
        match (self, &mut state.0) {
            (Self::Exact(b), Backend2dStateInner::Exact(st)) => b.compute_repulsion_with_kernels(
                st,
                layout,
                kernel,
                entropy_kernel,
                epsilon_r,
                compute_entropy,
                rep_forces,
                ent_forces,
            ),
            (Self::BarnesHut(b), Backend2dStateInner::BarnesHut(st)) => b
                .compute_repulsion_with_kernels(
                    st,
                    layout,
                    kernel,
                    entropy_kernel,
                    epsilon_r,
                    compute_entropy,
                    rep_forces,
                    ent_forces,
                ),
            (Self::FitFft(b), Backend2dStateInner::FitFft(st)) => b.compute_repulsion_with_kernels(
                st,
                layout,
                kernel,
                entropy_kernel,
                epsilon_r,
                compute_entropy,
                rep_forces,
                ent_forces,
            ),
            (Self::LinearFft(b), Backend2dStateInner::LinearFft(st)) => b
                .compute_repulsion_with_kernels(
                    st,
                    layout,
                    kernel,
                    entropy_kernel,
                    epsilon_r,
                    compute_entropy,
                    rep_forces,
                    ent_forces,
                ),
            (Self::Auto(b), Backend2dStateInner::Auto(st)) => b.compute_repulsion_with_kernels(
                st,
                layout,
                kernel,
                entropy_kernel,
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

    fn try_compute_repulsion_2d_soa<'a>(
        &self,
        state: &'a mut Self::State,
        layout: &Layout2d<S>,
        kernel: FieldRepulsionKernel,
        entropy_kernel: EntropyKernel,
        epsilon_r: f64,
        compute_entropy: bool,
    ) -> Option<CoreResult<TsNetRepulsion2dView<'a>>> {
        match (self, &mut state.0) {
            (Self::Exact(b), Backend2dStateInner::Exact(st)) => b.try_compute_repulsion_2d_soa(
                st,
                layout,
                kernel,
                entropy_kernel,
                epsilon_r,
                compute_entropy,
            ),
            (Self::BarnesHut(b), Backend2dStateInner::BarnesHut(st)) => b
                .try_compute_repulsion_2d_soa(
                    st,
                    layout,
                    kernel,
                    entropy_kernel,
                    epsilon_r,
                    compute_entropy,
                ),
            (Self::FitFft(b), Backend2dStateInner::FitFft(st)) => b.try_compute_repulsion_2d_soa(
                st,
                layout,
                kernel,
                entropy_kernel,
                epsilon_r,
                compute_entropy,
            ),
            (Self::LinearFft(b), Backend2dStateInner::LinearFft(st)) => b
                .try_compute_repulsion_2d_soa(
                    st,
                    layout,
                    kernel,
                    entropy_kernel,
                    epsilon_r,
                    compute_entropy,
                ),
            (Self::Auto(b), Backend2dStateInner::Auto(st)) => b.try_compute_repulsion_2d_soa(
                st,
                layout,
                kernel,
                entropy_kernel,
                epsilon_r,
                compute_entropy,
            ),
            _ => Some(Err(CoreError::numerical_breakdown(
                "TsNetBackend2d variant mismatch",
            ))),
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

use egraph_core::{CoreError, CoreResult, ForceBufferMut, Layout2d, Scalar};
use egraph_spatial_fft::{EntropyKernel, FieldRepulsionKernel, FitFieldStats, IbFftConfig};

use crate::backends::{BarnesHut, Exact, FitFft, LinearFft, TsNetBackend2d};

use super::repulsion::TsNetRepulsion;
use super::repulsion_barnes_hut::BarnesHut2dState;
use super::repulsion_fft::FitFft2dState;
use super::repulsion_impls::ExactTsNetState;

#[derive(Debug, Clone)]
enum Backend2dStateInner<S: Scalar> {
    Exact(ExactTsNetState),
    BarnesHut(BarnesHut2dState<S>),
    FitFft(FitFft2dState<S>),
    LinearFft(FitFft2dState<S>),
}

/// Workspace state for [`TsNetBackend2d`] repulsion in [`TsNetSolver`](super::TsNetSolver).
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct Backend2dState<S: Scalar>(Backend2dStateInner<S>);

impl<S: Scalar> TsNetRepulsion<Layout2d<S>> for TsNetBackend2d {
    type State = Backend2dState<S>;

    fn validate(&self) -> CoreResult<()> {
        TsNetBackend2d::validate(self)
    }

    fn init_state(
        &self,
        num_nodes: usize,
        epsilon_r: f64,
        any_entropy: bool,
        init_entropy: bool,
        entropy_kernel: EntropyKernel,
    ) -> CoreResult<Self::State> {
        Ok(Backend2dState(match self {
            Self::Exact(b) => {
                Backend2dStateInner::Exact(<Exact as TsNetRepulsion<Layout2d<S>>>::init_state(
                    b,
                    num_nodes,
                    epsilon_r,
                    any_entropy,
                    init_entropy,
                    entropy_kernel,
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
                entropy_kernel,
            )?),
            Self::FitFft(b) => {
                Backend2dStateInner::FitFft(<FitFft as TsNetRepulsion<Layout2d<S>>>::init_state(
                    b,
                    num_nodes,
                    epsilon_r,
                    any_entropy,
                    init_entropy,
                    entropy_kernel,
                )?)
            }
            Self::LinearFft(b) => Backend2dStateInner::LinearFft(<LinearFft as TsNetRepulsion<
                Layout2d<S>,
            >>::init_state(
                b,
                num_nodes,
                epsilon_r,
                any_entropy,
                init_entropy,
                entropy_kernel,
            )?),
        }))
    }

    fn on_stage_enter(
        &self,
        state: &mut Self::State,
        epsilon_r: f64,
        compute_entropy: bool,
        entropy_kernel: EntropyKernel,
    ) -> CoreResult<()> {
        match (self, &mut state.0) {
            (Self::FitFft(b), Backend2dStateInner::FitFft(st)) => {
                <FitFft as TsNetRepulsion<Layout2d<S>>>::on_stage_enter(
                    b,
                    st,
                    epsilon_r,
                    compute_entropy,
                    entropy_kernel,
                )
            }
            (Self::LinearFft(b), Backend2dStateInner::LinearFft(st)) => {
                <LinearFft as TsNetRepulsion<Layout2d<S>>>::on_stage_enter(
                    b,
                    st,
                    epsilon_r,
                    compute_entropy,
                    entropy_kernel,
                )
            }
            _ => Ok(()),
        }
    }

    #[inline]
    fn supports_repulsion_kernel(&self, kernel: FieldRepulsionKernel) -> bool {
        match self {
            Self::Exact(_) | Self::FitFft(_) | Self::LinearFft(_) => true,
            Self::BarnesHut(_) => matches!(kernel, FieldRepulsionKernel::Cauchy),
        }
    }

    #[inline]
    fn supports_entropy_kernel(&self, _kernel: EntropyKernel) -> bool {
        true
    }

    fn evaluate_repulsion(
        &self,
        state: &mut Self::State,
        layout: &Layout2d<S>,
        kernel: FieldRepulsionKernel,
        entropy_kernel: EntropyKernel,
        epsilon_r: f64,
        compute_entropy: bool,
        rep_out: ForceBufferMut<'_>,
        ent_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        match (self, &mut state.0) {
            (Self::Exact(b), Backend2dStateInner::Exact(st)) => b.evaluate_repulsion(
                st,
                layout,
                kernel,
                entropy_kernel,
                epsilon_r,
                compute_entropy,
                rep_out,
                ent_out,
            ),
            (Self::BarnesHut(b), Backend2dStateInner::BarnesHut(st)) => b.evaluate_repulsion(
                st,
                layout,
                kernel,
                entropy_kernel,
                epsilon_r,
                compute_entropy,
                rep_out,
                ent_out,
            ),
            (Self::FitFft(b), Backend2dStateInner::FitFft(st)) => b.evaluate_repulsion(
                st,
                layout,
                kernel,
                entropy_kernel,
                epsilon_r,
                compute_entropy,
                rep_out,
                ent_out,
            ),
            (Self::LinearFft(b), Backend2dStateInner::LinearFft(st)) => b.evaluate_repulsion(
                st,
                layout,
                kernel,
                entropy_kernel,
                epsilon_r,
                compute_entropy,
                rep_out,
                ent_out,
            ),
            _ => Err(CoreError::numerical_breakdown(
                "TsNetBackend2d variant mismatch",
            )),
        }
    }

    #[inline]
    fn last_fft_stats<'a>(&self, state: &'a Self::State) -> Option<&'a FitFieldStats> {
        match (self, &state.0) {
            (Self::FitFft(b), Backend2dStateInner::FitFft(st)) => {
                <FitFft as TsNetRepulsion<Layout2d<S>>>::last_fft_stats(b, st)
            }
            (Self::LinearFft(b), Backend2dStateInner::LinearFft(st)) => {
                <LinearFft as TsNetRepulsion<Layout2d<S>>>::last_fft_stats(b, st)
            }
            _ => None,
        }
    }

    #[inline]
    fn total_fft_2d_calls(&self, state: &Self::State) -> u64 {
        match (self, &state.0) {
            (Self::FitFft(b), Backend2dStateInner::FitFft(st)) => {
                <FitFft as TsNetRepulsion<Layout2d<S>>>::total_fft_2d_calls(b, st)
            }
            (Self::LinearFft(b), Backend2dStateInner::LinearFft(st)) => {
                <LinearFft as TsNetRepulsion<Layout2d<S>>>::total_fft_2d_calls(b, st)
            }
            _ => 0,
        }
    }

    #[inline]
    fn total_repulsion_refreshes(&self, state: &Self::State) -> u64 {
        match (self, &state.0) {
            (Self::FitFft(b), Backend2dStateInner::FitFft(st)) => {
                <FitFft as TsNetRepulsion<Layout2d<S>>>::total_repulsion_refreshes(b, st)
            }
            (Self::LinearFft(b), Backend2dStateInner::LinearFft(st)) => {
                <LinearFft as TsNetRepulsion<Layout2d<S>>>::total_repulsion_refreshes(b, st)
            }
            _ => 0,
        }
    }

    #[inline]
    fn last_virial_q(&self, state: &Self::State) -> Option<f64> {
        match (self, &state.0) {
            (Self::FitFft(b), Backend2dStateInner::FitFft(st)) => {
                <FitFft as TsNetRepulsion<Layout2d<S>>>::last_virial_q(b, st)
            }
            (Self::LinearFft(b), Backend2dStateInner::LinearFft(st)) => {
                <LinearFft as TsNetRepulsion<Layout2d<S>>>::last_virial_q(b, st)
            }
            _ => None,
        }
    }

    #[inline]
    fn last_phi_1<'a>(&self, state: &'a Self::State) -> Option<&'a [f64]> {
        match (self, &state.0) {
            (Self::Exact(b), Backend2dStateInner::Exact(st)) => {
                <Exact as TsNetRepulsion<Layout2d<S>>>::last_phi_1(b, st)
            }
            _ => None,
        }
    }

    #[inline]
    fn last_total_z(&self, state: &Self::State) -> Option<f64> {
        match (self, &state.0) {
            (Self::Exact(b), Backend2dStateInner::Exact(st)) => {
                <Exact as TsNetRepulsion<Layout2d<S>>>::last_total_z(b, st)
            }
            (Self::FitFft(b), Backend2dStateInner::FitFft(st)) => {
                <FitFft as TsNetRepulsion<Layout2d<S>>>::last_total_z(b, st)
            }
            (Self::LinearFft(b), Backend2dStateInner::LinearFft(st)) => {
                <LinearFft as TsNetRepulsion<Layout2d<S>>>::last_total_z(b, st)
            }
            _ => None,
        }
    }

    #[inline]
    fn last_grid_h_max(&self, state: &Self::State) -> Option<f64> {
        match (self, &state.0) {
            (Self::FitFft(b), Backend2dStateInner::FitFft(st)) => {
                <FitFft as TsNetRepulsion<Layout2d<S>>>::last_grid_h_max(b, st)
            }
            (Self::LinearFft(b), Backend2dStateInner::LinearFft(st)) => {
                <LinearFft as TsNetRepulsion<Layout2d<S>>>::last_grid_h_max(b, st)
            }
            _ => None,
        }
    }

    #[inline]
    fn virial_ibfft_config(&self) -> Option<IbFftConfig> {
        match self {
            Self::FitFft(b) => <FitFft as TsNetRepulsion<Layout2d<S>>>::virial_ibfft_config(b),
            Self::LinearFft(b) => {
                <LinearFft as TsNetRepulsion<Layout2d<S>>>::virial_ibfft_config(b)
            }
            _ => None,
        }
    }

    #[inline]
    fn validate_polish_config(
        &self,
        polish: &super::scale_polish::ScaleNormalizedPolishConfig,
    ) -> CoreResult<()> {
        match self {
            Self::FitFft(b) => {
                <FitFft as TsNetRepulsion<Layout2d<S>>>::validate_polish_config(b, polish)
            }
            Self::LinearFft(b) => {
                <LinearFft as TsNetRepulsion<Layout2d<S>>>::validate_polish_config(b, polish)
            }
            _ => Ok(()),
        }
    }

    fn on_polish_enter(&self, state: &mut Self::State, gamma_end: f64) -> CoreResult<()> {
        match (self, &mut state.0) {
            (Self::FitFft(b), Backend2dStateInner::FitFft(st)) => {
                <FitFft as TsNetRepulsion<Layout2d<S>>>::on_polish_enter(b, st, gamma_end)
            }
            (Self::LinearFft(b), Backend2dStateInner::LinearFft(st)) => {
                <LinearFft as TsNetRepulsion<Layout2d<S>>>::on_polish_enter(b, st, gamma_end)
            }
            _ => Ok(()),
        }
    }
}

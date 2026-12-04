use egraph_core::{CoreResult, Layout2d, Layout3d, Scalar};
#[cfg(test)]
use egraph_spatial_fft::FitField2d;
use egraph_spatial_fft::{EntropyKernel, FieldRepulsionKernel, FitFieldStats};

use crate::backends::{Auto2d, Auto3d, BarnesHut, Exact};

use super::repulsion::{TsNetRepulsion, TsNetRepulsion2dView};
use super::repulsion_barnes_hut::BarnesHut3dState;
use super::repulsion_fft::FitFft2dState;
use super::repulsion_impls::ExactTsNetState;

#[derive(Debug, Clone)]
enum Auto2dStateInner<S: Scalar> {
    Exact(ExactTsNetState),
    LinearFft(Box<FitFft2dState<S>>),
}

/// Workspace state for [`Auto2d`] repulsion in [`TsNetSolver`](super::TsNetSolver).
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct Auto2dState<S: Scalar>(Auto2dStateInner<S>);

impl<S: Scalar> Auto2dState<S> {
    #[cfg(test)]
    pub(super) fn is_exact(&self) -> bool {
        matches!(self.0, Auto2dStateInner::Exact(_))
    }

    #[cfg(test)]
    pub(super) fn fit_field(&self) -> Option<&FitField2d<S>> {
        match &self.0 {
            Auto2dStateInner::Exact(_) => None,
            Auto2dStateInner::LinearFft(st) => Some(&st.fit_field),
        }
    }
}

#[derive(Debug, Clone)]
enum Auto3dStateInner<S: Scalar> {
    Exact(ExactTsNetState),
    BarnesHut(Box<BarnesHut3dState<S>>),
}

/// Workspace state for [`Auto3d`] repulsion in [`TsNetSolver`](super::TsNetSolver).
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct Auto3dState<S: Scalar>(Auto3dStateInner<S>);

impl<S: Scalar> Auto3dState<S> {
    #[cfg(test)]
    pub(super) fn is_exact(&self) -> bool {
        matches!(self.0, Auto3dStateInner::Exact(_))
    }
}

impl<S: Scalar> TsNetRepulsion<Layout2d<S>> for Auto2d {
    type State = Auto2dState<S>;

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
        self.init_state_with_config(
            num_nodes,
            epsilon_r,
            any_entropy,
            init_entropy,
            None,
            self.linear_fft.kernel_cache_tolerance,
        )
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
        if num_nodes <= self.exact_threshold {
            Ok(Auto2dState(Auto2dStateInner::Exact(
                <Exact as TsNetRepulsion<Layout2d<S>>>::init_state_with_config(
                    &Exact::new(),
                    num_nodes,
                    epsilon_r,
                    any_entropy,
                    init_entropy,
                    entropy_kernel,
                    kernel_cache_tolerance,
                )?,
            )))
        } else {
            Ok(Auto2dState(Auto2dStateInner::LinearFft(Box::new(
                self.linear_fft.init_state_with_config(
                    num_nodes,
                    epsilon_r,
                    any_entropy,
                    init_entropy,
                    entropy_kernel,
                    kernel_cache_tolerance,
                )?,
            ))))
        }
    }

    fn on_stage_enter(
        &self,
        state: &mut Self::State,
        epsilon_r: f64,
        compute_entropy: bool,
    ) -> CoreResult<()> {
        match &mut state.0 {
            Auto2dStateInner::Exact(_) => Ok(()),
            Auto2dStateInner::LinearFft(st) => {
                self.linear_fft
                    .on_stage_enter(st, epsilon_r, compute_entropy)
            }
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
        match &mut state.0 {
            Auto2dStateInner::Exact(_) => Ok(()),
            Auto2dStateInner::LinearFft(st) => self.linear_fft.on_stage_enter_with_kernels(
                st,
                epsilon_r,
                compute_entropy,
                entropy_kernel,
                kernel_cache_tolerance,
            ),
        }
    }

    #[inline]
    fn has_builtin_step_kernels(&self) -> bool {
        true
    }

    #[inline]
    fn default_entropy_kernel_for_state(&self, state: &Self::State) -> EntropyKernel {
        match &state.0 {
            Auto2dStateInner::Exact(_) => EntropyKernel::InverseDistanceLinear,
            Auto2dStateInner::LinearFft(_) => EntropyKernel::InverseSquaredSoftened,
        }
    }

    #[inline]
    fn supports_repulsion_kernel(&self, _kernel: FieldRepulsionKernel) -> bool {
        true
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
        match &mut state.0 {
            Auto2dStateInner::Exact(st) => Exact::new().compute_repulsion_with_kernels(
                st,
                layout,
                kernel,
                entropy_kernel,
                epsilon_r,
                compute_entropy,
                rep_forces,
                ent_forces,
            ),
            Auto2dStateInner::LinearFft(st) => self.linear_fft.compute_repulsion_with_kernels(
                st,
                layout,
                kernel,
                entropy_kernel,
                epsilon_r,
                compute_entropy,
                rep_forces,
                ent_forces,
            ),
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
        match &mut state.0 {
            Auto2dStateInner::Exact(st) => Exact::new().try_compute_repulsion_2d_soa(
                st,
                layout,
                kernel,
                entropy_kernel,
                epsilon_r,
                compute_entropy,
            ),
            Auto2dStateInner::LinearFft(st) => self.linear_fft.try_compute_repulsion_2d_soa(
                st,
                layout,
                kernel,
                entropy_kernel,
                epsilon_r,
                compute_entropy,
            ),
        }
    }

    #[inline]
    fn last_fft_stats<'a>(&self, state: &'a Self::State) -> Option<&'a FitFieldStats> {
        match &state.0 {
            Auto2dStateInner::Exact(_) => None,
            Auto2dStateInner::LinearFft(st) => self.linear_fft.last_fft_stats(st),
        }
    }

    #[inline]
    fn total_fft_2d_calls(&self, state: &Self::State) -> u64 {
        match &state.0 {
            Auto2dStateInner::Exact(_) => 0,
            Auto2dStateInner::LinearFft(st) => self.linear_fft.total_fft_2d_calls(st),
        }
    }
}

impl<S: Scalar> TsNetRepulsion<Layout3d<S>> for Auto3d {
    type State = Auto3dState<S>;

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
        if num_nodes <= self.exact_threshold {
            Ok(Auto3dState(Auto3dStateInner::Exact(
                <Exact as TsNetRepulsion<Layout3d<S>>>::init_state(
                    &Exact::new(),
                    num_nodes,
                    epsilon_r,
                    any_entropy,
                    init_entropy,
                )?,
            )))
        } else {
            Ok(Auto3dState(Auto3dStateInner::BarnesHut(Box::new(
                <BarnesHut as TsNetRepulsion<Layout3d<S>>>::init_state(
                    &self.barnes_hut,
                    num_nodes,
                    epsilon_r,
                    any_entropy,
                    init_entropy,
                )?,
            ))))
        }
    }

    #[inline]
    fn has_builtin_step_kernels(&self) -> bool {
        true
    }

    #[inline]
    fn default_entropy_kernel_for_state(&self, _state: &Self::State) -> EntropyKernel {
        EntropyKernel::InverseDistanceLinear
    }

    #[inline]
    fn supports_entropy_kernel(&self, _kernel: EntropyKernel) -> bool {
        true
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
        self.compute_repulsion_with_kernels(
            state,
            layout,
            FieldRepulsionKernel::Cauchy,
            EntropyKernel::InverseDistanceLinear,
            epsilon_r,
            compute_entropy,
            rep_forces,
            ent_forces,
        )
    }

    fn compute_repulsion_with_kernels(
        &self,
        state: &mut Self::State,
        layout: &Layout3d<S>,
        kernel: FieldRepulsionKernel,
        entropy_kernel: EntropyKernel,
        epsilon_r: f64,
        compute_entropy: bool,
        rep_forces: &mut [f64],
        ent_forces: &mut [f64],
    ) -> CoreResult<()> {
        match &mut state.0 {
            Auto3dStateInner::Exact(st) => Exact::new().compute_repulsion_with_kernels(
                st,
                layout,
                kernel,
                entropy_kernel,
                epsilon_r,
                compute_entropy,
                rep_forces,
                ent_forces,
            ),
            Auto3dStateInner::BarnesHut(st) => self.barnes_hut.compute_repulsion_with_kernels(
                st.as_mut(),
                layout,
                kernel,
                entropy_kernel,
                epsilon_r,
                compute_entropy,
                rep_forces,
                ent_forces,
            ),
        }
    }
}

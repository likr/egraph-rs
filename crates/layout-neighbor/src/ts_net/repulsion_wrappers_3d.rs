use egraph_core::{CoreError, CoreResult, Layout3d, Scalar};
use egraph_spatial_fft::{EntropyKernel, FieldRepulsionKernel};

use crate::backends::{BarnesHut, Exact, TsNetBackend3d};

use super::repulsion::TsNetRepulsion;
use super::repulsion_auto::Auto3dState;
use super::repulsion_barnes_hut::BarnesHut3dState;
use super::repulsion_impls::ExactTsNetState;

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
    fn has_builtin_step_kernels(&self) -> bool {
        true
    }

    #[inline]
    fn default_entropy_kernel_for_state(&self, _state: &Self::State) -> EntropyKernel {
        EntropyKernel::InverseDistanceLinear
    }

    #[inline]
    fn supports_repulsion_kernel(&self, kernel: FieldRepulsionKernel) -> bool {
        match self {
            Self::Exact(_) => true,
            Self::BarnesHut(_) | Self::Auto(_) => matches!(kernel, FieldRepulsionKernel::Cauchy),
        }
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
        self.compute_repulsion_with_kernels(
            state,
            layout,
            kernel,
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
        match (self, &mut state.0) {
            (Self::Exact(b), Backend3dStateInner::Exact(st)) => b.compute_repulsion_with_kernels(
                st,
                layout,
                kernel,
                entropy_kernel,
                epsilon_r,
                compute_entropy,
                rep_forces,
                ent_forces,
            ),
            (Self::BarnesHut(b), Backend3dStateInner::BarnesHut(st)) => b
                .compute_repulsion_with_kernels(
                    st.as_mut(),
                    layout,
                    kernel,
                    entropy_kernel,
                    epsilon_r,
                    compute_entropy,
                    rep_forces,
                    ent_forces,
                ),
            (Self::Auto(b), Backend3dStateInner::Auto(st)) => b.compute_repulsion_with_kernels(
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
                "TsNetBackend3d variant mismatch",
            )),
        }
    }
}

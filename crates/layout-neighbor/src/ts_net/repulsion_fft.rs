use egraph_core::{CoreError, CoreResult, ForceBufferMut, Layout2d, Scalar};
use egraph_spatial_fft::{
    EntropyKernel, FieldRepulsionKernel, FitField2d, FitFieldConfig, FitFieldOutput, FitFieldStats,
    IbFftConfig,
};

use crate::backends::{FitFft, LinearFft};

use super::repulsion::TsNetRepulsion;
use super::repulsion_impls::check_force_buffers;

/// Workspace state for [`FitFft`] and [`LinearFft`] repulsion in [`TsNetSolver`](super::TsNetSolver).
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct FitFft2dState<S: Scalar> {
    pub(super) fit_field: FitField2d<S>,
    fit_out: FitFieldOutput<S>,
    last_fft_stats: Option<FitFieldStats>,
    total_fft_2d_calls: u64,
}

fn init_fit_state<S: Scalar>(
    ibfft: IbFftConfig,
    num_nodes: usize,
    epsilon_r: f64,
    any_entropy: bool,
    init_entropy: bool,
    entropy_kernel: EntropyKernel,
    kernel_cache_tolerance: f64,
) -> CoreResult<FitFft2dState<S>> {
    let fit_field = FitField2d::new(
        FitFieldConfig::default()
            .with_ibfft(ibfft)
            .with_epsilon_r(epsilon_r)
            .with_compute_entropy(init_entropy)
            .with_entropy_kernel(entropy_kernel)
            .with_kernel_cache_tolerance(kernel_cache_tolerance),
    )?;
    let mut fit_out = FitFieldOutput::new();
    fit_out.kl_repulsion_x.reserve(num_nodes);
    fit_out.kl_repulsion_y.reserve(num_nodes);
    if any_entropy {
        fit_out.entropy_repulsion_x.reserve(num_nodes);
        fit_out.entropy_repulsion_y.reserve(num_nodes);
    }
    Ok(FitFft2dState {
        fit_field,
        fit_out,
        last_fft_stats: None,
        total_fft_2d_calls: 0,
    })
}

fn stage_enter_fit_state<S: Scalar>(
    state: &mut FitFft2dState<S>,
    epsilon_r: f64,
    compute_entropy: bool,
    entropy_kernel: EntropyKernel,
) -> CoreResult<()> {
    state
        .fit_field
        .update_stage_config(epsilon_r, compute_entropy, entropy_kernel)
}

fn evaluate_fit_field_core<S: Scalar>(
    state: &mut FitFft2dState<S>,
    layout: &Layout2d<S>,
    kernel: FieldRepulsionKernel,
    entropy_kernel: EntropyKernel,
    epsilon_r: f64,
    compute_entropy: bool,
) -> CoreResult<()> {
    kernel.validate()?;
    stage_enter_fit_state(state, epsilon_r, compute_entropy, entropy_kernel)?;
    if state.fit_field.config().repulsion_kernel != kernel {
        state.fit_field.set_repulsion_kernel(kernel)?;
    }
    state.fit_field.evaluate(layout, &mut state.fit_out)?;
    state.last_fft_stats = Some(state.fit_out.stats.clone());
    state.total_fft_2d_calls += state.fit_out.stats.total_fft_2d_calls;
    Ok(())
}

fn write_2d_forces<S: Scalar>(src_x: &[S], src_y: &[S], out: ForceBufferMut<'_>) -> CoreResult<()> {
    let n = src_x.len();
    match out {
        ForceBufferMut::Soa2d { x, y } => {
            for i in 0..n {
                x[i] = src_x[i].to_f64();
                y[i] = src_y[i].to_f64();
            }
            Ok(())
        }
        ForceBufferMut::Interleaved { values, .. } => {
            for i in 0..n {
                values[2 * i] = src_x[i].to_f64();
                values[2 * i + 1] = src_y[i].to_f64();
            }
            Ok(())
        }
        _ => Err(CoreError::dimension_mismatch(
            2,
            3,
            "FitFft::write_2d_forces",
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_fit_state<S: Scalar>(
    state: &mut FitFft2dState<S>,
    layout: &Layout2d<S>,
    kernel: FieldRepulsionKernel,
    entropy_kernel: EntropyKernel,
    epsilon_r: f64,
    compute_entropy: bool,
    mut rep_out: ForceBufferMut<'_>,
    mut ent_out: ForceBufferMut<'_>,
) -> CoreResult<()> {
    kernel.validate()?;
    let n = layout.len();
    check_force_buffers(
        n,
        2,
        compute_entropy,
        &rep_out,
        &ent_out,
        "FitFft::evaluate_repulsion",
    )?;
    if n < 2 {
        rep_out.zero_fill();
        if compute_entropy {
            ent_out.zero_fill();
        }
        return Ok(());
    }
    evaluate_fit_field_core(
        state,
        layout,
        kernel,
        entropy_kernel,
        epsilon_r,
        compute_entropy,
    )?;

    write_2d_forces(
        &state.fit_out.kl_repulsion_x,
        &state.fit_out.kl_repulsion_y,
        rep_out,
    )?;
    if compute_entropy {
        write_2d_forces(
            &state.fit_out.entropy_repulsion_x,
            &state.fit_out.entropy_repulsion_y,
            ent_out,
        )?;
    }
    Ok(())
}

macro_rules! impl_fft_repulsion {
    ($ty:ty, $ibfft_expr:expr) => {
        impl<S: Scalar> TsNetRepulsion<Layout2d<S>> for $ty {
            type State = FitFft2dState<S>;

            fn validate(&self) -> CoreResult<()> {
                <$ty>::validate(self)
            }

            fn init_state(
                &self,
                num_nodes: usize,
                epsilon_r: f64,
                any_entropy: bool,
                init_entropy: bool,
                entropy_kernel: EntropyKernel,
            ) -> CoreResult<Self::State> {
                init_fit_state(
                    $ibfft_expr(self),
                    num_nodes,
                    epsilon_r,
                    any_entropy,
                    init_entropy,
                    entropy_kernel,
                    self.kernel_cache_tolerance,
                )
            }

            fn on_stage_enter(
                &self,
                state: &mut Self::State,
                epsilon_r: f64,
                compute_entropy: bool,
                entropy_kernel: EntropyKernel,
            ) -> CoreResult<()> {
                stage_enter_fit_state(state, epsilon_r, compute_entropy, entropy_kernel)
            }

            #[inline]
            fn supports_repulsion_kernel(&self, _kernel: FieldRepulsionKernel) -> bool {
                true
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
                evaluate_fit_state(
                    state,
                    layout,
                    kernel,
                    entropy_kernel,
                    epsilon_r,
                    compute_entropy,
                    rep_out,
                    ent_out,
                )
            }

            #[inline]
            fn last_fft_stats<'a>(&self, state: &'a Self::State) -> Option<&'a FitFieldStats> {
                state.last_fft_stats.as_ref()
            }

            #[inline]
            fn total_fft_2d_calls(&self, state: &Self::State) -> u64 {
                state.total_fft_2d_calls
            }
        }
    };
}

impl_fft_repulsion!(FitFft, |b: &FitFft| b.ibfft.clone());
impl_fft_repulsion!(LinearFft, |b: &LinearFft| b.ibfft.clone());

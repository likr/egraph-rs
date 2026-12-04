use std::any::Any;

use egraph_core::{CoreResult, Layout2d, Scalar};
use egraph_spatial_fft::{
    EntropyKernel, FieldRepulsionKernel, FitField2d, FitFieldConfig, FitFieldOutput, FitFieldStats,
    IbFftConfig,
};

use crate::backends::{FitFft, LinearFft};

use super::repulsion::{TsNetRepulsion, TsNetRepulsion2dView};
use super::repulsion_impls::check_force_slices;

/// Workspace state for [`FitFft`] and [`LinearFft`] repulsion in [`TsNetSolver`](super::TsNetSolver).
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct FitFft2dState<S: Scalar> {
    pub(super) fit_field: FitField2d<S>,
    fit_out: FitFieldOutput<S>,
    rep_x_f64: Vec<f64>,
    rep_y_f64: Vec<f64>,
    ent_x_f64: Vec<f64>,
    ent_y_f64: Vec<f64>,
    last_fft_stats: Option<FitFieldStats>,
    total_fft_2d_calls: u64,
}

#[inline]
fn resolve_kernel_cache_tol(backend_tol: f64, config_tol: f64) -> f64 {
    const DEFAULT_TOL: f64 = 0.005;
    if (backend_tol - DEFAULT_TOL).abs() > 0.0 {
        if (config_tol - DEFAULT_TOL).abs() == 0.0 {
            backend_tol
        } else if backend_tol == 0.0 || config_tol == 0.0 {
            0.0
        } else {
            config_tol
        }
    } else {
        config_tol
    }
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
        rep_x_f64: Vec::new(),
        rep_y_f64: Vec::new(),
        ent_x_f64: Vec::new(),
        ent_y_f64: Vec::new(),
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

#[allow(clippy::too_many_arguments)]
fn evaluate_fit_state<S: Scalar>(
    state: &mut FitFft2dState<S>,
    layout: &Layout2d<S>,
    kernel: FieldRepulsionKernel,
    entropy_kernel: EntropyKernel,
    epsilon_r: f64,
    compute_entropy: bool,
    rep_forces: &mut [f64],
    ent_forces: &mut [f64],
) -> CoreResult<()> {
    kernel.validate()?;
    let n = layout.len();
    check_force_slices(
        n,
        2,
        compute_entropy,
        rep_forces,
        ent_forces,
        "FitFft::compute_repulsion",
    )?;
    if n < 2 {
        rep_forces.fill(0.0);
        if compute_entropy {
            ent_forces.fill(0.0);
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

    for i in 0..n {
        rep_forces[2 * i] = state.fit_out.kl_repulsion_x[i].to_f64();
        rep_forces[2 * i + 1] = state.fit_out.kl_repulsion_y[i].to_f64();
    }
    if compute_entropy {
        for i in 0..n {
            ent_forces[2 * i] = state.fit_out.entropy_repulsion_x[i].to_f64();
            ent_forces[2 * i + 1] = state.fit_out.entropy_repulsion_y[i].to_f64();
        }
    }
    Ok(())
}

fn evaluate_fit_state_2d_soa<'a, S: Scalar>(
    state: &'a mut FitFft2dState<S>,
    layout: &Layout2d<S>,
    kernel: FieldRepulsionKernel,
    entropy_kernel: EntropyKernel,
    epsilon_r: f64,
    compute_entropy: bool,
) -> CoreResult<TsNetRepulsion2dView<'a>> {
    kernel.validate()?;
    let n = layout.len();
    if n < 2 {
        state.rep_x_f64.resize(n, 0.0);
        state.rep_x_f64.fill(0.0);
        state.rep_y_f64.resize(n, 0.0);
        state.rep_y_f64.fill(0.0);
        if compute_entropy {
            state.ent_x_f64.resize(n, 0.0);
            state.ent_x_f64.fill(0.0);
            state.ent_y_f64.resize(n, 0.0);
            state.ent_y_f64.fill(0.0);
            return Ok(TsNetRepulsion2dView::new(
                &state.rep_x_f64,
                &state.rep_y_f64,
                &state.ent_x_f64,
                &state.ent_y_f64,
            ));
        }
        return Ok(TsNetRepulsion2dView::new(
            &state.rep_x_f64,
            &state.rep_y_f64,
            &[],
            &[],
        ));
    }

    evaluate_fit_field_core(
        state,
        layout,
        kernel,
        entropy_kernel,
        epsilon_r,
        compute_entropy,
    )?;

    if let (Some(rx), Some(ry)) = (
        (&state.fit_out.kl_repulsion_x as &dyn Any).downcast_ref::<Vec<f64>>(),
        (&state.fit_out.kl_repulsion_y as &dyn Any).downcast_ref::<Vec<f64>>(),
    ) {
        let (ex, ey) = if compute_entropy {
            let ex = (&state.fit_out.entropy_repulsion_x as &dyn Any)
                .downcast_ref::<Vec<f64>>()
                .expect("S == f64")
                .as_slice();
            let ey = (&state.fit_out.entropy_repulsion_y as &dyn Any)
                .downcast_ref::<Vec<f64>>()
                .expect("S == f64")
                .as_slice();
            (ex, ey)
        } else {
            (&[][..], &[][..])
        };
        return Ok(TsNetRepulsion2dView::new(rx, ry, ex, ey));
    }

    state.rep_x_f64.resize(n, 0.0);
    state.rep_y_f64.resize(n, 0.0);
    for i in 0..n {
        state.rep_x_f64[i] = state.fit_out.kl_repulsion_x[i].to_f64();
        state.rep_y_f64[i] = state.fit_out.kl_repulsion_y[i].to_f64();
    }
    if compute_entropy {
        state.ent_x_f64.resize(n, 0.0);
        state.ent_y_f64.resize(n, 0.0);
        for i in 0..n {
            state.ent_x_f64[i] = state.fit_out.entropy_repulsion_x[i].to_f64();
            state.ent_y_f64[i] = state.fit_out.entropy_repulsion_y[i].to_f64();
        }
        Ok(TsNetRepulsion2dView::new(
            &state.rep_x_f64,
            &state.rep_y_f64,
            &state.ent_x_f64,
            &state.ent_y_f64,
        ))
    } else {
        Ok(TsNetRepulsion2dView::new(
            &state.rep_x_f64,
            &state.rep_y_f64,
            &[],
            &[],
        ))
    }
}

macro_rules! impl_fft_repulsion {
    ($ty:ty, $ibfft_expr:expr) => {
        impl<S: Scalar> TsNetRepulsion<Layout2d<S>> for $ty {
            type State = FitFft2dState<S>;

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
                init_fit_state(
                    $ibfft_expr(self),
                    num_nodes,
                    epsilon_r,
                    any_entropy,
                    init_entropy,
                    EntropyKernel::InverseSquaredSoftened,
                    self.kernel_cache_tolerance,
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
                init_fit_state(
                    $ibfft_expr(self),
                    num_nodes,
                    epsilon_r,
                    any_entropy,
                    init_entropy,
                    entropy_kernel.unwrap_or(EntropyKernel::InverseSquaredSoftened),
                    resolve_kernel_cache_tol(self.kernel_cache_tolerance, kernel_cache_tolerance),
                )
            }

            fn on_stage_enter(
                &self,
                state: &mut Self::State,
                epsilon_r: f64,
                compute_entropy: bool,
            ) -> CoreResult<()> {
                let entropy_kernel = state.fit_field.config().entropy_kernel;
                stage_enter_fit_state(state, epsilon_r, compute_entropy, entropy_kernel)
            }

            fn on_stage_enter_with_kernels(
                &self,
                state: &mut Self::State,
                epsilon_r: f64,
                compute_entropy: bool,
                entropy_kernel: Option<EntropyKernel>,
                _kernel_cache_tolerance: f64,
            ) -> CoreResult<()> {
                let ek = entropy_kernel.unwrap_or(EntropyKernel::InverseSquaredSoftened);
                stage_enter_fit_state(state, epsilon_r, compute_entropy, ek)
            }

            #[inline]
            fn has_builtin_step_kernels(&self) -> bool {
                true
            }

            #[inline]
            fn default_entropy_kernel_for_state(&self, _state: &Self::State) -> EntropyKernel {
                EntropyKernel::InverseSquaredSoftened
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
                evaluate_fit_state(
                    state,
                    layout,
                    FieldRepulsionKernel::Cauchy,
                    state.fit_field.config().entropy_kernel,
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
                evaluate_fit_state(
                    state,
                    layout,
                    kernel,
                    state.fit_field.config().entropy_kernel,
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
                evaluate_fit_state(
                    state,
                    layout,
                    kernel,
                    entropy_kernel,
                    epsilon_r,
                    compute_entropy,
                    rep_forces,
                    ent_forces,
                )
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
                Some(evaluate_fit_state_2d_soa(
                    state,
                    layout,
                    kernel,
                    entropy_kernel,
                    epsilon_r,
                    compute_entropy,
                ))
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
impl_fft_repulsion!(LinearFft, |b: &LinearFft| b.effective_ibfft());

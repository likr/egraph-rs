use egraph_core::{CoreError, CoreResult, ForceBufferMut, Layout2d, Scalar};
use egraph_spatial_fft::{
    EntropyKernel, FieldRepulsionKernel, FitField2d, FitFieldConfig, FitFieldOutput, FitFieldStats,
    IbFftConfig, IbFftGridPolicy, KernelCompensationPolicy,
};

use crate::backends::{FitFft, LinearFft, RepulsionRefreshPolicy};

use super::repulsion::TsNetRepulsion;
use super::repulsion_fft_refresh::evaluate_adaptive_refresh;
use super::repulsion_impls::check_force_buffers;
use super::scale_polish::ScaleNormalizedPolishConfig;

/// Workspace state for [`FitFft`] and [`LinearFft`] repulsion in [`TsNetSolver`](super::TsNetSolver).
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct FitFft2dState<S: Scalar> {
    pub(super) fit_field: FitField2d<S>,
    pub(super) fit_out: FitFieldOutput<S>,
    last_fft_stats: Option<FitFieldStats>,
    total_fft_2d_calls: u64,
    total_repulsion_refreshes: u64,
    has_eval: bool,
    last_total_z: f64,
    last_total_z2: f64,
    pub(super) prev_kl_x: Vec<f64>,
    pub(super) prev_kl_y: Vec<f64>,
    pub(super) prev2_kl_x: Vec<f64>,
    pub(super) prev2_kl_y: Vec<f64>,
    pub(super) prev_x: Vec<f64>,
    pub(super) prev_y: Vec<f64>,
    pub(super) prev2_x: Vec<f64>,
    pub(super) prev2_y: Vec<f64>,
    pub(super) has_prev: bool,
    pub(super) has_prev2: bool,
    pub(super) skip_stride: usize,
    pub(super) skips_since_refresh: usize,
    pub(super) last_kernel: Option<FieldRepulsionKernel>,
    pub(super) last_entropy_kernel: Option<EntropyKernel>,
    pub(super) last_epsilon_r: f64,
    pub(super) last_compute_entropy: bool,
    pub(super) last_screen_inv_sq: f64,
}

#[allow(clippy::too_many_arguments)]
fn init_fit_state<S: Scalar>(
    ibfft: IbFftConfig,
    num_nodes: usize,
    epsilon_r: f64,
    any_entropy: bool,
    init_entropy: bool,
    entropy_kernel: EntropyKernel,
    kernel_cache_tolerance: f64,
    kernel_compensation: KernelCompensationPolicy,
    refresh_policy: RepulsionRefreshPolicy,
) -> CoreResult<FitFft2dState<S>> {
    let fit_field = FitField2d::new(
        FitFieldConfig::default()
            .with_ibfft(ibfft)
            .with_epsilon_r(epsilon_r)
            .with_compute_entropy(init_entropy)
            .with_entropy_kernel(entropy_kernel)
            .with_kernel_cache_tolerance(kernel_cache_tolerance)
            .with_kernel_compensation(kernel_compensation),
    )?;
    let mut fit_out = FitFieldOutput::new();
    fit_out.kl_repulsion_x.reserve(num_nodes);
    fit_out.kl_repulsion_y.reserve(num_nodes);
    if any_entropy {
        fit_out.entropy_repulsion_x.reserve(num_nodes);
        fit_out.entropy_repulsion_y.reserve(num_nodes);
    }
    let cache_len = match refresh_policy {
        RepulsionRefreshPolicy::EveryStep => 0,
        RepulsionRefreshPolicy::AdaptiveForceDrift { .. } => num_nodes,
    };
    Ok(FitFft2dState {
        fit_field,
        fit_out,
        last_fft_stats: None,
        total_fft_2d_calls: 0,
        total_repulsion_refreshes: 0,
        has_eval: false,
        last_total_z: 0.0,
        last_total_z2: 0.0,
        prev_kl_x: vec![0.0; cache_len],
        prev_kl_y: vec![0.0; cache_len],
        prev2_kl_x: vec![0.0; cache_len],
        prev2_kl_y: vec![0.0; cache_len],
        prev_x: vec![0.0; cache_len],
        prev_y: vec![0.0; cache_len],
        prev2_x: vec![0.0; cache_len],
        prev2_y: vec![0.0; cache_len],
        has_prev: false,
        has_prev2: false,
        skip_stride: 0,
        skips_since_refresh: 0,
        last_kernel: None,
        last_entropy_kernel: None,
        last_epsilon_r: epsilon_r,
        last_compute_entropy: init_entropy,
        last_screen_inv_sq: 0.0,
    })
}

fn stage_enter_fit_state<S: Scalar>(
    state: &mut FitFft2dState<S>,
    epsilon_r: f64,
    compute_entropy: bool,
    entropy_kernel: EntropyKernel,
) -> CoreResult<()> {
    state.has_prev = false;
    state.has_prev2 = false;
    state.skip_stride = 0;
    state.skips_since_refresh = 0;
    state
        .fit_field
        .update_stage_config(epsilon_r, compute_entropy, entropy_kernel)
}

pub(super) fn amari_renyi_escort_exponents(alpha: f64) -> CoreResult<(f64, f64)> {
    if !alpha.is_finite() {
        return Err(CoreError::non_finite("TsNetConfig::amari_alpha"));
    }
    if alpha >= 1.0 {
        return Err(CoreError::invalid_input(format!(
            "amari_alpha must be < 1.0, got {alpha}"
        )));
    }
    Ok((0.5 * (1.0 - alpha), 0.5 * (1.0 + alpha)))
}

#[inline]
pub(super) fn amari_screen_inv_sq_2d<S: Scalar>(
    xs: &[S],
    ys: &[S],
    kernel: FieldRepulsionKernel,
) -> f64 {
    if !matches!(kernel, FieldRepulsionKernel::ScreenedCauchy { .. }) {
        return 0.0;
    }
    let n = xs.len();
    if n == 0 {
        return kernel.screen_inv_sq_from_span(0.0);
    }
    let (mut min_x, mut max_x) = (xs[0].to_f64(), xs[0].to_f64());
    let (mut min_y, mut max_y) = (ys[0].to_f64(), ys[0].to_f64());
    for i in 1..n {
        let x = xs[i].to_f64();
        let y = ys[i].to_f64();
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    kernel.screen_inv_sq_from_span((max_x - min_x).max(max_y - min_y))
}

#[inline]
pub(super) fn eval_amari_kernel_terms(
    kernel: FieldRepulsionKernel,
    r2: f64,
    screen_inv_sq: f64,
    q_pow: f64,
) -> (f64, f64) {
    let (k1, k2) = kernel.eval_k1_k2(r2, 0.0, screen_inv_sq);
    let k1_qpow = if q_pow == 0.0 {
        1.0
    } else if k1 <= 0.0 {
        0.0
    } else if (q_pow - 1.0).abs() <= 1e-15 {
        k1
    } else {
        k1.powf(q_pow)
    };
    let k2_over_k1 = if k1 > 0.0 {
        k2 / k1
    } else {
        kernel.attr_gamma() / (1.0 + r2)
    };
    (k1_qpow, k2_over_k1)
}

pub(super) fn evaluate_fit_field_core<S: Scalar>(
    state: &mut FitFft2dState<S>,
    layout: &Layout2d<S>,
    kernel: FieldRepulsionKernel,
    entropy_kernel: EntropyKernel,
    epsilon_r: f64,
    compute_entropy: bool,
) -> CoreResult<()> {
    kernel.validate()?;
    state
        .fit_field
        .update_stage_config(epsilon_r, compute_entropy, entropy_kernel)?;
    if state.fit_field.config().repulsion_kernel != kernel {
        state.fit_field.set_repulsion_kernel(kernel)?;
    }
    state.fit_field.evaluate(layout, &mut state.fit_out)?;
    state.last_fft_stats = Some(state.fit_out.stats.clone());
    state.total_fft_2d_calls += state.fit_out.stats.total_fft_2d_calls;
    state.total_repulsion_refreshes += 1;
    state.has_eval = true;
    state.last_total_z = state.fit_out.total_z.to_f64();
    state.last_total_z2 = state.fit_out.total_z2.to_f64();
    state.last_screen_inv_sq = amari_screen_inv_sq_2d(layout.x(), layout.y(), kernel);
    Ok(())
}

pub(super) fn write_2d_forces<S: Scalar>(
    src_x: &[S],
    src_y: &[S],
    out: ForceBufferMut<'_>,
) -> CoreResult<()> {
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
    refresh_policy: RepulsionRefreshPolicy,
    mut rep_out: ForceBufferMut<'_>,
    mut ent_out: ForceBufferMut<'_>,
) -> CoreResult<()> {
    kernel.validate()?;
    refresh_policy.validate()?;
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
    if matches!(
        refresh_policy,
        RepulsionRefreshPolicy::AdaptiveForceDrift { .. }
    ) {
        return evaluate_adaptive_refresh(
            state,
            layout,
            kernel,
            entropy_kernel,
            epsilon_r,
            compute_entropy,
            refresh_policy,
            rep_out,
            ent_out,
        );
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
    ($ty:ty, $ibfft_expr:expr, $allow_cubic:expr) => {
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
                    self.kernel_compensation,
                    self.repulsion_refresh_policy,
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
                    self.repulsion_refresh_policy,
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

            #[inline]
            fn total_repulsion_refreshes(&self, state: &Self::State) -> u64 {
                state.total_repulsion_refreshes
            }

            #[inline]
            fn last_virial_q(&self, state: &Self::State) -> Option<f64> {
                if !state.has_eval || !state.last_total_z.is_finite() || state.last_total_z <= 0.0 {
                    return None;
                }
                let vq = 1.0 - state.last_total_z2 / state.last_total_z;
                vq.is_finite().then_some(vq)
            }

            #[inline]
            fn last_total_z(&self, state: &Self::State) -> Option<f64> {
                state.has_eval.then_some(state.last_total_z)
            }

            #[inline]
            fn last_grid_h_max(&self, state: &Self::State) -> Option<f64> {
                state.fit_field.grid_spec().map(|spec| spec.hx.max(spec.hy))
            }

            #[inline]
            fn virial_ibfft_config(&self) -> Option<IbFftConfig> {
                Some(self.ibfft.clone())
            }

            fn validate_polish_config(
                &self,
                polish: &ScaleNormalizedPolishConfig,
            ) -> CoreResult<()> {
                if $allow_cubic {
                    polish.resolve_ibfft_config(&self.ibfft).validate()?;
                }
                Ok(())
            }

            fn on_polish_enter(&self, state: &mut Self::State, gamma_end: f64) -> CoreResult<()> {
                let mut cfg = state.fit_field.config().clone();
                if $allow_cubic {
                    let polish_ib = ScaleNormalizedPolishConfig::default()
                        .with_gamma_end(gamma_end)
                        .resolve_ibfft_config(&self.ibfft);
                    cfg.ibfft = polish_ib;
                    cfg.kernel_compensation = KernelCompensationPolicy::None;
                } else if gamma_end > 1.0 {
                    cfg.kernel_compensation = KernelCompensationPolicy::None;
                    if let IbFftGridPolicy::SpanScaled {
                        intervals,
                        min_grid_dim,
                        max_grid_dim,
                    } = cfg.ibfft.grid_policy
                    {
                        let scaled =
                            ((intervals as f64) * gamma_end.sqrt()).round().max(1.0) as usize;
                        cfg.ibfft.grid_policy = IbFftGridPolicy::SpanScaled {
                            intervals: scaled,
                            min_grid_dim,
                            max_grid_dim,
                        };
                    }
                }
                cfg.compute_entropy = false;
                state.has_prev = false;
                state.has_prev2 = false;
                state.skip_stride = 0;
                state.skips_since_refresh = 0;
                state.fit_field.set_config(cfg)
            }
        }
    };
}

impl_fft_repulsion!(FitFft, |b: &FitFft| b.ibfft.clone(), true);
impl_fft_repulsion!(LinearFft, |b: &LinearFft| b.ibfft.clone(), false);

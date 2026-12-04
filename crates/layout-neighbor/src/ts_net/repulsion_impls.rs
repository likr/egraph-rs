use egraph_core::{CoreError, CoreResult, RiemannianLayout};
use egraph_spatial_fft::{EntropyKernel, FieldRepulsionKernel};

use crate::backends::Exact;

use super::repulsion::{TsNetRepulsion, TsNetRepulsion2dView};

/// Workspace state for [`Exact`] repulsion in [`TsNetSolver`](super::TsNetSolver).
#[doc(hidden)]
#[derive(Debug, Clone, Default)]
pub struct ExactTsNetState {
    dims: usize,
    log_buf: Vec<f64>,
    rf_buf: Vec<f64>,
    ef_buf: Vec<f64>,
    rep_x: Vec<f64>,
    rep_y: Vec<f64>,
    ent_x: Vec<f64>,
    ent_y: Vec<f64>,
}

pub(super) fn check_force_slices(
    n: usize,
    dims: usize,
    compute_entropy: bool,
    rep_forces: &[f64],
    ent_forces: &[f64],
    ctx: &'static str,
) -> CoreResult<usize> {
    let expected = n
        .checked_mul(dims)
        .ok_or_else(|| CoreError::invalid_input("repulsion force buffer size overflow"))?;
    if rep_forces.len() != expected {
        return Err(CoreError::dimension_mismatch(
            expected,
            rep_forces.len(),
            ctx,
        ));
    }
    if compute_entropy && ent_forces.len() != expected {
        return Err(CoreError::dimension_mismatch(
            expected,
            ent_forces.len(),
            ctx,
        ));
    }
    Ok(expected)
}

#[inline]
fn eval_screen_inv_sq<L: RiemannianLayout + ?Sized>(
    layout: &L,
    kernel: FieldRepulsionKernel,
    n: usize,
    dims: usize,
    log_buf: &mut [f64],
) -> CoreResult<f64> {
    if !matches!(kernel, FieldRepulsionKernel::ScreenedCauchy { .. }) {
        return Ok(0.0);
    }
    let mut min_c = vec![0.0_f64; dims];
    let mut max_c = vec![0.0_f64; dims];
    for i in 1..n {
        layout.log_map_into(0, i, log_buf)?;
        for d in 0..dims {
            let v = log_buf[d];
            min_c[d] = min_c[d].min(v);
            max_c[d] = max_c[d].max(v);
        }
    }
    let mut span = 1e-4_f64;
    for d in 0..dims {
        span = span.max(max_c[d] - min_c[d]);
    }
    Ok(kernel.screen_inv_sq_from_span(span))
}

#[inline]
fn eval_exact_entropy_mult(
    entropy_kernel: EntropyKernel,
    entropy_min_dist: f64,
    dist_sq: f64,
    epsilon_r: f64,
) -> Option<f64> {
    match entropy_kernel {
        EntropyKernel::InverseDistanceLinear => {
            let dist = dist_sq.sqrt();
            if dist > entropy_min_dist {
                Some(1.0 / (dist * (dist + epsilon_r)))
            } else {
                None
            }
        }
        EntropyKernel::InverseSquaredSoftened => Some(1.0 / (epsilon_r + dist_sq)),
        _ => None,
    }
}

fn validate_exact_kernels(
    kernel: FieldRepulsionKernel,
    entropy_kernel: EntropyKernel,
    epsilon_r: f64,
    compute_entropy: bool,
) -> CoreResult<()> {
    kernel.validate()?;
    if compute_entropy {
        if !matches!(
            entropy_kernel,
            EntropyKernel::InverseDistanceLinear | EntropyKernel::InverseSquaredSoftened
        ) {
            return Err(CoreError::unsupported(format!(
                "Exact does not support entropy_kernel {entropy_kernel:?}"
            )));
        }
        if !epsilon_r.is_finite() || epsilon_r <= 0.0 {
            return Err(CoreError::invalid_input(
                "epsilon_r must be finite and > 0.0",
            ));
        }
    }
    Ok(())
}

impl<L: RiemannianLayout> TsNetRepulsion<L> for Exact {
    type State = ExactTsNetState;

    fn validate_config(&self) -> CoreResult<()> {
        self.validate()
    }

    fn init_state(
        &self,
        _num_nodes: usize,
        _epsilon_r: f64,
        _any_entropy: bool,
        _init_entropy: bool,
    ) -> CoreResult<Self::State> {
        Ok(ExactTsNetState::default())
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
        layout: &L,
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
        layout: &L,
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
        layout: &L,
        kernel: FieldRepulsionKernel,
        entropy_kernel: EntropyKernel,
        epsilon_r: f64,
        compute_entropy: bool,
        rep_forces: &mut [f64],
        ent_forces: &mut [f64],
    ) -> CoreResult<()> {
        validate_exact_kernels(kernel, entropy_kernel, epsilon_r, compute_entropy)?;
        let n = layout.len();
        let dims = layout.tangent_dim();
        check_force_slices(
            n,
            dims,
            compute_entropy,
            rep_forces,
            ent_forces,
            "Exact::compute_repulsion",
        )?;
        if n < 2 || dims == 0 {
            rep_forces.fill(0.0);
            if compute_entropy {
                ent_forces.fill(0.0);
            }
            return Ok(());
        }
        if state.dims != dims {
            state.dims = dims;
            state.log_buf.resize(dims, 0.0);
            state.rf_buf.resize(dims, 0.0);
            state.ef_buf.resize(dims, 0.0);
        }

        let screen_inv_sq = eval_screen_inv_sq(layout, kernel, n, dims, &mut state.log_buf)?;

        let mut total_z = 0.0_f64;
        for i in 0..n {
            let i_base = i * dims;
            let mut z_i = 0.0_f64;
            state.rf_buf.fill(0.0);
            if compute_entropy {
                state.ef_buf.fill(0.0);
            }
            for j in 0..n {
                if j == i {
                    continue;
                }
                layout.log_map_into(i, j, &mut state.log_buf)?;
                let mut dist_sq = 0.0_f64;
                for &v in &state.log_buf {
                    dist_sq += v * v;
                }
                let (k1, k2) = kernel.eval_k1_k2(dist_sq, 0.0, screen_inv_sq);
                z_i += k1;
                let ent_mult = if compute_entropy {
                    eval_exact_entropy_mult(
                        entropy_kernel,
                        self.entropy_min_dist,
                        dist_sq,
                        epsilon_r,
                    )
                } else {
                    None
                };
                for d in 0..dims {
                    let dx = -state.log_buf[d];
                    state.rf_buf[d] += k2 * dx;
                    if let Some(mult) = ent_mult {
                        state.ef_buf[d] += mult * dx;
                    }
                }
            }
            total_z += z_i;
            for d in 0..dims {
                rep_forces[i_base + d] = state.rf_buf[d];
                if compute_entropy {
                    ent_forces[i_base + d] = state.ef_buf[d];
                }
            }
        }
        let denom = total_z.max(self.min_total_z);
        for v in rep_forces.iter_mut() {
            *v /= denom;
        }
        Ok(())
    }

    fn try_compute_repulsion_2d_soa<'a>(
        &self,
        state: &'a mut Self::State,
        layout: &L,
        kernel: FieldRepulsionKernel,
        entropy_kernel: EntropyKernel,
        epsilon_r: f64,
        compute_entropy: bool,
    ) -> Option<CoreResult<TsNetRepulsion2dView<'a>>> {
        if layout.tangent_dim() != 2 {
            return None;
        }
        if let Err(err) = validate_exact_kernels(kernel, entropy_kernel, epsilon_r, compute_entropy)
        {
            return Some(Err(err));
        }
        let n = layout.len();
        state.rep_x.resize(n, 0.0);
        state.rep_y.resize(n, 0.0);
        if compute_entropy {
            state.ent_x.resize(n, 0.0);
            state.ent_y.resize(n, 0.0);
        }
        if n < 2 {
            state.rep_x.fill(0.0);
            state.rep_y.fill(0.0);
            if compute_entropy {
                state.ent_x.fill(0.0);
                state.ent_y.fill(0.0);
                return Some(Ok(TsNetRepulsion2dView::new(
                    &state.rep_x,
                    &state.rep_y,
                    &state.ent_x,
                    &state.ent_y,
                )));
            }
            return Some(Ok(TsNetRepulsion2dView::new(
                &state.rep_x,
                &state.rep_y,
                &[],
                &[],
            )));
        }

        if state.dims != 2 {
            state.dims = 2;
            state.log_buf.resize(2, 0.0);
            state.rf_buf.resize(2, 0.0);
            state.ef_buf.resize(2, 0.0);
        }

        let screen_inv_sq = match eval_screen_inv_sq(layout, kernel, n, 2, &mut state.log_buf) {
            Ok(v) => v,
            Err(err) => return Some(Err(err)),
        };

        let mut total_z = 0.0_f64;
        for i in 0..n {
            let mut z_i = 0.0_f64;
            let mut rfx = 0.0_f64;
            let mut rfy = 0.0_f64;
            let mut efx = 0.0_f64;
            let mut efy = 0.0_f64;
            for j in 0..n {
                if j == i {
                    continue;
                }
                if let Err(err) = layout.log_map_into(i, j, &mut state.log_buf) {
                    return Some(Err(err));
                }
                let dx = -state.log_buf[0];
                let dy = -state.log_buf[1];
                let dist_sq = dx * dx + dy * dy;
                let (k1, k2) = kernel.eval_k1_k2(dist_sq, 0.0, screen_inv_sq);
                z_i += k1;
                rfx += k2 * dx;
                rfy += k2 * dy;
                if compute_entropy
                    && let Some(mult) = eval_exact_entropy_mult(
                        entropy_kernel,
                        self.entropy_min_dist,
                        dist_sq,
                        epsilon_r,
                    )
                {
                    efx += mult * dx;
                    efy += mult * dy;
                }
            }
            total_z += z_i;
            state.rep_x[i] = rfx;
            state.rep_y[i] = rfy;
            if compute_entropy {
                state.ent_x[i] = efx;
                state.ent_y[i] = efy;
            }
        }

        let denom = total_z.max(self.min_total_z);
        for v in &mut state.rep_x {
            *v /= denom;
        }
        for v in &mut state.rep_y {
            *v /= denom;
        }

        if compute_entropy {
            Some(Ok(TsNetRepulsion2dView::new(
                &state.rep_x,
                &state.rep_y,
                &state.ent_x,
                &state.ent_y,
            )))
        } else {
            Some(Ok(TsNetRepulsion2dView::new(
                &state.rep_x,
                &state.rep_y,
                &[],
                &[],
            )))
        }
    }
}

use egraph_core::{CoreError, CoreResult, ForceBufferMut, LayoutStorage, RiemannianLayout};
use egraph_spatial_fft::{EntropyKernel, FieldRepulsionKernel};

use crate::backends::Exact;

use super::repulsion::TsNetRepulsion;

/// Workspace state for [`Exact`] repulsion in [`TsNetSolver`](super::TsNetSolver).
#[doc(hidden)]
#[derive(Debug, Clone, Default)]
pub struct ExactTsNetState {
    dims: usize,
    log_buf: Vec<f64>,
    rf_buf: Vec<f64>,
    ef_buf: Vec<f64>,
    last_phi_1: Vec<f64>,
    last_total_z: f64,
}

pub(super) fn check_force_buffers(
    n: usize,
    dims: usize,
    compute_entropy: bool,
    rep_out: &ForceBufferMut<'_>,
    ent_out: &ForceBufferMut<'_>,
    ctx: &'static str,
) -> CoreResult<()> {
    rep_out.validate_shape(n, dims, ctx)?;
    if compute_entropy {
        ent_out.validate_shape(n, dims, ctx)?;
    }
    Ok(())
}

#[inline]
fn write_force_row(buf: &mut ForceBufferMut<'_>, i: usize, dims: usize, vals: &[f64]) {
    match buf {
        ForceBufferMut::Soa2d { x, y } => {
            x[i] = vals[0];
            y[i] = vals[1];
        }
        ForceBufferMut::Soa3d { x, y, z } => {
            x[i] = vals[0];
            y[i] = vals[1];
            z[i] = vals[2];
        }
        ForceBufferMut::Interleaved { values, .. } => {
            let base = i * dims;
            values[base..base + dims].copy_from_slice(&vals[..dims]);
        }
        _ => unreachable!("validated force buffer"),
    }
}

#[inline]
fn scale_force_buffer(buf: &mut ForceBufferMut<'_>, inv_denom: f64) {
    match buf {
        ForceBufferMut::Soa2d { x, y } => {
            for v in x.iter_mut() {
                *v *= inv_denom;
            }
            for v in y.iter_mut() {
                *v *= inv_denom;
            }
        }
        ForceBufferMut::Soa3d { x, y, z } => {
            for v in x.iter_mut() {
                *v *= inv_denom;
            }
            for v in y.iter_mut() {
                *v *= inv_denom;
            }
            for v in z.iter_mut() {
                *v *= inv_denom;
            }
        }
        ForceBufferMut::Interleaved { values, .. } => {
            for v in values.iter_mut() {
                *v *= inv_denom;
            }
        }
        _ => unreachable!("validated force buffer"),
    }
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

impl<L: RiemannianLayout + LayoutStorage + ?Sized> TsNetRepulsion<L> for Exact {
    type State = ExactTsNetState;

    fn validate(&self) -> CoreResult<()> {
        Exact::validate(self)
    }

    fn init_state(
        &self,
        _num_nodes: usize,
        _epsilon_r: f64,
        _any_entropy: bool,
        _init_entropy: bool,
        _entropy_kernel: EntropyKernel,
    ) -> CoreResult<Self::State> {
        Ok(ExactTsNetState::default())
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
        layout: &L,
        kernel: FieldRepulsionKernel,
        entropy_kernel: EntropyKernel,
        epsilon_r: f64,
        compute_entropy: bool,
        mut rep_out: ForceBufferMut<'_>,
        mut ent_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        validate_exact_kernels(kernel, entropy_kernel, epsilon_r, compute_entropy)?;
        let n = layout.len();
        let dims = layout.tangent_dim();
        check_force_buffers(
            n,
            dims,
            compute_entropy,
            &rep_out,
            &ent_out,
            "Exact::evaluate_repulsion",
        )?;
        if n < 2 || dims == 0 {
            rep_out.zero_fill();
            if compute_entropy {
                ent_out.zero_fill();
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
        state.last_phi_1.resize(n, 0.0);

        let mut total_z = 0.0_f64;
        for i in 0..n {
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
            state.last_phi_1[i] = z_i;
            total_z += z_i;
            write_force_row(&mut rep_out, i, dims, &state.rf_buf);
            if compute_entropy {
                write_force_row(&mut ent_out, i, dims, &state.ef_buf);
            }
        }
        state.last_total_z = total_z.max(self.min_total_z);
        let inv_denom = 1.0 / state.last_total_z;
        scale_force_buffer(&mut rep_out, inv_denom);
        Ok(())
    }

    #[inline]
    fn last_phi_1<'a>(&self, state: &'a Self::State) -> Option<&'a [f64]> {
        if state.last_phi_1.is_empty() {
            None
        } else {
            Some(&state.last_phi_1)
        }
    }

    #[inline]
    fn last_total_z(&self, state: &Self::State) -> Option<f64> {
        (state.last_total_z > 0.0).then_some(state.last_total_z)
    }
}

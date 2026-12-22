use egraph_core::{CoreError, CoreResult, ForceBufferMut, Layout2d, Scalar};
use egraph_spatial_fft::{EntropyKernel, FieldRepulsionKernel, GridOriginPhasePolicy};

use crate::backends::RepulsionRefreshPolicy;

use super::repulsion_fft::{FitFft2dState, evaluate_fit_field_core, write_2d_forces};

fn screen_inv_sq_from_layout<S: Scalar>(layout: &Layout2d<S>, kernel: FieldRepulsionKernel) -> f64 {
    if !matches!(kernel, FieldRepulsionKernel::ScreenedCauchy { .. }) {
        return 0.0;
    }
    let n = layout.len();
    if n == 0 {
        return kernel.screen_inv_sq_from_span(0.0);
    }
    let xs = layout.x();
    let ys = layout.y();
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
fn predict_kl_xy(
    i: usize,
    prev_x: &[f64],
    prev_y: &[f64],
    prev2_x: &[f64],
    prev2_y: &[f64],
    use_lin: bool,
    max_norm: f64,
) -> (f64, f64) {
    if !use_lin {
        return (prev_x[i], prev_y[i]);
    }
    let mut px = 2.0 * prev_x[i] - prev2_x[i];
    let mut py = 2.0 * prev_y[i] - prev2_y[i];
    let norm = px.hypot(py);
    if !norm.is_finite() {
        return (prev_x[i], prev_y[i]);
    }
    if norm > max_norm {
        let s = max_norm / norm;
        px *= s;
        py *= s;
    }
    (px, py)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn evaluate_adaptive_refresh<S: Scalar>(
    state: &mut FitFft2dState<S>,
    layout: &Layout2d<S>,
    kernel: FieldRepulsionKernel,
    entropy_kernel: EntropyKernel,
    epsilon_r: f64,
    compute_entropy: bool,
    refresh_policy: RepulsionRefreshPolicy,
    rep_out: ForceBufferMut<'_>,
    ent_out: ForceBufferMut<'_>,
) -> CoreResult<()> {
    let RepulsionRefreshPolicy::AdaptiveForceDrift {
        drift_tol,
        max_skip,
        extrapolate_linear,
    } = refresh_policy
    else {
        unreachable!("validated AdaptiveForceDrift policy");
    };
    let n = layout.len();
    if state.prev_kl_x.len() != n {
        state.prev_kl_x.resize(n, 0.0);
        state.prev_kl_y.resize(n, 0.0);
        state.prev2_kl_x.resize(n, 0.0);
        state.prev2_kl_y.resize(n, 0.0);
        state.prev_x.resize(n, 0.0);
        state.prev_y.resize(n, 0.0);
        state.prev2_x.resize(n, 0.0);
        state.prev2_y.resize(n, 0.0);
        state.has_prev = false;
        state.has_prev2 = false;
        state.skip_stride = 0;
        state.skips_since_refresh = 0;
    }

    let is_kronecker = matches!(
        state.fit_field.config().ibfft.grid_origin_phase_policy,
        GridOriginPhasePolicy::KroneckerR2
    );
    let cfg_changed = state.last_kernel != Some(kernel)
        || state.last_entropy_kernel != Some(entropy_kernel)
        || state.last_epsilon_r.to_bits() != epsilon_r.to_bits()
        || state.last_compute_entropy != compute_entropy;
    let must_refresh =
        !state.has_prev || cfg_changed || state.skips_since_refresh >= state.skip_stride;
    let prev_coords_stationary = is_kronecker
        && state.has_prev2
        && (0..n).all(|i| {
            let dx = state.prev_x[i] - state.prev2_x[i];
            let dy = state.prev_y[i] - state.prev2_y[i];
            dx * dx + dy * dy <= 1e-24
        });
    let use_lin = extrapolate_linear
        && state.has_prev
        && state.has_prev2
        && !cfg_changed
        && !prev_coords_stationary;
    let max_norm = kernel.max_normalized_repulsion_norm(state.last_screen_inv_sq);

    if !must_refresh {
        state.skips_since_refresh += 1;
        match rep_out {
            ForceBufferMut::Soa2d { x, y } => {
                for i in 0..n {
                    let (px, py) = predict_kl_xy(
                        i,
                        &state.prev_kl_x,
                        &state.prev_kl_y,
                        &state.prev2_kl_x,
                        &state.prev2_kl_y,
                        use_lin,
                        max_norm,
                    );
                    x[i] = px;
                    y[i] = py;
                }
            }
            ForceBufferMut::Interleaved { values, .. } => {
                for i in 0..n {
                    let (px, py) = predict_kl_xy(
                        i,
                        &state.prev_kl_x,
                        &state.prev_kl_y,
                        &state.prev2_kl_x,
                        &state.prev2_kl_y,
                        use_lin,
                        max_norm,
                    );
                    values[2 * i] = px;
                    values[2 * i + 1] = py;
                }
            }
            _ => {
                return Err(CoreError::dimension_mismatch(
                    2,
                    3,
                    "FitFft::evaluate_repulsion",
                ));
            }
        }
        if compute_entropy {
            write_2d_forces(
                &state.fit_out.entropy_repulsion_x,
                &state.fit_out.entropy_repulsion_y,
                ent_out,
            )?;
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
    let screen_inv_sq = screen_inv_sq_from_layout(layout, kernel);
    if state.has_prev && !cfg_changed {
        let xs = layout.x();
        let ys = layout.y();
        let coords_stationary = is_kronecker
            && (0..n).all(|i| {
                let dx = xs[i].to_f64() - state.prev_x[i];
                let dy = ys[i].to_f64() - state.prev_y[i];
                dx * dx + dy * dy <= 1e-24
            });
        let drift = if coords_stationary {
            0.0
        } else {
            let mut diff_sq = 0.0_f64;
            let mut norm_sq = 0.0_f64;
            for i in 0..n {
                let fx = state.fit_out.kl_repulsion_x[i].to_f64();
                let fy = state.fit_out.kl_repulsion_y[i].to_f64();
                let (px, py) = predict_kl_xy(
                    i,
                    &state.prev_kl_x,
                    &state.prev_kl_y,
                    &state.prev2_kl_x,
                    &state.prev2_kl_y,
                    use_lin,
                    max_norm,
                );
                let dx = fx - px;
                let dy = fy - py;
                diff_sq += dx * dx + dy * dy;
                norm_sq += fx * fx + fy * fy;
            }
            diff_sq.sqrt() / (norm_sq.sqrt() + 1e-12)
        };
        if drift.is_finite() && drift <= drift_tol {
            state.skip_stride = (state.skip_stride + 1).min(max_skip);
        } else {
            state.skip_stride = 0;
        }
    } else {
        state.skip_stride = 0;
    }

    let had_prev = state.has_prev && !cfg_changed;
    std::mem::swap(&mut state.prev2_kl_x, &mut state.prev_kl_x);
    std::mem::swap(&mut state.prev2_kl_y, &mut state.prev_kl_y);
    std::mem::swap(&mut state.prev2_x, &mut state.prev_x);
    std::mem::swap(&mut state.prev2_y, &mut state.prev_y);
    let xs = layout.x();
    let ys = layout.y();
    for i in 0..n {
        state.prev_kl_x[i] = state.fit_out.kl_repulsion_x[i].to_f64();
        state.prev_kl_y[i] = state.fit_out.kl_repulsion_y[i].to_f64();
        state.prev_x[i] = xs[i].to_f64();
        state.prev_y[i] = ys[i].to_f64();
    }
    state.has_prev2 = had_prev;
    state.has_prev = true;
    state.skips_since_refresh = 0;
    state.last_kernel = Some(kernel);
    state.last_entropy_kernel = Some(entropy_kernel);
    state.last_epsilon_r = epsilon_r;
    state.last_compute_entropy = compute_entropy;
    state.last_screen_inv_sq = screen_inv_sq;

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

#[cfg(test)]
mod tests {
    use egraph_core::ForceBufferMut;
    use egraph_spatial_fft::IbFftConfig;

    use crate::backends::{FitFft, RepulsionRefreshPolicy};
    use crate::ts_net::TsNetRepulsion;

    use super::*;

    #[test]
    fn t15_common_phase_adaptive_refresh_suppresses_stationary_kronecker_resets() {
        let xs = [-1.2_f64, -0.3, 0.4, 1.3, -0.8, 0.9, 0.1, -0.5];
        let ys = [0.7_f64, -1.1, 0.5, -0.2, 1.2, 0.8, -0.9, 0.3];
        let layout = Layout2d::from_xy(xs.to_vec(), ys.to_vec()).unwrap();
        let policy = RepulsionRefreshPolicy::AdaptiveForceDrift {
            drift_tol: 1e-4,
            max_skip: 3,
            extrapolate_linear: true,
        };
        let backend = FitFft::new()
            .with_ibfft(
                IbFftConfig::default()
                    .with_fixed_grid(32, 32)
                    .with_grid_origin_phase_policy(GridOriginPhasePolicy::KroneckerR2),
            )
            .with_repulsion_refresh_policy(policy);
        let mut state = <FitFft as TsNetRepulsion<Layout2d<f64>>>::init_state(
            &backend,
            xs.len(),
            1.0,
            false,
            false,
            EntropyKernel::default(),
        )
        .unwrap();
        let mut rx = vec![0.0_f64; xs.len()];
        let mut ry = vec![0.0_f64; xs.len()];
        let mut ex = vec![0.0_f64; xs.len()];
        let mut ey = vec![0.0_f64; xs.len()];
        for _ in 0..4 {
            evaluate_adaptive_refresh(
                &mut state,
                &layout,
                FieldRepulsionKernel::Cauchy,
                EntropyKernel::default(),
                1.0,
                false,
                policy,
                ForceBufferMut::Soa2d {
                    x: &mut rx,
                    y: &mut ry,
                },
                ForceBufferMut::Soa2d {
                    x: &mut ex,
                    y: &mut ey,
                },
            )
            .unwrap();
        }
        assert!(
            state.skip_stride >= 1,
            "stationary KroneckerR2 should advance skip_stride, got {}",
            state.skip_stride
        );
    }
}

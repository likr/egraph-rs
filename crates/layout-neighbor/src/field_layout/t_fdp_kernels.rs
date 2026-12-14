use egraph_core::{CoreError, CoreResult, ForceBufferMut, ForceBufferRef, Layout2d, Scalar};

use super::repulsion::{BasicTFdpKernels, TFdpAttractionParams, TFdpStepKernels, TFdpUpdateParams};

#[inline]
pub(super) fn validate_csr(
    n: usize,
    params: &TFdpAttractionParams<'_>,
    ctx: &'static str,
) -> CoreResult<()> {
    if params.indptr.len() != n + 1 {
        return Err(CoreError::dimension_mismatch(
            n + 1,
            params.indptr.len(),
            ctx,
        ));
    }
    let nnz = params.indices.len();
    if params.edge_weights.len() != nnz {
        return Err(CoreError::dimension_mismatch(
            nnz,
            params.edge_weights.len(),
            ctx,
        ));
    }
    Ok(())
}

#[inline]
fn read_2d(buf: ForceBufferRef<'_>, i: usize) -> (f64, f64) {
    match buf {
        ForceBufferRef::Soa2d { x, y } => (x[i], y[i]),
        ForceBufferRef::Interleaved { values, .. } => (values[2 * i], values[2 * i + 1]),
        _ => unreachable!("validated 2D ForceBufferRef"),
    }
}

/// Scratch state owned by [`BasicTFdpKernels`] for 2D layouts.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct BasicTFdp2dKernelState {
    next_x: Vec<f64>,
    next_y: Vec<f64>,
}

impl<S: Scalar> TFdpStepKernels<Layout2d<S>> for BasicTFdpKernels {
    type State = BasicTFdp2dKernelState;

    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }

    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State> {
        Ok(BasicTFdp2dKernelState {
            next_x: vec![0.0; num_nodes],
            next_y: vec![0.0; num_nodes],
        })
    }

    fn compute_attraction(
        &self,
        _state: &mut Self::State,
        layout: &Layout2d<S>,
        params: &TFdpAttractionParams<'_>,
        attr_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        attr_out.validate_shape(n, 2, "BasicTFdpKernels::compute_attraction(2d)")?;
        validate_csr(n, params, "BasicTFdpKernels::compute_attraction(2d)")?;
        if n == 0 {
            return Ok(());
        }
        let xs = layout.x();
        let ys = layout.y();
        match attr_out {
            ForceBufferMut::Soa2d { x: ax, y: ay } => {
                for i in 0..n {
                    let xi = xs[i].to_f64();
                    let yi = ys[i].to_f64();
                    let start = params.indptr[i] as usize;
                    let end = params.indptr[i + 1] as usize;
                    let mut fx = 0.0_f64;
                    let mut fy = 0.0_f64;
                    for pos in start..end {
                        let j = params.indices[pos] as usize;
                        if j == i {
                            continue;
                        }
                        let dx = xi - xs[j].to_f64();
                        let dy = yi - ys[j].to_f64();
                        let d2 = dx * dx + dy * dy;
                        let mult =
                            (params.edge_weights[pos] as f64) / (1.0 + d2 * params.inv_alpha_sq);
                        fx -= mult * dx;
                        fy -= mult * dy;
                    }
                    ax[i] = fx;
                    ay[i] = fy;
                }
            }
            ForceBufferMut::Interleaved { values, .. } => {
                for i in 0..n {
                    let xi = xs[i].to_f64();
                    let yi = ys[i].to_f64();
                    let start = params.indptr[i] as usize;
                    let end = params.indptr[i + 1] as usize;
                    let mut fx = 0.0_f64;
                    let mut fy = 0.0_f64;
                    for pos in start..end {
                        let j = params.indices[pos] as usize;
                        if j == i {
                            continue;
                        }
                        let dx = xi - xs[j].to_f64();
                        let dy = yi - ys[j].to_f64();
                        let d2 = dx * dx + dy * dy;
                        let mult =
                            (params.edge_weights[pos] as f64) / (1.0 + d2 * params.inv_alpha_sq);
                        fx -= mult * dx;
                        fy -= mult * dy;
                    }
                    values[2 * i] = fx;
                    values[2 * i + 1] = fy;
                }
            }
            _ => {
                return Err(CoreError::invalid_input(
                    "BasicTFdpKernels 2D requires Soa2d or Interleaved ForceBufferMut",
                ));
            }
        }
        Ok(())
    }

    fn apply_update(
        &self,
        state: &mut Self::State,
        layout: &mut Layout2d<S>,
        mut vel: ForceBufferMut<'_>,
        params: &TFdpUpdateParams<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        vel.validate_shape(n, 2, "BasicTFdpKernels::apply_update(2d)::vel")?;
        params.attr_forces.validate_shape(
            n,
            2,
            "BasicTFdpKernels::apply_update(2d)::attr_forces",
        )?;
        params
            .rep_forces
            .validate_shape(n, 2, "BasicTFdpKernels::apply_update(2d)::rep_forces")?;
        if n == 0 {
            return Ok(());
        }
        if state.next_x.len() != n {
            state.next_x.resize(n, 0.0);
            state.next_y.resize(n, 0.0);
        }

        let mut mean_x = 0.0_f64;
        let mut mean_y = 0.0_f64;
        {
            let xs = layout.x();
            let ys = layout.y();
            for i in 0..n {
                let xi = xs[i].to_f64();
                let yi = ys[i].to_f64();
                let (ax, ay) = read_2d(params.attr_forces, i);
                let (rx, ry) = read_2d(params.rep_forces, i);
                let raw_fx = ax + params.rho * rx;
                let raw_fy = ay + params.rho * ry;
                let fx = if raw_fx.is_finite() { raw_fx } else { 0.0 };
                let fy = if raw_fy.is_finite() { raw_fy } else { 0.0 };

                let (vx_old, vy_old) = read_2d(vel.as_ref(), i);
                let mut vx = params.momentum * vx_old + params.step_lr * fx;
                let mut vy = params.momentum * vy_old + params.step_lr * fy;
                if !vx.is_finite() {
                    vx = 0.0;
                }
                if !vy.is_finite() {
                    vy = 0.0;
                }
                let v_norm = vx.hypot(vy);
                if v_norm > params.max_step && v_norm > 0.0 {
                    let scale = params.max_step / v_norm;
                    vx *= scale;
                    vy *= scale;
                }
                match vel.reborrow() {
                    ForceBufferMut::Soa2d { x, y } => {
                        x[i] = vx;
                        y[i] = vy;
                    }
                    ForceBufferMut::Interleaved { values, .. } => {
                        values[2 * i] = vx;
                        values[2 * i + 1] = vy;
                    }
                    _ => unreachable!(),
                }

                let cand_x = xi + vx;
                let cand_y = yi + vy;
                let nx_val = if cand_x.is_finite() { cand_x } else { xi };
                let ny_val = if cand_y.is_finite() { cand_y } else { yi };
                state.next_x[i] = nx_val;
                state.next_y[i] = ny_val;
                mean_x += nx_val;
                mean_y += ny_val;
            }
        }

        let inv_n = 1.0 / (n as f64);
        mean_x *= inv_n;
        mean_y *= inv_n;
        let shift_x = if mean_x.is_finite() { mean_x } else { 0.0 };
        let shift_y = if mean_y.is_finite() { mean_y } else { 0.0 };

        let (xs_mut, ys_mut) = layout.xy_mut();
        for i in 0..n {
            let cx = S::from_f64(state.next_x[i] - shift_x);
            let cy = S::from_f64(state.next_y[i] - shift_y);
            if cx.is_finite() {
                xs_mut[i] = cx;
            }
            if cy.is_finite() {
                ys_mut[i] = cy;
            }
        }
        Ok(())
    }
}

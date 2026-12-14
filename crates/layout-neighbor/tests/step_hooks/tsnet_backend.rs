use egraph_core::{CoreError, CoreResult, ForceBufferMut, ForceBufferRef, Layout2d};
use egraph_layout_neighbor::{
    BasicTsNetKernels, Exact, TsNetAttractionParams, TsNetKernelInit, TsNetMetricAnchorParams,
    TsNetRepulsion, TsNetStepKernels, TsNetUpdateParams,
};
use egraph_spatial_fft::{EntropyKernel, FieldRepulsionKernel};

use super::{HookState, HookedExactBackend};

#[inline]
fn read_2d_ref(buf: &ForceBufferRef<'_>, i: usize) -> (f64, f64) {
    match buf {
        ForceBufferRef::Soa2d { x, y } => (x[i], y[i]),
        ForceBufferRef::Interleaved { values, .. } => (values[2 * i], values[2 * i + 1]),
        _ => unreachable!(),
    }
}

#[inline]
fn read_2d_mut(buf: &ForceBufferMut<'_>, i: usize) -> (f64, f64) {
    match buf {
        ForceBufferMut::Soa2d { x, y } => (x[i], y[i]),
        ForceBufferMut::Interleaved { values, .. } => (values[2 * i], values[2 * i + 1]),
        _ => unreachable!(),
    }
}

#[inline]
fn write_2d_mut(buf: &mut ForceBufferMut<'_>, i: usize, vx: f64, vy: f64) {
    match buf {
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
}

impl TsNetRepulsion<Layout2d<f64>> for HookedExactBackend {
    type State = HookState<<Exact as TsNetRepulsion<Layout2d<f64>>>::State>;

    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }

    fn init_state(
        &self,
        num_nodes: usize,
        epsilon_r: f64,
        any_entropy: bool,
        init_entropy: bool,
        entropy_kernel: EntropyKernel,
    ) -> CoreResult<Self::State> {
        Ok(HookState {
            inner: <Exact as TsNetRepulsion<Layout2d<f64>>>::init_state(
                &Exact::default(),
                num_nodes,
                epsilon_r,
                any_entropy,
                init_entropy,
                entropy_kernel,
            )?,
        })
    }

    fn supports_repulsion_kernel(&self, _kernel: FieldRepulsionKernel) -> bool {
        true
    }

    fn supports_entropy_kernel(&self, _kernel: EntropyKernel) -> bool {
        true
    }

    fn evaluate_repulsion(
        &self,
        state: &mut Self::State,
        layout: &Layout2d<f64>,
        kernel: FieldRepulsionKernel,
        entropy_kernel: EntropyKernel,
        epsilon_r: f64,
        compute_entropy: bool,
        rep_out: ForceBufferMut<'_>,
        ent_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        Exact::default().evaluate_repulsion(
            &mut state.inner,
            layout,
            kernel,
            entropy_kernel,
            epsilon_r,
            compute_entropy,
            rep_out,
            ent_out,
        )
    }
}

impl TsNetStepKernels<Layout2d<f64>> for HookedExactBackend {
    type State = <BasicTsNetKernels as TsNetStepKernels<Layout2d<f64>>>::State;

    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }

    fn init_state(
        &self,
        num_nodes: usize,
        params: &TsNetKernelInit<'_>,
    ) -> CoreResult<Self::State> {
        <BasicTsNetKernels as TsNetStepKernels<Layout2d<f64>>>::init_state(
            &BasicTsNetKernels::new(),
            num_nodes,
            params,
        )
    }

    fn compute_attraction(
        &self,
        _state: &mut Self::State,
        layout: &Layout2d<f64>,
        params: &TsNetAttractionParams<'_>,
        mut attr_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        self.attr_calls.set(self.attr_calls.get() + 1);
        if self.fail_on_attr {
            return Err(CoreError::numerical_breakdown("injected attr failure"));
        }
        let (indptr, indices, p_vals) = params
            .probabilities_csr()
            .expect("HookedExactBackend tests CSR affinities");
        let n = layout.len();
        let (xs, ys) = (layout.x(), layout.y());
        for i in 0..n {
            let (xi, yi) = (xs[i], ys[i]);
            let mut ax = 0.0;
            let mut ay = 0.0;
            for pos in (indptr[i] as usize)..(indptr[i + 1] as usize) {
                let j = indices[pos] as usize;
                if j == i {
                    continue;
                }
                let dx = xi - xs[j];
                let dy = yi - ys[j];
                let dist_sq = dx * dx + dy * dy;
                let q = 1.0 / (1.0 + dist_sq);
                let mut mult = if params.attr_gamma == 1.0 {
                    (p_vals[pos] * params.exaggeration) * q
                } else {
                    (p_vals[pos] * params.exaggeration) * (params.attr_gamma * q)
                };
                if let Some(tether) = params.edge_tether {
                    let tw = tether[pos] as f64;
                    if tw > 0.0 {
                        if params.coercive_1hop > 0.0 {
                            mult += p_vals[pos] * params.exaggeration * params.coercive_1hop * tw
                                / (1.0 + dist_sq).sqrt();
                        }
                        if params.spring_1hop > 0.0 {
                            if params.spring_deadzone <= 0.0 {
                                mult += p_vals[pos] * params.spring_1hop * tw;
                            } else if dist_sq > params.spring_deadzone * params.spring_deadzone {
                                mult += p_vals[pos]
                                    * params.spring_1hop
                                    * tw
                                    * (1.0 - params.spring_deadzone / dist_sq.sqrt());
                            }
                        }
                    }
                }
                ax += mult * dx;
                ay += mult * dy;
            }
            write_2d_mut(&mut attr_out, i, ax, ay);
        }
        Ok(())
    }

    fn compute_metric_anchor(
        &self,
        state: &mut Self::State,
        layout: &Layout2d<f64>,
        params: &TsNetMetricAnchorParams<'_>,
        met_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        BasicTsNetKernels::new().compute_metric_anchor(state, layout, params, met_out)
    }

    fn apply_update(
        &self,
        _state: &mut Self::State,
        layout: &mut Layout2d<f64>,
        mut vel: ForceBufferMut<'_>,
        _gains: ForceBufferMut<'_>,
        params: &TsNetUpdateParams<'_>,
    ) -> CoreResult<()> {
        self.update_calls.set(self.update_calls.get() + 1);
        if self.fail_on_update {
            return Err(CoreError::numerical_breakdown("injected update failure"));
        }
        let n = layout.len();
        let nf = n as f64;
        let n2 = nf * nf;
        let lsum = (params.lambda_kl + params.lambda_c + params.lambda_r).max(1e-12);
        let mut nx = vec![0.0; n];
        let mut ny = vec![0.0; n];
        let mut mx = 0.0;
        let mut my = 0.0;
        {
            let (xs, ys) = (layout.x(), layout.y());
            for i in 0..n {
                let (ax, ay) = read_2d_ref(&params.attr_forces, i);
                let (rx, ry) = read_2d_ref(&params.rep_forces, i);
                let gkl_x = 4.0 * (ax - rx);
                let gkl_y = 4.0 * (ay - ry);
                let (gr_x, gr_y) = if params.compute_entropy {
                    let (ex, ey) = read_2d_ref(&params.ent_forces, i);
                    (-ex / n2, -ey / n2)
                } else {
                    (0.0, 0.0)
                };
                let mut gx = (params.lambda_kl * gkl_x
                    + params.lambda_c * (xs[i] / nf)
                    + params.lambda_r * gr_x)
                    / lsum;
                let mut gy = (params.lambda_kl * gkl_y
                    + params.lambda_c * (ys[i] / nf)
                    + params.lambda_r * gr_y)
                    / lsum;
                if let Some(ref met) = params.metric_forces {
                    let (mx_i, my_i) = read_2d_ref(met, i);
                    gx += params.lambda_metric * (4.0 * mx_i);
                    gy += params.lambda_metric * (4.0 * my_i);
                }
                let lr_i = if params.jacobi_precondition {
                    params.effective_lr * params.inv_jacobi[i]
                } else {
                    params.effective_lr
                };
                let (pvx, pvy) = read_2d_mut(&vel, i);
                let vx = params.momentum * pvx - lr_i * gx;
                let vy = params.momentum * pvy - lr_i * gy;
                write_2d_mut(&mut vel, i, vx, vy);
                nx[i] = xs[i] + vx;
                ny[i] = ys[i] + vy;
                mx += nx[i];
                my += ny[i];
            }
        }
        mx /= nf;
        my /= nf;
        let (xs_mut, ys_mut) = layout.xy_mut();
        for i in 0..n {
            xs_mut[i] = nx[i] - mx;
            ys_mut[i] = ny[i] - my;
        }
        Ok(())
    }
}

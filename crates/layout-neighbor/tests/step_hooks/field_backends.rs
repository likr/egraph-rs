use egraph_core::{CoreError, CoreResult, ForceBufferMut, ForceBufferRef, Layout2d};
use egraph_layout_neighbor::{
    BasicIbUmapKernels, BasicTFdpKernels, Exact, IbUmapAttractionParams, IbUmapRepulsion,
    IbUmapStepKernels, IbUmapUpdateParams, TFdpAttractionParams, TFdpRepulsion, TFdpStepKernels,
    TFdpUpdateParams,
};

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

impl TFdpRepulsion<Layout2d<f64>> for HookedExactBackend {
    type State = HookState<<Exact as TFdpRepulsion<Layout2d<f64>>>::State>;

    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }

    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State> {
        Ok(HookState {
            inner: <Exact as TFdpRepulsion<Layout2d<f64>>>::init_state(
                &Exact::default(),
                num_nodes,
            )?,
        })
    }

    fn compute_repulsion(
        &self,
        state: &mut Self::State,
        layout: &Layout2d<f64>,
        gamma: f64,
        rep_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        TFdpRepulsion::compute_repulsion(
            &Exact::default(),
            &mut state.inner,
            layout,
            gamma,
            rep_out,
        )
    }
}

impl TFdpStepKernels<Layout2d<f64>> for HookedExactBackend {
    type State = <BasicTFdpKernels as TFdpStepKernels<Layout2d<f64>>>::State;

    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }

    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State> {
        <BasicTFdpKernels as TFdpStepKernels<Layout2d<f64>>>::init_state(
            &BasicTFdpKernels::new(),
            num_nodes,
        )
    }

    fn compute_attraction(
        &self,
        _state: &mut Self::State,
        layout: &Layout2d<f64>,
        params: &TFdpAttractionParams<'_>,
        mut attr_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        self.attr_calls.set(self.attr_calls.get() + 1);
        if self.fail_on_attr {
            return Err(CoreError::numerical_breakdown("injected attr failure"));
        }
        let n = layout.len();
        let (xs, ys) = (layout.x(), layout.y());
        for i in 0..n {
            let (xi, yi) = (xs[i], ys[i]);
            let mut fx = 0.0;
            let mut fy = 0.0;
            for pos in (params.indptr[i] as usize)..(params.indptr[i + 1] as usize) {
                let j = params.indices[pos] as usize;
                if j == i {
                    continue;
                }
                let dx = xi - xs[j];
                let dy = yi - ys[j];
                let mult = (params.edge_weights[pos] as f64)
                    / (1.0 + (dx * dx + dy * dy) * params.inv_alpha_sq);
                fx -= mult * dx;
                fy -= mult * dy;
            }
            write_2d_mut(&mut attr_out, i, fx, fy);
        }
        Ok(())
    }

    fn apply_update(
        &self,
        _state: &mut Self::State,
        layout: &mut Layout2d<f64>,
        mut vel: ForceBufferMut<'_>,
        params: &TFdpUpdateParams<'_>,
    ) -> CoreResult<()> {
        self.update_calls.set(self.update_calls.get() + 1);
        if self.fail_on_update {
            return Err(CoreError::numerical_breakdown("injected update failure"));
        }
        let n = layout.len();
        let mut next_x = vec![0.0; n];
        let mut next_y = vec![0.0; n];
        let mut mx = 0.0;
        let mut my = 0.0;
        {
            let (xs, ys) = (layout.x(), layout.y());
            for i in 0..n {
                let (ax, ay) = read_2d_ref(&params.attr_forces, i);
                let (rx, ry) = read_2d_ref(&params.rep_forces, i);
                let fx = ax + params.rho * rx;
                let fy = ay + params.rho * ry;
                let (pvx, pvy) = read_2d_mut(&vel, i);
                let mut vx = params.momentum * pvx + params.step_lr * fx;
                let mut vy = params.momentum * pvy + params.step_lr * fy;
                let v_norm = vx.hypot(vy);
                if v_norm > params.max_step && v_norm > 0.0 {
                    let s = params.max_step / v_norm;
                    vx *= s;
                    vy *= s;
                }
                write_2d_mut(&mut vel, i, vx, vy);
                next_x[i] = xs[i] + vx;
                next_y[i] = ys[i] + vy;
                mx += next_x[i];
                my += next_y[i];
            }
        }
        let inv_n = 1.0 / (n as f64);
        mx *= inv_n;
        my *= inv_n;
        let (xs_mut, ys_mut) = layout.xy_mut();
        for i in 0..n {
            xs_mut[i] = next_x[i] - mx;
            ys_mut[i] = next_y[i] - my;
        }
        Ok(())
    }
}

impl IbUmapRepulsion<Layout2d<f64>> for HookedExactBackend {
    type State = HookState<<Exact as IbUmapRepulsion<Layout2d<f64>>>::State>;

    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }

    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State> {
        Ok(HookState {
            inner: <Exact as IbUmapRepulsion<Layout2d<f64>>>::init_state(
                &Exact::default(),
                num_nodes,
            )?,
        })
    }

    fn compute_repulsion(
        &self,
        state: &mut Self::State,
        layout: &Layout2d<f64>,
        a: f64,
        b: f64,
        c_k: f64,
        repulsive_eps: f64,
        rep_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        IbUmapRepulsion::compute_repulsion(
            &Exact::default(),
            &mut state.inner,
            layout,
            a,
            b,
            c_k,
            repulsive_eps,
            rep_out,
        )
    }
}

impl IbUmapStepKernels<Layout2d<f64>> for HookedExactBackend {
    type State = <BasicIbUmapKernels as IbUmapStepKernels<Layout2d<f64>>>::State;

    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }

    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State> {
        <BasicIbUmapKernels as IbUmapStepKernels<Layout2d<f64>>>::init_state(
            &BasicIbUmapKernels::new(),
            num_nodes,
        )
    }

    fn compute_attraction(
        &self,
        _state: &mut Self::State,
        layout: &Layout2d<f64>,
        params: &IbUmapAttractionParams<'_>,
        mut attr_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        self.attr_calls.set(self.attr_calls.get() + 1);
        if self.fail_on_attr {
            return Err(CoreError::numerical_breakdown("injected attr failure"));
        }
        let n = layout.len();
        let two_ab = 2.0 * params.a * params.b;
        let (xs, ys) = (layout.x(), layout.y());
        for i in 0..n {
            let (xi, yi) = (xs[i], ys[i]);
            let mut fx = 0.0;
            let mut fy = 0.0;
            for pos in (params.indptr[i] as usize)..(params.indptr[i + 1] as usize) {
                let j = params.indices[pos] as usize;
                if j == i {
                    continue;
                }
                let p_ij = params.edge_weights[pos] as f64;
                if p_ij <= 0.0 {
                    continue;
                }
                let dx = xi - xs[j];
                let dy = yi - ys[j];
                let d2 = (dx * dx + dy * dy).max(params.min_dist_sq_clamp);
                let d_2b = d2.powf(params.b);
                let coeff = -two_ab * p_ij * (d_2b / d2) / (1.0 + params.a * d_2b);
                if coeff.is_finite() {
                    fx += coeff * dx;
                    fy += coeff * dy;
                }
            }
            if params.attr_scale != 1.0 {
                fx *= params.attr_scale;
                fy *= params.attr_scale;
            }
            write_2d_mut(&mut attr_out, i, fx, fy);
        }
        Ok(())
    }

    fn apply_update(
        &self,
        _state: &mut Self::State,
        layout: &mut Layout2d<f64>,
        params: &IbUmapUpdateParams<'_>,
    ) -> CoreResult<()> {
        self.update_calls.set(self.update_calls.get() + 1);
        if self.fail_on_update {
            return Err(CoreError::numerical_breakdown("injected update failure"));
        }
        let n = layout.len();
        let mut nx = vec![0.0; n];
        let mut ny = vec![0.0; n];
        let mut mx = 0.0;
        let mut my = 0.0;
        {
            let (xs, ys) = (layout.x(), layout.y());
            for i in 0..n {
                let (ax, ay) = read_2d_ref(&params.attr_forces, i);
                let (rx, ry) = read_2d_ref(&params.rep_forces, i);
                let fx = ax + rx * params.inv_n;
                let fy = ay + ry * params.inv_n;
                let s = params.alpha_t * params.hub_eta[i];
                let mut dx = s * fx;
                let mut dy = s * fy;
                let norm = dx.hypot(dy);
                if norm > params.tau_t && norm > 0.0 {
                    let clip = params.tau_t / norm;
                    dx *= clip;
                    dy *= clip;
                }
                nx[i] = xs[i] + dx;
                ny[i] = ys[i] + dy;
                mx += nx[i];
                my += ny[i];
            }
        }
        mx *= params.inv_n;
        my *= params.inv_n;
        let (xs_mut, ys_mut) = layout.xy_mut();
        for i in 0..n {
            xs_mut[i] = nx[i] - mx;
            ys_mut[i] = ny[i] - my;
        }
        Ok(())
    }
}

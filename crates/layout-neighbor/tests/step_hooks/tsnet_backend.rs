use egraph_core::{CoreError, CoreResult, Layout2d};
use egraph_layout_neighbor::{
    Exact, FieldRepulsionKernel, TsNetAttractionParams, TsNetRepulsion, TsNetUpdateParams,
};

use super::{HookState, HookedExactBackend};

impl TsNetRepulsion<Layout2d<f64>> for HookedExactBackend {
    type State = HookState<<Exact as TsNetRepulsion<Layout2d<f64>>>::State>;

    fn validate_config(&self) -> CoreResult<()> {
        Ok(())
    }

    fn init_state(
        &self,
        num_nodes: usize,
        epsilon_r: f64,
        any_entropy: bool,
        init_entropy: bool,
    ) -> CoreResult<Self::State> {
        Ok(HookState {
            inner: <Exact as TsNetRepulsion<Layout2d<f64>>>::init_state(
                &Exact::default(),
                num_nodes,
                epsilon_r,
                any_entropy,
                init_entropy,
            )?,
        })
    }

    fn supports_repulsion_kernel(&self, _kernel: FieldRepulsionKernel) -> bool {
        true
    }

    fn compute_repulsion(
        &self,
        state: &mut Self::State,
        layout: &Layout2d<f64>,
        epsilon_r: f64,
        compute_entropy: bool,
        rep_forces: &mut [f64],
        ent_forces: &mut [f64],
    ) -> CoreResult<()> {
        TsNetRepulsion::compute_repulsion(
            &Exact::default(),
            &mut state.inner,
            layout,
            epsilon_r,
            compute_entropy,
            rep_forces,
            ent_forces,
        )
    }

    fn compute_repulsion_with_kernel(
        &self,
        state: &mut Self::State,
        layout: &Layout2d<f64>,
        kernel: FieldRepulsionKernel,
        epsilon_r: f64,
        compute_entropy: bool,
        rep_forces: &mut [f64],
        ent_forces: &mut [f64],
    ) -> CoreResult<()> {
        TsNetRepulsion::compute_repulsion_with_kernel(
            &Exact::default(),
            &mut state.inner,
            layout,
            kernel,
            epsilon_r,
            compute_entropy,
            rep_forces,
            ent_forces,
        )
    }

    fn try_compute_attraction(
        &self,
        _state: &mut Self::State,
        layout: &Layout2d<f64>,
        params: &TsNetAttractionParams<'_>,
        attr_forces: &mut [f64],
    ) -> Option<CoreResult<()>> {
        self.attr_calls.set(self.attr_calls.get() + 1);
        if self.fail_on_attr {
            return Some(Err(CoreError::numerical_breakdown("injected attr failure")));
        }
        let n = layout.len();
        let (xs, ys) = (layout.x(), layout.y());
        for i in 0..n {
            let (xi, yi) = (xs[i], ys[i]);
            let mut ax = 0.0;
            let mut ay = 0.0;
            for pos in (params.indptr[i] as usize)..(params.indptr[i + 1] as usize) {
                let j = params.indices[pos] as usize;
                if j == i {
                    continue;
                }
                let dx = xi - xs[j];
                let dy = yi - ys[j];
                let dist_sq = dx * dx + dy * dy;
                let q = 1.0 / (1.0 + dist_sq);
                let mut mult = if params.attr_gamma == 1.0 {
                    (params.p_vals[pos] * params.exaggeration) * q
                } else {
                    (params.p_vals[pos] * params.exaggeration) * (params.attr_gamma * q)
                };
                if let Some(tether) = params.edge_tether {
                    let tw = tether[pos] as f64;
                    if tw > 0.0 {
                        if params.coercive_1hop > 0.0 {
                            mult += params.p_vals[pos]
                                * params.exaggeration
                                * params.coercive_1hop
                                * tw
                                / (1.0 + dist_sq).sqrt();
                        }
                        if params.spring_1hop > 0.0 {
                            if params.spring_deadzone <= 0.0 {
                                mult += params.p_vals[pos] * params.spring_1hop * tw;
                            } else if dist_sq > params.spring_deadzone * params.spring_deadzone {
                                mult += params.p_vals[pos]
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
            attr_forces[2 * i] = ax;
            attr_forces[2 * i + 1] = ay;
        }
        Some(Ok(()))
    }

    fn try_apply_update(
        &self,
        _state: &mut Self::State,
        layout: &mut Layout2d<f64>,
        vel: &mut [f64],
        params: &TsNetUpdateParams<'_>,
    ) -> Option<CoreResult<()>> {
        self.update_calls.set(self.update_calls.get() + 1);
        if self.fail_on_update {
            return Some(Err(CoreError::numerical_breakdown(
                "injected update failure",
            )));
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
                let gkl_x = 4.0 * (params.attr_forces[2 * i] - params.rep_forces[2 * i]);
                let gkl_y = 4.0 * (params.attr_forces[2 * i + 1] - params.rep_forces[2 * i + 1]);
                let (gr_x, gr_y) = if params.compute_entropy {
                    (
                        -params.ent_forces[2 * i] / n2,
                        -params.ent_forces[2 * i + 1] / n2,
                    )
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
                if let Some(met) = params.metric_forces {
                    gx += params.lambda_metric * (4.0 * met[2 * i]);
                    gy += params.lambda_metric * (4.0 * met[2 * i + 1]);
                }
                let lr_i = if params.jacobi_precondition {
                    params.effective_lr * params.inv_jacobi[i]
                } else {
                    params.effective_lr
                };
                let vx = params.momentum * vel[2 * i] - lr_i * gx;
                let vy = params.momentum * vel[2 * i + 1] - lr_i * gy;
                vel[2 * i] = vx;
                vel[2 * i + 1] = vy;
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
        Some(Ok(()))
    }
}

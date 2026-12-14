use egraph_core::{
    CoreResult, ForceBufferMut, ForceBufferRef, LayoutStorage, ManifoldLayout2d, RiemannianLayout,
};
use egraph_layout_neighbor::{
    BasicTsNetKernels, RiemannianTsNetKernels, TsNetAttractionParams, TsNetKernelInit,
    TsNetMetricAnchorParams, TsNetStepKernels, TsNetUpdateParams,
};

use super::{CustomRiemannian2d, ParityHookBackend};

impl TsNetStepKernels<ManifoldLayout2d<f64>> for ParityHookBackend {
    type State = <BasicTsNetKernels as TsNetStepKernels<ManifoldLayout2d<f64>>>::State;

    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }

    fn init_state(
        &self,
        num_nodes: usize,
        params: &TsNetKernelInit<'_>,
    ) -> CoreResult<Self::State> {
        <BasicTsNetKernels as TsNetStepKernels<ManifoldLayout2d<f64>>>::init_state(
            &BasicTsNetKernels::new(),
            num_nodes,
            params,
        )
    }

    fn compute_attraction(
        &self,
        _state: &mut Self::State,
        layout: &ManifoldLayout2d<f64>,
        params: &TsNetAttractionParams<'_>,
        mut attr_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        self.attr_calls.set(self.attr_calls.get() + 1);
        let (indptr, indices, p_vals) = params.probabilities_csr().expect("CSR");
        let ForceBufferMut::Interleaved {
            values: attr_forces,
            ..
        } = &mut attr_out
        else {
            unreachable!();
        };
        for i in 0..layout.len() {
            let (mut ax, mut ay) = (0.0, 0.0);
            for pos in (indptr[i] as usize)..(indptr[i + 1] as usize) {
                let j = indices[pos] as usize;
                if j == i {
                    continue;
                }
                let (tx, ty) = layout.tangent_delta(i, j)?;
                let (dx, dy) = (-tx, -ty);
                let dist_sq = dx * dx + dy * dy;
                let q = 1.0 / (1.0 + dist_sq);
                let mult = (p_vals[pos] * params.exaggeration) * q;
                ax += mult * dx;
                ay += mult * dy;
            }
            attr_forces[2 * i] = ax;
            attr_forces[2 * i + 1] = ay;
        }
        Ok(())
    }

    fn compute_metric_anchor(
        &self,
        state: &mut Self::State,
        layout: &ManifoldLayout2d<f64>,
        params: &TsNetMetricAnchorParams<'_>,
        met_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        <BasicTsNetKernels as TsNetStepKernels<ManifoldLayout2d<f64>>>::compute_metric_anchor(
            &BasicTsNetKernels::new(),
            state,
            layout,
            params,
            met_out,
        )
    }

    fn apply_update(
        &self,
        _state: &mut Self::State,
        layout: &mut ManifoldLayout2d<f64>,
        mut vel_buf: ForceBufferMut<'_>,
        _gains: ForceBufferMut<'_>,
        params: &TsNetUpdateParams<'_>,
    ) -> CoreResult<()> {
        self.update_calls.set(self.update_calls.get() + 1);
        let n = layout.len();
        let lsum = (params.lambda_kl + params.lambda_c + params.lambda_r).max(1e-12);
        let (
            ForceBufferRef::Interleaved {
                values: attr_forces,
                ..
            },
            ForceBufferRef::Interleaved {
                values: rep_forces, ..
            },
            ForceBufferMut::Interleaved { values: vel, .. },
        ) = (&params.attr_forces, &params.rep_forces, &mut vel_buf)
        else {
            unreachable!();
        };
        for i in 0..n {
            let gx = (params.lambda_kl * (4.0 * (attr_forces[2 * i] - rep_forces[2 * i]))) / lsum;
            let gy = (params.lambda_kl * (4.0 * (attr_forces[2 * i + 1] - rep_forces[2 * i + 1])))
                / lsum;
            let lr_i = if params.jacobi_precondition {
                params.effective_lr * params.inv_jacobi[i]
            } else {
                params.effective_lr
            };
            vel[2 * i] = params.momentum * vel[2 * i] - lr_i * gx;
            vel[2 * i + 1] = params.momentum * vel[2 * i + 1] - lr_i * gy;
        }
        for i in 0..n {
            let delta = [vel[2 * i], vel[2 * i + 1]];
            let mut v_i = delta;
            if delta[0] != 0.0 || delta[1] != 0.0 {
                layout.exp_map_and_transport(i, &delta, &mut v_i)?;
                vel[2 * i] = v_i[0];
                vel[2 * i + 1] = v_i[1];
            }
        }
        Ok(())
    }
}

impl TsNetStepKernels<CustomRiemannian2d> for ParityHookBackend {
    type State = <RiemannianTsNetKernels as TsNetStepKernels<CustomRiemannian2d>>::State;

    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }

    fn init_state(
        &self,
        num_nodes: usize,
        params: &TsNetKernelInit<'_>,
    ) -> CoreResult<Self::State> {
        <RiemannianTsNetKernels as TsNetStepKernels<CustomRiemannian2d>>::init_state(
            &RiemannianTsNetKernels::new(),
            num_nodes,
            params,
        )
    }

    fn compute_attraction(
        &self,
        _state: &mut Self::State,
        layout: &CustomRiemannian2d,
        params: &TsNetAttractionParams<'_>,
        mut attr_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        self.attr_calls.set(self.attr_calls.get() + 1);
        let (indptr, indices, p_vals) = params.probabilities_csr().expect("CSR");
        let ForceBufferMut::Interleaved {
            values: attr_forces,
            ..
        } = &mut attr_out
        else {
            unreachable!();
        };
        let mut log_buf = [0.0; 2];
        for i in 0..layout.len() {
            let (mut ax, mut ay) = (0.0, 0.0);
            for pos in (indptr[i] as usize)..(indptr[i + 1] as usize) {
                let j = indices[pos] as usize;
                if j == i {
                    continue;
                }
                layout.log_map_into(i, j, &mut log_buf)?;
                let (dx, dy) = (-log_buf[0], -log_buf[1]);
                let dist_sq = dx * dx + dy * dy;
                let q = 1.0 / (1.0 + dist_sq);
                let mult = (p_vals[pos] * params.exaggeration) * q;
                ax += mult * dx;
                ay += mult * dy;
            }
            attr_forces[2 * i] = ax;
            attr_forces[2 * i + 1] = ay;
        }
        Ok(())
    }

    fn compute_metric_anchor(
        &self,
        state: &mut Self::State,
        layout: &CustomRiemannian2d,
        params: &TsNetMetricAnchorParams<'_>,
        met_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        <RiemannianTsNetKernels as TsNetStepKernels<CustomRiemannian2d>>::compute_metric_anchor(
            &RiemannianTsNetKernels::new(),
            state,
            layout,
            params,
            met_out,
        )
    }

    fn apply_update(
        &self,
        _state: &mut Self::State,
        layout: &mut CustomRiemannian2d,
        mut vel_buf: ForceBufferMut<'_>,
        _gains: ForceBufferMut<'_>,
        params: &TsNetUpdateParams<'_>,
    ) -> CoreResult<()> {
        self.update_calls.set(self.update_calls.get() + 1);
        let lsum = (params.lambda_kl + params.lambda_c + params.lambda_r).max(1e-12);
        let (
            ForceBufferRef::Interleaved {
                values: attr_forces,
                ..
            },
            ForceBufferRef::Interleaved {
                values: rep_forces, ..
            },
            ForceBufferMut::Interleaved { values: vel, .. },
        ) = (&params.attr_forces, &params.rep_forces, &mut vel_buf)
        else {
            unreachable!();
        };
        for i in 0..layout.len() {
            let lr_i = if params.jacobi_precondition {
                params.effective_lr * params.inv_jacobi[i]
            } else {
                params.effective_lr
            };
            let gx = (params.lambda_kl * (4.0 * (attr_forces[2 * i] - rep_forces[2 * i]))) / lsum;
            let gy = (params.lambda_kl * (4.0 * (attr_forces[2 * i + 1] - rep_forces[2 * i + 1])))
                / lsum;
            let delta = [
                params.momentum * vel[2 * i] - lr_i * gx,
                params.momentum * vel[2 * i + 1] - lr_i * gy,
            ];
            let mut v_i = delta;
            if delta[0] != 0.0 || delta[1] != 0.0 {
                layout.exp_map_and_transport(i, &delta, &mut v_i)?;
                vel[2 * i] = v_i[0];
                vel[2 * i + 1] = v_i[1];
            }
        }
        Ok(())
    }
}

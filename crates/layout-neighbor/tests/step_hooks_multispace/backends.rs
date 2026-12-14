use egraph_core::{
    CoreResult, ForceBufferMut, ForceBufferRef, Layout3d, LayoutNd, ManifoldLayout2d,
};
use egraph_layout_neighbor::{
    BasicTsNetKernels, Exact, FieldRepulsionKernel, TsNetAttractionParams, TsNetKernelInit,
    TsNetMetricAnchorParams, TsNetRepulsion, TsNetStepKernels, TsNetUpdateParams,
};
use egraph_spatial_fft::EntropyKernel;

use super::{CustomRiemannian2d, HookState, ParityHookBackend};

macro_rules! impl_tsnet_repulsion_common {
    ($layout:ty) => {
        impl TsNetRepulsion<$layout> for ParityHookBackend {
            type State = HookState<<Exact as TsNetRepulsion<$layout>>::State>;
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
                    inner: <Exact as TsNetRepulsion<$layout>>::init_state(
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
                layout: &$layout,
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
    };
}

impl_tsnet_repulsion_common!(Layout3d<f64>);
impl_tsnet_repulsion_common!(LayoutNd<f64>);
impl_tsnet_repulsion_common!(ManifoldLayout2d<f64>);
impl_tsnet_repulsion_common!(CustomRiemannian2d);

impl TsNetStepKernels<Layout3d<f64>> for ParityHookBackend {
    type State = <BasicTsNetKernels as TsNetStepKernels<Layout3d<f64>>>::State;

    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }

    fn init_state(
        &self,
        num_nodes: usize,
        params: &TsNetKernelInit<'_>,
    ) -> CoreResult<Self::State> {
        <BasicTsNetKernels as TsNetStepKernels<Layout3d<f64>>>::init_state(
            &BasicTsNetKernels::new(),
            num_nodes,
            params,
        )
    }

    fn compute_attraction(
        &self,
        _state: &mut Self::State,
        layout: &Layout3d<f64>,
        params: &TsNetAttractionParams<'_>,
        mut attr_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        self.attr_calls.set(self.attr_calls.get() + 1);
        let (indptr, indices, p_vals) = params.probabilities_csr().expect("CSR");
        let (xs, ys, zs) = (layout.x(), layout.y(), layout.z());
        let ForceBufferMut::Interleaved {
            values: attr_forces,
            ..
        } = &mut attr_out
        else {
            unreachable!();
        };
        for i in 0..layout.len() {
            let (mut ax, mut ay, mut az) = (0.0, 0.0, 0.0);
            for pos in (indptr[i] as usize)..(indptr[i + 1] as usize) {
                let j = indices[pos] as usize;
                if j == i {
                    continue;
                }
                let (dx, dy, dz) = (xs[i] - xs[j], ys[i] - ys[j], zs[i] - zs[j]);
                let dist_sq = dx * dx + dy * dy + dz * dz;
                let q = 1.0 / (1.0 + dist_sq);
                let mult = (p_vals[pos] * params.exaggeration) * q;
                ax += mult * dx;
                ay += mult * dy;
                az += mult * dz;
            }
            attr_forces[3 * i] = ax;
            attr_forces[3 * i + 1] = ay;
            attr_forces[3 * i + 2] = az;
        }
        Ok(())
    }

    fn compute_metric_anchor(
        &self,
        state: &mut Self::State,
        layout: &Layout3d<f64>,
        params: &TsNetMetricAnchorParams<'_>,
        met_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        <BasicTsNetKernels as TsNetStepKernels<Layout3d<f64>>>::compute_metric_anchor(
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
        layout: &mut Layout3d<f64>,
        mut vel_buf: ForceBufferMut<'_>,
        _gains: ForceBufferMut<'_>,
        params: &TsNetUpdateParams<'_>,
    ) -> CoreResult<()> {
        self.update_calls.set(self.update_calls.get() + 1);
        let n = layout.len();
        let nf = n as f64;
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
        let (mut mx, mut my, mut mz) = (0.0, 0.0, 0.0);
        let mut nx = vec![0.0; n];
        let mut ny = vec![0.0; n];
        let mut nz = vec![0.0; n];
        for i in 0..n {
            let b = 3 * i;
            let gx = (params.lambda_kl * (4.0 * (attr_forces[b] - rep_forces[b]))) / lsum;
            let gy = (params.lambda_kl * (4.0 * (attr_forces[b + 1] - rep_forces[b + 1]))) / lsum;
            let gz = (params.lambda_kl * (4.0 * (attr_forces[b + 2] - rep_forces[b + 2]))) / lsum;
            let lr_i = if params.jacobi_precondition {
                params.effective_lr * params.inv_jacobi[i]
            } else {
                params.effective_lr
            };
            vel[b] = params.momentum * vel[b] - lr_i * gx;
            vel[b + 1] = params.momentum * vel[b + 1] - lr_i * gy;
            vel[b + 2] = params.momentum * vel[b + 2] - lr_i * gz;
            nx[i] = layout.x()[i] + vel[b];
            ny[i] = layout.y()[i] + vel[b + 1];
            nz[i] = layout.z()[i] + vel[b + 2];
            mx += nx[i];
            my += ny[i];
            mz += nz[i];
        }
        mx /= nf;
        my /= nf;
        mz /= nf;
        let (xs, ys, zs) = layout.xyz_mut();
        for i in 0..n {
            xs[i] = nx[i] - mx;
            ys[i] = ny[i] - my;
            zs[i] = nz[i] - mz;
        }
        Ok(())
    }
}

impl TsNetStepKernels<LayoutNd<f64>> for ParityHookBackend {
    type State = <BasicTsNetKernels as TsNetStepKernels<LayoutNd<f64>>>::State;

    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }

    fn init_state(
        &self,
        num_nodes: usize,
        params: &TsNetKernelInit<'_>,
    ) -> CoreResult<Self::State> {
        <BasicTsNetKernels as TsNetStepKernels<LayoutNd<f64>>>::init_state(
            &BasicTsNetKernels::new(),
            num_nodes,
            params,
        )
    }

    fn compute_attraction(
        &self,
        state: &mut Self::State,
        layout: &LayoutNd<f64>,
        params: &TsNetAttractionParams<'_>,
        attr_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        self.attr_calls.set(self.attr_calls.get() + 1);
        <BasicTsNetKernels as TsNetStepKernels<LayoutNd<f64>>>::compute_attraction(
            &BasicTsNetKernels::new(),
            state,
            layout,
            params,
            attr_out,
        )
    }

    fn compute_metric_anchor(
        &self,
        state: &mut Self::State,
        layout: &LayoutNd<f64>,
        params: &TsNetMetricAnchorParams<'_>,
        met_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        <BasicTsNetKernels as TsNetStepKernels<LayoutNd<f64>>>::compute_metric_anchor(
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
        layout: &mut LayoutNd<f64>,
        mut vel_buf: ForceBufferMut<'_>,
        _gains: ForceBufferMut<'_>,
        params: &TsNetUpdateParams<'_>,
    ) -> CoreResult<()> {
        self.update_calls.set(self.update_calls.get() + 1);
        let n = layout.num_nodes();
        let d = layout.dims();
        let nf = n as f64;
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
        let mut means = vec![0.0; d];
        let coords = layout.coords_mut();
        for i in 0..n {
            let b = i * d;
            let lr_i = if params.jacobi_precondition {
                params.effective_lr * params.inv_jacobi[i]
            } else {
                params.effective_lr
            };
            for k in 0..d {
                let g =
                    (params.lambda_kl * (4.0 * (attr_forces[b + k] - rep_forces[b + k]))) / lsum;
                let v = params.momentum * vel[b + k] - lr_i * g;
                vel[b + k] = v;
                coords[b + k] += v;
                means[k] += coords[b + k];
            }
        }
        for m in &mut means {
            *m /= nf;
        }
        for i in 0..n {
            for k in 0..d {
                coords[i * d + k] -= means[k];
            }
        }
        Ok(())
    }
}

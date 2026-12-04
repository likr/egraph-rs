use egraph_core::{
    CoreResult, Layout3d, LayoutNd, LayoutStorage, ManifoldLayout2d, RiemannianLayout,
};
use egraph_layout_neighbor::{
    Exact, FieldRepulsionKernel, TsNetAttractionParams, TsNetRepulsion, TsNetUpdateParams,
};

use super::{CustomRiemannian2d, HookState, ParityHookBackend};

macro_rules! impl_tsnet_common {
    ($layout:ty) => {
        type State = HookState<<Exact as TsNetRepulsion<$layout>>::State>;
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
                inner: <Exact as TsNetRepulsion<$layout>>::init_state(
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
            layout: &$layout,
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
            layout: &$layout,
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
    };
}

impl TsNetRepulsion<Layout3d<f64>> for ParityHookBackend {
    impl_tsnet_common!(Layout3d<f64>);

    fn try_compute_attraction(
        &self,
        _state: &mut Self::State,
        layout: &Layout3d<f64>,
        params: &TsNetAttractionParams<'_>,
        attr_forces: &mut [f64],
    ) -> Option<CoreResult<()>> {
        self.attr_calls.set(self.attr_calls.get() + 1);
        let (indptr, indices, p_vals) = params.probabilities_csr().expect("CSR");
        let (xs, ys, zs) = (layout.x(), layout.y(), layout.z());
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
        Some(Ok(()))
    }

    fn try_apply_update(
        &self,
        _state: &mut Self::State,
        layout: &mut Layout3d<f64>,
        vel: &mut [f64],
        params: &TsNetUpdateParams<'_>,
    ) -> Option<CoreResult<()>> {
        self.update_calls.set(self.update_calls.get() + 1);
        let n = layout.len();
        let nf = n as f64;
        let lsum = (params.lambda_kl + params.lambda_c + params.lambda_r).max(1e-12);
        let (mut mx, mut my, mut mz) = (0.0, 0.0, 0.0);
        let mut nx = vec![0.0; n];
        let mut ny = vec![0.0; n];
        let mut nz = vec![0.0; n];
        for i in 0..n {
            let b = 3 * i;
            let gx =
                (params.lambda_kl * (4.0 * (params.attr_forces[b] - params.rep_forces[b]))) / lsum;
            let gy = (params.lambda_kl
                * (4.0 * (params.attr_forces[b + 1] - params.rep_forces[b + 1])))
                / lsum;
            let gz = (params.lambda_kl
                * (4.0 * (params.attr_forces[b + 2] - params.rep_forces[b + 2])))
                / lsum;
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
        Some(Ok(()))
    }
}

impl TsNetRepulsion<LayoutNd<f64>> for ParityHookBackend {
    impl_tsnet_common!(LayoutNd<f64>);

    fn try_compute_attraction(
        &self,
        _state: &mut Self::State,
        _layout: &LayoutNd<f64>,
        _params: &TsNetAttractionParams<'_>,
        _attr_forces: &mut [f64],
    ) -> Option<CoreResult<()>> {
        self.attr_calls.set(self.attr_calls.get() + 1);
        None
    }

    fn try_apply_update(
        &self,
        _state: &mut Self::State,
        layout: &mut LayoutNd<f64>,
        vel: &mut [f64],
        params: &TsNetUpdateParams<'_>,
    ) -> Option<CoreResult<()>> {
        self.update_calls.set(self.update_calls.get() + 1);
        let n = layout.num_nodes();
        let d = layout.dims();
        let nf = n as f64;
        let lsum = (params.lambda_kl + params.lambda_c + params.lambda_r).max(1e-12);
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
                let g = (params.lambda_kl
                    * (4.0 * (params.attr_forces[b + k] - params.rep_forces[b + k])))
                    / lsum;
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
        Some(Ok(()))
    }
}

impl TsNetRepulsion<ManifoldLayout2d<f64>> for ParityHookBackend {
    impl_tsnet_common!(ManifoldLayout2d<f64>);

    fn try_compute_attraction(
        &self,
        _state: &mut Self::State,
        layout: &ManifoldLayout2d<f64>,
        params: &TsNetAttractionParams<'_>,
        attr_forces: &mut [f64],
    ) -> Option<CoreResult<()>> {
        self.attr_calls.set(self.attr_calls.get() + 1);
        let (indptr, indices, p_vals) = params.probabilities_csr().expect("CSR");
        for i in 0..layout.len() {
            let (mut ax, mut ay) = (0.0, 0.0);
            for pos in (indptr[i] as usize)..(indptr[i + 1] as usize) {
                let j = indices[pos] as usize;
                if j == i {
                    continue;
                }
                let (tx, ty) = match layout.tangent_delta(i, j) {
                    Ok(v) => v,
                    Err(e) => return Some(Err(e)),
                };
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
        Some(Ok(()))
    }

    fn try_apply_update(
        &self,
        _state: &mut Self::State,
        layout: &mut ManifoldLayout2d<f64>,
        vel: &mut [f64],
        params: &TsNetUpdateParams<'_>,
    ) -> Option<CoreResult<()>> {
        self.update_calls.set(self.update_calls.get() + 1);
        let n = layout.len();
        let lsum = (params.lambda_kl + params.lambda_c + params.lambda_r).max(1e-12);
        for i in 0..n {
            let gx = (params.lambda_kl
                * (4.0 * (params.attr_forces[2 * i] - params.rep_forces[2 * i])))
                / lsum;
            let gy = (params.lambda_kl
                * (4.0 * (params.attr_forces[2 * i + 1] - params.rep_forces[2 * i + 1])))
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
                if let Err(err) = layout.exp_map_and_transport(i, &delta, &mut v_i) {
                    return Some(Err(err));
                }
                vel[2 * i] = v_i[0];
                vel[2 * i + 1] = v_i[1];
            }
        }
        Some(Ok(()))
    }
}

impl TsNetRepulsion<CustomRiemannian2d> for ParityHookBackend {
    impl_tsnet_common!(CustomRiemannian2d);

    fn try_compute_attraction(
        &self,
        _state: &mut Self::State,
        layout: &CustomRiemannian2d,
        params: &TsNetAttractionParams<'_>,
        attr_forces: &mut [f64],
    ) -> Option<CoreResult<()>> {
        self.attr_calls.set(self.attr_calls.get() + 1);
        let (indptr, indices, p_vals) = params.probabilities_csr().expect("CSR");
        let mut log_buf = [0.0; 2];
        for i in 0..layout.len() {
            let (mut ax, mut ay) = (0.0, 0.0);
            for pos in (indptr[i] as usize)..(indptr[i + 1] as usize) {
                let j = indices[pos] as usize;
                if j == i {
                    continue;
                }
                if let Err(err) = layout.log_map_into(i, j, &mut log_buf) {
                    return Some(Err(err));
                }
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
        Some(Ok(()))
    }

    fn try_apply_update(
        &self,
        _state: &mut Self::State,
        layout: &mut CustomRiemannian2d,
        vel: &mut [f64],
        params: &TsNetUpdateParams<'_>,
    ) -> Option<CoreResult<()>> {
        self.update_calls.set(self.update_calls.get() + 1);
        let lsum = (params.lambda_kl + params.lambda_c + params.lambda_r).max(1e-12);
        for i in 0..layout.len() {
            let lr_i = if params.jacobi_precondition {
                params.effective_lr * params.inv_jacobi[i]
            } else {
                params.effective_lr
            };
            let gx = (params.lambda_kl
                * (4.0 * (params.attr_forces[2 * i] - params.rep_forces[2 * i])))
                / lsum;
            let gy = (params.lambda_kl
                * (4.0 * (params.attr_forces[2 * i + 1] - params.rep_forces[2 * i + 1])))
                / lsum;
            let delta = [
                params.momentum * vel[2 * i] - lr_i * gx,
                params.momentum * vel[2 * i + 1] - lr_i * gy,
            ];
            let mut v_i = delta;
            if delta[0] != 0.0 || delta[1] != 0.0 {
                if let Err(err) = layout.exp_map_and_transport(i, &delta, &mut v_i) {
                    return Some(Err(err));
                }
                vel[2 * i] = v_i[0];
                vel[2 * i + 1] = v_i[1];
            }
        }
        Some(Ok(()))
    }
}

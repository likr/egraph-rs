use super::repulsion::TsNetCore;

#[derive(Clone, Copy)]
pub(super) struct ScalarUpdateParams {
    pub(super) kl_scale: f64,
    pub(super) c_scale: f64,
    pub(super) r_scale: f64,
    pub(super) compute_entropy: bool,
    pub(super) effective_lr: f64,
    pub(super) momentum: f64,
    pub(super) cap_opt: Option<f64>,
    pub(super) cap_sq_guard_opt: Option<f64>,
    pub(super) xs_ptr: *const f64,
    pub(super) ys_ptr: *const f64,
    pub(super) ax_ptr: *mut f64,
    pub(super) ay_ptr: *mut f64,
    pub(super) rx_ptr: *const f64,
    pub(super) ry_ptr: *const f64,
    pub(super) ex_ptr: *const f64,
    pub(super) ey_ptr: *const f64,
    pub(super) vx_ptr: *mut f64,
    pub(super) vy_ptr: *mut f64,
    pub(super) gx_ptr: *mut f64,
    pub(super) gy_ptr: *mut f64,
    pub(super) inv_j_ptr: *const f64,
}

#[inline(always)]
pub(super) unsafe fn update_node_scalar<const USE_JACOBI: bool, const ADAPTIVE_GAINS: bool>(
    k: usize,
    p: &ScalarUpdateParams,
    mean_x: &mut f64,
    mean_y: &mut f64,
) {
    // SAFETY: Caller verified all pointer bounds up to `k < n`.
    unsafe {
        let xk = *p.xs_ptr.add(k);
        let yk = *p.ys_ptr.add(k);
        let mut rx = p.kl_scale * (*p.ax_ptr.add(k) - *p.rx_ptr.add(k)) + p.c_scale * xk;
        let mut ry = p.kl_scale * (*p.ay_ptr.add(k) - *p.ry_ptr.add(k)) + p.c_scale * yk;
        if p.compute_entropy {
            rx += p.r_scale * *p.ex_ptr.add(k);
            ry += p.r_scale * *p.ey_ptr.add(k);
        }
        let gxk = if rx.is_finite() { rx } else { 0.0 };
        let gyk = if ry.is_finite() { ry } else { 0.0 };
        let lrk = if USE_JACOBI {
            p.effective_lr * *p.inv_j_ptr.add(k)
        } else {
            p.effective_lr
        };
        let (mut vxk, mut vyk) = if ADAPTIVE_GAINS {
            let ngxk = TsNetCore::jacobs_gain_step(gxk, *p.vx_ptr.add(k), *p.gx_ptr.add(k));
            let ngyk = TsNetCore::jacobs_gain_step(gyk, *p.vy_ptr.add(k), *p.gy_ptr.add(k));
            *p.gx_ptr.add(k) = ngxk;
            *p.gy_ptr.add(k) = ngyk;
            (
                p.momentum * *p.vx_ptr.add(k) - lrk * ngxk * gxk,
                p.momentum * *p.vy_ptr.add(k) - lrk * ngyk * gyk,
            )
        } else {
            (
                p.momentum * *p.vx_ptr.add(k) - lrk * gxk,
                p.momentum * *p.vy_ptr.add(k) - lrk * gyk,
            )
        };
        if !vxk.is_finite() {
            vxk = 0.0;
        }
        if !vyk.is_finite() {
            vyk = 0.0;
        }
        if let (Some(cap), Some(cap_sq_guard)) = (p.cap_opt, p.cap_sq_guard_opt) {
            let n2 = vxk * vxk + vyk * vyk;
            if !n2.is_finite() || n2 >= cap_sq_guard {
                let norm = vxk.hypot(vyk);
                if norm > cap {
                    let scale = cap / norm;
                    vxk *= scale;
                    vyk *= scale;
                }
            }
        }
        *p.vx_ptr.add(k) = vxk;
        *p.vy_ptr.add(k) = vyk;
        let cxk = xk + vxk;
        let cyk = yk + vyk;
        let nxk = if cxk.is_finite() { cxk } else { xk };
        let nyk = if cyk.is_finite() { cyk } else { yk };
        *p.ax_ptr.add(k) = nxk;
        *p.ay_ptr.add(k) = nyk;
        *mean_x += nxk;
        *mean_y += nyk;
    }
}

use egraph_core::CoreResult;

use super::super::pcg::SparsePcgWorkspace;
use super::amg::AmgHierarchy;

impl SparsePcgWorkspace {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn solve_ldu_2rhs_amg(
        &mut self,
        diag: &[f64],
        diag_inv: &[f64],
        l_indptr: &[u32],
        l_indices: &[u32],
        l_values: &[f64],
        u_indptr: &[u32],
        u_indices: &[u32],
        u_values: &[f64],
        bx: &[f64],
        by: &[f64],
        x: &mut [f64],
        y: &mut [f64],
        tol: f64,
        max_iters: usize,
        amg: &mut AmgHierarchy,
    ) -> CoreResult<usize> {
        let n = bx.len();
        self.ensure_capacity(n);

        let mut rr0_x = 0.0_f64;
        let mut rr0_y = 0.0_f64;
        for i in 0..n {
            let di = diag[i];
            let mut ax = di * x[i];
            let mut ay = di * y[i];
            for pos in l_indptr[i] as usize..l_indptr[i + 1] as usize {
                let j = l_indices[pos] as usize;
                let v = l_values[pos];
                ax += v * x[j];
                ay += v * y[j];
            }
            for pos in u_indptr[i] as usize..u_indptr[i + 1] as usize {
                let j = u_indices[pos] as usize;
                let v = u_values[pos];
                ax += v * x[j];
                ay += v * y[j];
            }
            let rxi = bx[i] - ax;
            let ryi = by[i] - ay;
            self.r[i] = rxi;
            self.r_y[i] = ryi;
            rr0_x += rxi * rxi;
            rr0_y += ryi * ryi;
        }

        let tol_sq = tol * tol;
        let stop_rr_x = tol_sq * rr0_x;
        let stop_rr_y = tol_sq * rr0_y;
        let mut active_x = rr0_x.is_finite() && rr0_x > 1e-30 && rr0_x > stop_rr_x;
        let mut active_y = rr0_y.is_finite() && rr0_y > 1e-30 && rr0_y > stop_rr_y;
        if !active_x && !active_y {
            return Ok(0);
        }

        amg.vcycle_2rhs(
            diag,
            diag_inv,
            l_indptr,
            l_indices,
            l_values,
            u_indptr,
            u_indices,
            u_values,
            &self.r[..n],
            &self.r_y[..n],
            &mut self.z[..n],
            &mut self.z_y[..n],
        )?;
        let mut rz_old_x = 0.0_f64;
        let mut rz_old_y = 0.0_f64;
        for i in 0..n {
            let zx = self.z[i];
            let zy = self.z_y[i];
            self.p[i] = zx;
            self.p_y[i] = zy;
            rz_old_x += self.r[i] * zx;
            rz_old_y += self.r_y[i] * zy;
        }
        if !rz_old_x.is_finite() || rz_old_x <= 1e-30 {
            active_x = false;
        }
        if !rz_old_y.is_finite() || rz_old_y <= 1e-30 {
            active_y = false;
        }
        if !active_x && !active_y {
            return Ok(0);
        }

        let mut zeros: Vec<f64> = Vec::new();
        let mut zy_scratch: Vec<f64> = Vec::new();
        for iter in 0..max_iters {
            let mut denom_x = 0.0_f64;
            let mut denom_y = 0.0_f64;
            for i in 0..n {
                let di = diag[i];
                let mut sx = if active_x { di * self.p[i] } else { 0.0 };
                let mut sy = if active_y { di * self.p_y[i] } else { 0.0 };
                for pos in l_indptr[i] as usize..l_indptr[i + 1] as usize {
                    let j = l_indices[pos] as usize;
                    let v = l_values[pos];
                    if active_x {
                        sx += v * self.p[j];
                    }
                    if active_y {
                        sy += v * self.p_y[j];
                    }
                }
                for pos in u_indptr[i] as usize..u_indptr[i + 1] as usize {
                    let j = u_indices[pos] as usize;
                    let v = u_values[pos];
                    if active_x {
                        sx += v * self.p[j];
                    }
                    if active_y {
                        sy += v * self.p_y[j];
                    }
                }
                if active_x {
                    self.ap[i] = sx;
                    denom_x += self.p[i] * sx;
                }
                if active_y {
                    self.ap_y[i] = sy;
                    denom_y += self.p_y[i] * sy;
                }
            }

            let alpha_x = if active_x && denom_x.is_finite() && denom_x > 1e-30 {
                let a = rz_old_x / denom_x;
                if a.is_finite() {
                    a
                } else {
                    active_x = false;
                    0.0
                }
            } else {
                active_x = false;
                0.0
            };
            let alpha_y = if active_y && denom_y.is_finite() && denom_y > 1e-30 {
                let a = rz_old_y / denom_y;
                if a.is_finite() {
                    a
                } else {
                    active_y = false;
                    0.0
                }
            } else {
                active_y = false;
                0.0
            };
            if !active_x && !active_y {
                return Ok(iter);
            }

            let mut rr_x = 0.0_f64;
            let mut rr_y = 0.0_f64;
            for i in 0..n {
                if active_x {
                    let cand = x[i] + alpha_x * self.p[i];
                    if cand.is_finite() {
                        x[i] = cand;
                        let rxi = self.r[i] - alpha_x * self.ap[i];
                        self.r[i] = rxi;
                        rr_x += rxi * rxi;
                    } else {
                        active_x = false;
                    }
                }
                if active_y {
                    let cand = y[i] + alpha_y * self.p_y[i];
                    if cand.is_finite() {
                        y[i] = cand;
                        let ryi = self.r_y[i] - alpha_y * self.ap_y[i];
                        self.r_y[i] = ryi;
                        rr_y += ryi * ryi;
                    } else {
                        active_y = false;
                    }
                }
            }
            if active_x && (!rr_x.is_finite() || rr_x == 0.0 || rr_x <= stop_rr_x) {
                active_x = false;
            }
            if active_y && (!rr_y.is_finite() || rr_y == 0.0 || rr_y <= stop_rr_y) {
                active_y = false;
            }
            if !active_x && !active_y {
                return Ok(iter + 1);
            }

            if active_x && active_y {
                amg.vcycle_2rhs(
                    diag,
                    diag_inv,
                    l_indptr,
                    l_indices,
                    l_values,
                    u_indptr,
                    u_indices,
                    u_values,
                    &self.r[..n],
                    &self.r_y[..n],
                    &mut self.z[..n],
                    &mut self.z_y[..n],
                )?;
            } else if active_x {
                if zeros.len() < n {
                    zeros.resize(n, 0.0);
                    zy_scratch.resize(n, 0.0);
                }
                amg.vcycle_1rhs(
                    diag,
                    diag_inv,
                    l_indptr,
                    l_indices,
                    l_values,
                    u_indptr,
                    u_indices,
                    u_values,
                    &self.r[..n],
                    &zeros[..n],
                    &mut self.z[..n],
                    &mut zy_scratch[..n],
                )?;
            } else {
                if zeros.len() < n {
                    zeros.resize(n, 0.0);
                    zy_scratch.resize(n, 0.0);
                }
                amg.vcycle_1rhs(
                    diag,
                    diag_inv,
                    l_indptr,
                    l_indices,
                    l_values,
                    u_indptr,
                    u_indices,
                    u_values,
                    &self.r_y[..n],
                    &zeros[..n],
                    &mut self.z_y[..n],
                    &mut zy_scratch[..n],
                )?;
            }

            let mut rz_new_x = 0.0_f64;
            let mut rz_new_y = 0.0_f64;
            for i in 0..n {
                if active_x {
                    rz_new_x += self.r[i] * self.z[i];
                }
                if active_y {
                    rz_new_y += self.r_y[i] * self.z_y[i];
                }
            }
            if active_x {
                if rz_new_x.is_finite() && rz_new_x > 1e-30 {
                    let beta_x = rz_new_x / rz_old_x;
                    if beta_x.is_finite() {
                        rz_old_x = rz_new_x;
                        for i in 0..n {
                            self.p[i] = self.z[i] + beta_x * self.p[i];
                        }
                    } else {
                        active_x = false;
                    }
                } else {
                    active_x = false;
                }
            }
            if active_y {
                if rz_new_y.is_finite() && rz_new_y > 1e-30 {
                    let beta_y = rz_new_y / rz_old_y;
                    if beta_y.is_finite() {
                        rz_old_y = rz_new_y;
                        for i in 0..n {
                            self.p_y[i] = self.z_y[i] + beta_y * self.p_y[i];
                        }
                    } else {
                        active_y = false;
                    }
                } else {
                    active_y = false;
                }
            }
            if !active_x && !active_y {
                return Ok(iter + 1);
            }
        }
        Ok(max_iters)
    }
}

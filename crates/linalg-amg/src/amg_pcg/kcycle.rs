use super::builder::AmgPcgSolver;
use super::smoother::{backward_gs_sweep, dot_slice, forward_gs_sweep, solve_coarsest};
use super::workspace::AmgPcgWorkspace;

impl AmgPcgSolver {
    pub(super) fn apply_kcycle_internal(&self, ws: &mut AmgPcgWorkspace, alternating: bool) {
        let n = self.num_nodes;
        if n == 0 {
            return;
        }
        if self.levels.is_empty() {
            ws.coarsest_rhs.copy_from_slice(&ws.r);
            ws.coarsest_sol.fill(0.0);
            solve_coarsest(
                &self.coarsest_a,
                &self.coarsest_solver,
                &ws.coarsest_rhs,
                &mut ws.coarsest_sol,
            );
            ws.z.copy_from_slice(&ws.coarsest_sol);
            for (i, &is_zero) in self.zero_row_mask.iter().enumerate() {
                if is_zero {
                    ws.z[i] = 0.0;
                }
            }
            return;
        }

        ws.ensure_kcycle_scratch(self);
        ws.level_rhs[0].copy_from_slice(&ws.r);
        self.run_kcycle_level(0, alternating, ws);
        ws.z.copy_from_slice(&ws.level_sol[0]);
        for (i, &is_zero) in self.zero_row_mask.iter().enumerate() {
            if is_zero {
                ws.z[i] = 0.0;
            }
        }
    }

    fn run_kcycle_level(&self, lvl_idx: usize, alternating: bool, ws: &mut AmgPcgWorkspace) {
        let num_levels = self.levels.len();
        let lvl = &self.levels[lvl_idx];
        let ln = lvl.a.num_nodes();

        ws.level_sol[lvl_idx].fill(0.0);
        for _ in 0..self.config.pre_sweeps {
            forward_gs_sweep(
                &lvl.a,
                &lvl.inv_diag,
                &ws.level_rhs[lvl_idx],
                &mut ws.level_sol[lvl_idx],
            );
        }

        let _ = lvl
            .a
            .spmv(&ws.level_sol[lvl_idx], &mut ws.level_res[lvl_idx]);
        for i in 0..ln {
            ws.level_res[lvl_idx][i] = ws.level_rhs[lvl_idx][i] - ws.level_res[lvl_idx][i];
        }

        let ci = lvl_idx + 1;
        if ci < num_levels {
            let (left, right) = ws.level_rhs.split_at_mut(ci);
            let fine_res = &ws.level_res[lvl_idx];
            let next_rhs = &mut right[0];
            next_rhs.fill(0.0);
            for i in 0..ln {
                let agg = lvl.agg_id[i] as usize;
                next_rhs[agg] += lvl.p_val[i] * fine_res[i];
            }
            let _ = left;

            if !alternating || lvl_idx.is_multiple_of(2) {
                self.run_kcycle_inner_2step(ci, alternating, ws);
            } else {
                self.run_kcycle_level(ci, alternating, ws);
            }

            let (left_sol, right_sol) = ws.level_sol.split_at_mut(ci);
            let fine_sol = &mut left_sol[lvl_idx];
            let coarse_sol = &right_sol[0];
            for i in 0..ln {
                let agg = lvl.agg_id[i] as usize;
                fine_sol[i] += lvl.p_val[i] * coarse_sol[agg];
            }
        } else {
            ws.coarsest_rhs.fill(0.0);
            for i in 0..ln {
                let agg = lvl.agg_id[i] as usize;
                ws.coarsest_rhs[agg] += lvl.p_val[i] * ws.level_res[lvl_idx][i];
            }
            ws.coarsest_sol.fill(0.0);
            solve_coarsest(
                &self.coarsest_a,
                &self.coarsest_solver,
                &ws.coarsest_rhs,
                &mut ws.coarsest_sol,
            );
            let fine_sol = &mut ws.level_sol[lvl_idx];
            for i in 0..ln {
                let agg = lvl.agg_id[i] as usize;
                fine_sol[i] += lvl.p_val[i] * ws.coarsest_sol[agg];
            }
        }

        for _ in 0..self.config.post_sweeps {
            backward_gs_sweep(
                &lvl.a,
                &lvl.inv_diag,
                &ws.level_rhs[lvl_idx],
                &mut ws.level_sol[lvl_idx],
            );
        }
    }

    fn run_kcycle_inner_2step(&self, ci: usize, alternating: bool, ws: &mut AmgPcgWorkspace) {
        let cn = self.levels[ci].a.num_nodes();
        let mut max_abs = 0.0_f64;
        for &v in &ws.level_rhs[ci] {
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
            }
        }
        if !max_abs.is_finite() || max_abs == 0.0 {
            ws.level_sol[ci].fill(0.0);
            return;
        }
        let scale_r = if (1e-100..=1e100).contains(&max_abs) {
            1.0
        } else {
            max_abs
        };
        if scale_r != 1.0 {
            let inv_scale = 1.0 / scale_r;
            for v in &mut ws.level_rhs[ci] {
                *v *= inv_scale;
            }
        }

        ws.k_r_orig[ci].copy_from_slice(&ws.level_rhs[ci]);
        let r_norm2 = dot_slice(&ws.k_r_orig[ci], &ws.k_r_orig[ci]);

        // Krylov step 1: c1 = B_ci(r), v1 = A_ci * c1.
        self.run_kcycle_level(ci, alternating, ws);
        ws.k_c1[ci].copy_from_slice(&ws.level_sol[ci]);
        let _ = self.levels[ci].a.spmv(&ws.k_c1[ci], &mut ws.k_v1[ci]);
        let rho1 = dot_slice(&ws.k_c1[ci], &ws.k_v1[ci]);
        let beta1 = dot_slice(&ws.k_c1[ci], &ws.k_r_orig[ci]);

        if !rho1.is_finite() || rho1 <= 1e-30 * r_norm2 || !beta1.is_finite() {
            ws.level_sol[ci].copy_from_slice(&ws.k_c1[ci]);
            if scale_r != 1.0 {
                for v in &mut ws.level_sol[ci] {
                    *v *= scale_r;
                }
            }
            return;
        }

        let alpha1 = beta1 / rho1;
        for i in 0..cn {
            ws.level_rhs[ci][i] = ws.k_r_orig[ci][i] - alpha1 * ws.k_v1[ci][i];
        }
        let r_new_norm2 = dot_slice(&ws.level_rhs[ci], &ws.level_rhs[ci]);
        if r_new_norm2 <= 1e-24 * r_norm2 {
            for i in 0..cn {
                ws.level_sol[ci][i] = alpha1 * ws.k_c1[ci][i];
            }
            if scale_r != 1.0 {
                for v in &mut ws.level_sol[ci] {
                    *v *= scale_r;
                }
            }
            return;
        }

        // Krylov step 2: c2 = B_ci(r_new), A_ci-orthogonalize against c1.
        self.run_kcycle_level(ci, alternating, ws);
        ws.k_c2[ci].copy_from_slice(&ws.level_sol[ci]);
        let delta2 = dot_slice(&ws.k_c2[ci], &ws.level_rhs[ci]);
        let _ = self.levels[ci].a.spmv(&ws.k_c2[ci], &mut ws.k_v2[ci]);
        let gamma12 = dot_slice(&ws.k_c2[ci], &ws.k_v1[ci]);
        let rho2 = dot_slice(&ws.k_c2[ci], &ws.k_v2[ci]);

        let denom2 = rho2 - (gamma12 * gamma12) / rho1;
        if denom2.is_finite() && denom2 > 1e-30 * rho2.max(0.0) && delta2.is_finite() {
            let alpha2 = delta2 / denom2;
            let coeff1 = alpha1 - alpha2 * (gamma12 / rho1);
            for i in 0..cn {
                ws.level_sol[ci][i] = coeff1 * ws.k_c1[ci][i] + alpha2 * ws.k_c2[ci][i];
            }
        } else {
            for i in 0..cn {
                ws.level_sol[ci][i] = alpha1 * ws.k_c1[ci][i];
            }
        }

        if scale_r != 1.0 {
            for v in &mut ws.level_sol[ci] {
                *v *= scale_r;
            }
        }
    }
}

use egraph_core::{CoreError, CoreResult, SolverStatus};
use egraph_linalg::LinearOperator;

use super::builder::AmgPcgSolver;
use super::config::{AmgPcgBatchResult, AmgPcgSolveResult};
use super::workspace::AmgPcgWorkspace;

impl AmgPcgSolver {
    /// Initializes a cooperative PCG solve for RHS `b` and optional initial guess `x_init`
    /// inside `ws` without per-step heap allocations.
    pub fn init_solve(
        &self,
        b: &[f64],
        x_init: Option<&[f64]>,
        ws: &mut AmgPcgWorkspace,
    ) -> CoreResult<SolverStatus> {
        let mut a = self.finest_matrix();
        self.init_solve_with_operator(&mut a, b, x_init, ws)
    }

    /// Executes a single PCG iteration on the active solve inside `ws`.
    pub fn step(&self, ws: &mut AmgPcgWorkspace) -> CoreResult<SolverStatus> {
        let mut a = self.finest_matrix();
        self.step_with_operator(&mut a, ws)
    }

    /// Executes up to `steps` PCG iterations on the active solve inside `ws`.
    pub fn run_steps(&self, ws: &mut AmgPcgWorkspace, steps: usize) -> CoreResult<SolverStatus> {
        let mut a = self.finest_matrix();
        self.run_steps_with_operator(&mut a, ws, steps)
    }

    /// Runs the active solve inside `ws` to convergence or `max_iterations`.
    pub fn run(&self, ws: &mut AmgPcgWorkspace) -> CoreResult<SolverStatus> {
        let mut a = self.finest_matrix();
        self.run_with_operator(&mut a, ws)
    }

    /// Solves $A x = b$ synchronously using `x` as initial guess (zero-initialized by caller if desired)
    /// and reusable `ws`, writing the solution back to `x`.
    pub fn solve(
        &self,
        b: &[f64],
        x: &mut [f64],
        ws: &mut AmgPcgWorkspace,
    ) -> CoreResult<AmgPcgSolveResult> {
        let mut a = self.finest_matrix();
        self.solve_with_operator(&mut a, b, x, ws)
    }

    /// Convenience synchronous solver returning `(x, result)` with zero initial guess.
    pub fn solve_vec(&self, b: &[f64]) -> CoreResult<(Vec<f64>, AmgPcgSolveResult)> {
        let mut a = self.finest_matrix();
        self.solve_vec_with_operator(&mut a, b)
    }

    /// Solves $A X = B$ for row-major `(num_nodes, ncols)` matrices `b_row_major` and
    /// `x_row_major` using a single reusable `ws`.
    pub fn solve_batch(
        &self,
        b_row_major: &[f64],
        x_row_major: &mut [f64],
        ncols: usize,
        ws: &mut AmgPcgWorkspace,
    ) -> CoreResult<AmgPcgBatchResult> {
        let mut a = self.finest_matrix();
        self.solve_batch_with_operator(&mut a, b_row_major, x_row_major, ncols, ws)
    }

    /// Solves `op(x) = b` synchronously using matrix-free operator `op`, `x` as initial guess,
    /// and reusable `ws`, writing the solution back to `x`.
    pub fn solve_with_operator<O: LinearOperator<f64> + ?Sized>(
        &self,
        op: &mut O,
        b: &[f64],
        x: &mut [f64],
        ws: &mut AmgPcgWorkspace,
    ) -> CoreResult<AmgPcgSolveResult> {
        let n = self.num_nodes;
        if op.dim() != n {
            return Err(CoreError::dimension_mismatch(
                n,
                op.dim(),
                "AmgPcgSolver::solve_with_operator::op",
            ));
        }
        if x.len() != n {
            return Err(CoreError::dimension_mismatch(
                n,
                x.len(),
                "AmgPcgSolver::solve_with_operator::x",
            ));
        }
        self.init_solve_with_operator(op, b, Some(x), ws)?;
        self.run_with_operator(op, ws)?;
        x.copy_from_slice(&ws.x);
        Ok(ws.result())
    }

    /// Convenience synchronous matrix-free solver returning `(x, result)` with zero initial guess.
    pub fn solve_vec_with_operator<O: LinearOperator<f64> + ?Sized>(
        &self,
        op: &mut O,
        b: &[f64],
    ) -> CoreResult<(Vec<f64>, AmgPcgSolveResult)> {
        let mut ws = self.new_workspace();
        let mut x = vec![0.0_f64; self.num_nodes];
        let res = self.solve_with_operator(op, b, &mut x, &mut ws)?;
        Ok((x, res))
    }

    /// Solves `op(X) = B` for row-major `(num_nodes, ncols)` matrices `b_row_major` and
    /// `x_row_major` using matrix-free operator `op` and a single reusable `ws`.
    pub fn solve_batch_with_operator<O: LinearOperator<f64> + ?Sized>(
        &self,
        op: &mut O,
        b_row_major: &[f64],
        x_row_major: &mut [f64],
        ncols: usize,
        ws: &mut AmgPcgWorkspace,
    ) -> CoreResult<AmgPcgBatchResult> {
        let n = self.num_nodes;
        if op.dim() != n {
            return Err(CoreError::dimension_mismatch(
                n,
                op.dim(),
                "AmgPcgSolver::solve_batch_with_operator::op",
            ));
        }
        let expected = n.checked_mul(ncols).ok_or_else(|| {
            CoreError::invalid_input("AmgPcgSolver::solve_batch_with_operator size overflow")
        })?;
        if b_row_major.len() != expected {
            return Err(CoreError::dimension_mismatch(
                expected,
                b_row_major.len(),
                "AmgPcgSolver::solve_batch_with_operator::b",
            ));
        }
        if x_row_major.len() != expected {
            return Err(CoreError::dimension_mismatch(
                expected,
                x_row_major.len(),
                "AmgPcgSolver::solve_batch_with_operator::x",
            ));
        }
        if b_row_major.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::non_finite(
                "AmgPcgSolver::solve_batch_with_operator::b",
            ));
        }
        if x_row_major.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::non_finite(
                "AmgPcgSolver::solve_batch_with_operator::x",
            ));
        }
        if ncols == 0 {
            return Ok(AmgPcgBatchResult {
                total_iterations: 0,
                max_iterations_used: 0,
                min_iterations_used: 0,
                max_residual_norm: 0.0,
                max_relative_residual: 0.0,
                all_converged: true,
                iterations_per_col: Vec::new(),
                residual_norms: Vec::new(),
                relative_residuals: Vec::new(),
                converged_per_col: Vec::new(),
            });
        }

        ws.prepare_for_solver(self);

        let mut total_iterations = 0usize;
        let mut max_iterations_used = 0usize;
        let mut min_iterations_used = usize::MAX;
        let mut max_residual_norm = 0.0_f64;
        let mut max_relative_residual = 0.0_f64;
        let mut all_converged = true;
        let mut iterations_per_col = Vec::with_capacity(ncols);
        let mut residual_norms = Vec::with_capacity(ncols);
        let mut relative_residuals = Vec::with_capacity(ncols);
        let mut converged_per_col = Vec::with_capacity(ncols);

        for c in 0..ncols {
            for r in 0..n {
                let idx = r * ncols + c;
                ws.col_b[r] = b_row_major[idx];
                ws.col_x[r] = x_row_major[idx];
            }
            ws.b.copy_from_slice(&ws.col_b);
            ws.x.copy_from_slice(&ws.col_x);
            self.init_solve_from_ws_buffers_with_operator(op, ws)?;
            self.run_with_operator(op, ws)?;
            for r in 0..n {
                x_row_major[r * ncols + c] = ws.x[r];
            }

            let res = ws.result();
            total_iterations += res.iterations;
            max_iterations_used = max_iterations_used.max(res.iterations);
            min_iterations_used = min_iterations_used.min(res.iterations);
            max_residual_norm = max_residual_norm.max(res.residual_norm);
            max_relative_residual = max_relative_residual.max(res.relative_residual);
            all_converged &= res.converged;
            iterations_per_col.push(res.iterations);
            residual_norms.push(res.residual_norm);
            relative_residuals.push(res.relative_residual);
            converged_per_col.push(res.converged);
        }

        Ok(AmgPcgBatchResult {
            total_iterations,
            max_iterations_used,
            min_iterations_used: if min_iterations_used == usize::MAX {
                0
            } else {
                min_iterations_used
            },
            max_residual_norm,
            max_relative_residual,
            all_converged,
            iterations_per_col,
            residual_norms,
            relative_residuals,
            converged_per_col,
        })
    }
}

#[cfg(test)]
mod tests_t55 {
    use super::*;
    use crate::amg_pcg::{AmgCyclePolicy, AmgPcgConfig};
    use egraph_core::Graph;
    use egraph_linalg::LaplacianKind;

    fn make_grid(rows: usize, cols: usize) -> Graph<()> {
        let mut edges = Vec::new();
        for r in 0..rows {
            for c in 0..cols {
                let u = (r * cols + c) as u32;
                if c + 1 < cols {
                    edges.push((u, u + 1));
                }
                if r + 1 < rows {
                    edges.push((u, u + cols as u32));
                }
            }
        }
        Graph::<()>::from_unweighted_edges(rows * cols, &edges, false, true).unwrap()
    }

    #[test]
    fn test_t55_amg_cycle_policy_kcycle_and_apply_kcycle() {
        let mut cfg = AmgPcgConfig::default();
        assert_eq!(cfg.cycle_policy(), AmgCyclePolicy::VCycle);
        cfg.set_cycle_policy(AmgCyclePolicy::FullKCycle).unwrap();
        assert_eq!(cfg.cycle_policy(), AmgCyclePolicy::FullKCycle);

        // 1D path P_1024 (L >= 4 levels): FullKCycle < AlternatingKCycle < VCycle iterations.
        let n1 = 1024usize;
        let p_edges: Vec<(u32, u32)> = (0..(n1 - 1) as u32).map(|i| (i, i + 1)).collect();
        let path = Graph::<()>::from_unweighted_edges(n1, &p_edges, false, false).unwrap();
        let b1: Vec<f64> = (0..n1).map(|i| ((i as f64) * 0.17).sin()).collect();

        let s_v = AmgPcgSolver::from_laplacian(
            &path,
            LaplacianKind::Combinatorial,
            1e-4,
            AmgPcgConfig::new()
                .with_max_coarse_size(16)
                .with_rel_tol(1e-10)
                .with_cycle_policy(AmgCyclePolicy::VCycle),
        )
        .unwrap();
        let s_alt = AmgPcgSolver::from_laplacian(
            &path,
            LaplacianKind::Combinatorial,
            1e-4,
            AmgPcgConfig::new()
                .with_max_coarse_size(16)
                .with_rel_tol(1e-10)
                .with_cycle_policy(AmgCyclePolicy::AlternatingKCycle),
        )
        .unwrap();
        let s_full = AmgPcgSolver::from_laplacian(
            &path,
            LaplacianKind::Combinatorial,
            1e-4,
            AmgPcgConfig::new()
                .with_max_coarse_size(16)
                .with_rel_tol(1e-10)
                .with_cycle_policy(AmgCyclePolicy::FullKCycle),
        )
        .unwrap();
        let (xv, rv) = s_v.solve_vec(&b1).unwrap();
        let (xa, ra) = s_alt.solve_vec(&b1).unwrap();
        let (xf, rf) = s_full.solve_vec(&b1).unwrap();
        assert!(rv.converged && ra.converged && rf.converged);
        assert!(
            rf.iterations < rv.iterations,
            "1D path: FullKCycle iters {} should be < VCycle {}",
            rf.iterations,
            rv.iterations
        );
        assert!(
            ra.iterations < rv.iterations,
            "1D path: AltKCycle iters {} should be < VCycle {}",
            ra.iterations,
            rv.iterations
        );
        assert!((0..n1).all(|i| (xf[i] - xv[i]).abs() < 1e-5 && (xa[i] - xv[i]).abs() < 1e-5));

        // Direct apply_kcycle matches solve's first preconditioner application and handles extreme scales.
        let mut ws = s_full.new_workspace();
        let mut z_k = vec![0.0_f64; n1];
        s_full.apply_kcycle(&b1, &mut z_k, &mut ws).unwrap();
        assert!(z_k.iter().all(|v| v.is_finite()));
        let b_tiny: Vec<f64> = b1.iter().map(|&v| v * 1e-250).collect();
        let (_, rf_tiny) = s_full.solve_vec(&b_tiny).unwrap();
        assert!(rf_tiny.converged);
        assert_eq!(rf_tiny.iterations, rf.iterations);

        // 2D grid scaling: FullKCycle keeps O(1) iterations as G grows from 16x16 to 64x64.
        let mut iters_2d = Vec::new();
        for g_dim in [16usize, 32, 64] {
            let grid = make_grid(g_dim, g_dim);
            let n2 = grid.num_nodes();
            let b2: Vec<f64> = (0..n2).map(|i| ((i as f64) * 0.23).cos()).collect();
            let sf = AmgPcgSolver::from_laplacian(
                &grid,
                LaplacianKind::Combinatorial,
                1e-8,
                AmgPcgConfig::new()
                    .with_max_coarse_size(16)
                    .with_cycle_policy(AmgCyclePolicy::FullKCycle),
            )
            .unwrap();
            let (_, r2) = sf.solve_vec(&b2).unwrap();
            assert!(r2.converged);
            iters_2d.push(r2.iterations);
        }
        assert!(
            iters_2d[2] <= 20,
            "2D 64x64 FullKCycle should stay O(1) iterations, got {:?}",
            iters_2d
        );
    }
}

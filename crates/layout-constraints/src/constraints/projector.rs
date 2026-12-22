use std::marker::PhantomData;

use egraph_core::{CoreError, CoreResult, Layout2d, PinMask, Scalar, VisitStamp};

use super::separation::SeparationConstraint;

#[derive(Debug, Clone, Copy)]
pub(super) struct InternalConstraint {
    pub(super) left: u32,
    pub(super) right: u32,
    pub(super) gap: f64,
}

/// Flat `Vec`-backed arena projector for 1D quadratic-programming separation constraints
/// (Dwyer, Marriott & Stuckey 2006).
///
/// Uses intrusive singly-linked lists for block membership, flat CSR neighbor lists, and
/// [`VisitStamp`] for $O(1)$ clear traversals with zero `HashMap`/`HashSet` allocations and
/// zero recursion.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct ConstraintProjector<S: Scalar = f64> {
    /// Constraint-violation feasibility tolerance (`default: 1e-9`).
    pub(super) violation_tol: f64,
    /// Active-block Lagrange multiplier split tolerance (`default: 1e-9`).
    pub(super) split_lm_tol: f64,
    pub(super) num_vars: usize,
    // Per-variable arena state.
    pub(super) block_of_var: Vec<u32>,
    pub(super) var_offset: Vec<f64>,
    pub(super) var_next: Vec<u32>,
    pub(super) desired_x: Vec<f64>,
    pub(super) dfdv: Vec<f64>,
    pub(super) parent_var: Vec<u32>,
    pub(super) parent_cidx: Vec<u32>,
    // Per-block arena state.
    pub(super) block_head: Vec<u32>,
    pub(super) block_tail: Vec<u32>,
    pub(super) block_len: Vec<u32>,
    pub(super) block_pos: Vec<f64>,
    pub(super) block_pinned: Vec<bool>,
    pub(super) block_pin_var: Vec<u32>,
    pub(super) free_blocks: Vec<u32>,
    // Per-solve constraint state and CSR adjacency.
    pub(super) constraints: Vec<InternalConstraint>,
    pub(super) is_active: Vec<u8>,
    pub(super) lm: Vec<f64>,
    pub(super) adj_indptr: Vec<u32>,
    pub(super) adj_to: Vec<u32>,
    pub(super) adj_cidx: Vec<u32>,
    pub(super) adj_cursor: Vec<u32>,
    // Iterative DFS/BFS scratch.
    pub(super) dfs_order: Vec<(u32, u32, u32, bool)>,
    pub(super) bfs_queue: Vec<u32>,
    pub(super) stamp: VisitStamp,
    _marker: PhantomData<S>,
}

impl<S: Scalar> ConstraintProjector<S> {
    /// Creates a [`ConstraintProjector`] pre-sized for `num_vars` variables.
    pub fn new(num_vars: usize) -> Self {
        Self {
            violation_tol: 1e-9,
            split_lm_tol: 1e-9,
            num_vars,
            block_of_var: vec![0; num_vars],
            var_offset: vec![0.0; num_vars],
            var_next: vec![u32::MAX; num_vars],
            desired_x: vec![0.0; num_vars],
            dfdv: vec![0.0; num_vars],
            parent_var: vec![u32::MAX; num_vars],
            parent_cidx: vec![u32::MAX; num_vars],
            block_head: vec![u32::MAX; num_vars],
            block_tail: vec![u32::MAX; num_vars],
            block_len: vec![0; num_vars],
            block_pos: vec![0.0; num_vars],
            block_pinned: vec![false; num_vars],
            block_pin_var: vec![u32::MAX; num_vars],
            free_blocks: Vec::new(),
            constraints: Vec::new(),
            is_active: Vec::new(),
            lm: Vec::new(),
            adj_indptr: vec![0; num_vars + 1],
            adj_to: Vec::new(),
            adj_cidx: Vec::new(),
            adj_cursor: vec![0; num_vars],
            dfs_order: Vec::with_capacity(num_vars),
            bfs_queue: Vec::with_capacity(num_vars),
            stamp: VisitStamp::new(num_vars),
            _marker: PhantomData,
        }
    }

    /// Returns the number of variables managed by this projector.
    #[inline]
    pub fn num_vars(&self) -> usize {
        self.num_vars
    }

    /// Projects `coords` in-place onto the feasible region defined by `constraints`,
    /// minimizing $\sum_i (x'_i - x_i)^2$.
    pub fn project_1d(
        &mut self,
        coords: &mut [S],
        constraints: &[SeparationConstraint<S>],
    ) -> CoreResult<()> {
        self.project_1d_impl(coords, constraints, None)
    }

    /// Projects `coords` in-place onto the feasible region defined by `constraints` while
    /// keeping every vertex marked `true` in `pins` fixed at its input coordinate.
    ///
    /// Minimizes $\sum_{i \notin \text{pins}} (x'_i - x_i)^2$ subject to $x'_{\text{left}} +
    /// \text{gap} \le x'_{\text{right}}$. Rejects mismatched lengths, non-finite inputs, or
    /// unsatisfiable pinned-pinned conflicts without mutating `coords`.
    pub fn project_1d_with_pins(
        &mut self,
        coords: &mut [S],
        constraints: &[SeparationConstraint<S>],
        pins: &PinMask,
    ) -> CoreResult<()> {
        self.project_1d_impl(coords, constraints, Some(pins))
    }

    fn project_1d_impl(
        &mut self,
        coords: &mut [S],
        constraints: &[SeparationConstraint<S>],
        pins: Option<&PinMask>,
    ) -> CoreResult<()> {
        self.validate()?;
        let n = self.num_vars;
        let ctx = if pins.is_some() {
            "ConstraintProjector::project_1d_with_pins::coords"
        } else {
            "ConstraintProjector::project_1d::coords"
        };
        if coords.len() != n {
            return Err(CoreError::dimension_mismatch(n, coords.len(), ctx));
        }
        if let Some(pin_mask) = pins
            && pin_mask.len() != n
        {
            return Err(CoreError::dimension_mismatch(
                n,
                pin_mask.len(),
                "ConstraintProjector::project_1d_with_pins::pins",
            ));
        }
        if u32::try_from(n).is_err() {
            return Err(CoreError::invalid_input(
                "ConstraintProjector num_vars exceeds u32::MAX",
            ));
        }
        for &v in coords.iter() {
            if !v.is_finite() {
                return Err(CoreError::non_finite(ctx));
            }
        }

        // Validate and deduplicate parallel constraints (retaining maximum gap).
        self.constraints.clear();
        for c in constraints {
            if (c.left as usize) >= n {
                return Err(CoreError::index_out_of_bounds(
                    c.left as usize,
                    n,
                    "SeparationConstraint::left",
                ));
            }
            if (c.right as usize) >= n {
                return Err(CoreError::index_out_of_bounds(
                    c.right as usize,
                    n,
                    "SeparationConstraint::right",
                ));
            }
            if !c.gap.is_finite() {
                return Err(CoreError::non_finite("SeparationConstraint::gap"));
            }
            let gap = c.gap.to_f64();
            if c.left == c.right {
                if gap > self.violation_tol {
                    return Err(CoreError::invalid_input(
                        "infeasible self-constraint with positive gap",
                    ));
                }
                continue;
            }
            if let Some(pin_mask) = pins
                && pin_mask.is_pinned(c.left as usize)
                && pin_mask.is_pinned(c.right as usize)
            {
                let lhs = coords[c.left as usize].to_f64() + gap;
                let rhs = coords[c.right as usize].to_f64();
                if lhs > rhs + self.violation_tol {
                    return Err(CoreError::invalid_input(
                        "unsatisfiable separation constraint between pinned nodes",
                    ));
                }
                continue;
            }
            self.constraints.push(InternalConstraint {
                left: c.left,
                right: c.right,
                gap,
            });
        }

        if n == 0 || self.constraints.is_empty() {
            return Ok(());
        }

        self.constraints.sort_unstable_by(|a, b| {
            a.left
                .cmp(&b.left)
                .then_with(|| a.right.cmp(&b.right))
                .then_with(|| b.gap.total_cmp(&a.gap))
        });
        self.constraints
            .dedup_by(|b, a| a.left == b.left && a.right == b.right);

        let m = self.constraints.len();
        self.is_active.clear();
        self.is_active.resize(m, 0);
        self.lm.clear();
        self.lm.resize(m, 0.0);

        // Initialize singleton blocks.
        self.block_head.truncate(n);
        self.block_tail.truncate(n);
        self.block_len.truncate(n);
        self.block_pos.truncate(n);
        self.block_pinned.truncate(n);
        self.block_pin_var.truncate(n);
        self.free_blocks.clear();

        for (i, &coord) in coords.iter().enumerate() {
            let x_val = coord.to_f64();
            let i_u32 = i as u32;
            let is_pinned = pins.is_some_and(|p| p.is_pinned(i));
            self.desired_x[i] = x_val;
            self.block_of_var[i] = i_u32;
            self.var_offset[i] = 0.0;
            self.var_next[i] = u32::MAX;
            self.block_head[i] = i_u32;
            self.block_tail[i] = i_u32;
            self.block_len[i] = 1;
            self.block_pos[i] = x_val;
            self.block_pinned[i] = is_pinned;
            self.block_pin_var[i] = if is_pinned { i_u32 } else { u32::MAX };
        }

        // Build static undirected CSR neighbor list over all constraints.
        self.build_constraint_csr()?;

        // QPSC outer loop: allow enough passes for unpinned chains to reach exact KKT optimality.
        let max_outer = (m + 1).clamp(64, 4096);
        let max_expand_per_pass = (m + 1).saturating_mul(8);

        for _outer in 0..max_outer {
            self.project_feasible(max_expand_per_pass)?;
            if self.split_blocks() {
                break;
            }
        }
        // Final projection pass to guarantee feasibility after any split.
        self.project_feasible(max_expand_per_pass)?;

        for (i, out) in coords.iter_mut().enumerate() {
            if !pins.is_some_and(|p| p.is_pinned(i)) {
                *out = S::from_f64(self.var_pos(i));
            }
        }

        Ok(())
    }

    /// Projects axis `axis` (`0` for X, `1` for Y) of `layout` in-place using `constraints`.
    pub fn project_layout_axis(
        &mut self,
        layout: &mut Layout2d<S>,
        axis: usize,
        constraints: &[SeparationConstraint<S>],
    ) -> CoreResult<()> {
        if layout.len() != self.num_vars {
            return Err(CoreError::dimension_mismatch(
                self.num_vars,
                layout.len(),
                "ConstraintProjector::project_layout_axis",
            ));
        }
        match axis {
            0 => self.project_1d(layout.x_mut(), constraints),
            1 => self.project_1d(layout.y_mut(), constraints),
            _ => Err(CoreError::invalid_input(format!(
                "layout axis must be 0 (x) or 1 (y), got {axis}"
            ))),
        }
    }

    /// Projects axis `axis` (`0` for X, `1` for Y) of `layout` in-place using `constraints` and
    /// fixed-node mask `pins`.
    pub fn project_layout_axis_with_pins(
        &mut self,
        layout: &mut Layout2d<S>,
        axis: usize,
        constraints: &[SeparationConstraint<S>],
        pins: &PinMask,
    ) -> CoreResult<()> {
        if layout.len() != self.num_vars {
            return Err(CoreError::dimension_mismatch(
                self.num_vars,
                layout.len(),
                "ConstraintProjector::project_layout_axis_with_pins",
            ));
        }
        match axis {
            0 => self.project_1d_with_pins(layout.x_mut(), constraints, pins),
            1 => self.project_1d_with_pins(layout.y_mut(), constraints, pins),
            _ => Err(CoreError::invalid_input(format!(
                "layout axis must be 0 (x) or 1 (y), got {axis}"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpinned_qpsc_large_chain_converges_to_exact_kkt() {
        // 48 variables with alternating inverted desired positions exceeding the legacy 16-pass cap.
        let n = 48usize;
        let mut desired = vec![0.0_f64; n];
        let mut constraints = Vec::new();
        for (i, slot) in desired.iter_mut().enumerate().take(n) {
            *slot = ((n - i) as f64) * 2.0 + if i % 3 == 0 { -5.0 } else { 0.0 };
            if i + 1 < n {
                constraints.push(SeparationConstraint::new(i as u32, (i + 1) as u32, 1.0).unwrap());
            }
        }
        let mut x = desired.clone();
        let mut proj = ConstraintProjector::<f64>::new(n);
        proj.project_1d(&mut x, &constraints).unwrap();

        // Primal feasibility and exact 1D QPSC KKT conditions on active blocks.
        for i in 0..(n - 1) {
            assert!(x[i] + 1.0 <= x[i + 1] + 1e-11);
        }
        let mut block_start = 0usize;
        while block_start < n {
            let mut block_end = block_start + 1;
            while block_end < n && (x[block_end] - x[block_end - 1] - 1.0).abs() <= 1e-9 {
                block_end += 1;
            }
            let mut prefix_sum = 0.0_f64;
            for t in block_start..block_end {
                prefix_sum += x[t] - desired[t];
                if t + 1 < block_end {
                    assert!(
                        prefix_sum <= 1e-9,
                        "negative KKT multiplier at split boundary t={t}: {prefix_sum}"
                    );
                }
            }
            assert!(
                prefix_sum.abs() <= 1e-9,
                "non-zero block stationarity residual at [{block_start}..{block_end}]: {prefix_sum}"
            );
            block_start = block_end;
        }
    }

    #[test]
    fn alternating_1d_qpsc_exhibits_exact_n_plus_1_over_2_suboptimality_on_2d_stack() {
        // N clustered unit rectangles (size 2x2) with 0 < ox < oy: separating solely along X
        // costs N*(N^2-1)/3, while a balanced alternating 2-column / joint 2D assignment costs
        // 2*N*(N-1)/3 when ox, oy -> 0, yielding exact (N+1)/2 suboptimality ratio for pure 1D.
        for n in [9usize, 25usize] {
            let mut constraints = Vec::new();
            for i in 0..(n - 1) {
                constraints.push(SeparationConstraint::new(i as u32, (i + 1) as u32, 2.0).unwrap());
            }
            let mut x: Vec<f64> = (0..n).map(|i| (i as f64) * 1e-8).collect();
            let desired = x.clone();
            let mut proj = ConstraintProjector::<f64>::new(n);
            proj.project_1d(&mut x, &constraints).unwrap();
            let cost_1d: f64 = x
                .iter()
                .zip(desired.iter())
                .map(|(&xi, &di)| (xi - di) * (xi - di))
                .sum();
            let expected_1d = ((n * (n * n - 1)) as f64) / 3.0;
            let opt_2d_bound = (2.0 * (n as f64) * ((n - 1) as f64)) / 3.0;
            let ratio = cost_1d / opt_2d_bound;
            assert!((cost_1d - expected_1d).abs() < 1e-3);
            assert!(
                (ratio - ((n + 1) as f64) * 0.5).abs() < 1e-3,
                "expected ratio {}, got {ratio}",
                ((n + 1) as f64) * 0.5
            );
        }
    }
}

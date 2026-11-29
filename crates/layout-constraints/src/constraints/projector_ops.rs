use egraph_core::{CoreError, CoreResult, Scalar};

use super::projector::ConstraintProjector;

impl<S: Scalar> ConstraintProjector<S> {
    /// Returns the constraint-violation feasibility tolerance `violation_tol`.
    #[inline]
    pub fn violation_tol(&self) -> f64 {
        self.violation_tol
    }

    /// Returns the active-block Lagrange multiplier split tolerance `split_lm_tol`.
    #[inline]
    pub fn split_lm_tol(&self) -> f64 {
        self.split_lm_tol
    }

    /// Sets the constraint-violation feasibility tolerance `violation_tol`.
    pub fn with_violation_tol(mut self, violation_tol: f64) -> Self {
        self.violation_tol = violation_tol;
        self
    }

    /// Sets the active-block Lagrange multiplier split tolerance `split_lm_tol`.
    pub fn with_split_lm_tol(mut self, split_lm_tol: f64) -> Self {
        self.split_lm_tol = split_lm_tol;
        self
    }

    /// Validates `violation_tol` and `split_lm_tol` (both must be finite and `>= 0.0`).
    pub fn validate(&self) -> CoreResult<()> {
        if !self.violation_tol.is_finite() {
            return Err(CoreError::non_finite("ConstraintProjector::violation_tol"));
        }
        if self.violation_tol < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "ConstraintProjector::violation_tol must be >= 0.0, got {}",
                self.violation_tol
            )));
        }
        if !self.split_lm_tol.is_finite() {
            return Err(CoreError::non_finite("ConstraintProjector::split_lm_tol"));
        }
        if self.split_lm_tol < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "ConstraintProjector::split_lm_tol must be >= 0.0, got {}",
                self.split_lm_tol
            )));
        }
        Ok(())
    }

    /// Validates and sets `violation_tol`, rolling back on error.
    pub fn set_violation_tol(&mut self, violation_tol: f64) -> CoreResult<()> {
        let prev = self.violation_tol;
        self.violation_tol = violation_tol;
        if let Err(err) = self.validate() {
            self.violation_tol = prev;
            return Err(err);
        }
        Ok(())
    }

    /// Validates and sets `split_lm_tol`, rolling back on error.
    pub fn set_split_lm_tol(&mut self, split_lm_tol: f64) -> CoreResult<()> {
        let prev = self.split_lm_tol;
        self.split_lm_tol = split_lm_tol;
        if let Err(err) = self.validate() {
            self.split_lm_tol = prev;
            return Err(err);
        }
        Ok(())
    }

    #[inline]
    pub(super) fn var_pos(&self, v: usize) -> f64 {
        let b = self.block_of_var[v] as usize;
        self.block_pos[b] + self.var_offset[v]
    }

    #[inline]
    pub(super) fn violation(&self, c_idx: usize) -> f64 {
        let c = &self.constraints[c_idx];
        self.var_pos(c.left as usize) + c.gap - self.var_pos(c.right as usize)
    }

    pub(super) fn build_constraint_csr(&mut self) -> CoreResult<()> {
        let n = self.num_vars;
        self.adj_indptr.fill(0);
        for c in &self.constraints {
            self.adj_indptr[c.left as usize + 1] += 1;
            self.adj_indptr[c.right as usize + 1] += 1;
        }
        for i in 0..n {
            self.adj_indptr[i + 1] = self.adj_indptr[i + 1]
                .checked_add(self.adj_indptr[i])
                .ok_or_else(|| CoreError::invalid_csr("ConstraintProjector CSR nnz overflow"))?;
        }
        let total = self.adj_indptr[n] as usize;
        self.adj_to.resize(total, 0);
        self.adj_cidx.resize(total, 0);
        self.adj_cursor.copy_from_slice(&self.adj_indptr[..n]);

        for (c_idx, c) in self.constraints.iter().enumerate() {
            let c_u32 = c_idx as u32;
            let pl = self.adj_cursor[c.left as usize] as usize;
            self.adj_to[pl] = c.right;
            self.adj_cidx[pl] = c_u32;
            self.adj_cursor[c.left as usize] += 1;

            let pr = self.adj_cursor[c.right as usize] as usize;
            self.adj_to[pr] = c.left;
            self.adj_cidx[pr] = c_u32;
            self.adj_cursor[c.right as usize] += 1;
        }
        Ok(())
    }

    pub(super) fn project_feasible(&mut self, max_expands: usize) -> CoreResult<()> {
        let m = self.constraints.len();
        let mut expands = 0usize;

        loop {
            let mut best_c = usize::MAX;
            let mut best_viol = self.violation_tol;
            for c_idx in 0..m {
                let v = self.violation(c_idx);
                if v > best_viol {
                    best_viol = v;
                    best_c = c_idx;
                }
            }
            if best_c == usize::MAX {
                break;
            }

            let c = self.constraints[best_c];
            let bl = self.block_of_var[c.left as usize] as usize;
            let br = self.block_of_var[c.right as usize] as usize;
            if bl != br {
                if self.block_pinned[bl] && self.block_pinned[br] {
                    expands += 1;
                    if expands > max_expands {
                        return Err(CoreError::invalid_input(
                            "separation constraints failed to converge with pinned nodes",
                        ));
                    }
                    self.split_two_pinned_blocks(bl, br, best_c)?;
                } else {
                    self.merge_block(bl, br, best_c);
                }
            } else {
                expands += 1;
                if expands > max_expands {
                    return Err(CoreError::invalid_input(
                        "separation constraints failed to converge (possible infeasible cycle)",
                    ));
                }
                self.expand_block(bl, best_c)?;
            }
        }

        Ok(())
    }

    pub(super) fn optimal_position(&self, b: usize) -> f64 {
        if self.block_pinned[b] {
            let pin = self.block_pin_var[b] as usize;
            return self.desired_x[pin] - self.var_offset[pin];
        }
        let len = self.block_len[b];
        if len == 0 {
            return 0.0;
        }
        let mut sum = 0.0_f64;
        let mut cur = self.block_head[b];
        while cur != u32::MAX {
            let idx = cur as usize;
            sum += self.desired_x[idx] - self.var_offset[idx];
            cur = self.var_next[idx];
        }
        sum / (len as f64)
    }
}

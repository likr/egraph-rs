use egraph_core::{CoreError, CoreResult, Scalar};

use super::ArenaQuadtree2d;

impl<S: Scalar> ArenaQuadtree2d<S> {
    /// Evaluates unnormalized Barnes-Hut inverse-squared entropy repulsion `(fx, fy)` for vertex
    /// `point_idx` (Eq. 8):
    /// $\sum_{j \neq i} \frac{y_i - y_j}{\varepsilon_r + \|y_i - y_j\|^2}$.
    pub fn eval_point_entropy_inverse_sq_raw(
        &mut self,
        point_idx: usize,
        theta_sq: f64,
        epsilon_r: f64,
    ) -> CoreResult<(f64, f64)> {
        self.validate()?;
        self.ensure_traversal_stack_capacity()?;
        let n = self.point_count();
        if point_idx >= n {
            return Err(CoreError::index_out_of_bounds(
                point_idx,
                n,
                "ArenaQuadtree2d::eval_point_entropy_inverse_sq_raw",
            ));
        }
        if !theta_sq.is_finite() || theta_sq < 0.0 {
            return Err(CoreError::invalid_input(
                "theta_sq must be finite and >= 0.0",
            ));
        }
        if !epsilon_r.is_finite() || epsilon_r <= 0.0 {
            return Err(CoreError::invalid_input(
                "epsilon_r must be finite and > 0.0",
            ));
        }
        if self.nodes.is_empty() {
            return Ok((0.0, 0.0));
        }

        let x = self.coords_x[point_idx];
        let y = self.coords_y[point_idx];
        let own_leaf = self.leaf_of_point[point_idx];

        self.traversal_stack.clear();
        self.traversal_stack.push(0);

        let mut fx = 0.0_f64;
        let mut fy = 0.0_f64;

        while let Some(node_idx) = self.traversal_stack.pop() {
            let node = &self.nodes[node_idx as usize];
            if node.count == 0 {
                continue;
            }

            if node.first_child == u32::MAX {
                if node_idx == own_leaf || theta_sq == 0.0 {
                    let mut p = node.leaf_head;
                    while p != u32::MAX {
                        let other = p as usize;
                        if other != point_idx {
                            let dx = x - self.coords_x[other];
                            let dy = y - self.coords_y[other];
                            let mult = 1.0 / (epsilon_r + dx * dx + dy * dy);
                            fx += mult * dx;
                            fy += mult * dy;
                        }
                        p = self.next_in_leaf[other];
                    }
                } else {
                    let dx = x - node.com_x;
                    let dy = y - node.com_y;
                    let mult = (node.count as f64) / (epsilon_r + dx * dx + dy * dy);
                    fx += mult * dx;
                    fy += mult * dy;
                }
                continue;
            }

            let dx = x - node.com_x;
            let dy = y - node.com_y;
            let dist_sq = dx * dx + dy * dy;
            let max_dim = node.width.max(node.height);
            if (max_dim * max_dim) < theta_sq * dist_sq {
                let mult = (node.count as f64) / (epsilon_r + dist_sq);
                fx += mult * dx;
                fy += mult * dy;
            } else {
                let base = node.first_child;
                for c in 0..4 {
                    let child = base + c;
                    if self.nodes[child as usize].count > 0 {
                        self.traversal_stack.push(child);
                    }
                }
            }
        }

        Ok((fx, fy))
    }

    /// Evaluates Barnes-Hut inverse-squared entropy repulsion forces (Eq. 8:
    /// $\sum_{j \neq i} \frac{y_i - y_j}{\varepsilon_r + \|y_i - y_j\|^2}$) across all points.
    pub fn compute_entropy_repulsion_inverse_sq(
        &mut self,
        theta: S,
        epsilon_r: S,
        out_x: &mut [S],
        out_y: &mut [S],
    ) -> CoreResult<()> {
        self.validate()?;
        self.ensure_traversal_stack_capacity()?;
        let n = self.point_count();
        if out_x.len() != n {
            return Err(CoreError::dimension_mismatch(
                n,
                out_x.len(),
                "ArenaQuadtree2d::compute_entropy_repulsion_inverse_sq::out_x",
            ));
        }
        if out_y.len() != n {
            return Err(CoreError::dimension_mismatch(
                n,
                out_y.len(),
                "ArenaQuadtree2d::compute_entropy_repulsion_inverse_sq::out_y",
            ));
        }
        let theta_f = theta.to_f64();
        let eps_f = epsilon_r.to_f64();
        if !theta_f.is_finite() || theta_f < 0.0 {
            return Err(CoreError::invalid_input("theta must be finite and >= 0.0"));
        }
        if !eps_f.is_finite() || eps_f <= 0.0 {
            return Err(CoreError::invalid_input(
                "epsilon_r must be finite and > 0.0",
            ));
        }
        if n < 2 {
            out_x.fill(S::ZERO);
            out_y.fill(S::ZERO);
            return Ok(());
        }

        let theta_sq = theta_f * theta_f;
        for i in 0..n {
            let (fx, fy) = self.eval_point_entropy_inverse_sq_raw(i, theta_sq, eps_f)?;
            out_x[i] = S::from_f64(fx);
            out_y[i] = S::from_f64(fy);
        }
        Ok(())
    }

    /// Evaluates Barnes-Hut inverse-squared entropy repulsion forces (Eq. 8) across all points
    /// into flat row-major `[N * 2]`.
    pub fn compute_entropy_repulsion_inverse_sq_flat(
        &mut self,
        theta: S,
        epsilon_r: S,
        out_flat: &mut [S],
    ) -> CoreResult<()> {
        self.validate()?;
        self.ensure_traversal_stack_capacity()?;
        let n = self.point_count();
        let expected = n
            .checked_mul(2)
            .ok_or_else(|| CoreError::invalid_input("point_count * 2 overflows usize"))?;
        if out_flat.len() != expected {
            return Err(CoreError::dimension_mismatch(
                expected,
                out_flat.len(),
                "ArenaQuadtree2d::compute_entropy_repulsion_inverse_sq_flat",
            ));
        }
        let theta_f = theta.to_f64();
        let eps_f = epsilon_r.to_f64();
        if !theta_f.is_finite() || theta_f < 0.0 {
            return Err(CoreError::invalid_input("theta must be finite and >= 0.0"));
        }
        if !eps_f.is_finite() || eps_f <= 0.0 {
            return Err(CoreError::invalid_input(
                "epsilon_r must be finite and > 0.0",
            ));
        }
        if n < 2 {
            out_flat.fill(S::ZERO);
            return Ok(());
        }

        let theta_sq = theta_f * theta_f;
        for i in 0..n {
            let (fx, fy) = self.eval_point_entropy_inverse_sq_raw(i, theta_sq, eps_f)?;
            let base = i * 2;
            out_flat[base] = S::from_f64(fx);
            out_flat[base + 1] = S::from_f64(fy);
        }
        Ok(())
    }
}

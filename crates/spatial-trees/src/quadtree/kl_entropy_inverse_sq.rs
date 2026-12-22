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
                let dx = x - node.com_x;
                let dy = y - node.com_y;
                let dist_sq = dx * dx + dy * dy;
                let max_dim = node.width.max(node.height);
                if node_idx == own_leaf
                    || theta_sq == 0.0
                    || (node.count > 1 && (max_dim * max_dim) >= theta_sq * dist_sq)
                {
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
                    let mult = (node.count as f64) / (epsilon_r + dist_sq);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn t46_quadtree_theta_zero_and_multipoint_leaf_exact_parity_with_outlier() {
        // An outlier at 1e9 makes max_depth=32 leaf width ~0.233, forcing nearby points into a
        // shared multi-point leaf.
        let xs = [0.0_f64, 0.04, -0.05, 1.2, 1.0e9];
        let ys = [0.0_f64, 0.03, -0.02, 0.0, 0.0];
        let masses = [1.0_f64, 1.2, 0.8, 1.5, 1.0];
        let mut tree = ArenaQuadtree2d::<f64>::new();
        tree.build_weighted_xy(&xs, &ys, &masses).unwrap();
        let query = 3usize;
        let qx = xs[query];
        let qy = ys[query];

        // Exact O(N^2) oracles for query point across all 5 quadtree evaluators.
        let (mut z_ex, mut kl_fx, mut kl_fy) = (0.0, 0.0, 0.0);
        let (mut ent_fx, mut ent_fy) = (0.0, 0.0);
        let (mut isq_fx, mut isq_fy) = (0.0, 0.0);
        let (mut cou_fx, mut cou_fy) = (0.0, 0.0);
        let (mut max_fx, mut max_fy) = (0.0, 0.0);
        let eps = 0.05;
        let q_pow = 1.5;
        let exp_max = 0.5 * (q_pow + 2.0);
        for j in 0..xs.len() {
            if j == query {
                continue;
            }
            let dx = qx - xs[j];
            let dy = qy - ys[j];
            let d2 = dx * dx + dy * dy;
            let w = 1.0 / (1.0 + d2);
            z_ex += w;
            kl_fx += w * w * dx;
            kl_fy += w * w * dy;
            let d = d2.sqrt();
            let me = 1.0 / (d * (d + eps));
            ent_fx += me * dx;
            ent_fy += me * dy;
            let mi = 1.0 / (eps + d2);
            isq_fx += mi * dx;
            isq_fy += mi * dy;
            let mc = masses[j] / (d2 + eps);
            cou_fx += mc * dx;
            cou_fy += mc * dy;
            let mm = masses[j] / (d2 + eps).powf(exp_max);
            max_fx += mm * dx;
            max_fy += mm * dy;
        }

        // Both theta=0.0 and small theta=0.05 (must open shared multi-point leaf) match exact O(N^2).
        for theta_sq in [0.0, 0.05 * 0.05] {
            let (z, kx, ky) = tree.eval_point_kl_raw(query, theta_sq).unwrap();
            assert!((z - z_ex).abs() < 1e-13);
            assert!((kx - kl_fx).abs() < 1e-13);
            assert!((ky - kl_fy).abs() < 1e-13);

            let (ex, ey) = tree.eval_point_entropy_raw(query, theta_sq, eps).unwrap();
            assert!((ex - ent_fx).abs() < 1e-13);
            assert!((ey - ent_fy).abs() < 1e-13);

            let (ix, iy) = tree
                .eval_point_entropy_inverse_sq_raw(query, theta_sq, eps)
                .unwrap();
            assert!((ix - isq_fx).abs() < 1e-13);
            assert!((iy - isq_fy).abs() < 1e-13);

            let (cx, cy) = tree.eval_point_coulomb_raw(query, theta_sq, eps).unwrap();
            assert!((cx - cou_fx).abs() < 1e-13);
            assert!((cy - cou_fy).abs() < 1e-13);

            let (mx, my) = tree
                .eval_point_maxent_raw(query, theta_sq, q_pow, eps)
                .unwrap();
            assert!((mx - max_fx).abs() < 1e-13);
            assert!((my - max_fy).abs() < 1e-13);
        }
    }

    #[test]
    fn t46_2d_cauchy_doubly_inflated_annulus_bias_signs() {
        // 4-point isotropic cluster at origin (rho = 0.05); query at (1.2, 0.5) gives r=1.3 in
        // (r_Z=1, r_F=sqrt(2)) while keeping all 4 cluster points inside a single quadtree quadrant.
        let rho = 0.05_f64;
        let xs = [rho, -rho, 0.0, 0.0, 1.2];
        let ys = [0.0, 0.0, rho, -rho, 0.5];
        let mut tree = ArenaQuadtree2d::<f64>::new();
        tree.build_xy(&xs, &ys).unwrap();
        let (z_ex, fx_ex, _) = tree.eval_point_kl_raw(4, 0.0).unwrap();
        let (z_bh, fx_bh, _) = tree.eval_point_kl_raw(4, 0.8 * 0.8).unwrap();
        // In (1, sqrt(2)), delta_Z > 0 (BH underestimates Z) and delta_F < 0 (BH overestimates F).
        assert!(z_ex - z_bh > 0.0);
        assert!(fx_ex - fx_bh < 0.0);
    }
}

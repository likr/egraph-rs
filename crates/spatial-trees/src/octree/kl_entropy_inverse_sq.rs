use egraph_core::{CoreError, CoreResult, Scalar};

use super::ArenaOctree3d;

impl<S: Scalar> ArenaOctree3d<S> {
    /// Evaluates unnormalized Barnes-Hut inverse-squared entropy repulsion `(fx, fy, fz)` for
    /// vertex `point_idx` (Eq. 8):
    /// $\sum_{j \neq i} \frac{y_i - y_j}{\varepsilon_r + \|y_i - y_j\|^2}$.
    pub fn eval_point_entropy_inverse_sq_raw(
        &mut self,
        point_idx: usize,
        theta_sq: f64,
        epsilon_r: f64,
    ) -> CoreResult<(f64, f64, f64)> {
        self.validate()?;
        self.ensure_traversal_stack_capacity()?;
        let n = self.point_count();
        if point_idx >= n {
            return Err(CoreError::index_out_of_bounds(
                point_idx,
                n,
                "ArenaOctree3d::eval_point_entropy_inverse_sq_raw",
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
            return Ok((0.0, 0.0, 0.0));
        }

        let x = self.coords_x[point_idx];
        let y = self.coords_y[point_idx];
        let z = self.coords_z[point_idx];
        let own_leaf = self.leaf_of_point[point_idx];

        self.traversal_stack.clear();
        self.traversal_stack.push(0);

        let mut fx = 0.0_f64;
        let mut fy = 0.0_f64;
        let mut fz = 0.0_f64;

        while let Some(node_idx) = self.traversal_stack.pop() {
            let node = &self.nodes[node_idx as usize];
            if node.point_count == 0 {
                continue;
            }

            if node.is_leaf {
                let dx = x - node.com[0];
                let dy = y - node.com[1];
                let dz = z - node.com[2];
                let dist_sq = dx * dx + dy * dy + dz * dz;
                let full_span = 2.0 * node.half_span;
                if node_idx == own_leaf
                    || theta_sq == 0.0
                    || (node.point_count > 1 && (full_span * full_span) >= theta_sq * dist_sq)
                {
                    let mut p = node.leaf_head;
                    while p != u32::MAX {
                        let other = p as usize;
                        if other != point_idx {
                            let dx = x - self.coords_x[other];
                            let dy = y - self.coords_y[other];
                            let dz = z - self.coords_z[other];
                            let mult = 1.0 / (epsilon_r + dx * dx + dy * dy + dz * dz);
                            fx += mult * dx;
                            fy += mult * dy;
                            fz += mult * dz;
                        }
                        p = self.next_in_leaf[other];
                    }
                } else {
                    let mult = f64::from(node.point_count) / (epsilon_r + dist_sq);
                    fx += mult * dx;
                    fy += mult * dy;
                    fz += mult * dz;
                }
                continue;
            }

            let dx = x - node.com[0];
            let dy = y - node.com[1];
            let dz = z - node.com[2];
            let dist_sq = dx * dx + dy * dy + dz * dz;
            let full_span = 2.0 * node.half_span;
            if (full_span * full_span) < theta_sq * dist_sq {
                let mult = f64::from(node.point_count) / (epsilon_r + dist_sq);
                fx += mult * dx;
                fy += mult * dy;
                fz += mult * dz;
            } else {
                let children = node.children;
                for child in children {
                    if child != u32::MAX && self.nodes[child as usize].point_count > 0 {
                        self.traversal_stack.push(child);
                    }
                }
            }
        }

        Ok((fx, fy, fz))
    }

    /// Evaluates Barnes-Hut inverse-squared entropy repulsion forces (Eq. 8:
    /// $\sum_{j \neq i} \frac{y_i - y_j}{\varepsilon_r + \|y_i - y_j\|^2}$) across all points
    /// into separate `x`/`y`/`z` slices.
    pub fn compute_entropy_repulsion_inverse_sq(
        &mut self,
        theta: S,
        epsilon_r: S,
        out_x: &mut [S],
        out_y: &mut [S],
        out_z: &mut [S],
    ) -> CoreResult<()> {
        self.validate()?;
        self.ensure_traversal_stack_capacity()?;
        let n = self.point_count();
        if out_x.len() != n {
            return Err(CoreError::dimension_mismatch(
                n,
                out_x.len(),
                "ArenaOctree3d::compute_entropy_repulsion_inverse_sq::out_x",
            ));
        }
        if out_y.len() != n {
            return Err(CoreError::dimension_mismatch(
                n,
                out_y.len(),
                "ArenaOctree3d::compute_entropy_repulsion_inverse_sq::out_y",
            ));
        }
        if out_z.len() != n {
            return Err(CoreError::dimension_mismatch(
                n,
                out_z.len(),
                "ArenaOctree3d::compute_entropy_repulsion_inverse_sq::out_z",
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
            out_z.fill(S::ZERO);
            return Ok(());
        }

        let theta_sq = theta_f * theta_f;
        for i in 0..n {
            let (fx, fy, fz) = self.eval_point_entropy_inverse_sq_raw(i, theta_sq, eps_f)?;
            out_x[i] = S::from_f64(fx);
            out_y[i] = S::from_f64(fy);
            out_z[i] = S::from_f64(fz);
        }
        Ok(())
    }

    /// Evaluates Barnes-Hut inverse-squared entropy repulsion forces (Eq. 8) across all points
    /// into flat row-major `[N * 3]`.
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
            .checked_mul(3)
            .ok_or_else(|| CoreError::invalid_input("point_count * 3 overflows usize"))?;
        if out_flat.len() != expected {
            return Err(CoreError::dimension_mismatch(
                expected,
                out_flat.len(),
                "ArenaOctree3d::compute_entropy_repulsion_inverse_sq_flat",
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
            let (fx, fy, fz) = self.eval_point_entropy_inverse_sq_raw(i, theta_sq, eps_f)?;
            let base = i * 3;
            out_flat[base] = S::from_f64(fx);
            out_flat[base + 1] = S::from_f64(fy);
            out_flat[base + 2] = S::from_f64(fz);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn t46_octree_theta_zero_and_multipoint_leaf_exact_parity_with_outlier() {
        let xs = [0.0_f64, 0.04, -0.05, 2.0, 1.0e9];
        let ys = [0.0_f64, 0.03, -0.02, 0.0, 0.0];
        let zs = [0.0_f64, -0.02, 0.03, 0.0, 0.0];
        let masses = [1.0_f64, 1.2, 0.8, 1.5, 1.0];
        let mut tree = ArenaOctree3d::<f64>::new();
        tree.build_weighted_xyz(&xs, &ys, &zs, &masses).unwrap();
        let query = 3usize;
        let (qx, qy, qz) = (xs[query], ys[query], zs[query]);

        let (mut z_ex, mut kl_fx, mut kl_fy, mut kl_fz) = (0.0, 0.0, 0.0, 0.0);
        let (mut ent_fx, mut ent_fy, mut ent_fz) = (0.0, 0.0, 0.0);
        let (mut isq_fx, mut isq_fy, mut isq_fz) = (0.0, 0.0, 0.0);
        let (mut cou_fx, mut cou_fy, mut cou_fz) = (0.0, 0.0, 0.0);
        let eps = 0.05;
        for j in 0..xs.len() {
            if j == query {
                continue;
            }
            let dx = qx - xs[j];
            let dy = qy - ys[j];
            let dz = qz - zs[j];
            let d2 = dx * dx + dy * dy + dz * dz;
            let w = 1.0 / (1.0 + d2);
            z_ex += w;
            kl_fx += w * w * dx;
            kl_fy += w * w * dy;
            kl_fz += w * w * dz;
            let d = d2.sqrt();
            let me = 1.0 / (d * (d + eps));
            ent_fx += me * dx;
            ent_fy += me * dy;
            ent_fz += me * dz;
            let mi = 1.0 / (eps + d2);
            isq_fx += mi * dx;
            isq_fy += mi * dy;
            isq_fz += mi * dz;
            let mc = masses[j] / (d2 + eps);
            cou_fx += mc * dx;
            cou_fy += mc * dy;
            cou_fz += mc * dz;
        }

        for theta_sq in [0.0, 0.05 * 0.05] {
            let (kx, ky, kz, z) = tree.eval_point_kl_raw(query, theta_sq).unwrap();
            assert!((z - z_ex).abs() < 1e-13);
            assert!((kx - kl_fx).abs() < 1e-13);
            assert!((ky - kl_fy).abs() < 1e-13);
            assert!((kz - kl_fz).abs() < 1e-13);

            let (ex, ey, ez) = tree.eval_point_entropy_raw(query, theta_sq, eps).unwrap();
            assert!((ex - ent_fx).abs() < 1e-13);
            assert!((ey - ent_fy).abs() < 1e-13);
            assert!((ez - ent_fz).abs() < 1e-13);

            let (ix, iy, iz) = tree
                .eval_point_entropy_inverse_sq_raw(query, theta_sq, eps)
                .unwrap();
            assert!((ix - isq_fx).abs() < 1e-13);
            assert!((iy - isq_fy).abs() < 1e-13);
            assert!((iz - isq_fz).abs() < 1e-13);

            let (cx, cy, cz) = tree.eval_point_coulomb_raw(query, theta_sq, eps).unwrap();
            assert!((cx - cou_fx).abs() < 1e-13);
            assert!((cy - cou_fy).abs() < 1e-13);
            assert!((cz - cou_fz).abs() < 1e-13);
        }
    }

    #[test]
    fn t46_3d_cauchy_doubly_inflated_annulus_and_superharmonic_transition() {
        // 6-point 3D isotropic cluster (rho = 0.05); query at (1.9, 0.5, 0.5) gives r~2.027 in
        // (sqrt(3), sqrt(5)) while keeping all 6 cluster points in a single octant.
        let rho = 0.05_f64;
        let xs = [rho, -rho, 0.0, 0.0, 0.0, 0.0, 1.9];
        let ys = [0.0, 0.0, rho, -rho, 0.0, 0.0, 0.5];
        let zs = [0.0, 0.0, 0.0, 0.0, rho, -rho, 0.5];
        let mut tree = ArenaOctree3d::<f64>::new();
        tree.build_xyz(&xs, &ys, &zs).unwrap();
        let (fx_ex, _, _, z_ex) = tree.eval_point_kl_raw(6, 0.0).unwrap();
        let (fx_bh, _, _, z_bh) = tree.eval_point_kl_raw(6, 0.8 * 0.8).unwrap();
        assert!(z_ex - z_bh > 0.0);
        assert!(fx_ex - fx_bh < 0.0);

        // Superharmonic transition (D=3 >= 2*gamma + 2): for gamma=0 (Coulomb, eps_sq=1.0),
        // delta_F < 0 holds globally across both near and far radii (no sign flip).
        for far_x in [1.9_f64, 5.0_f64] {
            let xs_s = [rho, -rho, 0.0, 0.0, 0.0, 0.0, far_x];
            let mut t3 = ArenaOctree3d::<f64>::new();
            t3.build_xyz(&xs_s, &ys, &zs).unwrap();
            let (cfx_ex, _, _) = t3.eval_point_coulomb_raw(6, 0.0, 1.0).unwrap();
            let (cfx_bh, _, _) = t3.eval_point_coulomb_raw(6, 0.8 * 0.8, 1.0).unwrap();
            assert!(
                cfx_ex - cfx_bh < 0.0,
                "expected superharmonic delta_F < 0 at x={far_x}"
            );
        }
    }
}

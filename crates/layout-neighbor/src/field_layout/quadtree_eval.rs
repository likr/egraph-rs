use egraph_core::{CoreResult, Scalar};

use super::quadtree::FieldQuadtree;

impl FieldQuadtree {
    pub(super) fn compute_isotropic_repulsion<S: Scalar, F: Fn(f64) -> f64>(
        &mut self,
        theta: f64,
        kernel_fn: F,
        out_x: &mut [S],
        out_y: &mut [S],
    ) -> CoreResult<()> {
        let n = self.coords_x.len();
        if n < 2 || self.nodes.is_empty() {
            out_x.fill(S::ZERO);
            out_y.fill(S::ZERO);
            return Ok(());
        }
        let needed = Self::checked_depth_stack_len(self.max_depth)?;
        if needed > self.traversal_stack.capacity() {
            self.traversal_stack
                .try_reserve(needed - self.traversal_stack.len())
                .map_err(|_| {
                    egraph_core::CoreError::invalid_input(
                        "FieldQuadtree traversal stack exceeds available memory",
                    )
                })?;
        }
        let theta_sq = theta * theta;

        for i in 0..n {
            let x = self.coords_x[i];
            let y = self.coords_y[i];
            let own_leaf = self.leaf_of_point[i];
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
                    if node_idx == own_leaf {
                        let mut p = node.leaf_head;
                        while p != u32::MAX {
                            let other = p as usize;
                            if other != i {
                                let dx = x - self.coords_x[other];
                                let dy = y - self.coords_y[other];
                                let k = kernel_fn(dx * dx + dy * dy);
                                fx += k * dx;
                                fy += k * dy;
                            }
                            p = self.next_in_leaf[other];
                        }
                    } else {
                        let dx = x - node.com_x;
                        let dy = y - node.com_y;
                        let k = (node.count as f64) * kernel_fn(dx * dx + dy * dy);
                        fx += k * dx;
                        fy += k * dy;
                    }
                    continue;
                }

                let dx = x - node.com_x;
                let dy = y - node.com_y;
                let dist_sq = dx * dx + dy * dy;
                let max_dim = node.width.max(node.height);
                if (max_dim * max_dim) < theta_sq * dist_sq {
                    let k = (node.count as f64) * kernel_fn(dist_sq);
                    fx += k * dx;
                    fy += k * dy;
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

            out_x[i] = S::from_f64(fx);
            out_y[i] = S::from_f64(fy);
        }
        Ok(())
    }
}

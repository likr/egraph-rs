use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

use egraph_core::{CoreError, CoreResult, Scalar};

use super::solver::GTreeOverlapRemoval;

#[derive(Debug, Clone, Copy)]
struct PrimEntry {
    cost: f64,
    t_factor: f64,
    parent: u32,
    child: u32,
}

impl PartialEq for PrimEntry {
    fn eq(&self, other: &Self) -> bool {
        self.cost.total_cmp(&other.cost) == Ordering::Equal
            && self.child == other.child
            && self.parent == other.parent
    }
}

impl Eq for PrimEntry {}

impl PartialOrd for PrimEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for PrimEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.cost
            .total_cmp(&other.cost)
            .then_with(|| self.child.cmp(&other.child))
            .then_with(|| self.parent.cmp(&other.parent))
    }
}

const TINY_AXIS_GUARD: f64 = 1e-12;

impl<S: Scalar> GTreeOverlapRemoval<S> {
    #[inline]
    fn axis_separation_params(&self, u: usize, v: usize) -> (bool, f64, f64, f64, f64, f64, f64) {
        let xs = self.work_layout.x();
        let ys = self.work_layout.y();

        let dx = (xs[u] - xs[v]).abs();
        let dy = (ys[u] - ys[v]).abs();
        let req_x = self.eff_hw_f64[u] + self.eff_hw_f64[v];
        let req_y = self.eff_hh_f64[u] + self.eff_hh_f64[v];

        let xu_s = S::from_f64(xs[u]);
        let xv_s = S::from_f64(xs[v]);
        let yu_s = S::from_f64(ys[u]);
        let yv_s = S::from_f64(ys[v]);
        let overlaps_in_s = (xu_s - self.eff_hw_s[u]) < (xv_s + self.eff_hw_s[v])
            && (xv_s - self.eff_hw_s[v]) < (xu_s + self.eff_hw_s[u])
            && (yu_s - self.eff_hh_s[u]) < (yv_s + self.eff_hh_s[v])
            && (yv_s - self.eff_hh_s[v]) < (yu_s + self.eff_hh_s[u]);

        let has_area = req_x > 0.0 && req_y > 0.0;
        let overlaps_f64 = dx < req_x && dy < req_y;

        if has_area && (overlaps_f64 || overlaps_in_s) {
            let sep_eps = 1.0 + 1e-6_f64.max(16.0 * S::EPSILON.to_f64());
            let ulp_x = (xs[u].abs().max(xs[v].abs()) + req_x) * (8.0 * S::EPSILON.to_f64());
            let ulp_y = (ys[u].abs().max(ys[v].abs()) + req_y) * (8.0 * S::EPSILON.to_f64());
            let target_x = req_x * sep_eps + ulp_x;
            let target_y = req_y * sep_eps + ulp_y;
            let delta_x = (target_x - dx).max(0.0);
            let delta_y = (target_y - dy).max(0.0);
            (true, dx, dy, target_x, target_y, delta_x, delta_y)
        } else {
            (false, dx, dy, req_x, req_y, 0.0, 0.0)
        }
    }

    #[inline]
    fn edge_cost_and_expansion(&self, u: usize, v: usize) -> (f64, f64, bool) {
        let (is_ov, dx, dy, target_x, target_y, delta_x, delta_y) =
            self.axis_separation_params(u, v);
        if is_ov {
            // Separate along the axis requiring minimum displacement to avoid Theta(A)
            // radial explosion and Prim priority inversions on elongated labels.
            let min_disp = delta_x.min(delta_y);
            let t_ij = if delta_x <= delta_y {
                if dx > TINY_AXIS_GUARD {
                    (target_x / dx).max(1.0)
                } else {
                    1e6
                }
            } else if dy > TINY_AXIS_GUARD {
                (target_y / dy).max(1.0)
            } else {
                1e6
            };
            let cost = -min_disp;
            (cost, t_ij, true)
        } else {
            let gap_x = (dx - target_x).max(0.0);
            let gap_y = (dy - target_y).max(0.0);
            let cost = gap_x.hypot(gap_y);
            (cost, 1.0, false)
        }
    }

    pub(super) fn run_mst_growth_pass(&mut self, t_cap: Option<f64>) -> CoreResult<bool> {
        let n = self.num_nodes;
        self.deg.fill(0);
        let mut any_edge_overlap = false;

        for &(u, v) in &self.raw_edges {
            if u == v {
                continue;
            }
            self.deg[u as usize] += 1;
            self.deg[v as usize] += 1;
        }

        self.indptr[0] = 0;
        for i in 0..n {
            self.indptr[i + 1] = self.indptr[i]
                .checked_add(self.deg[i])
                .ok_or_else(|| CoreError::invalid_csr("GTree proximity CSR nnz overflow"))?;
        }
        let nnz = self.indptr[n] as usize;
        self.adj_to.resize(nnz, 0);
        self.adj_cost.resize(nnz, 0.0);
        self.adj_t.resize(nnz, 1.0);
        self.pos.copy_from_slice(&self.indptr[..n]);

        for idx in 0..self.raw_edges.len() {
            let (u32_u, u32_v) = self.raw_edges[idx];
            if u32_u == u32_v {
                continue;
            }
            let u = u32_u as usize;
            let v = u32_v as usize;
            let (cost, t_ij, is_ov) = self.edge_cost_and_expansion(u, v);
            if is_ov {
                any_edge_overlap = true;
            }

            let pu = self.pos[u] as usize;
            self.adj_to[pu] = u32_v;
            self.adj_cost[pu] = cost;
            self.adj_t[pu] = t_ij;
            self.pos[u] += 1;

            let pv = self.pos[v] as usize;
            self.adj_to[pv] = u32_u;
            self.adj_cost[pv] = cost;
            self.adj_t[pv] = t_ij;
            self.pos[v] += 1;
        }

        if !any_edge_overlap {
            return Ok(false);
        }

        // Choose deterministic root nearest to the layout centroid.
        let xs = self.work_layout.x();
        let ys = self.work_layout.y();
        let mean_x = xs.iter().sum::<f64>() / (n as f64);
        let mean_y = ys.iter().sum::<f64>() / (n as f64);
        let mut root = 0usize;
        let mut best_r_dist = f64::INFINITY;
        for i in 0..n {
            let d2 = (xs[i] - mean_x).powi(2) + (ys[i] - mean_y).powi(2);
            if d2 < best_r_dist {
                best_r_dist = d2;
                root = i;
            }
        }

        // Prim's MST rooted at `root`.
        self.visited.fill(false);
        self.tree_order.clear();
        let mut heap: BinaryHeap<Reverse<PrimEntry>> = BinaryHeap::new();

        self.visited[root] = true;
        let r_start = self.indptr[root] as usize;
        let r_end = self.indptr[root + 1] as usize;
        for p in r_start..r_end {
            heap.push(Reverse(PrimEntry {
                cost: self.adj_cost[p],
                t_factor: self.adj_t[p],
                parent: root as u32,
                child: self.adj_to[p],
            }));
        }

        while let Some(Reverse(entry)) = heap.pop() {
            let c = entry.child as usize;
            if self.visited[c] {
                continue;
            }
            self.visited[c] = true;
            self.tree_order
                .push((entry.parent, entry.child, entry.t_factor));
            let c_start = self.indptr[c] as usize;
            let c_end = self.indptr[c + 1] as usize;
            for p in c_start..c_end {
                let nb = self.adj_to[p];
                if !self.visited[nb as usize] {
                    heap.push(Reverse(PrimEntry {
                        cost: self.adj_cost[p],
                        t_factor: self.adj_t[p],
                        parent: entry.child,
                        child: nb,
                    }));
                }
            }
        }

        // Grow tree top-down in Prim discovery order using axis-separated expansion.
        self.new_x[root] = xs[root];
        self.new_y[root] = ys[root];
        for &(parent, child, _t_ij) in &self.tree_order {
            let p = parent as usize;
            let c = child as usize;
            let (is_ov, dx, dy, target_x, target_y, delta_x, delta_y) =
                self.axis_separation_params(p, c);
            if !is_ov {
                self.new_x[c] = self.new_x[p] + (xs[c] - xs[p]);
                self.new_y[c] = self.new_y[p] + (ys[c] - ys[p]);
                continue;
            }
            if delta_x <= delta_y {
                let off_x = xs[c] - xs[p];
                let new_dx = if dx > TINY_AXIS_GUARD {
                    let t_x = (target_x / dx).max(1.0);
                    let t_used = match t_cap {
                        Some(cap) => t_x.min(cap),
                        None => t_x,
                    };
                    t_used * off_x
                } else {
                    let sign = if off_x > 0.0 || (off_x == 0.0 && p < c) {
                        1.0
                    } else {
                        -1.0
                    };
                    let step = if t_cap.is_some() {
                        0.5 * delta_x
                    } else {
                        delta_x
                    };
                    off_x + sign * step
                };
                self.new_x[c] = self.new_x[p] + new_dx;
                self.new_y[c] = self.new_y[p] + (ys[c] - ys[p]);
            } else {
                let off_y = ys[c] - ys[p];
                let new_dy = if dy > TINY_AXIS_GUARD {
                    let t_y = (target_y / dy).max(1.0);
                    let t_used = match t_cap {
                        Some(cap) => t_y.min(cap),
                        None => t_y,
                    };
                    t_used * off_y
                } else {
                    let sign = if off_y > 0.0 || (off_y == 0.0 && p < c) {
                        1.0
                    } else {
                        -1.0
                    };
                    let step = if t_cap.is_some() {
                        0.5 * delta_y
                    } else {
                        delta_y
                    };
                    off_y + sign * step
                };
                self.new_x[c] = self.new_x[p] + (xs[c] - xs[p]);
                self.new_y[c] = self.new_y[p] + new_dy;
            }
        }
        // Defensive fallback for any unvisited node (should never happen due to bridging).
        for i in 0..n {
            if !self.visited[i] {
                self.new_x[i] = xs[i];
                self.new_y[i] = ys[i];
            }
        }

        // Preserve centroid to prevent layout drift across passes.
        let mean_x_after = self.new_x.iter().sum::<f64>() / (n as f64);
        let mean_y_after = self.new_y.iter().sum::<f64>() / (n as f64);
        let shift_x = mean_x - mean_x_after;
        let shift_y = mean_y - mean_y_after;
        let (wx_mut, wy_mut) = self.work_layout.xy_mut();
        for i in 0..n {
            wx_mut[i] = self.new_x[i] + shift_x;
            wy_mut[i] = self.new_y[i] + shift_y;
        }

        Ok(true)
    }
}

#[cfg(test)]
mod tests_t83_gtree {
    use egraph_core::{IterativeSolver, Layout2d, NodeExtents2d, SolverStatus};
    use egraph_spatial_trees::RectangleOverlapSweep;

    use crate::gtree::{GTreeConfig, GTreeOverlapRemoval};

    #[test]
    fn gtree_elongated_labels_avoid_aspect_displacement_explosion_and_prim_inversion() {
        for aspect in [5.0_f64, 20.0, 100.0] {
            let hw = [0.5 * aspect, 0.5 * aspect, 0.5 * aspect];
            let hh = [0.5, 0.5, 0.5];
            // Pair (0, 1): glancing elongated overlap (dx = W, dy = 0.5 H).
            // Pair (0, 2): head-on vertical collision (dx = 0, dy = 0.1 H).
            let xs = [0.0_f64, hw[0] * 2.0 * 0.5, 0.0];
            let ys = [0.0_f64, 0.5, -0.1];
            let ext = NodeExtents2d::new(&hw, &hh).unwrap();
            let mut solver = GTreeOverlapRemoval::new(ext, GTreeConfig::default()).unwrap();
            {
                let (wx, wy) = solver.work_layout.xy_mut();
                wx.copy_from_slice(&xs);
                wy.copy_from_slice(&ys);
            }
            let (cost_glancing, _, ov_g) = solver.edge_cost_and_expansion(0, 1);
            let (cost_headon, _, ov_h) = solver.edge_cost_and_expansion(0, 2);
            assert!(ov_g && ov_h);
            // Head-on vertical collision needs 0.9 separation vs glancing 0.5, so head-on is prioritized
            // (cost_headon < cost_glancing) without any Theta(A) Prim inversion!
            assert!(
                cost_headon < cost_glancing,
                "aspect={aspect}: expected head-on priority cost_headon={cost_headon} < cost_glancing={cost_glancing}"
            );

            // Two-node glancing test: displacement must be O(H), not Theta(A * H).
            let hw2 = [0.5 * aspect, 0.5 * aspect];
            let hh2 = [0.5, 0.5];
            let mut layout2 =
                Layout2d::from_xy(vec![0.0_f64, 0.5 * aspect], vec![0.0, 0.5]).unwrap();
            let mut s2 = GTreeOverlapRemoval::new(
                NodeExtents2d::new(&hw2, &hh2).unwrap(),
                GTreeConfig::default(),
            )
            .unwrap();
            assert_eq!(s2.run(&mut layout2).unwrap(), SolverStatus::Converged);
            assert!(!RectangleOverlapSweep::has_layout_overlaps(&layout2, &hw2, &hh2).unwrap());
            let total_x_span = (layout2.x()[1] - layout2.x()[0]).abs();
            assert!(
                total_x_span <= 0.5 * aspect + 1e-6,
                "aspect={aspect}: expected X not to explode horizontally, x_span={total_x_span}"
            );
        }
    }

    #[test]
    fn gtree_unified_tiny_guard_is_continuous_across_1e15_to_1e12() {
        let hw = [1.0_f64, 1.0];
        let hh = [1.0_f64, 1.0];
        let ext = NodeExtents2d::new(&hw, &hh).unwrap();
        let mut s_a = GTreeOverlapRemoval::new(ext, GTreeConfig::default()).unwrap();
        {
            let (wx, wy) = s_a.work_layout.xy_mut();
            wx[1] = 1e-16;
            wy[1] = 0.0;
        }
        let (cost_a, _, _) = s_a.edge_cost_and_expansion(0, 1);

        let mut s_b = GTreeOverlapRemoval::new(ext, GTreeConfig::default()).unwrap();
        {
            let (wx, wy) = s_b.work_layout.xy_mut();
            wx[1] = 5e-13;
            wy[1] = 0.0;
        }
        let (cost_b, _, _) = s_b.edge_cost_and_expansion(0, 1);
        assert!(
            (cost_a - cost_b).abs() < 1e-6,
            "expected continuous cost across 1e-15..1e-12 guard: {cost_a} vs {cost_b}"
        );

        let mut layout = Layout2d::from_xy(vec![0.0_f64, 5e-13], vec![0.0, 0.0]).unwrap();
        let mut solver = GTreeOverlapRemoval::new(ext, GTreeConfig::default()).unwrap();
        assert_eq!(solver.run(&mut layout).unwrap(), SolverStatus::Converged);
        assert!(!RectangleOverlapSweep::has_layout_overlaps(&layout, &hw, &hh).unwrap());
    }
}

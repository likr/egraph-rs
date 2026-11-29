use egraph_core::{CoreError, CoreResult};

#[derive(Debug, Clone, Copy)]
pub(super) struct OverlapQuadNode {
    pub(super) center_x: f64,
    pub(super) center_y: f64,
    pub(super) width: f64,
    pub(super) height: f64,
    pub(super) count: usize,
    pub(super) total_mass: f64,
    pub(super) com_x: f64,
    pub(super) com_y: f64,
    pub(super) max_radius: f64,
    pub(super) avg_radius: f64,
    pub(super) leaf_head: u32,
    pub(super) first_child: u32,
}

impl OverlapQuadNode {
    #[inline]
    fn new(center_x: f64, center_y: f64, width: f64, height: f64) -> Self {
        Self {
            center_x,
            center_y,
            width,
            height,
            count: 0,
            total_mass: 0.0,
            com_x: 0.0,
            com_y: 0.0,
            max_radius: 0.0,
            avg_radius: 0.0,
            leaf_head: u32::MAX,
            first_child: u32::MAX,
        }
    }

    #[inline]
    fn quadrant(&self, x: f64, y: f64) -> usize {
        let right = usize::from(x >= self.center_x);
        let bottom = usize::from(y >= self.center_y) * 2;
        right + bottom
    }

    #[inline]
    fn is_unsplitable_at_depth(&self, depth: usize, max_depth: usize) -> bool {
        if depth >= max_depth {
            return true;
        }
        let qw = self.width * 0.25;
        let qh = self.height * 0.25;
        qw <= 0.0
            || qh <= 0.0
            || (self.center_x - qw) == self.center_x
            || (self.center_x + qw) == self.center_x
            || (self.center_y - qh) == self.center_y
            || (self.center_y + qh) == self.center_y
    }
}

/// Radius-aware flat arena Barnes-Hut quadtree for Jacomy (2014) `prevent_overlap` repulsion.
///
/// Tracks `max_radius` per quadtree cell so multipole approximation is only used when
/// `max_dim < theta * d` AND `d > 2 * (r_i + cell.max_radius)` (strictly well-separated,
/// guaranteeing `d' > 0`), while descending to exact pairwise `d' = d - r_i - r_j` checks
/// for all nearby or overlapping pairs.
#[derive(Debug, Clone)]
pub(super) struct OverlapQuadtree {
    pub(super) max_depth: usize,
    pub(super) coincident_dist_sq: f64,
    pub(super) dprime_min: f64,
    pub(super) repulsion_k: f64,
    pub(super) nodes: Vec<OverlapQuadNode>,
    pub(super) leaf_of_point: Vec<u32>,
    pub(super) next_in_leaf: Vec<u32>,
    pub(super) traversal_stack: Vec<u32>,
}

impl Default for OverlapQuadtree {
    fn default() -> Self {
        let max_depth = 32;
        Self {
            max_depth,
            coincident_dist_sq: 1e-12,
            dprime_min: 1e-6,
            repulsion_k: 100.0,
            nodes: Vec::new(),
            leaf_of_point: Vec::new(),
            next_in_leaf: Vec::new(),
            traversal_stack: Vec::with_capacity(3 * max_depth + 1),
        }
    }
}

impl OverlapQuadtree {
    #[inline]
    fn fits_u32_vec_bytes(len: usize) -> bool {
        len.checked_mul(std::mem::size_of::<u32>())
            .is_some_and(|bytes| bytes <= isize::MAX as usize)
    }

    #[inline]
    pub(super) fn checked_depth_stack_len(max_depth: usize) -> CoreResult<usize> {
        if max_depth < 1 {
            return Err(CoreError::invalid_input(
                "overlap_quadtree_max_depth must be >= 1 and 3 * max_depth + 1 must fit in Vec<u32> capacity",
            ));
        }
        max_depth
            .checked_mul(3)
            .and_then(|v| v.checked_add(1))
            .filter(|&v| Self::fits_u32_vec_bytes(v))
            .ok_or_else(|| {
                CoreError::invalid_input(
                    "overlap_quadtree_max_depth must be >= 1 and 3 * max_depth + 1 must fit in Vec<u32> capacity",
                )
            })
    }

    #[inline]
    pub(super) fn try_reserve_traversal_stack(&mut self, needed: usize) -> CoreResult<()> {
        if !Self::fits_u32_vec_bytes(needed) {
            return Err(CoreError::invalid_input(
                "traversal_stack capacity exceeds maximum Vec<u32> allocation size",
            ));
        }
        if self.traversal_stack.capacity() < needed {
            let additional = needed.saturating_sub(self.traversal_stack.len());
            self.traversal_stack
                .try_reserve(additional)
                .map_err(|err| {
                    CoreError::invalid_input(format!(
                        "failed to reserve traversal_stack capacity ({needed} entries): {err}"
                    ))
                })?;
        }
        Ok(())
    }

    pub(super) fn set_max_depth(&mut self, max_depth: usize) -> CoreResult<()> {
        let needed = Self::checked_depth_stack_len(max_depth)?;
        self.try_reserve_traversal_stack(needed)?;
        self.max_depth = max_depth;
        Ok(())
    }

    pub(super) fn set_coincident_dist_sq(&mut self, coincident_dist_sq: f64) -> CoreResult<()> {
        if !coincident_dist_sq.is_finite() {
            return Err(CoreError::non_finite(
                "OverlapQuadtree::set_coincident_dist_sq",
            ));
        }
        if coincident_dist_sq < 0.0 {
            return Err(CoreError::invalid_input(
                "overlap_quadtree_coincident_sq must be finite and >= 0.0",
            ));
        }
        self.coincident_dist_sq = coincident_dist_sq;
        Ok(())
    }

    pub(super) fn set_dprime_min(&mut self, dprime_min: f64) -> CoreResult<()> {
        if !dprime_min.is_finite() {
            return Err(CoreError::non_finite("OverlapQuadtree::set_dprime_min"));
        }
        if dprime_min <= 0.0 {
            return Err(CoreError::invalid_input(
                "overlap_dprime_min must be finite and > 0.0",
            ));
        }
        self.dprime_min = dprime_min;
        Ok(())
    }

    pub(super) fn set_repulsion_k(&mut self, repulsion_k: f64) -> CoreResult<()> {
        if !repulsion_k.is_finite() {
            return Err(CoreError::non_finite("OverlapQuadtree::set_repulsion_k"));
        }
        if repulsion_k < 0.0 {
            return Err(CoreError::invalid_input(
                "overlap_repulsion_k must be finite and >= 0.0",
            ));
        }
        self.repulsion_k = repulsion_k;
        Ok(())
    }

    pub(super) fn build(&mut self, xs: &[f64], ys: &[f64], masses: &[f64], radii: &[f64]) {
        self.nodes.clear();
        self.leaf_of_point.clear();
        self.next_in_leaf.clear();

        let n = xs.len();
        if n == 0 {
            return;
        }

        let mut min_x = xs[0];
        let mut max_x = xs[0];
        let mut min_y = ys[0];
        let mut max_y = ys[0];
        for i in 1..n {
            min_x = min_x.min(xs[i]);
            max_x = max_x.max(xs[i]);
            min_y = min_y.min(ys[i]);
            max_y = max_y.max(ys[i]);
        }

        self.leaf_of_point.resize(n, u32::MAX);
        self.next_in_leaf.resize(n, u32::MAX);

        let center_x = 0.5 * (min_x + max_x);
        let center_y = 0.5 * (min_y + max_y);
        let width = ((max_x - min_x) * 1.01).max(1e-4);
        let height = ((max_y - min_y) * 1.01).max(1e-4);
        self.nodes
            .push(OverlapQuadNode::new(center_x, center_y, width, height));

        for i in 0..n {
            self.insert(i, xs, ys, masses, radii);
        }
    }

    fn insert(&mut self, point_idx: usize, xs: &[f64], ys: &[f64], masses: &[f64], radii: &[f64]) {
        let x = xs[point_idx];
        let y = ys[point_idx];
        let mass = masses[point_idx];
        let rad = radii[point_idx];
        let mut cur = 0usize;
        let mut depth = 0usize;

        loop {
            let node = self.nodes[cur];
            if node.count == 0 {
                let slot = &mut self.nodes[cur];
                slot.count = 1;
                slot.total_mass = mass;
                slot.com_x = x;
                slot.com_y = y;
                slot.max_radius = rad;
                slot.avg_radius = rad;
                slot.leaf_head = point_idx as u32;
                self.leaf_of_point[point_idx] = cur as u32;
                self.next_in_leaf[point_idx] = u32::MAX;
                return;
            }

            let old_c = node.count as f64;
            let new_c = (node.count + 1) as f64;
            let old_m = node.total_mass;
            let new_m = old_m + mass;
            {
                let slot = &mut self.nodes[cur];
                if new_m > 0.0 {
                    slot.com_x = (slot.com_x * old_m + x * mass) / new_m;
                    slot.com_y = (slot.com_y * old_m + y * mass) / new_m;
                    slot.avg_radius = (slot.avg_radius * old_m + rad * mass) / new_m;
                } else {
                    slot.com_x = (slot.com_x * old_c + x) / new_c;
                    slot.com_y = (slot.com_y * old_c + y) / new_c;
                    slot.avg_radius = (slot.avg_radius * old_c + rad) / new_c;
                }
                slot.max_radius = slot.max_radius.max(rad);
                slot.total_mass = new_m;
                slot.count += 1;
            }

            if node.first_child == u32::MAX {
                let ref_idx = node.leaf_head as usize;
                let rx = xs[ref_idx];
                let ry = ys[ref_idx];
                let dist_sq = (rx - x) * (rx - x) + (ry - y) * (ry - y);
                if !dist_sq.is_finite()
                    || dist_sq < self.coincident_dist_sq
                    || node.is_unsplitable_at_depth(depth, self.max_depth)
                {
                    self.next_in_leaf[point_idx] = self.nodes[cur].leaf_head;
                    self.nodes[cur].leaf_head = point_idx as u32;
                    self.leaf_of_point[point_idx] = cur as u32;
                    return;
                }

                let head = self.nodes[cur].leaf_head;
                self.nodes[cur].leaf_head = u32::MAX;
                let base_child = self.subdivide(cur);

                let mut existing = head;
                while existing != u32::MAX {
                    let e_idx = existing as usize;
                    let next = self.next_in_leaf[e_idx];
                    self.next_in_leaf[e_idx] = u32::MAX;
                    let ex = xs[e_idx];
                    let ey = ys[e_idx];
                    let em = masses[e_idx];
                    let er = radii[e_idx];
                    let q = self.nodes[cur].quadrant(ex, ey);
                    let child = base_child + q;
                    let c_node = &mut self.nodes[child];
                    if c_node.count == 0 {
                        c_node.count = 1;
                        c_node.total_mass = em;
                        c_node.com_x = ex;
                        c_node.com_y = ey;
                        c_node.max_radius = er;
                        c_node.avg_radius = er;
                        c_node.leaf_head = e_idx as u32;
                        self.leaf_of_point[e_idx] = child as u32;
                    } else {
                        let oc = c_node.count as f64;
                        let nc = (c_node.count + 1) as f64;
                        let om = c_node.total_mass;
                        let nm = om + em;
                        if nm > 0.0 {
                            c_node.com_x = (c_node.com_x * om + ex * em) / nm;
                            c_node.com_y = (c_node.com_y * om + ey * em) / nm;
                            c_node.avg_radius = (c_node.avg_radius * om + er * em) / nm;
                        } else {
                            c_node.com_x = (c_node.com_x * oc + ex) / nc;
                            c_node.com_y = (c_node.com_y * oc + ey) / nc;
                            c_node.avg_radius = (c_node.avg_radius * oc + er) / nc;
                        }
                        c_node.max_radius = c_node.max_radius.max(er);
                        c_node.total_mass = nm;
                        c_node.count += 1;
                        self.next_in_leaf[e_idx] = c_node.leaf_head;
                        c_node.leaf_head = e_idx as u32;
                        self.leaf_of_point[e_idx] = child as u32;
                    }
                    existing = next;
                }

                let q_new = self.nodes[cur].quadrant(x, y);
                cur = base_child + q_new;
                depth += 1;
            } else {
                let q = node.quadrant(x, y);
                cur = (node.first_child as usize) + q;
                depth += 1;
            }
        }
    }

    fn subdivide(&mut self, parent_idx: usize) -> usize {
        let p = self.nodes[parent_idx];
        let hw = p.width * 0.5;
        let hh = p.height * 0.5;
        let qw = p.width * 0.25;
        let qh = p.height * 0.25;
        let base = self.nodes.len();
        self.nodes[parent_idx].first_child = base as u32;
        self.nodes.push(OverlapQuadNode::new(
            p.center_x - qw,
            p.center_y - qh,
            hw,
            hh,
        ));
        self.nodes.push(OverlapQuadNode::new(
            p.center_x + qw,
            p.center_y - qh,
            hw,
            hh,
        ));
        self.nodes.push(OverlapQuadNode::new(
            p.center_x - qw,
            p.center_y + qh,
            hw,
            hh,
        ));
        self.nodes.push(OverlapQuadNode::new(
            p.center_x + qw,
            p.center_y + qh,
            hw,
            hh,
        ));
        base
    }
}

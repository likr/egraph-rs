//! Bounding-box and upper-bound augmented 2D KD-tree for lossless active-constraint pruning
//! in asymmetric polytope twin decluttering.

struct AugKdNode {
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
    max_bk: f64,
    max_kp: f64,
    split_val: f64,
    axis: u8,
    left: u32,
    right: u32,
    start: u32,
    end: u32,
}

pub(super) struct AugmentedKdTree2d {
    nodes: Vec<AugKdNode>,
    pts: Vec<[f64; 2]>,
    ids: Vec<u32>,
}

impl AugmentedKdTree2d {
    const LEAF_SIZE: usize = 16;

    pub(super) fn build(cx: &[f64], cy: &[f64]) -> Self {
        let n = cx.len();
        let mut order: Vec<(f64, f64, u32)> = cx
            .iter()
            .zip(cy.iter())
            .enumerate()
            .map(|(i, (&x, &y))| (x, y, i as u32))
            .collect();
        let mut nodes = Vec::with_capacity((2 * n / Self::LEAF_SIZE).max(8));
        if n > 0 {
            Self::build_node(&mut order, &mut nodes, 0, n);
        }
        let mut pts = Vec::with_capacity(n);
        let mut ids = Vec::with_capacity(n);
        for (x, y, id) in order {
            pts.push([x, y]);
            ids.push(id);
        }
        Self { nodes, pts, ids }
    }

    fn build_node(
        order: &mut [(f64, f64, u32)],
        nodes: &mut Vec<AugKdNode>,
        start: usize,
        end: usize,
    ) -> u32 {
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for &(x, y, _) in &order[start..end] {
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
        let idx = nodes.len() as u32;
        if end - start <= Self::LEAF_SIZE {
            nodes.push(AugKdNode {
                min_x,
                max_x,
                min_y,
                max_y,
                max_bk: 0.0,
                max_kp: 0.0,
                split_val: 0.0,
                axis: 0,
                left: u32::MAX,
                right: u32::MAX,
                start: start as u32,
                end: end as u32,
            });
            return idx;
        }
        let axis = if (max_y - min_y) > (max_x - min_x) {
            1u8
        } else {
            0u8
        };
        let mid_rel = (end - start) / 2;
        order[start..end].select_nth_unstable_by(mid_rel, |a, b| {
            let va = if axis == 0 { a.0 } else { a.1 };
            let vb = if axis == 0 { b.0 } else { b.1 };
            va.total_cmp(&vb)
        });
        let mid = start + mid_rel;
        let split_val = if axis == 0 {
            order[mid].0
        } else {
            order[mid].1
        };
        nodes.push(AugKdNode {
            min_x,
            max_x,
            min_y,
            max_y,
            max_bk: 0.0,
            max_kp: 0.0,
            split_val,
            axis,
            left: u32::MAX,
            right: u32::MAX,
            start: start as u32,
            end: end as u32,
        });
        let left = Self::build_node(order, nodes, start, mid);
        let right = Self::build_node(order, nodes, mid, end);
        nodes[idx as usize].left = left;
        nodes[idx as usize].right = right;
        idx
    }

    pub(super) fn nearest_excluding_self(
        &self,
        target_id: u32,
        q: [f64; 2],
        stack: &mut Vec<u32>,
    ) -> Option<f64> {
        if self.nodes.is_empty() {
            return None;
        }
        let mut best_d2 = f64::INFINITY;
        stack.clear();
        stack.push(0);
        // SAFETY: Node indices and `start..end` ranges are valid by construction.
        unsafe {
            while let Some(ni) = stack.pop() {
                let node = self.nodes.get_unchecked(ni as usize);
                if node.left == u32::MAX {
                    for p in (node.start as usize)..(node.end as usize) {
                        if *self.ids.get_unchecked(p) == target_id {
                            continue;
                        }
                        let pt = *self.pts.get_unchecked(p);
                        let dx = q[0] - pt[0];
                        let dy = q[1] - pt[1];
                        let d2 = dx * dx + dy * dy;
                        if d2 < best_d2 {
                            best_d2 = d2;
                        }
                    }
                    continue;
                }
                let diff = q[node.axis as usize] - node.split_val;
                let (near, far) = if diff <= 0.0 {
                    (node.left, node.right)
                } else {
                    (node.right, node.left)
                };
                if diff * diff < best_d2 {
                    stack.push(far);
                }
                stack.push(near);
            }
        }
        best_d2.is_finite().then(|| best_d2.sqrt())
    }

    pub(super) fn update_subtree_bounds(&mut self, bk: &[f64], kp: &[f64]) {
        // Topological preorder guarantees `left > ni` and `right > ni`.
        for ni in (0..self.nodes.len()).rev() {
            let left = self.nodes[ni].left;
            if left == u32::MAX {
                let s = self.nodes[ni].start as usize;
                let e = self.nodes[ni].end as usize;
                let mut mb = 0.0_f64;
                let mut mk = 0.0_f64;
                for &id in &self.ids[s..e] {
                    let i = id as usize;
                    mb = mb.max(bk[i]);
                    mk = mk.max(kp[i]);
                }
                self.nodes[ni].max_bk = mb;
                self.nodes[ni].max_kp = mk;
            } else {
                let r = self.nodes[ni].right as usize;
                let l = left as usize;
                self.nodes[ni].max_bk = self.nodes[l].max_bk.max(self.nodes[r].max_bk);
                self.nodes[ni].max_kp = self.nodes[l].max_kp.max(self.nodes[r].max_kp);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn collect_active_edges(
        &self,
        i: usize,
        q: [f64; 2],
        ki_rb: f64,
        bi_rb: f64,
        locked_i: bool,
        factor: f64,
        bk: &[f64],
        kp: &[f64],
        locked: &[bool],
        stack: &mut Vec<u32>,
        edges: &mut Vec<(u32, u32, f64)>,
    ) {
        if self.nodes.is_empty() {
            return;
        }
        let prune_scale = (1.0 + 1e-12) / factor;
        stack.clear();
        stack.push(0);
        // SAFETY: Node indices, `start..end`, and `id < bk.len()` hold by construction.
        unsafe {
            while let Some(ni) = stack.pop() {
                let node = self.nodes.get_unchecked(ni as usize);
                let q_node = (ki_rb + node.max_bk).max(bi_rb + node.max_kp) * prune_scale;
                let dx_box = if q[0] < node.min_x {
                    node.min_x - q[0]
                } else if q[0] > node.max_x {
                    q[0] - node.max_x
                } else {
                    0.0
                };
                let dy_box = if q[1] < node.min_y {
                    node.min_y - q[1]
                } else if q[1] > node.max_y {
                    q[1] - node.max_y
                } else {
                    0.0
                };
                let d2_box = dx_box * dx_box + dy_box * dy_box;
                let q2_node = q_node * q_node;
                let far = if d2_box.is_finite() && q2_node.is_finite() {
                    d2_box > q2_node
                } else {
                    dx_box.hypot(dy_box) > q_node
                };
                if far {
                    continue;
                }
                if node.left == u32::MAX {
                    for p in (node.start as usize)..(node.end as usize) {
                        let ju = *self.ids.get_unchecked(p);
                        let j = ju as usize;
                        if j <= i || (locked_i && *locked.get_unchecked(j)) {
                            continue;
                        }
                        let pt = *self.pts.get_unchecked(p);
                        let dx = q[0] - pt[0];
                        let dy = q[1] - pt[1];
                        let rhs = (ki_rb + *bk.get_unchecked(j)).max(bi_rb + *kp.get_unchecked(j));
                        let thresh = rhs * prune_scale;
                        let d2 = dx * dx + dy * dy;
                        let t2 = thresh * thresh;
                        if d2.is_finite() && t2.is_finite() && d2 > t2 {
                            continue;
                        }
                        let d_tilde = factor * dx.hypot(dy);
                        if rhs > d_tilde {
                            edges.push((i as u32, ju, d_tilde));
                        }
                    }
                    continue;
                }
                stack.push(node.left);
                stack.push(node.right);
            }
        }
    }
}

pub(super) struct FlatKdNode {
    split_val: f64,
    axis: u8,
    left: u32,
    right: u32,
    start: u32,
    end: u32,
}

pub(super) struct FastKdTree2d {
    nodes: Vec<FlatKdNode>,
    pts: Vec<[f64; 2]>,
    ids: Vec<u32>,
}

impl FastKdTree2d {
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
        nodes: &mut Vec<FlatKdNode>,
        start: usize,
        end: usize,
    ) -> u32 {
        let idx = nodes.len() as u32;
        if end - start <= Self::LEAF_SIZE {
            nodes.push(FlatKdNode {
                split_val: 0.0,
                axis: 0,
                left: u32::MAX,
                right: u32::MAX,
                start: start as u32,
                end: end as u32,
            });
            return idx;
        }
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
        nodes.push(FlatKdNode {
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
                        best_d2 = best_d2.min(dx * dx + dy * dy);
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
}

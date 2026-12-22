use std::cmp::Ordering;

use super::double_double::dd_sub;
use super::hyperbolic::PoincareArc;

const NONE_U32: u32 = u32::MAX;

#[derive(Debug, Clone, Copy)]
struct ArcAvlNode {
    parent: u32,
    left: u32,
    right: u32,
    height: u16,
    arc_idx: usize,
}

#[inline]
pub(super) fn cmp_arcs_post_x(a: &PoincareArc, b: &PoincareArc, x: f64) -> Ordering {
    let ya = a.y_at_dd(x);
    let yb = b.y_at_dd(x);
    let dy = dd_sub(ya, yb);
    if dy.hi.abs() > 1e-24 {
        return if dy.hi > 0.0 {
            Ordering::Greater
        } else {
            Ordering::Less
        };
    }
    a.cmp_slope_at(b, x, ya, yb).then_with(|| a.id.cmp(&b.id))
}

pub(super) struct ActiveArcTree {
    nodes: Vec<ArcAvlNode>,
    free_list: Vec<u32>,
    root: u32,
    node_of_arc: Vec<u32>,
}

impl ActiveArcTree {
    pub(super) fn new(num_arcs: usize) -> Self {
        Self {
            nodes: Vec::new(),
            free_list: Vec::new(),
            root: NONE_U32,
            node_of_arc: vec![NONE_U32; num_arcs],
        }
    }

    #[inline]
    pub(super) fn is_active(&self, arc_idx: usize) -> bool {
        self.node_of_arc[arc_idx] != NONE_U32
    }

    #[inline]
    fn height(&self, n: u32) -> u16 {
        if n == NONE_U32 {
            0
        } else {
            self.nodes[n as usize].height
        }
    }

    #[inline]
    fn update(&mut self, n: u32) {
        let l = self.nodes[n as usize].left;
        let r = self.nodes[n as usize].right;
        self.nodes[n as usize].height = 1 + self.height(l).max(self.height(r));
    }

    #[inline]
    fn balance_factor(&self, n: u32) -> i32 {
        self.height(self.nodes[n as usize].left) as i32
            - self.height(self.nodes[n as usize].right) as i32
    }

    fn alloc_node(&mut self, parent: u32, arc_idx: usize) -> u32 {
        let node = ArcAvlNode {
            parent,
            left: NONE_U32,
            right: NONE_U32,
            height: 1,
            arc_idx,
        };
        if let Some(id) = self.free_list.pop() {
            self.nodes[id as usize] = node;
            id
        } else {
            let id = self.nodes.len() as u32;
            self.nodes.push(node);
            id
        }
    }

    fn rotate_left(&mut self, x: u32) -> u32 {
        let y = self.nodes[x as usize].right;
        let t2 = self.nodes[y as usize].left;
        let p = self.nodes[x as usize].parent;

        self.nodes[y as usize].left = x;
        self.nodes[x as usize].parent = y;
        self.nodes[x as usize].right = t2;
        if t2 != NONE_U32 {
            self.nodes[t2 as usize].parent = x;
        }
        self.nodes[y as usize].parent = p;
        if p == NONE_U32 {
            self.root = y;
        } else if self.nodes[p as usize].left == x {
            self.nodes[p as usize].left = y;
        } else {
            self.nodes[p as usize].right = y;
        }
        self.update(x);
        self.update(y);
        y
    }

    fn rotate_right(&mut self, y: u32) -> u32 {
        let x = self.nodes[y as usize].left;
        let t2 = self.nodes[x as usize].right;
        let p = self.nodes[y as usize].parent;

        self.nodes[x as usize].right = y;
        self.nodes[y as usize].parent = x;
        self.nodes[y as usize].left = t2;
        if t2 != NONE_U32 {
            self.nodes[t2 as usize].parent = y;
        }
        self.nodes[x as usize].parent = p;
        if p == NONE_U32 {
            self.root = x;
        } else if self.nodes[p as usize].left == y {
            self.nodes[p as usize].left = x;
        } else {
            self.nodes[p as usize].right = x;
        }
        self.update(y);
        self.update(x);
        x
    }

    fn rebalance_up(&mut self, mut cur: u32) {
        while cur != NONE_U32 {
            self.update(cur);
            let bf = self.balance_factor(cur);
            if bf > 1 {
                let left = self.nodes[cur as usize].left;
                if self.balance_factor(left) < 0 {
                    self.rotate_left(left);
                }
                cur = self.rotate_right(cur);
            } else if bf < -1 {
                let right = self.nodes[cur as usize].right;
                if self.balance_factor(right) > 0 {
                    self.rotate_right(right);
                }
                cur = self.rotate_left(cur);
            }
            cur = self.nodes[cur as usize].parent;
        }
    }

    fn leftmost(&self, mut n: u32) -> u32 {
        while self.nodes[n as usize].left != NONE_U32 {
            n = self.nodes[n as usize].left;
        }
        n
    }

    fn rightmost(&self, mut n: u32) -> u32 {
        while self.nodes[n as usize].right != NONE_U32 {
            n = self.nodes[n as usize].right;
        }
        n
    }

    fn prev_node(&self, mut n: u32) -> u32 {
        let left = self.nodes[n as usize].left;
        if left != NONE_U32 {
            return self.rightmost(left);
        }
        let mut p = self.nodes[n as usize].parent;
        while p != NONE_U32 && self.nodes[p as usize].left == n {
            n = p;
            p = self.nodes[p as usize].parent;
        }
        p
    }

    fn next_node(&self, mut n: u32) -> u32 {
        let right = self.nodes[n as usize].right;
        if right != NONE_U32 {
            return self.leftmost(right);
        }
        let mut p = self.nodes[n as usize].parent;
        while p != NONE_U32 && self.nodes[p as usize].right == n {
            n = p;
            p = self.nodes[p as usize].parent;
        }
        p
    }

    pub(super) fn prev_arc(&self, arc_idx: usize) -> Option<usize> {
        let n = self.node_of_arc[arc_idx];
        if n == NONE_U32 {
            return None;
        }
        let p = self.prev_node(n);
        if p == NONE_U32 {
            None
        } else {
            Some(self.nodes[p as usize].arc_idx)
        }
    }

    pub(super) fn next_arc(&self, arc_idx: usize) -> Option<usize> {
        let n = self.node_of_arc[arc_idx];
        if n == NONE_U32 {
            return None;
        }
        let nx = self.next_node(n);
        if nx == NONE_U32 {
            None
        } else {
            Some(self.nodes[nx as usize].arc_idx)
        }
    }

    pub(super) fn insert(&mut self, arc_idx: usize, sweep_x: f64, arcs: &[PoincareArc]) {
        if self.node_of_arc[arc_idx] != NONE_U32 {
            return;
        }
        if self.root == NONE_U32 {
            let id = self.alloc_node(NONE_U32, arc_idx);
            self.root = id;
            self.node_of_arc[arc_idx] = id;
            return;
        }
        let a_new = &arcs[arc_idx];
        let mut cur = self.root;
        loop {
            let cur_arc = self.nodes[cur as usize].arc_idx;
            if cmp_arcs_post_x(a_new, &arcs[cur_arc], sweep_x) == Ordering::Less {
                let left = self.nodes[cur as usize].left;
                if left == NONE_U32 {
                    let id = self.alloc_node(cur, arc_idx);
                    self.nodes[cur as usize].left = id;
                    self.node_of_arc[arc_idx] = id;
                    self.rebalance_up(cur);
                    return;
                }
                cur = left;
            } else {
                let right = self.nodes[cur as usize].right;
                if right == NONE_U32 {
                    let id = self.alloc_node(cur, arc_idx);
                    self.nodes[cur as usize].right = id;
                    self.node_of_arc[arc_idx] = id;
                    self.rebalance_up(cur);
                    return;
                }
                cur = right;
            }
        }
    }

    pub(super) fn remove_by_arc(&mut self, arc_idx: usize) -> (Option<usize>, Option<usize>) {
        let node = self.node_of_arc[arc_idx];
        if node == NONE_U32 {
            return (None, None);
        }
        let prev_id = self.prev_arc(arc_idx);
        let next_id = self.next_arc(arc_idx);

        let mut target = node;
        if self.nodes[node as usize].left != NONE_U32 && self.nodes[node as usize].right != NONE_U32
        {
            let succ = self.leftmost(self.nodes[node as usize].right);
            let succ_arc = self.nodes[succ as usize].arc_idx;
            self.nodes[node as usize].arc_idx = succ_arc;
            self.node_of_arc[succ_arc] = node;
            target = succ;
        }

        let child = if self.nodes[target as usize].left != NONE_U32 {
            self.nodes[target as usize].left
        } else {
            self.nodes[target as usize].right
        };
        let parent = self.nodes[target as usize].parent;
        if child != NONE_U32 {
            self.nodes[child as usize].parent = parent;
        }
        if parent == NONE_U32 {
            self.root = child;
        } else if self.nodes[parent as usize].left == target {
            self.nodes[parent as usize].left = child;
        } else {
            self.nodes[parent as usize].right = child;
        }

        self.node_of_arc[arc_idx] = NONE_U32;
        self.free_list.push(target);
        if parent != NONE_U32 {
            self.rebalance_up(parent);
        }
        (prev_id, next_id)
    }

    pub(super) fn swap_adjacent_arcs(&mut self, a_idx: usize, b_idx: usize) {
        let na = self.node_of_arc[a_idx];
        let nb = self.node_of_arc[b_idx];
        if na == NONE_U32 || nb == NONE_U32 {
            return;
        }
        self.nodes[na as usize].arc_idx = b_idx;
        self.nodes[nb as usize].arc_idx = a_idx;
        self.node_of_arc[b_idx] = na;
        self.node_of_arc[a_idx] = nb;
    }

    pub(super) fn lower_bound_y(
        &self,
        y_target: f64,
        sweep_x: f64,
        arcs: &[PoincareArc],
    ) -> Option<usize> {
        let mut cur = self.root;
        let mut best = NONE_U32;
        while cur != NONE_U32 {
            let arc_idx = self.nodes[cur as usize].arc_idx;
            let yc = arcs[arc_idx].y_at_dd(sweep_x).to_f64();
            if yc >= y_target {
                best = cur;
                cur = self.nodes[cur as usize].left;
            } else {
                cur = self.nodes[cur as usize].right;
            }
        }
        if best == NONE_U32 {
            None
        } else {
            Some(self.nodes[best as usize].arc_idx)
        }
    }
}

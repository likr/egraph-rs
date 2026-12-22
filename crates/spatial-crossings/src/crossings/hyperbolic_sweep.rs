use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

use super::CrossingPair;
use super::double_double::dd_sub;
use super::hyperbolic::{PoincareArc, PoincareEdge, mobius_cross_and_angle};
use super::hyperbolic_tree::{ActiveArcTree, cmp_arcs_post_x};
use super::pair_set::{PairSet, pack_pair};

#[derive(Debug, Clone, Copy)]
enum HypEventKind {
    Intersection { a1: usize, a2: usize },
    Start { arc: usize },
    Vertical { arc: usize },
    End { arc: usize },
}

impl HypEventKind {
    #[inline]
    fn priority(self) -> u8 {
        match self {
            Self::Intersection { .. } => 0,
            Self::Start { .. } => 1,
            Self::Vertical { .. } => 2,
            Self::End { .. } => 3,
        }
    }

    #[inline]
    fn tie_key(self) -> (usize, usize) {
        match self {
            Self::Intersection { a1, a2 } => (a1, a2),
            Self::Start { arc } | Self::Vertical { arc } | Self::End { arc } => (arc, 0),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct HypSweepEvent {
    x: f64,
    kind: HypEventKind,
}

impl PartialEq for HypSweepEvent {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for HypSweepEvent {}

impl PartialOrd for HypSweepEvent {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HypSweepEvent {
    fn cmp(&self, other: &Self) -> Ordering {
        self.x
            .total_cmp(&other.x)
            .then_with(|| self.kind.priority().cmp(&other.kind.priority()))
            .then_with(|| self.kind.tie_key().cmp(&other.kind.tie_key()))
    }
}

#[inline]
fn next_up_f64(v: f64) -> f64 {
    if v.is_nan() || v == f64::INFINITY {
        return v;
    }
    if v == 0.0 {
        return f64::from_bits(1);
    }
    let bits = v.to_bits();
    if v > 0.0 {
        f64::from_bits(bits + 1)
    } else {
        let next = f64::from_bits(bits - 1);
        if next == 0.0 { 0.0 } else { next }
    }
}

#[inline]
fn same_branch(arc: &PoincareArc, yi: f64) -> bool {
    if arc.k0.is_zero() || arc.branch_sign == 0.0 {
        return true;
    }
    let fy = (2.0 * arc.k0.hi * yi - arc.ky.hi) * arc.branch_sign;
    let scale = arc.k0.hi.abs().max(arc.ky.hi.abs()).max(1e-30);
    fy >= -1e-11 * scale
}

#[inline]
fn refine_xi_ceil(a: &PoincareArc, b: &PoincareArc, mut x: f64, x_hi: f64) -> f64 {
    let ya0 = a.y_at_dd(x);
    let yb0 = b.y_at_dd(x);
    let slope_ord = a.cmp_slope_at(b, x, ya0, yb0);
    if slope_ord == Ordering::Equal {
        return x;
    }
    for _ in 0..8 {
        let ya = a.y_at_dd(x);
        let yb = b.y_at_dd(x);
        let dy = dd_sub(ya, yb);
        if dy.hi.abs() > 1e-24 {
            let y_ord = if dy.hi > 0.0 {
                Ordering::Greater
            } else {
                Ordering::Less
            };
            if y_ord == slope_ord {
                break;
            }
        }
        if x >= x_hi {
            break;
        }
        x = next_up_f64(x).min(x_hi);
    }
    x
}

struct HypSweepState<'a> {
    edges: &'a [PoincareEdge],
    arcs: &'a [PoincareArc],
    recorded: PairSet,
    scheduled: PairSet,
    pairs: Vec<CrossingPair>,
}

impl<'a> HypSweepState<'a> {
    fn record_edge_pair(&mut self, e1: usize, e2: usize, angle_rad: Option<f64>, cos_sq: f64) {
        if e1 == e2 {
            return;
        }
        let (ea, eb) = if e1 < e2 { (e1, e2) } else { (e2, e1) };
        if self.recorded.insert(pack_pair(ea, eb)) {
            let edge_a = &self.edges[ea];
            let edge_b = &self.edges[eb];
            self.pairs.push(CrossingPair {
                edge_a: ea,
                edge_b: eb,
                u1: edge_a.u,
                v1: edge_a.v,
                u2: edge_b.u,
                v2: edge_b.v,
                angle_rad,
                cos_sq,
            });
        }
    }

    fn check_arc_pair(
        &mut self,
        a1_idx: usize,
        a2_idx: usize,
        x_evt: f64,
        events: &mut BinaryHeap<Reverse<HypSweepEvent>>,
    ) {
        let a1 = &self.arcs[a1_idx];
        let a2 = &self.arcs[a2_idx];
        if a1.shares_endpoint(a2) {
            return;
        }
        let x_lo = a1.x1.max(a2.x1);
        let x_hi = a1.x2.min(a2.x2);
        if x_lo > x_hi {
            return;
        }
        let e1 = &self.edges[a1.edge_id];
        let e2 = &self.edges[a2.edge_id];
        let Some((xi, yi, angle_rad, cos_sq)) = mobius_cross_and_angle(e1.p, e1.q, e2.p, e2.q)
        else {
            return;
        };
        if xi < x_lo - 1e-12 || xi > x_hi + 1e-12 {
            return;
        }
        if !same_branch(a1, yi) || !same_branch(a2, yi) {
            return;
        }
        let x_clamped = xi.clamp(x_lo, x_hi);
        let x_int = refine_xi_ceil(a1, a2, x_clamped, x_hi);
        if x_int > x_evt {
            let (p, q) = if a1_idx < a2_idx {
                (a1_idx, a2_idx)
            } else {
                (a2_idx, a1_idx)
            };
            if self.scheduled.insert(pack_pair(p, q)) {
                events.push(Reverse(HypSweepEvent {
                    x: x_int,
                    kind: HypEventKind::Intersection { a1: p, a2: q },
                }));
            }
        } else {
            self.record_edge_pair(a1.edge_id, a2.edge_id, angle_rad, cos_sq);
        }
    }
}

pub(super) fn sweep_poincare_arcs(
    edges: &[PoincareEdge],
    arcs: &[PoincareArc],
) -> Vec<CrossingPair> {
    let mut state = HypSweepState {
        edges,
        arcs,
        recorded: PairSet::default(),
        scheduled: PairSet::default(),
        pairs: Vec::new(),
    };
    if arcs.len() < 2 {
        return state.pairs;
    }

    let mut vert_indices = Vec::new();
    let mut non_vert_count = 0usize;
    for a in arcs {
        if a.is_vertical {
            vert_indices.push(a.id);
        } else {
            non_vert_count += 1;
        }
    }

    // 1. Vertical-vs-vertical diameter crossings sharing exact x1.
    if vert_indices.len() >= 2 {
        vert_indices.sort_unstable_by(|&a, &b| {
            arcs[a]
                .x1
                .total_cmp(&arcs[b].x1)
                .then_with(|| arcs[a].y1.total_cmp(&arcs[b].y1))
                .then_with(|| arcs[a].y2.total_cmp(&arcs[b].y2))
                .then_with(|| a.cmp(&b))
        });
        let mut i = 0;
        let mut active_y: Vec<usize> = Vec::new();
        while i < vert_indices.len() {
            let x_cur = arcs[vert_indices[i]].x1;
            let mut j = i;
            while j < vert_indices.len() && arcs[vert_indices[j]].x1 == x_cur {
                j += 1;
            }
            if j - i >= 2 {
                active_y.clear();
                for &v_id in &vert_indices[i..j] {
                    let s_cur = &arcs[v_id];
                    active_y.retain(|&prev_id| arcs[prev_id].y2 >= s_cur.y1);
                    for &prev_id in &active_y {
                        let s_prev = &arcs[prev_id];
                        if !s_cur.shares_endpoint(s_prev) {
                            let e1 = &edges[s_cur.edge_id];
                            let e2 = &edges[s_prev.edge_id];
                            if let Some((_, _, ang, csq)) =
                                mobius_cross_and_angle(e1.p, e1.q, e2.p, e2.q)
                            {
                                state.record_edge_pair(s_cur.edge_id, s_prev.edge_id, ang, csq);
                            }
                        }
                    }
                    active_y.push(v_id);
                }
            }
            i = j;
        }
    }

    if non_vert_count == 0 {
        return state.pairs;
    }

    // 2. X-sweep over non-vertical Poincaré geodesic sub-arcs + vertical queries.
    let mut events: BinaryHeap<Reverse<HypSweepEvent>> =
        BinaryHeap::with_capacity(non_vert_count * 2 + vert_indices.len());
    for a in arcs {
        if a.is_vertical {
            continue;
        }
        events.push(Reverse(HypSweepEvent {
            x: a.x1,
            kind: HypEventKind::Start { arc: a.id },
        }));
        events.push(Reverse(HypSweepEvent {
            x: a.x2,
            kind: HypEventKind::End { arc: a.id },
        }));
    }
    for &v_idx in &vert_indices {
        events.push(Reverse(HypSweepEvent {
            x: arcs[v_idx].x1,
            kind: HypEventKind::Vertical { arc: v_idx },
        }));
    }

    let mut tree = ActiveArcTree::new(arcs.len());
    let mut started_batch = Vec::<usize>::new();
    let mut vert_batch = Vec::<usize>::new();
    let mut end_batch = Vec::<usize>::new();
    let mut touched = Vec::<usize>::new();

    while let Some(Reverse(first)) = events.peek().copied() {
        let x_evt = first.x;
        started_batch.clear();
        vert_batch.clear();
        end_batch.clear();
        touched.clear();

        while let Some(Reverse(ev)) = events.peek().copied() {
            if ev.x != x_evt {
                break;
            }
            events.pop();
            match ev.kind {
                HypEventKind::Intersection { a1, a2 } => {
                    if !arcs[a1].shares_endpoint(&arcs[a2]) {
                        let e1 = &edges[arcs[a1].edge_id];
                        let e2 = &edges[arcs[a2].edge_id];
                        if let Some((_, _, ang, csq)) =
                            mobius_cross_and_angle(e1.p, e1.q, e2.p, e2.q)
                        {
                            state.record_edge_pair(arcs[a1].edge_id, arcs[a2].edge_id, ang, csq);
                        }
                    }
                    if tree.is_active(a1) {
                        touched.push(a1);
                    }
                    if tree.is_active(a2) {
                        touched.push(a2);
                    }
                }
                HypEventKind::Start { arc } => started_batch.push(arc),
                HypEventKind::Vertical { arc } => vert_batch.push(arc),
                HypEventKind::End { arc } => end_batch.push(arc),
            }
        }

        for &arc in &started_batch {
            tree.insert(arc, x_evt, arcs);
            touched.push(arc);
        }

        if !touched.is_empty() {
            reorder_and_check_touched(&touched, x_evt, arcs, &mut tree, &mut events, &mut state);
        }

        for &v_idx in &vert_batch {
            let va = &arcs[v_idx];
            let lo = va.y1 - 1e-12;
            let hi = va.y2 + 1e-12;
            if let Some(mut cur) = tree.lower_bound_y(lo, x_evt, arcs) {
                while let Some(prev) = tree.prev_arc(cur) {
                    if arcs[prev].y_at_dd(x_evt).to_f64() < lo {
                        break;
                    }
                    cur = prev;
                }
                loop {
                    let s_cur = &arcs[cur];
                    if s_cur.y_at_dd(x_evt).to_f64() > hi {
                        break;
                    }
                    if !va.shares_endpoint(s_cur) {
                        let e1 = &edges[va.edge_id];
                        let e2 = &edges[s_cur.edge_id];
                        if let Some((xi, yi, ang, csq)) =
                            mobius_cross_and_angle(e1.p, e1.q, e2.p, e2.q)
                            && xi >= s_cur.x1 - 1e-12
                            && xi <= s_cur.x2 + 1e-12
                            && same_branch(s_cur, yi)
                        {
                            state.record_edge_pair(va.edge_id, s_cur.edge_id, ang, csq);
                        }
                    }
                    let Some(nx) = tree.next_arc(cur) else {
                        break;
                    };
                    cur = nx;
                }
            }
        }

        touched.clear();
        for &arc in &end_batch {
            if !tree.is_active(arc) {
                continue;
            }
            let y_arc = arcs[arc].y_at_dd(x_evt);
            let mut pv = tree.prev_arc(arc);
            while let Some(p) = pv {
                state.check_arc_pair(p, arc, x_evt, &mut events);
                if dd_sub(arcs[p].y_at_dd(x_evt), y_arc).hi.abs() > 1e-14 {
                    break;
                }
                pv = tree.prev_arc(p);
            }
            let mut nx = tree.next_arc(arc);
            while let Some(n) = nx {
                state.check_arc_pair(arc, n, x_evt, &mut events);
                if dd_sub(arcs[n].y_at_dd(x_evt), y_arc).hi.abs() > 1e-14 {
                    break;
                }
                nx = tree.next_arc(n);
            }
        }
        for &arc in &end_batch {
            let (prev, next) = tree.remove_by_arc(arc);
            if let (Some(p), Some(n)) = (prev, next) {
                state.check_arc_pair(p, n, x_evt, &mut events);
                touched.push(p);
                touched.push(n);
            }
        }
        if !touched.is_empty() {
            reorder_and_check_touched(&touched, x_evt, arcs, &mut tree, &mut events, &mut state);
        }
    }

    state.pairs.sort_unstable_by(|a, b| {
        a.edge_a
            .cmp(&b.edge_a)
            .then_with(|| a.edge_b.cmp(&b.edge_b))
    });
    state.pairs
}

fn reorder_and_check_touched(
    touched: &[usize],
    x_evt: f64,
    arcs: &[PoincareArc],
    tree: &mut ActiveArcTree,
    events: &mut BinaryHeap<Reverse<HypSweepEvent>>,
    state: &mut HypSweepState<'_>,
) {
    // Restore exact post-x_evt ordering around touched arcs, then probe immediate and co-located neighbors.
    let max_passes = touched.len().clamp(1, 16);
    for _ in 0..max_passes {
        let mut moved = false;
        for &arc in touched {
            if !tree.is_active(arc) {
                continue;
            }
            while let Some(nx) = tree.next_arc(arc) {
                if cmp_arcs_post_x(&arcs[arc], &arcs[nx], x_evt) != Ordering::Greater {
                    break;
                }
                tree.swap_adjacent_arcs(arc, nx);
                moved = true;
            }
            while let Some(pv) = tree.prev_arc(arc) {
                if cmp_arcs_post_x(&arcs[pv], &arcs[arc], x_evt) != Ordering::Greater {
                    break;
                }
                tree.swap_adjacent_arcs(pv, arc);
                moved = true;
            }
        }
        if !moved {
            break;
        }
    }

    for &arc in touched {
        if !tree.is_active(arc) {
            continue;
        }
        let y_arc = arcs[arc].y_at_dd(x_evt);
        let mut pv = tree.prev_arc(arc);
        let mut steps = 0usize;
        while let Some(p) = pv {
            state.check_arc_pair(p, arc, x_evt, events);
            let dy = dd_sub(arcs[p].y_at_dd(x_evt), y_arc).hi.abs();
            if dy > 1e-14 && steps > 0 {
                break;
            }
            if dy > 1e-14 {
                break;
            }
            steps += 1;
            pv = tree.prev_arc(p);
        }
        let mut nx = tree.next_arc(arc);
        steps = 0;
        while let Some(n) = nx {
            state.check_arc_pair(arc, n, x_evt, events);
            let dy = dd_sub(arcs[n].y_at_dd(x_evt), y_arc).hi.abs();
            if dy > 1e-14 && steps > 0 {
                break;
            }
            if dy > 1e-14 {
                break;
            }
            steps += 1;
            nx = tree.next_arc(n);
        }
    }
}

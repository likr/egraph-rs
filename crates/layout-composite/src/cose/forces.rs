//! Border ray clipping, CoSE spring/repulsion/gravity forces, and top-down cart propagation.

use egraph_core::Scalar;

use crate::compound::{CompoundHierarchy, CompoundRect};

use super::config::CoseRepulsionBackend;

#[derive(Debug, Clone, Copy)]
pub(crate) struct CoseForceParams {
    pub(crate) ideal_edge_length: f64,
    pub(crate) edge_elasticity: f64,
    pub(crate) repulsion_strength: f64,
    pub(crate) repulsion_range: f64,
    pub(crate) gravity_strength: f64,
    pub(crate) compound_gravity_strength: f64,
}

#[derive(Debug, Clone)]
pub(crate) struct CoseScratch {
    pub(crate) fx: Vec<f64>,
    pub(crate) fy: Vec<f64>,
    pub(crate) disp_x: Vec<f64>,
    pub(crate) disp_y: Vec<f64>,
    pub(crate) sibs: Vec<u32>,
    pub(crate) cells: Vec<(i64, i64, u32)>,
    pub(crate) buckets: Vec<(i64, i64, usize, usize)>,
    pub(crate) oversized: Vec<u32>,
}

impl CoseScratch {
    pub(crate) fn new(n: usize) -> Self {
        Self {
            fx: vec![0.0; n],
            fy: vec![0.0; n],
            disp_x: vec![0.0; n],
            disp_y: vec![0.0; n],
            sibs: Vec::new(),
            cells: Vec::new(),
            buckets: Vec::new(),
            oversized: Vec::new(),
        }
    }
}

#[inline]
fn clip_fraction(dx: f64, dy: f64, hw: f64, hh: f64) -> f64 {
    let tx = if dx.abs() > 1e-12 {
        hw / dx.abs()
    } else {
        f64::INFINITY
    };
    let ty = if dy.abs() > 1e-12 {
        hh / dy.abs()
    } else {
        f64::INFINITY
    };
    tx.min(ty).min(1.0)
}

/// Computes unit direction `(ux, uy)` from `u` to `v` and clamped border-to-border distance
/// `d_eff >= d_min` between two axis-aligned rectangles, guarding against overlap sign inversion
/// and zero-area rectangles.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn clip_ray_to_rect<S: Scalar>(
    ru: &CompoundRect<S>,
    rv: &CompoundRect<S>,
    u_idx: u32,
    v_idx: u32,
    d_min: f64,
) -> (f64, f64, f64) {
    let dx = rv.center_x().to_f64() - ru.center_x().to_f64();
    let dy = rv.center_y().to_f64() - ru.center_y().to_f64();
    let dist_c = dx.hypot(dy);
    if dist_c <= 1e-12 {
        let (ux, uy) = if u_idx < v_idx {
            (1.0, 0.0)
        } else {
            (-1.0, 0.0)
        };
        return (ux, uy, d_min);
    }

    let ux = dx / dist_c;
    let uy = dy / dist_c;
    let hw_u = 0.5 * ru.width().to_f64();
    let hh_u = 0.5 * ru.height().to_f64();
    let hw_v = 0.5 * rv.width().to_f64();
    let hh_v = 0.5 * rv.height().to_f64();

    if dx.abs() < hw_u + hw_v && dy.abs() < hh_u + hh_v {
        return (ux, uy, d_min);
    }

    let tu = clip_fraction(dx, dy, hw_u, hh_u);
    let tv = clip_fraction(dx, dy, hw_v, hh_v);
    let remain = (1.0 - tu - tv).max(0.0);
    let d_clip = remain * dist_c;
    (ux, uy, d_clip.max(d_min))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn accumulate_cose_forces<S: Scalar>(
    edges: &[(u32, u32)],
    edge_ideal_lengths: &[f64],
    hierarchy: &CompoundHierarchy,
    rects: &[CompoundRect<S>],
    active: Option<&[bool]>,
    params: &CoseForceParams,
    backend: CoseRepulsionBackend,
    enable_gravity: bool,
    scratch: &mut CoseScratch,
) {
    scratch.fx.fill(0.0);
    scratch.fy.fill(0.0);

    let d_min = (params.ideal_edge_length * 0.01).clamp(1e-6, 1.0);

    // 1. Border-clipped spring forces (Doğrusöz 2009, Eq. 1).
    let inv_eta = 1.0 / params.edge_elasticity;
    for (idx, &(u, v)) in edges.iter().enumerate() {
        let ui = u as usize;
        let vi = v as usize;
        if let Some(mask) = active
            && (!mask[ui] || !mask[vi])
        {
            continue;
        }
        let (ux, uy, d) = clip_ray_to_rect(&rects[ui], &rects[vi], u, v, d_min);
        let diff = d - edge_ideal_lengths[idx];
        let mag = diff.signum() * (diff * diff) * inv_eta;
        let dfx = mag * ux;
        let dfy = mag * uy;
        scratch.fx[ui] += dfx;
        scratch.fy[ui] += dfy;
        scratch.fx[vi] -= dfx;
        scratch.fy[vi] -= dfy;
    }

    // 2. Intra-graph range-limited sibling repulsion (Doğrusöz 2009, Eq. 2).
    if params.repulsion_strength > 0.0 {
        accumulate_owner_repulsion(
            hierarchy.children(None),
            rects,
            active,
            params,
            backend,
            d_min,
            scratch,
        );
        for &p in hierarchy.non_empty_compounds_post_order() {
            accumulate_owner_repulsion(
                hierarchy.children(Some(p)),
                rects,
                active,
                params,
                backend,
                d_min,
                scratch,
            );
        }
    }

    // 3. Dynamic per-owner fixed-magnitude gravity toward owner bounding rect center.
    if enable_gravity {
        if params.gravity_strength > 0.0 {
            apply_owner_gravity(
                hierarchy.children(None),
                rects,
                active,
                params.gravity_strength,
                &mut scratch.fx,
                &mut scratch.fy,
            );
        }
        if params.compound_gravity_strength > 0.0 {
            for &p in hierarchy.non_empty_compounds_post_order() {
                apply_owner_gravity(
                    hierarchy.children(Some(p)),
                    rects,
                    active,
                    params.compound_gravity_strength,
                    &mut scratch.fx,
                    &mut scratch.fy,
                );
            }
        }
    }
}

#[inline]
fn apply_repulsion_pair<S: Scalar>(
    u: u32,
    v: u32,
    rects: &[CompoundRect<S>],
    params: &CoseForceParams,
    d_min: f64,
    fx: &mut [f64],
    fy: &mut [f64],
) {
    let ui = u as usize;
    let vi = v as usize;
    let (ux, uy, d) = clip_ray_to_rect(&rects[ui], &rects[vi], u, v, d_min);
    if d >= params.repulsion_range {
        return;
    }
    let mag = params.repulsion_strength / (d * d);
    let dfx = mag * ux;
    let dfy = mag * uy;
    fx[ui] -= dfx;
    fy[ui] -= dfy;
    fx[vi] += dfx;
    fy[vi] += dfy;
}

fn accumulate_owner_repulsion<S: Scalar>(
    children: &[u32],
    rects: &[CompoundRect<S>],
    active: Option<&[bool]>,
    params: &CoseForceParams,
    backend: CoseRepulsionBackend,
    d_min: f64,
    scratch: &mut CoseScratch,
) {
    scratch.sibs.clear();
    if let Some(mask) = active {
        for &c in children {
            if mask[c as usize] {
                scratch.sibs.push(c);
            }
        }
    } else {
        scratch.sibs.extend_from_slice(children);
    }

    let m = scratch.sibs.len();
    if m < 2 {
        return;
    }

    let r_rep = params.repulsion_range;

    if backend == CoseRepulsionBackend::Exact || m <= 32 {
        for i in 0..m {
            let u = scratch.sibs[i];
            for j in (i + 1)..m {
                let v = scratch.sibs[j];
                apply_repulsion_pair(u, v, rects, params, d_min, &mut scratch.fx, &mut scratch.fy);
            }
        }
        return;
    }

    // Spatial cell grid: cell_size = 2 * R_rep ensures any pair with hw, hh <= 0.5 * R_rep
    // and border distance < R_rep lies within adjacent cells (|dx_cell| <= 1, |dy_cell| <= 1).
    let cell_size = (2.0 * r_rep).max(1e-6);
    let max_half = 0.5 * r_rep;
    scratch.cells.clear();
    scratch.buckets.clear();
    scratch.oversized.clear();

    for &u in &scratch.sibs {
        let r = &rects[u as usize];
        let cx_f = r.center_x().to_f64();
        let cy_f = r.center_y().to_f64();
        let hw = 0.5 * r.width().to_f64();
        let hh = 0.5 * r.height().to_f64();
        let gx = (cx_f / cell_size).floor();
        let gy = (cy_f / cell_size).floor();
        if hw > max_half || hh > max_half || gx.abs() > 1e12 || gy.abs() > 1e12 {
            scratch.oversized.push(u);
        } else {
            scratch.cells.push((gx as i64, gy as i64, u));
        }
    }

    scratch.cells.sort_unstable();
    let len = scratch.cells.len();
    let mut start = 0usize;
    while start < len {
        let (cx, cy, _) = scratch.cells[start];
        let mut end = start + 1;
        while end < len && scratch.cells[end].0 == cx && scratch.cells[end].1 == cy {
            end += 1;
        }
        scratch.buckets.push((cx, cy, start, end));
        start = end;
    }

    const FORWARD_OFFSETS: [(i64, i64); 4] = [(0, 1), (1, -1), (1, 0), (1, 1)];
    for &(cx, cy, b_start, b_end) in &scratch.buckets {
        for i in b_start..b_end {
            let u = scratch.cells[i].2;
            for j in (i + 1)..b_end {
                let v = scratch.cells[j].2;
                apply_repulsion_pair(u, v, rects, params, d_min, &mut scratch.fx, &mut scratch.fy);
            }
        }
        for (dx, dy) in FORWARD_OFFSETS {
            let nx = cx + dx;
            let ny = cy + dy;
            if let Ok(nb_idx) = scratch
                .buckets
                .binary_search_by_key(&(nx, ny), |&(bx, by, _, _)| (bx, by))
            {
                let (_, _, n_start, n_end) = scratch.buckets[nb_idx];
                for i in b_start..b_end {
                    let u = scratch.cells[i].2;
                    for j in n_start..n_end {
                        let v = scratch.cells[j].2;
                        apply_repulsion_pair(
                            u,
                            v,
                            rects,
                            params,
                            d_min,
                            &mut scratch.fx,
                            &mut scratch.fy,
                        );
                    }
                }
            }
        }
    }

    for (oi, &u) in scratch.oversized.iter().enumerate() {
        for &(_, _, v) in &scratch.cells {
            apply_repulsion_pair(u, v, rects, params, d_min, &mut scratch.fx, &mut scratch.fy);
        }
        for &v in &scratch.oversized[oi + 1..] {
            apply_repulsion_pair(u, v, rects, params, d_min, &mut scratch.fx, &mut scratch.fy);
        }
    }
}

fn apply_owner_gravity<S: Scalar>(
    children: &[u32],
    rects: &[CompoundRect<S>],
    active: Option<&[bool]>,
    strength: f64,
    fx: &mut [f64],
    fy: &mut [f64],
) {
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut count = 0usize;

    for &c in children {
        let ci = c as usize;
        if let Some(mask) = active
            && !mask[ci]
        {
            continue;
        }
        let r = &rects[ci];
        let cx = r.center_x().to_f64();
        let cy = r.center_y().to_f64();
        let hw = 0.5 * r.width().to_f64();
        let hh = 0.5 * r.height().to_f64();
        min_x = min_x.min(cx - hw);
        max_x = max_x.max(cx + hw);
        min_y = min_y.min(cy - hh);
        max_y = max_y.max(cy + hh);
        count += 1;
    }

    if count < 2 {
        return;
    }

    let gx = 0.5 * (min_x + max_x);
    let gy = 0.5 * (min_y + max_y);

    for &c in children {
        let ci = c as usize;
        if let Some(mask) = active
            && !mask[ci]
        {
            continue;
        }
        let r = &rects[ci];
        let dx = gx - r.center_x().to_f64();
        let dy = gy - r.center_y().to_f64();
        let dist = dx.hypot(dy);
        if dist > 1e-9 {
            fx[ci] += strength * (dx / dist);
            fy[ci] += strength * (dy / dist);
        }
    }
}

/// Computes clamped per-node displacements from accumulated forces and propagates compound-cart
/// translations top-down in pre-order. Returns the maximum effective displacement magnitude.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_and_propagate_displacements(
    hierarchy: &CompoundHierarchy,
    active: Option<&[bool]>,
    temperature: f64,
    initial_temperature: f64,
    max_displacement: f64,
    scratch: &mut CoseScratch,
) -> f64 {
    let n = hierarchy.num_nodes();
    let scale = temperature / initial_temperature.max(1e-12);
    let limit = max_displacement.min(temperature).max(0.0);

    for i in 0..n {
        if let Some(mask) = active
            && !mask[i]
        {
            scratch.disp_x[i] = 0.0;
            scratch.disp_y[i] = 0.0;
            continue;
        }
        let mut dx = scratch.fx[i] * scale;
        let mut dy = scratch.fy[i] * scale;
        let norm = dx.hypot(dy);
        if norm > limit && norm > 0.0 {
            let s = limit / norm;
            dx *= s;
            dy *= s;
        }
        scratch.disp_x[i] = dx;
        scratch.disp_y[i] = dy;
    }

    // Top-down compound-cart propagation in pre-order: parent translation shifts all descendants.
    let parents = hierarchy.parents();
    let mut max_disp = 0.0_f64;
    for &u in hierarchy.pre_order() {
        let ui = u as usize;
        if let Some(mask) = active
            && !mask[ui]
        {
            continue;
        }
        if let Some(p) = parents[ui] {
            let pi = p as usize;
            scratch.disp_x[ui] += scratch.disp_x[pi];
            scratch.disp_y[ui] += scratch.disp_y[pi];
        }
        if hierarchy.children(Some(u)).is_empty() {
            let d = scratch.disp_x[ui].hypot(scratch.disp_y[ui]);
            if d > max_disp {
                max_disp = d;
            }
        }
    }
    max_disp
}

pub(crate) fn build_cose_edge_list<W>(
    graph: &egraph_core::Graph<W>,
    hierarchy: &CompoundHierarchy,
    ideal_edge_length: f64,
    nesting_factor: f64,
) -> (Vec<(u32, u32)>, Vec<f64>) {
    let edges = graph.canonical_undirected_edges();
    let parents = hierarchy.parents();
    let mut ideal_lengths = Vec::with_capacity(edges.len());
    for &(u, v) in &edges {
        let ui = u as usize;
        let vi = v as usize;
        let len = if parents[ui] == parents[vi] {
            ideal_edge_length
        } else {
            let d_sum = (hierarchy.depth(u) + hierarchy.depth(v)) as f64;
            ideal_edge_length + d_sum * nesting_factor
        };
        ideal_lengths.push(len);
    }
    (edges, ideal_lengths)
}

//! Cascade reflection/WCC helpers and meta-node DAG constraint enforcement for `fCoSE`.

use std::collections::VecDeque;

use egraph_core::{CoreError, CoreResult};

use super::super::constraints::{AxisDag, CompiledConstraints};

pub(super) fn translate_to_single_fixed(
    fixed_node: (u32, f64, f64),
    simple_mask: &[bool],
    x: &mut [f64],
    y: &mut [f64],
) {
    let (u, fx, fy) = fixed_node;
    let dx = fx - x[u as usize];
    let dy = fy - y[u as usize];
    for i in 0..x.len() {
        if simple_mask[i] {
            x[i] += dx;
            y[i] += dy;
        }
    }
}

pub(super) fn reflect_axes_if_majority_inverted(
    compiled: &CompiledConstraints,
    simple_mask: &[bool],
    x: &mut [f64],
    y: &mut [f64],
) {
    if !compiled.rel_h.is_empty() {
        let inv = compiled
            .rel_h
            .iter()
            .filter(|&&(u, v, _)| x[v as usize] < x[u as usize])
            .count();
        if inv * 2 > compiled.rel_h.len() {
            reflect_1d(simple_mask, x);
        }
    }
    if !compiled.rel_v.is_empty() {
        let inv = compiled
            .rel_v
            .iter()
            .filter(|&&(u, v, _)| y[v as usize] < y[u as usize])
            .count();
        if inv * 2 > compiled.rel_v.len() {
            reflect_1d(simple_mask, y);
        }
    }
}

fn reflect_1d(simple_mask: &[bool], coords: &mut [f64]) {
    let mut sum = 0.0_f64;
    let mut cnt = 0usize;
    for (i, &c) in coords.iter().enumerate() {
        if simple_mask[i] {
            sum += c;
            cnt += 1;
        }
    }
    if cnt == 0 {
        return;
    }
    let two_mean = 2.0 * (sum / (cnt as f64));
    for (i, c) in coords.iter_mut().enumerate() {
        if simple_mask[i] {
            *c = two_mean - *c;
        }
    }
}

pub(super) fn largest_relative_wcc(n: usize, compiled: &CompiledConstraints) -> (Vec<u32>, usize) {
    let mut in_d = vec![false; n];
    let mut adj = vec![Vec::<u32>::new(); n];
    for &(u, v, _) in compiled.rel_h.iter().chain(compiled.rel_v.iter()) {
        in_d[u as usize] = true;
        in_d[v as usize] = true;
        adj[u as usize].push(v);
        adj[v as usize].push(u);
    }

    let total_d_nodes = in_d.iter().filter(|&&b| b).count();
    let mut visited = vec![false; n];
    let mut queue = VecDeque::new();
    let mut best = Vec::new();

    for start in 0..n {
        if !in_d[start] || visited[start] {
            continue;
        }
        visited[start] = true;
        queue.push_back(start as u32);
        let mut comp = Vec::new();
        while let Some(u) = queue.pop_front() {
            comp.push(u);
            for &v in &adj[u as usize] {
                if !visited[v as usize] {
                    visited[v as usize] = true;
                    queue.push_back(v);
                }
            }
        }
        if comp.len() > best.len() {
            best = comp;
        }
    }
    best.sort_unstable();
    (best, total_d_nodes)
}

pub(super) fn longest_path_targets_for_wcc(
    comp_nodes: &[u32],
    compiled: &CompiledConstraints,
    x: &[f64],
    y: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let n = x.len();
    let mut in_comp = vec![false; n];
    for &u in comp_nodes {
        in_comp[u as usize] = true;
    }

    let mut tx = x.to_vec();
    let mut ty = y.to_vec();

    assign_longest_path_1d(comp_nodes, &in_comp, &compiled.rel_h, &mut tx);
    assign_longest_path_1d(comp_nodes, &in_comp, &compiled.rel_v, &mut ty);

    (tx, ty)
}

fn assign_longest_path_1d(
    comp_nodes: &[u32],
    in_comp: &[bool],
    edges: &[(u32, u32, f64)],
    out: &mut [f64],
) {
    let n = out.len();
    let mut has_edge = vec![false; n];
    let mut succs = vec![Vec::<(u32, f64)>::new(); n];
    let mut in_deg = vec![0usize; n];
    for &(u, v, gap) in edges {
        if in_comp[u as usize] && in_comp[v as usize] {
            has_edge[u as usize] = true;
            has_edge[v as usize] = true;
            succs[u as usize].push((v, gap));
            in_deg[v as usize] += 1;
        }
    }

    let mut queue = VecDeque::new();
    let mut lp = vec![0.0_f64; n];
    for &u in comp_nodes {
        let ui = u as usize;
        if has_edge[ui] && in_deg[ui] == 0 {
            queue.push_back(u);
        }
    }

    while let Some(u) = queue.pop_front() {
        let ui = u as usize;
        for &(v, gap) in &succs[ui] {
            let vi = v as usize;
            let cand = lp[ui] + gap;
            if cand > lp[vi] {
                lp[vi] = cand;
            }
            in_deg[vi] -= 1;
            if in_deg[vi] == 0 {
                queue.push_back(v);
            }
        }
    }

    let mut sum = 0.0_f64;
    let mut cnt = 0usize;
    for &u in comp_nodes {
        let ui = u as usize;
        if has_edge[ui] {
            sum += lp[ui];
            cnt += 1;
        }
    }
    if cnt > 0 {
        let mean_lp = sum / (cnt as f64);
        let mean_orig = comp_nodes
            .iter()
            .filter(|&&u| has_edge[u as usize])
            .map(|&u| out[u as usize])
            .sum::<f64>()
            / (cnt as f64);
        for &u in comp_nodes {
            let ui = u as usize;
            if has_edge[ui] {
                out[ui] = (lp[ui] - mean_lp) + mean_orig;
            }
        }
    }
}

pub(super) fn enforce_constraints(
    compiled: &CompiledConstraints,
    simple_mask: &[bool],
    x: &mut [f64],
    y: &mut [f64],
) -> CoreResult<()> {
    // 1. Global shift average for fixed nodes (Balcı 2022, §4.2.3).
    if !compiled.fixed.is_empty() {
        let k = compiled.fixed.len() as f64;
        let mut sum_dx = 0.0_f64;
        let mut sum_dy = 0.0_f64;
        for &(u, fx, fy) in &compiled.fixed {
            sum_dx += fx - x[u as usize];
            sum_dy += fy - y[u as usize];
        }
        let dx = sum_dx / k;
        let dy = sum_dy / k;
        for i in 0..x.len() {
            if simple_mask[i] && !compiled.is_fixed[i] {
                x[i] += dx;
                y[i] += dy;
            }
        }
        for &(u, fx, fy) in &compiled.fixed {
            x[u as usize] = fx;
            y[u as usize] = fy;
        }
    }

    // 2. EnforceAlign + EnforceAux on D^h then D^v.
    enforce_axis_dag(&compiled.dag_h, x);
    enforce_axis_dag(&compiled.dag_v, y);

    for &(u, fx, fy) in &compiled.fixed {
        x[u as usize] = fx;
        y[u as usize] = fy;
    }

    for i in 0..x.len() {
        if !x[i].is_finite() || !y[i].is_finite() {
            return Err(CoreError::numerical_breakdown(
                "fCoSE constraint enforcement produced non-finite coordinates",
            ));
        }
    }
    Ok(())
}

fn enforce_axis_dag(dag: &AxisDag, coords: &mut [f64]) {
    if dag.active_topo_order.is_empty() {
        return;
    }
    let mut m_coord = vec![0.0_f64; dag.num_meta];
    enforce_axis_dag_with_buf(dag, coords, &mut m_coord);
}

pub(super) fn enforce_axis_dag_with_buf(dag: &AxisDag, coords: &mut [f64], m_coord: &mut [f64]) {
    if dag.active_topo_order.is_empty() {
        return;
    }

    for &m in &dag.active_topo_order {
        let mi = m as usize;
        if let Some(fx) = dag.fixed_coord[mi] {
            m_coord[mi] = fx;
        } else {
            let mem = &dag.members[mi];
            let sum: f64 = mem.iter().map(|&u| coords[u as usize]).sum();
            m_coord[mi] = sum / (mem.len() as f64);
        }
    }

    for _pass in 0..5 {
        let mut changed = false;
        for &m in &dag.active_topo_order {
            let mi = m as usize;
            if dag.fixed_coord[mi].is_some() {
                continue;
            }
            let mut val = m_coord[mi];
            for &(pred, gap) in &dag.preds[mi] {
                let req = m_coord[pred as usize] + gap;
                if req > val {
                    val = req;
                }
            }
            if (val - m_coord[mi]).abs() > 1e-13 {
                m_coord[mi] = val;
                changed = true;
            }
        }
        for &m in dag.active_topo_order.iter().rev() {
            let mi = m as usize;
            if dag.fixed_coord[mi].is_some() {
                continue;
            }
            let mut val = m_coord[mi];
            for &(succ, gap) in &dag.succs[mi] {
                let max_allowed = m_coord[succ as usize] - gap;
                if max_allowed < val {
                    val = max_allowed;
                }
            }
            if (val - m_coord[mi]).abs() > 1e-13 {
                m_coord[mi] = val;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    for &m in &dag.active_topo_order {
        let mi = m as usize;
        let val = m_coord[mi];
        for &u in &dag.members[mi] {
            coords[u as usize] = val;
        }
    }
}

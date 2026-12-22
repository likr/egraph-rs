use std::collections::VecDeque;

use egraph_core::{DeterministicRng, Scalar};

use super::GripConfig;
use super::filtration::GripComponent;

pub(super) fn initialize_coarsest_triangle(comp: &mut GripComponent, edge_length: f64) {
    let top_idx = comp.levels.len() - 1;
    let top = &comp.levels[top_idx];
    debug_assert_eq!(top.vertices.len(), 3);
    let a = top.vertices[0];
    let b = top.vertices[1];
    let c = top.vertices[2];

    let d_ab = bfs_pair_distance(a, b, &comp.adj_indptr, &comp.adj_indices) as f64;
    let d_ac = bfs_pair_distance(a, c, &comp.adj_indptr, &comp.adj_indices) as f64;
    let d_bc = bfs_pair_distance(b, c, &comp.adj_indptr, &comp.adj_indices) as f64;

    let l_ab = d_ab * edge_length;
    let l_ac = d_ac * edge_length;
    let l_bc = d_bc * edge_length;

    comp.pos_x[a] = 0.0;
    comp.pos_y[a] = 0.0;
    comp.pos_x[b] = l_ab;
    comp.pos_y[b] = 0.0;

    let denom = 2.0 * l_ab * l_ac;
    let cos_theta = if denom > 1e-18 {
        ((l_ab * l_ab + l_ac * l_ac - l_bc * l_bc) / denom).clamp(-1.0, 1.0)
    } else {
        0.5
    };
    let mut sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
    if sin_theta < 1e-6 {
        // Keep triangle non-collinear when graph distances satisfy exact triangle equality.
        sin_theta = 0.05;
    }
    comp.pos_x[c] = l_ac * cos_theta;
    comp.pos_y[c] = l_ac * sin_theta;

    for &v in &[a, b, c] {
        comp.heat[v] = edge_length / 6.0;
        comp.old_cos[v] = 0.0;
        comp.old_disp_x[v] = 0.0;
        comp.old_disp_y[v] = 0.0;
    }
    comp.level_initialized = true;
}

fn bfs_pair_distance(src: usize, dst: usize, adj_indptr: &[usize], adj_indices: &[usize]) -> usize {
    if src == dst {
        return 0;
    }
    let m = adj_indptr.len() - 1;
    let mut visited = vec![false; m];
    let mut queue = VecDeque::new();
    visited[src] = true;
    queue.push_back((src, 0usize));
    while let Some((u, d)) = queue.pop_front() {
        for &w in &adj_indices[adj_indptr[u]..adj_indptr[u + 1]] {
            if w == dst {
                return d + 1;
            }
            if !visited[w] {
                visited[w] = true;
                queue.push_back((w, d + 1));
            }
        }
    }
    1
}

fn initialize_level_vertices(
    comp: &mut GripComponent,
    level_idx: usize,
    edge_length: f64,
    coincident_sq_factor: f64,
    rng: &mut DeterministicRng,
) {
    let lvl = &comp.levels[level_idx];
    let l_sq = edge_length * edge_length;
    for (idx, &t) in lvl.new_vertices.iter().enumerate() {
        let a_start = lvl.anchor_indptr[idx];
        let a_end = lvl.anchor_indptr[idx + 1];
        let anchors = &lvl.anchor_nodes[a_start..a_end];
        let dists = &lvl.anchor_dists[a_start..a_end];

        let (mut px, mut py) = if anchors.is_empty() {
            (0.0, 0.0)
        } else {
            let mut sx = 0.0;
            let mut sy = 0.0;
            for &anc in anchors {
                sx += comp.pos_x[anc];
                sy += comp.pos_y[anc];
            }
            let inv = 1.0 / (anchors.len() as f64);
            (sx * inv, sy * inv)
        };

        // Add tiny deterministic jitter if the barycenter coincides with an anchor.
        let near_anchor = anchors.iter().any(|&anc| {
            let dx = px - comp.pos_x[anc];
            let dy = py - comp.pos_y[anc];
            dx * dx + dy * dy <= coincident_sq_factor * l_sq
        });
        if near_anchor || anchors.len() <= 1 {
            let angle = rng.next_f64() * std::f64::consts::TAU;
            let mag = 1e-3 * edge_length;
            px += mag * angle.cos();
            py += mag * angle.sin();
        }

        // Three local spring steps against the 3 nearest placed ancestors (Gajer 2002 §4).
        if !anchors.is_empty() {
            for _ in 0..3 {
                let mut fx = 0.0;
                let mut fy = 0.0;
                for (&anc, &dg) in anchors.iter().zip(dists.iter()) {
                    let dx = comp.pos_x[anc] - px;
                    let dy = comp.pos_y[anc] - py;
                    let target_sq = (dg * edge_length).powi(2).max(1e-18);
                    let d_sq = dx * dx + dy * dy;
                    let coeff = d_sq / target_sq - 1.0;
                    fx += coeff * dx;
                    fy += coeff * dy;
                }
                let norm = fx.hypot(fy);
                if norm > 1e-18 {
                    let step = norm.min(0.5 * edge_length) / norm;
                    px += step * fx;
                    py += step * fy;
                }
            }
        }

        comp.pos_x[t] = px;
        comp.pos_y[t] = py;
        comp.heat[t] = edge_length / 6.0;
        comp.old_cos[t] = 0.0;
        comp.old_disp_x[t] = 0.0;
        comp.old_disp_y[t] = 0.0;
    }
    comp.level_initialized = true;
}

pub(super) fn step_grip_component(
    comp: &mut GripComponent,
    config: &GripConfig,
    rng: &mut DeterministicRng,
) {
    if comp.finished {
        return;
    }

    // Advance past empty/zero-round levels cleanly.
    while !comp.finished {
        let lvl_idx = comp.current_level;
        if !comp.level_initialized {
            initialize_level_vertices(
                comp,
                lvl_idx,
                config.edge_length,
                config.coincident_sq_factor,
                rng,
            );
        }
        if comp.round_in_level < comp.levels[lvl_idx].rounds {
            break;
        }
        if comp.current_level == 0 {
            comp.finished = true;
            return;
        }
        comp.current_level -= 1;
        comp.round_in_level = 0;
        comp.level_initialized = false;
    }

    let lvl_idx = comp.current_level;
    let l = config.edge_length;
    let l_sq = l * l;
    let min_sep_sq = config.min_separation_sq_factor * l_sq;
    let coinc_sq = config.coincident_sq_factor * l_sq;
    let rep_scale = config.repulsion_scale;
    let comp_m = comp.pos_x.len().max(1) as f64;
    let mean_deg = (comp.adj_indices.len() as f64) / comp_m;
    let base_rep_weight = rep_scale * (config.local_neighborhood_size as f64);

    {
        let lvl = &comp.levels[lvl_idx];
        for (pos_in_lvl, &v) in lvl.vertices.iter().enumerate() {
            let vx = comp.pos_x[v];
            let vy = comp.pos_y[v];
            let mut fx = 0.0;
            let mut fy = 0.0;

            let n_start = lvl.nbr_indptr[pos_in_lvl];
            let n_end = lvl.nbr_indptr[pos_in_lvl + 1];

            if lvl_idx > 0 {
                // Coarse level: localized Kamada-Kawai force.
                for idx in n_start..n_end {
                    let u = lvl.nbr_nodes[idx];
                    let dg = lvl.nbr_dists[idx];
                    let dx = comp.pos_x[u] - vx;
                    let dy = comp.pos_y[u] - vy;
                    let d_sq = dx * dx + dy * dy;
                    let target_sq = (dg * l).powi(2).max(1e-18);
                    let coeff = d_sq / target_sq - 1.0;
                    fx += coeff * dx;
                    fy += coeff * dy;
                }
            } else {
                // Finest level (i == 0): localized Fruchterman-Reingold force with degree-aligned
                // repulsion scaling s_eff = base_rep_weight * (mean_deg / k_loc).
                let k_loc = (n_end - n_start).max(1) as f64;
                let eff_rep_scale = base_rep_weight * (mean_deg / k_loc);
                for &u in &comp.adj_indices[comp.adj_indptr[v]..comp.adj_indptr[v + 1]] {
                    let dx = comp.pos_x[u] - vx;
                    let dy = comp.pos_y[u] - vy;
                    let d_sq = dx * dx + dy * dy;
                    let coeff = d_sq / l_sq;
                    fx += coeff * dx;
                    fy += coeff * dy;
                }
                for &u in &lvl.nbr_nodes[n_start..n_end] {
                    let dx = vx - comp.pos_x[u];
                    let dy = vy - comp.pos_y[u];
                    let d_sq = dx * dx + dy * dy;
                    if d_sq <= coinc_sq {
                        let angle = rng.next_f64() * std::f64::consts::TAU;
                        let mag = eff_rep_scale * l_sq / min_sep_sq.sqrt();
                        fx += mag * angle.cos();
                        fy += mag * angle.sin();
                    } else {
                        let coeff = (eff_rep_scale * l_sq) / (d_sq + min_sep_sq);
                        fx += coeff * dx;
                        fy += coeff * dy;
                    }
                }
            }

            // Update local temperature with multiplicative cooling and norm-capped step.
            let norm = fx.hypot(fy);
            if norm > 1e-18 {
                let old_x = comp.old_disp_x[v];
                let old_y = comp.old_disp_y[v];
                let old_norm = old_x.hypot(old_y);
                if old_norm > 1e-18 {
                    let cos_val = ((fx * old_x + fy * old_y) / (norm * old_norm)).clamp(-1.0, 1.0);
                    let cool_rate = config.temp_r.min(0.5);
                    comp.heat[v] *= 1.0 + cool_rate * cos_val;
                    comp.old_cos[v] = cos_val;
                }
                comp.heat[v] = comp.heat[v].clamp(1e-6 * l, 2.0 * l);
                let step_len = comp.heat[v].min(norm);
                let step_scale = step_len / norm;
                comp.disp_x[v] = fx * step_scale;
                comp.disp_y[v] = fy * step_scale;
            } else {
                comp.disp_x[v] = 0.0;
                comp.disp_y[v] = 0.0;
            }
        }

        for &v in &lvl.vertices {
            let dx = comp.disp_x[v];
            let dy = comp.disp_y[v];
            comp.pos_x[v] += dx;
            comp.pos_y[v] += dy;
            comp.old_disp_x[v] = dx;
            comp.old_disp_y[v] = dy;
        }
    }

    comp.round_in_level += 1;
    while !comp.finished {
        let cur_idx = comp.current_level;
        if comp.round_in_level < comp.levels[cur_idx].rounds {
            break;
        }
        if cur_idx == 0 {
            comp.finished = true;
            break;
        }
        comp.current_level -= 1;
        comp.round_in_level = 0;
        comp.level_initialized = false;
        initialize_level_vertices(
            comp,
            comp.current_level,
            config.edge_length,
            config.coincident_sq_factor,
            rng,
        );
    }
}

pub(super) fn map_component_into_box<S: Scalar>(
    comp: &GripComponent,
    bounds: [f64; 4],
    treemap_padding: f64,
    out_x: &mut [S],
    out_y: &mut [S],
) {
    let [x_min, x_max, y_min, y_max] = bounds;
    let m = comp.global_nodes.len();
    if m == 0 {
        return;
    }
    let bw = x_max - x_min;
    let bh = y_max - y_min;
    let ix_min = x_min + treemap_padding * bw;
    let ix_max = x_max - treemap_padding * bw;
    let iy_min = y_min + treemap_padding * bh;
    let iy_max = y_max - treemap_padding * bh;
    let cx_box = 0.5 * (ix_min + ix_max);
    let cy_box = 0.5 * (iy_min + iy_max);

    if m == 1 {
        let ui = comp.global_nodes[0] as usize;
        out_x[ui] = S::from_f64(cx_box);
        out_y[ui] = S::from_f64(cy_box);
        return;
    }

    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for i in 0..m {
        min_x = min_x.min(comp.pos_x[i]);
        max_x = max_x.max(comp.pos_x[i]);
        min_y = min_y.min(comp.pos_y[i]);
        max_y = max_y.max(comp.pos_y[i]);
    }

    let span_x = max_x - min_x;
    let span_y = max_y - min_y;
    let pad_w = (ix_max - ix_min).max(0.0);
    let pad_h = (iy_max - iy_min).max(0.0);
    let cx_sub = 0.5 * (min_x + max_x);
    let cy_sub = 0.5 * (min_y + max_y);
    let eps = 1e-12;

    if span_x <= eps && span_y <= eps {
        for &g_u in &comp.global_nodes {
            let ui = g_u as usize;
            out_x[ui] = S::from_f64(cx_box);
            out_y[ui] = S::from_f64(cy_box);
        }
    } else if span_x <= eps {
        let scale = pad_h / span_y;
        for (i, &g_u) in comp.global_nodes.iter().enumerate() {
            let ui = g_u as usize;
            let my = (cy_box + (comp.pos_y[i] - cy_sub) * scale).clamp(iy_min, iy_max);
            out_x[ui] = S::from_f64(cx_box);
            out_y[ui] = S::from_f64(my);
        }
    } else if span_y <= eps {
        let scale = pad_w / span_x;
        for (i, &g_u) in comp.global_nodes.iter().enumerate() {
            let ui = g_u as usize;
            let mx = (cx_box + (comp.pos_x[i] - cx_sub) * scale).clamp(ix_min, ix_max);
            out_x[ui] = S::from_f64(mx);
            out_y[ui] = S::from_f64(cy_box);
        }
    } else {
        let scale = (pad_w / span_x).min(pad_h / span_y);
        for (i, &g_u) in comp.global_nodes.iter().enumerate() {
            let ui = g_u as usize;
            let mx = (cx_box + (comp.pos_x[i] - cx_sub) * scale).clamp(ix_min, ix_max);
            let my = (cy_box + (comp.pos_y[i] - cy_sub) * scale).clamp(iy_min, iy_max);
            out_x[ui] = S::from_f64(mx);
            out_y[ui] = S::from_f64(my);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grip::filtration::{GripLevel, build_grip_component, build_simple_undirected_adj};
    use egraph_core::Graph;

    #[test]
    fn test_t59_multiplicative_cooling_eliminates_period4_limit_cycle() {
        // Two-vertex edge starting at half-length 0.51 (edge length 1.02) that previously
        // trapped additive cooling in a [-31.3%, +5.3%] period-4 limit cycle.
        let cfg = GripConfig::default();
        let mut rng = DeterministicRng::from_seed_u64(42);
        let mut comp = GripComponent {
            global_nodes: vec![0, 1],
            adj_indptr: vec![0, 1, 2],
            adj_indices: vec![1, 0],
            levels: vec![GripLevel {
                vertices: vec![0, 1],
                nbr_indptr: vec![0, 1, 2],
                nbr_nodes: vec![1, 0],
                nbr_dists: vec![1.0, 1.0],
                new_vertices: Vec::new(),
                anchor_indptr: vec![0; 3],
                anchor_nodes: Vec::new(),
                anchor_dists: Vec::new(),
                rounds: 30,
            }],
            pos_x: vec![-0.51, 0.51],
            pos_y: vec![0.0, 0.0],
            disp_x: vec![0.0; 2],
            disp_y: vec![0.0; 2],
            old_disp_x: vec![0.0; 2],
            old_disp_y: vec![0.0; 2],
            old_cos: vec![0.0; 2],
            heat: vec![1.0 / 6.0; 2],
            current_level: 0,
            round_in_level: 0,
            level_initialized: true,
            finished: false,
        };
        for _ in 0..30 {
            step_grip_component(&mut comp, &cfg, &mut rng);
        }
        let len = (comp.pos_x[1] - comp.pos_x[0]).hypot(comp.pos_y[1] - comp.pos_y[0]);
        assert!(
            (len - 1.0).abs() < 5e-3,
            "expected period-4 oscillation eliminated and edge length ~1.0, got {len}"
        );
    }

    #[test]
    fn test_t59_degree_aligned_finest_layer_virial_and_mis_depth() {
        // 6x6 grid (mean_deg ~ 3.33) should preserve finest-layer edge lengths near 1.0
        // rather than shrinking to d^{-1/4} ~ 0.707, and MIS depth <= ceil(log2(diam)) + 1.
        let rows = 6usize;
        let cols = 6usize;
        let n = rows * cols;
        let mut edges = Vec::new();
        for r in 0..rows {
            for c in 0..cols {
                let u = (r * cols + c) as u32;
                if c + 1 < cols {
                    edges.push((u, u + 1));
                }
                if r + 1 < rows {
                    edges.push((u, u + cols as u32));
                }
            }
        }
        let g = Graph::<f64>::from_edges(n, &edges, None, false, false).unwrap();
        let (indptr, indices) = build_simple_undirected_adj(&g);
        let cfg = GripConfig::new().with_rounds_min(15).with_rounds_max(30);
        let mut rng = DeterministicRng::from_seed_u64(42);
        let mut comp =
            build_grip_component((0..n as u32).collect(), &indptr, &indices, &cfg, &mut rng);

        // T59.3: diameter of 6x6 grid is 10 -> ceil(log2(10)) + 1 = 5 levels max.
        assert!(
            comp.levels.len() <= 5,
            "expected MIS depth <= ceil(log2(10))+1 = 5, got {}",
            comp.levels.len()
        );

        while !comp.finished {
            step_grip_component(&mut comp, &cfg, &mut rng);
        }
        let mut sum_len = 0.0_f64;
        for &(u, v) in &edges {
            let ui = u as usize;
            let vi = v as usize;
            sum_len += (comp.pos_x[ui] - comp.pos_x[vi]).hypot(comp.pos_y[ui] - comp.pos_y[vi]);
        }
        let mean_len = sum_len / (edges.len() as f64);
        assert!(
            mean_len > 0.85 && mean_len < 1.15,
            "expected degree-aligned finest-layer mean edge length ~1.0, got {mean_len}"
        );
    }
}

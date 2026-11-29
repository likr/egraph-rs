use egraph_core::{CoreError, CoreResult, CsrGraph, DeterministicRng};
use egraph_linalg::{BfsWorkspace, DijkstraWorkspace, select_maxmin_sp_pivots};

use super::graph_helpers::compute_mssp_dists;

pub(super) fn select_weighted_maxmin_sp_pivots(
    graph: &CsrGraph<f64>,
    num_pivots: usize,
    seed: u64,
    min_degree: usize,
) -> CoreResult<Vec<u32>> {
    let n = graph.num_nodes();
    if n == 0 || num_pivots == 0 {
        return Ok(Vec::new());
    }
    let target = num_pivots.min(n);
    if target == n {
        return Ok((0..n as u32).collect());
    }

    let mut core_count = 0usize;
    let mut non_iso_count = 0usize;
    for u in 0..n {
        let deg = graph.degree(u);
        if deg >= min_degree {
            core_count += 1;
        }
        if deg > 0 {
            non_iso_count += 1;
        }
    }

    let mut rng = DeterministicRng::from_seed_u64(seed);
    let first_pivot = if core_count > 0 {
        let pick = rng.gen_range_usize(core_count);
        (0..n)
            .filter(|&u| graph.degree(u) >= min_degree)
            .nth(pick)
            .ok_or_else(|| CoreError::numerical_breakdown("failed to pick first core pivot"))?
            as u32
    } else if non_iso_count > 0 {
        let pick = rng.gen_range_usize(non_iso_count);
        (0..n)
            .filter(|&u| graph.degree(u) > 0)
            .nth(pick)
            .ok_or_else(|| CoreError::numerical_breakdown("failed to pick first non-iso pivot"))?
            as u32
    } else {
        rng.gen_range_usize(n) as u32
    };

    let mut pivots = Vec::with_capacity(target);
    let mut chosen = vec![false; n];
    let mut min_dist = vec![f64::INFINITY; n];
    let mut dijk_dist = vec![f64::INFINITY; n];
    let mut dijk = DijkstraWorkspace::new(n);

    pivots.push(first_pivot);
    chosen[first_pivot as usize] = true;
    let mut last = first_pivot as usize;

    for _ in 1..target {
        dijk.dijkstra_from(graph, last, &mut dijk_dist)?;

        let mut best_core: Option<(usize, f64)> = None;
        let mut best_non_iso: Option<(usize, f64)> = None;
        let mut best_any: Option<(usize, f64)> = None;

        for u in 0..n {
            let d = min_dist[u].min(dijk_dist[u]);
            min_dist[u] = d;
            if chosen[u] {
                continue;
            }
            let deg = graph.degree(u);
            if deg >= min_degree && best_core.is_none_or(|(_, bd)| d.total_cmp(&bd).is_gt()) {
                best_core = Some((u, d));
            }
            if deg > 0 && best_non_iso.is_none_or(|(_, bd)| d.total_cmp(&bd).is_gt()) {
                best_non_iso = Some((u, d));
            }
            if best_any.is_none_or(|(_, bd)| d.total_cmp(&bd).is_gt()) {
                best_any = Some((u, d));
            }
        }

        let next_pivot = best_core
            .or(best_non_iso)
            .or(best_any)
            .ok_or_else(|| {
                CoreError::numerical_breakdown("no unchosen vertex available for MaxMin pivot")
            })?
            .0 as u32;
        chosen[next_pivot as usize] = true;
        pivots.push(next_pivot);
        last = next_pivot as usize;
    }

    Ok(pivots)
}

pub(super) fn select_maxmin_random_sp_pivots(
    graph: &CsrGraph<f64>,
    target_k: usize,
    seed: u64,
) -> CoreResult<(Vec<u32>, Vec<f64>)> {
    let n = graph.num_nodes();
    if target_k == 0 || n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if target_k >= n {
        let pivots: Vec<u32> = (0..n as u32).collect();
        let dists = compute_mssp_dists(graph, &pivots)?;
        return Ok((pivots, dists));
    }

    let mut rng = DeterministicRng::from_seed_u64(seed);
    let mut pivots = Vec::with_capacity(target_k);
    let mut chosen = vec![false; n];
    let mut piv_dists = vec![f64::INFINITY; target_k * n];
    let mut min_d = vec![f64::INFINITY; n];
    let weighted = graph.is_weighted();
    let mut bfs = (!weighted).then(|| BfsWorkspace::new(n));
    let mut dijk = weighted.then(|| DijkstraWorkspace::new(n));

    let first = rng.gen_range_usize(n);
    pivots.push(first as u32);
    chosen[first] = true;
    if let Some(ws) = bfs.as_mut() {
        ws.bfs_from(graph, first, &mut piv_dists[0..n])?;
    } else if let Some(ws) = dijk.as_mut() {
        ws.dijkstra_from(graph, first, &mut piv_dists[0..n])?;
    }
    min_d.copy_from_slice(&piv_dists[0..n]);

    for k in 1..target_k {
        let mut inf_count = 0usize;
        let mut finite_sum = 0.0_f64;
        let mut last_unchosen = None;
        for u in 0..n {
            if chosen[u] {
                continue;
            }
            last_unchosen = Some(u);
            if !min_d[u].is_finite() {
                inf_count += 1;
            } else if min_d[u] > 0.0 {
                finite_sum += min_d[u];
            }
        }
        let next_u = if inf_count > 0 {
            let pick = rng.gen_range_usize(inf_count);
            let mut seen = 0usize;
            let mut chosen_u = last_unchosen.unwrap_or(0);
            for u in 0..n {
                if !chosen[u] && !min_d[u].is_finite() {
                    if seen == pick {
                        chosen_u = u;
                        break;
                    }
                    seen += 1;
                }
            }
            chosen_u
        } else if finite_sum.is_finite() && finite_sum > 0.0 {
            let threshold = rng.next_f64() * finite_sum;
            let mut acc = 0.0_f64;
            let mut picked = last_unchosen.unwrap_or(0);
            for u in 0..n {
                if !chosen[u] && min_d[u].is_finite() && min_d[u] > 0.0 {
                    acc += min_d[u];
                    picked = u;
                    if acc >= threshold {
                        break;
                    }
                }
            }
            picked
        } else {
            let unchosen_total = n - k;
            let pick = rng.gen_range_usize(unchosen_total);
            let mut seen = 0usize;
            let mut chosen_u = last_unchosen.unwrap_or(0);
            for (u, &is_chosen) in chosen.iter().enumerate().take(n) {
                if !is_chosen {
                    if seen == pick {
                        chosen_u = u;
                        break;
                    }
                    seen += 1;
                }
            }
            chosen_u
        };

        chosen[next_u] = true;
        pivots.push(next_u as u32);
        let row = &mut piv_dists[k * n..(k + 1) * n];
        if let Some(ws) = bfs.as_mut() {
            ws.bfs_from(graph, next_u, row)?;
        } else if let Some(ws) = dijk.as_mut() {
            ws.dijkstra_from(graph, next_u, row)?;
        }
        for u in 0..n {
            min_d[u] = min_d[u].min(row[u]);
        }
    }

    Ok((pivots, piv_dists))
}

pub(super) fn select_kmeans_sp_pivots(
    graph: &CsrGraph<f64>,
    target_k: usize,
    seed: u64,
) -> CoreResult<(Vec<u32>, Vec<f64>)> {
    let n = graph.num_nodes();
    if target_k == 0 || n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut pivots = if graph.is_weighted() {
        select_weighted_maxmin_sp_pivots(graph, target_k, seed, 2)?
    } else {
        select_maxmin_sp_pivots(graph, target_k, seed, 2)?
    };
    let h = pivots.len();
    let mut piv_dists = compute_mssp_dists(graph, &pivots)?;

    if h < 2 || h >= n || h.saturating_mul(n) > 2_000_000 {
        return Ok((pivots, piv_dists));
    }

    let mut max_finite = 0.0_f64;
    for &d in &piv_dists {
        if d.is_finite() {
            max_finite = max_finite.max(d);
        }
    }
    if max_finite <= 0.0 {
        return Ok((pivots, piv_dists));
    }
    let fallback = 2.0 * max_finite;

    let mut coords = vec![0.0_f64; n * h];
    for j in 0..n {
        for k in 0..h {
            let d = piv_dists[k * n + j];
            coords[j * h + k] = if d.is_finite() { d } else { fallback };
        }
    }

    let mut assign = vec![0usize; n];
    for j in 0..n {
        let mut best_k = 0usize;
        let mut best_d = f64::INFINITY;
        for k in 0..h {
            let d = piv_dists[k * n + j];
            if d.is_finite() && d < best_d {
                best_d = d;
                best_k = k;
            }
        }
        assign[j] = if best_d.is_finite() { best_k } else { j % h };
    }

    let mut centroids = vec![0.0_f64; h * h];
    let mut counts = vec![0usize; h];
    let mut new_pivots = vec![0u32; h];
    let mut used = vec![false; n];

    for round in 0..5 {
        centroids.fill(0.0);
        counts.fill(0);
        for j in 0..n {
            let c = assign[j];
            counts[c] += 1;
            let row_j = &coords[j * h..(j + 1) * h];
            let row_c = &mut centroids[c * h..(c + 1) * h];
            for d_idx in 0..h {
                row_c[d_idx] += row_j[d_idx];
            }
        }
        for c in 0..h {
            let cnt = counts[c];
            if cnt > 0 {
                let inv = 1.0 / (cnt as f64);
                let row_c = &mut centroids[c * h..(c + 1) * h];
                for val in row_c.iter_mut() {
                    *val *= inv;
                }
            } else {
                let p = pivots[c] as usize;
                centroids[c * h..(c + 1) * h].copy_from_slice(&coords[p * h..(p + 1) * h]);
            }
        }

        if round > 0 {
            for j in 0..n {
                let row_j = &coords[j * h..(j + 1) * h];
                let mut best_c = 0usize;
                let mut best_sq = f64::INFINITY;
                for c in 0..h {
                    let row_c = &centroids[c * h..(c + 1) * h];
                    let mut sq = 0.0_f64;
                    for d_idx in 0..h {
                        let diff = row_j[d_idx] - row_c[d_idx];
                        sq += diff * diff;
                    }
                    if sq < best_sq {
                        best_sq = sq;
                        best_c = c;
                    }
                }
                assign[j] = best_c;
            }
        }

        used.fill(false);
        for c in 0..h {
            let row_c = &centroids[c * h..(c + 1) * h];
            let mut best_in_cluster: Option<(usize, f64)> = None;
            let mut best_any: Option<(usize, f64)> = None;
            for j in 0..n {
                if used[j] {
                    continue;
                }
                let row_j = &coords[j * h..(j + 1) * h];
                let mut sq = 0.0_f64;
                for d_idx in 0..h {
                    let diff = row_j[d_idx] - row_c[d_idx];
                    sq += diff * diff;
                }
                if assign[j] == c && best_in_cluster.is_none_or(|(_, bsq)| sq < bsq) {
                    best_in_cluster = Some((j, sq));
                }
                if best_any.is_none_or(|(_, bsq)| sq < bsq) {
                    best_any = Some((j, sq));
                }
            }
            if let Some((best_j, _)) = best_in_cluster.or(best_any) {
                used[best_j] = true;
                new_pivots[c] = best_j as u32;
            }
        }

        if new_pivots == pivots {
            break;
        }
        pivots.copy_from_slice(&new_pivots);
    }

    piv_dists = compute_mssp_dists(graph, &pivots)?;
    Ok((pivots, piv_dists))
}

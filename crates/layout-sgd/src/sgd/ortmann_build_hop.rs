use egraph_core::{CoreError, CoreResult, Scalar};

use super::config::SgdScheduleConfig;
use super::ortmann::OrtmannSparseProblem;
use super::ortmann_build::{
    HopDistance, MAX_LUT_DIST, PivotEdgePrep, TILE_V, build_edges_and_pivot_adj,
    build_integer_prefix_lut, lookup_integer_count, record_positive_weight,
};
use super::pair_buffer::{SgdPairKind, SgdPairRecord};

/// Fast $O(h N)$ L1-tiled + $O(1)$ pivot-neighbor-mask + $O(1)$ prefix-LUT builder for
/// unsigned integer hop-distance slices (`u32`, `u16`, `u8`).
pub(super) fn build_ortmann_from_pivots_hop<S: Scalar, D: HopDistance>(
    n: usize,
    positive_edges: &[(u32, u32, f64)],
    pivots: Vec<u32>,
    piv_dists: &[D],
    schedule_cfg: SgdScheduleConfig,
) -> CoreResult<OrtmannSparseProblem<S>> {
    let h = pivots.len();
    let PivotEdgePrep {
        pivot_slot,
        pivot_adj,
        mut two_sided,
        mut w_min_raw,
        mut w_max_raw,
    } = build_edges_and_pivot_adj::<S>(n, positive_edges, &pivots)?;

    // 1. L1-tiled transpose for incremental Voronoi assignment R(p).
    let mut r_counts = vec![0usize; h];
    let mut r_dists: Vec<Vec<u32>> = vec![Vec::new(); h];
    let mut max_d_k = vec![0u32; h];
    let tile_cap = n.min(TILE_V);
    let mut tile_d = vec![u32::MAX; tile_cap * h];
    let mut v_base = 0usize;
    while v_base < n {
        let tile_len = (n - v_base).min(TILE_V);
        for k in 0..h {
            let src = &piv_dists[k * n + v_base..k * n + v_base + tile_len];
            let mut row_max = max_d_k[k];
            for local_v in 0..tile_len {
                let d = src[local_v].to_u32_or_max();
                tile_d[local_v * h + k] = d;
                if d != u32::MAX && d > row_max {
                    row_max = d;
                }
            }
            max_d_k[k] = row_max;
        }
        for local_v in 0..tile_len {
            let row = &tile_d[local_v * h..(local_v + 1) * h];
            let mut best_k = 0usize;
            let mut best_d = u32::MAX;
            let mut best_c = usize::MAX;
            for (k, &d) in row.iter().enumerate() {
                if d == u32::MAX {
                    continue;
                }
                let rc = r_counts[k];
                if d < best_d || (d == best_d && (rc < best_c || (rc == best_c && k < best_k))) {
                    best_d = d;
                    best_c = rc;
                    best_k = k;
                }
            }
            if best_d != u32::MAX {
                r_counts[best_k] += 1;
                r_dists[best_k].push(best_d);
            }
        }
        v_base += tile_len;
    }

    let mut r_luts: Vec<Vec<u32>> = Vec::with_capacity(h);
    for dists_k in &mut r_dists {
        dists_k.sort_unstable();
        r_luts.push(build_integer_prefix_lut(dists_k));
    }

    // 2. Non-edge pivot-pivot pairs using O(1) per-pivot adjacency stamp.
    let mut piv_adj_stamp = vec![0u32; h];
    for k1 in 0..h {
        let stamp = (k1 + 1) as u32;
        for &nb in &pivot_adj[k1] {
            let slot = pivot_slot[nb as usize];
            if slot != u32::MAX {
                piv_adj_stamp[slot as usize] = stamp;
            }
        }
        let p1 = pivots[k1];
        for k2 in (k1 + 1)..h {
            if piv_adj_stamp[k2] == stamp {
                continue;
            }
            let p2 = pivots[k2];
            let (u, v, ku, kv) = if p1 < p2 {
                (p1, p2, k1, k2)
            } else {
                (p2, p1, k2, k1)
            };
            let d_u32 = piv_dists[ku * n + (v as usize)].to_u32_or_max();
            let d_rev = piv_dists[kv * n + (u as usize)].to_u32_or_max();
            if d_u32 == u32::MAX || d_u32 == 0 || d_rev == u32::MAX || d_rev == 0 {
                continue;
            }
            let count_v = lookup_integer_count(&r_luts[kv], &r_dists[kv], d_u32);
            let count_u = lookup_integer_count(&r_luts[ku], &r_dists[ku], d_u32);
            if count_v == 0 && count_u == 0 {
                continue;
            }
            let d = f64::from(d_u32);
            let d2 = d * d;
            let d_s = S::from_f64(d);
            let w_uv_s = if count_v > 0 {
                S::from_f64((count_v as f64) / d2)
            } else {
                S::ZERO
            };
            let w_vu_s = if count_u > 0 {
                S::from_f64((count_u as f64) / d2)
            } else {
                S::ZERO
            };
            if !d_s.is_finite()
                || d_s <= S::ZERO
                || (count_v > 0 && (!w_uv_s.is_finite() || w_uv_s <= S::ZERO))
                || (count_u > 0 && (!w_vu_s.is_finite() || w_vu_s <= S::ZERO))
            {
                return Err(CoreError::invalid_input(format!(
                    "pivot pair ({u}, {v}) distance {d} produces non-finite or non-positive spring weight"
                )));
            }
            two_sided.push(SgdPairRecord::new(
                u,
                v,
                SgdPairKind::Spring,
                d_s,
                d_s,
                w_uv_s,
                w_vu_s,
            ));
            record_positive_weight(w_uv_s, &mut w_min_raw, &mut w_max_raw);
            record_positive_weight(w_vu_s, &mut w_min_raw, &mut w_max_raw);
        }
    }

    // 3. One-sided pivot-to-non-pivot pairs: sequential read on `piv_dists[k * n ..]`,
    // L2-resident 1-byte `skip` mask (`2` = pivot, `1` = 1-hop neighbor of pivot k), and
    // L1-resident per-pivot `(d_lut, w_lut)` eliminating float divisions from the O(h * N) loop.
    let mut skip = vec![0u8; n];
    for &p in &pivots {
        skip[p as usize] = 2;
    }

    let global_max_fast = (max_d_k.iter().copied().max().unwrap_or(0) as usize).min(MAX_LUT_DIST);
    let d_lut: Vec<S> = (0..=global_max_fast)
        .map(|d| S::from_f64(d as f64))
        .collect();
    let mut w_lut: Vec<S> = Vec::with_capacity(global_max_fast + 1);
    let mut wf_lut: Vec<f64> = Vec::with_capacity(global_max_fast + 1);

    let mut one_sided: Vec<SgdPairRecord<S>> = Vec::with_capacity(h * n.saturating_sub(h));
    for (k, &p_u32) in pivots.iter().enumerate() {
        for &nb in &pivot_adj[k] {
            let nbi = nb as usize;
            if skip[nbi] == 0 {
                skip[nbi] = 1;
            }
        }
        let dist_row = &piv_dists[k * n..(k + 1) * n];
        let lut = &r_luts[k];
        let r_k = &r_dists[k];

        // Precompute exact (d_s, w_s, w_f64) table for all hop distances 1..=min(max_d_k, 4096).
        let fast_len = (max_d_k[k] as usize).min(MAX_LUT_DIST) + 1;
        w_lut.clear();
        wf_lut.clear();
        w_lut.push(S::ZERO);
        wf_lut.push(0.0);
        let mut lut_valid = true;
        for d in 1..fast_len {
            let count = lookup_integer_count(lut, r_k, d as u32);
            if count == 0 {
                w_lut.push(S::ZERO);
                wf_lut.push(0.0);
            } else {
                let df = d as f64;
                let w_s = S::from_f64((count as f64) / (df * df));
                if !w_s.is_finite() || w_s <= S::ZERO {
                    lut_valid = false;
                    break;
                }
                w_lut.push(w_s);
                wf_lut.push(w_s.to_f64());
            }
        }
        if !lut_valid {
            w_lut.clear();
        }

        for (i, (&raw_d, &sk)) in dist_row.iter().zip(skip.iter()).enumerate() {
            if sk != 0 {
                continue;
            }
            let d_u32 = raw_d.to_u32_or_max();
            if d_u32 == u32::MAX || d_u32 == 0 {
                continue;
            }
            let du = d_u32 as usize;
            let (d_s, w_s, wf) = if du < w_lut.len() {
                let w_s = w_lut[du];
                if w_s <= S::ZERO {
                    continue;
                }
                (d_lut[du], w_s, wf_lut[du])
            } else {
                let count = lookup_integer_count(lut, r_k, d_u32);
                if count == 0 {
                    continue;
                }
                let dpi = f64::from(d_u32);
                let d_s = S::from_f64(dpi);
                let w_s = S::from_f64((count as f64) / (dpi * dpi));
                if !d_s.is_finite() || d_s <= S::ZERO || !w_s.is_finite() || w_s <= S::ZERO {
                    return Err(CoreError::invalid_input(format!(
                        "pivot-node pair ({p_u32}, {i}) distance {dpi} produces non-finite or non-positive spring weight"
                    )));
                }
                (d_s, w_s, w_s.to_f64())
            };
            one_sided.push(SgdPairRecord::new(
                p_u32,
                i as u32,
                SgdPairKind::Spring,
                d_s,
                d_s,
                S::ZERO,
                w_s,
            ));
            w_min_raw = w_min_raw.min(wf);
            w_max_raw = w_max_raw.max(wf);
        }
        for &nb in &pivot_adj[k] {
            let nbi = nb as usize;
            if skip[nbi] == 1 {
                skip[nbi] = 0;
            }
        }
    }

    let (w_min, w_max) = if w_max_raw > 0.0 && w_min_raw.is_finite() {
        (w_min_raw, w_max_raw)
    } else {
        (0.0, 0.0)
    };

    Ok(OrtmannSparseProblem {
        num_nodes: n,
        pivots,
        one_sided,
        two_sided,
        w_min,
        w_max,
        schedule_cfg,
    })
}

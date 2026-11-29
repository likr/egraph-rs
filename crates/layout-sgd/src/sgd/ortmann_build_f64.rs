use egraph_core::{CoreError, CoreResult, Scalar};

use super::config::SgdScheduleConfig;
use super::ortmann::OrtmannSparseProblem;
use super::ortmann_build::{
    MAX_LUT_DIST, PivotEdgePrep, TILE_V, build_edges_and_pivot_adj, build_integer_prefix_lut,
    record_positive_weight,
};
use super::pair_buffer::{SgdPairKind, SgdPairRecord};

/// Fast $O(h N)$ L1-tiled + $O(1)$ pivot-neighbor-mask builder for `f64` pivot distance tables,
/// using an exact $O(1)$ integer prefix-count LUT whenever a pivot's Voronoi region contains
/// integer hop distances (and exact `partition_point` for fractional weighted distances).
pub(super) fn build_ortmann_from_pivots_f64<S: Scalar>(
    n: usize,
    positive_edges: &[(u32, u32, f64)],
    pivots: Vec<u32>,
    piv_dists: &[f64],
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
    let mut r_dists: Vec<Vec<f64>> = vec![Vec::new(); h];
    let mut r_all_int = vec![true; h];
    let tile_cap = n.min(TILE_V);
    let mut tile_d = vec![f64::INFINITY; tile_cap * h];
    let mut v_base = 0usize;
    while v_base < n {
        let tile_len = (n - v_base).min(TILE_V);
        for k in 0..h {
            let src = &piv_dists[k * n + v_base..k * n + v_base + tile_len];
            for local_v in 0..tile_len {
                tile_d[local_v * h + k] = src[local_v];
            }
        }
        for local_v in 0..tile_len {
            let row = &tile_d[local_v * h..(local_v + 1) * h];
            let mut best: Option<(f64, usize, usize)> = None;
            for (k, &d) in row.iter().enumerate() {
                if !d.is_finite() {
                    continue;
                }
                let cand = (d, r_counts[k], k);
                if best.is_none_or(|b| {
                    cand.0
                        .total_cmp(&b.0)
                        .then_with(|| cand.1.cmp(&b.1))
                        .then_with(|| cand.2.cmp(&b.2))
                        .is_lt()
                }) {
                    best = Some(cand);
                }
            }
            if let Some((d, _, best_k)) = best {
                r_counts[best_k] += 1;
                if r_all_int[best_k] && (d < 0.0 || d != d.trunc() || d > (MAX_LUT_DIST as f64)) {
                    r_all_int[best_k] = false;
                }
                r_dists[best_k].push(d);
            }
        }
        v_base += tile_len;
    }

    let mut r_luts: Vec<Option<Vec<u32>>> = Vec::with_capacity(h);
    for (k, dists_k) in r_dists.iter_mut().enumerate() {
        dists_k.sort_unstable_by(f64::total_cmp);
        if r_all_int[k] {
            let ints: Vec<u32> = dists_k.iter().map(|&d| d as u32).collect();
            r_luts.push(Some(build_integer_prefix_lut(&ints)));
        } else {
            r_luts.push(None);
        }
    }

    let lookup_f64_count = |k: usize, d: f64| -> usize {
        if let Some(ref lut) = r_luts[k] {
            // Every dpj in r_dists[k] is an exact integer <= MAX_LUT_DIST, so 2*dpj <= d
            // holds iff integer 2*dpj <= floor(d).
            let df = d.floor();
            if df >= 0.0 && df <= (MAX_LUT_DIST as f64) {
                let du = df as usize;
                if du < lut.len() {
                    return lut[du] as usize;
                }
                return r_dists[k].len();
            }
        }
        r_dists[k].partition_point(|&dpj| dpj.is_finite() && 2.0 * dpj <= d)
    };

    // 2. Non-edge pivot-pivot pairs using O(1) adjacency stamp.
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
            let d = piv_dists[ku * n + (v as usize)];
            let d_rev = piv_dists[kv * n + (u as usize)];
            if !d.is_finite() || d <= 0.0 || !d_rev.is_finite() || d_rev <= 0.0 {
                continue;
            }
            let count_v = lookup_f64_count(kv, d);
            let count_u = lookup_f64_count(ku, d);
            if count_v == 0 && count_u == 0 {
                continue;
            }
            let d_s = S::from_f64(d);
            let w_uv_s = if count_v > 0 {
                S::from_f64((count_v as f64) / (d * d))
            } else {
                S::ZERO
            };
            let w_vu_s = if count_u > 0 {
                S::from_f64((count_u as f64) / (d * d))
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

    // 3. One-sided pivot-to-non-pivot pairs with O(1) skip mask and O(1) integer LUT.
    let mut skip = vec![0u8; n];
    for &p in &pivots {
        skip[p as usize] = 2;
    }

    let mut one_sided: Vec<SgdPairRecord<S>> = Vec::with_capacity(h * n.saturating_sub(h));
    for (k, &p_u32) in pivots.iter().enumerate() {
        for &nb in &pivot_adj[k] {
            let nbi = nb as usize;
            if skip[nbi] == 0 {
                skip[nbi] = 1;
            }
        }
        let dist_row = &piv_dists[k * n..(k + 1) * n];
        for (i, (&dpi, &sk)) in dist_row.iter().zip(skip.iter()).enumerate() {
            if sk != 0 || !dpi.is_finite() || dpi <= 0.0 {
                continue;
            }
            let count = lookup_f64_count(k, dpi);
            if count == 0 {
                continue;
            }
            let d_s = S::from_f64(dpi);
            let w_s = S::from_f64((count as f64) / (dpi * dpi));
            if !d_s.is_finite() || d_s <= S::ZERO || !w_s.is_finite() || w_s <= S::ZERO {
                return Err(CoreError::invalid_input(format!(
                    "pivot-node pair ({p_u32}, {i}) distance {dpi} produces non-finite or non-positive spring weight"
                )));
            }
            one_sided.push(SgdPairRecord::new(
                p_u32,
                i as u32,
                SgdPairKind::Spring,
                d_s,
                d_s,
                S::ZERO,
                w_s,
            ));
            record_positive_weight(w_s, &mut w_min_raw, &mut w_max_raw);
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

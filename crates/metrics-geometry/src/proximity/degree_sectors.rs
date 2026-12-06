use std::f64::consts::{FRAC_PI_2, FRAC_PI_3, PI, TAU};

use egraph_core::{CoreError, CoreResult};
use egraph_spatial_trees::{KdQueryScratch, NearestNeighborIndex};

use super::exact_predicates::dist_sq_2d;
use super::sector_pruning::{ProximityMode, validate_num_sectors};

/// Extracts Hong et al. (2022) `dRNG` / `dGG` edges `(u, v)` (`u < v`) in 2D Euclidean space
/// using degree-aware angular sector pruning and a shared [`NearestNeighborIndex`].
pub(super) fn degree_proximity_edges_2d_with_index<I: NearestNeighborIndex + ?Sized>(
    pts: &[[f64; 2]],
    deg: &[usize],
    index: &I,
    mode: ProximityMode,
    num_sectors: usize,
) -> CoreResult<Vec<(u32, u32)>> {
    validate_num_sectors(num_sectors)?;
    let n = pts.len();
    if n < 2 {
        return Ok(Vec::new());
    }

    let sector_width = TAU / (num_sectors as f64);
    let bounds_len = n
        .checked_mul(num_sectors)
        .ok_or_else(|| CoreError::invalid_input("proximity_num_sectors buffer size overflow"))?;

    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &[x, y] in pts {
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    let d_max_bound = (max_x - min_x).hypot(max_y - min_y) * (1.0 + 1e-9);

    let mut sector_bounds = vec![f64::INFINITY; bounds_len];
    let mut r_max = vec![f64::INFINITY; n];
    let mut covered = vec![false; n];
    let mut uncovered = Vec::new();
    let mut kd_scratch = KdQueryScratch::with_capacity(128);
    let mut knn_buf: Vec<(usize, f64)> = Vec::new();
    let mut sector_cands: Vec<Vec<f64>> = vec![Vec::new(); num_sectors];

    let max_allow = match mode {
        ProximityMode::Gabriel => FRAC_PI_2 - 1e-3,
        ProximityMode::RelativeNeighborhood => FRAC_PI_3 - 1e-3,
    };
    let sectors_can_close = sector_width < 2.0 * max_allow;

    // Pass 1: derive angular sector upper bounds from the (deg[i] + 1)-th closest witness
    // candidate in each sector's wedge around i.
    for i in 0..n {
        if !sectors_can_close {
            uncovered.push(i);
            continue;
        }
        let need = deg[i] + 1;
        if need > n - 1 {
            uncovered.push(i);
            continue;
        }
        let bounds_i = &mut sector_bounds[i * num_sectors..(i + 1) * num_sectors];
        let mut k = (need.saturating_mul(4)).clamp(32, 256).min(n - 1);
        index.query_knn_excluding_self_with_scratch(i, k, &mut kd_scratch, &mut knn_buf)?;
        update_degree_sector_bounds(
            i,
            need,
            pts,
            &knn_buf,
            mode,
            d_max_bound,
            sector_width,
            &mut sector_cands,
            bounds_i,
        );
        let mut bound = bounds_i.iter().copied().fold(0.0_f64, f64::max);

        let k_retry = (need.saturating_mul(16)).clamp(128, 1024).min(n - 1);
        if !bound.is_finite() && k < k_retry {
            k = k_retry;
            index.query_knn_excluding_self_with_scratch(i, k, &mut kd_scratch, &mut knn_buf)?;
            update_degree_sector_bounds(
                i,
                need,
                pts,
                &knn_buf,
                mode,
                d_max_bound,
                sector_width,
                &mut sector_cands,
                bounds_i,
            );
            bound = bounds_i.iter().copied().fold(0.0_f64, f64::max);
        }

        r_max[i] = bound;
        if bound.is_finite() {
            covered[i] = true;
        } else {
            uncovered.push(i);
        }
    }

    let mut edges = Vec::new();
    let mut cand_buf: Vec<(usize, f64)> = Vec::new();
    let mut witness_buf: Vec<(usize, f64)> = Vec::new();

    // Pass 2a: enumerate valid edges with at least one covered endpoint.
    for i in 0..n {
        if !covered[i] {
            continue;
        }
        let query_r = (r_max[i] * (1.0 + 1e-12)).min(f64::MAX);
        index.query_radius(&pts[i], query_r, &mut cand_buf)?;
        for &(j, d_ij_sq) in &cand_buf {
            if j == i || d_ij_sq <= 0.0 {
                continue;
            }
            if covered[j] && j < i {
                continue;
            }
            let dx = pts[j][0] - pts[i][0];
            let dy = pts[j][1] - pts[i][1];
            let s_j = sector_index(dx, dy, num_sectors, sector_width);
            let d_ij = d_ij_sq.sqrt();
            if d_ij > sector_bounds[i * num_sectors + s_j] {
                continue;
            }
            let s_i = sector_index(-dx, -dy, num_sectors, sector_width);
            if d_ij > sector_bounds[j * num_sectors + s_i] {
                continue;
            }
            let k_uv = deg[i].min(deg[j]);
            if is_degree_proximity_edge_2d(
                i,
                j,
                d_ij_sq,
                k_uv,
                pts,
                index,
                mode,
                &mut kd_scratch,
                &mut witness_buf,
            )? {
                let (a, b) = if i < j { (i, j) } else { (j, i) };
                edges.push((a as u32, b as u32));
            }
        }
    }

    // Pass 2b: remaining pairs whose endpoints both lie in `uncovered`.
    for (idx_a, &u) in uncovered.iter().enumerate() {
        for &v in &uncovered[(idx_a + 1)..] {
            let dx = pts[v][0] - pts[u][0];
            let dy = pts[v][1] - pts[u][1];
            let d_uv_sq = dx * dx + dy * dy;
            if d_uv_sq <= 0.0 {
                continue;
            }
            let d_uv = d_uv_sq.sqrt();
            let su = sector_index(dx, dy, num_sectors, sector_width);
            if d_uv > sector_bounds[u * num_sectors + su] {
                continue;
            }
            let sv = sector_index(-dx, -dy, num_sectors, sector_width);
            if d_uv > sector_bounds[v * num_sectors + sv] {
                continue;
            }
            let k_uv = deg[u].min(deg[v]);
            if is_degree_proximity_edge_2d(
                u,
                v,
                d_uv_sq,
                k_uv,
                pts,
                index,
                mode,
                &mut kd_scratch,
                &mut witness_buf,
            )? {
                let (a, b) = if u < v { (u, v) } else { (v, u) };
                edges.push((a as u32, b as u32));
            }
        }
    }

    edges.sort_unstable();
    edges.dedup();
    Ok(edges)
}

#[inline]
fn wrap_abs_angle(mut d: f64) -> f64 {
    while d > PI {
        d -= TAU;
    }
    while d < -PI {
        d += TAU;
    }
    d.abs()
}

#[inline]
pub(super) fn sector_index(dx: f64, dy: f64, num_sectors: usize, sector_width: f64) -> usize {
    let theta = dy.atan2(dx);
    let idx = ((theta + PI) / sector_width).floor() as isize;
    idx.clamp(0, (num_sectors - 1) as isize) as usize
}

#[allow(clippy::too_many_arguments)]
pub(super) fn update_degree_sector_bounds(
    center: usize,
    need: usize,
    pts: &[[f64; 2]],
    witnesses: &[(usize, f64)],
    mode: ProximityMode,
    d_max_bound: f64,
    sector_width: f64,
    sector_cands: &mut [Vec<f64>],
    bounds: &mut [f64],
) {
    let px = pts[center][0];
    let py = pts[center][1];
    let max_allow = match mode {
        ProximityMode::Gabriel => FRAC_PI_2 - 1e-3,
        ProximityMode::RelativeNeighborhood => FRAC_PI_3 - 1e-3,
    };
    if sector_width >= 2.0 * max_allow {
        return;
    }
    for buf in sector_cands.iter_mut() {
        buf.clear();
    }

    for &(r_idx, d_r_sq) in witnesses {
        if d_r_sq <= 0.0 {
            continue;
        }
        let dx = pts[r_idx][0] - px;
        let dy = pts[r_idx][1] - py;
        let d_r = d_r_sq.sqrt();
        let theta_r = dy.atan2(dx);

        for (s, buf) in sector_cands.iter_mut().enumerate() {
            let phi0 = -PI + (s as f64) * sector_width;
            let phi1 = phi0 + sector_width;
            let max_delta = wrap_abs_angle(theta_r - phi0).max(wrap_abs_angle(theta_r - phi1));
            if max_delta < max_allow {
                let cos_min = max_delta.cos();
                if let ProximityMode::RelativeNeighborhood = mode
                    && d_r < d_max_bound * (1e-11 / cos_min)
                {
                    continue;
                }
                let candidate = match mode {
                    ProximityMode::Gabriel => (d_r / cos_min) * (1.0 + 1e-7),
                    ProximityMode::RelativeNeighborhood => d_r * (1.0 + 1e-7),
                };
                buf.push(candidate);
            }
        }
    }

    for (s, buf) in sector_cands.iter_mut().enumerate() {
        if buf.len() >= need {
            let (_, nth, _) = buf.select_nth_unstable_by(need - 1, f64::total_cmp);
            if *nth < bounds[s] {
                bounds[s] = *nth;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn is_degree_proximity_edge_2d<I: NearestNeighborIndex + ?Sized>(
    i: usize,
    j: usize,
    d_ij_sq: f64,
    k_uv: usize,
    pts: &[[f64; 2]],
    index: &I,
    mode: ProximityMode,
    kd_scratch: &mut KdQueryScratch,
    witness_buf: &mut Vec<(usize, f64)>,
) -> CoreResult<bool> {
    let mid = [
        pts[i][0] + 0.5 * (pts[j][0] - pts[i][0]),
        pts[i][1] + 0.5 * (pts[j][1] - pts[i][1]),
    ];
    let base_r_sq = match mode {
        ProximityMode::Gabriel => 0.25 * d_ij_sq * (1.0 + 1e-11),
        ProximityMode::RelativeNeighborhood => 0.75 * d_ij_sq * (1.0 + 1e-11),
    };
    let max_coord_abs = pts[i][0]
        .abs()
        .max(pts[i][1].abs())
        .max(pts[j][0].abs())
        .max(pts[j][1].abs());
    let eps_mid = 4.0 * f64::EPSILON * max_coord_abs;
    let padded_r = base_r_sq.sqrt() + eps_mid;
    let query_r_sq = (padded_r * padded_r).min(f64::MAX);
    index.query_radius_sq_with_scratch(&mid, query_r_sq, kd_scratch, witness_buf)?;

    let mut witnesses = 0usize;
    for &(r, _) in witness_buf.iter() {
        if r == i || r == j {
            continue;
        }
        let d_ir_sq = dist_sq_2d(pts[i], pts[r]);
        let d_jr_sq = dist_sq_2d(pts[j], pts[r]);
        let is_witness = match mode {
            ProximityMode::Gabriel => d_ir_sq + d_jr_sq <= d_ij_sq * (1.0 + 1e-12),
            ProximityMode::RelativeNeighborhood => {
                let thresh = d_ij_sq * (1.0 - 1e-12);
                d_ir_sq < thresh && d_jr_sq < thresh
            }
        };
        if is_witness {
            witnesses += 1;
            if witnesses > k_uv {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

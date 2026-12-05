use egraph_core::CoreResult;

use super::fast_kdtree::FastKdTree2d;

#[inline]
pub(super) fn radix_sort_u64_u32(items: &mut [(u64, u32)]) {
    let n = items.len();
    if n < 256 {
        items.sort_unstable();
        return;
    }
    let mut counts = [[0usize; 256]; 8];
    for &(k, _) in items.iter() {
        for (p, cnts) in counts.iter_mut().enumerate() {
            cnts[((k >> (p * 8)) & 0xFF) as usize] += 1;
        }
    }
    let mut active_passes = [false; 8];
    let mut num_active = 0usize;
    for (p, active) in active_passes.iter_mut().enumerate() {
        let first_b = ((items[0].0 >> (p * 8)) & 0xFF) as usize;
        if counts[p][first_b] != n {
            *active = true;
            num_active += 1;
        }
    }
    if num_active == 0 {
        return;
    }
    let mut buf = vec![(0u64, 0u32); n];
    let mut in_buf = false;
    for (p, &active) in active_passes.iter().enumerate() {
        if !active {
            continue;
        }
        let shift = p * 8;
        let mut offs = [0usize; 256];
        let mut acc = 0usize;
        for b in 0..256 {
            offs[b] = acc;
            acc += counts[p][b];
        }
        let (src, dst): (&[(u64, u32)], &mut [_]) = if in_buf {
            (&buf, items)
        } else {
            (items, &mut buf)
        };
        // SAFETY: `offs[b]` starts at prefix sums over `src` and stays `< dst.len() == n`.
        unsafe {
            let dst_ptr = dst.as_mut_ptr();
            for &(k, v) in src {
                let b = ((k >> shift) & 0xFF) as usize;
                let pos = *offs.get_unchecked(b);
                *offs.get_unchecked_mut(b) = pos + 1;
                *dst_ptr.add(pos) = (k, v);
            }
        }
        in_buf = !in_buf;
    }
    if in_buf {
        items.copy_from_slice(&buf);
    }
}

pub(super) fn dedup_sorted_points(fx: &[f64], fy: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<u32>) {
    let n = fx.len();
    let mut order: Vec<(u64, u32)> = Vec::with_capacity(n);
    for (i, &x) in fx.iter().enumerate() {
        order.push((f64_total_cmp_key(x), i as u32));
    }
    radix_sort_u64_u32(&mut order);

    let mut ux = Vec::with_capacity(n);
    let mut uy = Vec::with_capacity(n);
    let mut vert_to_uniq = vec![0u32; n];
    let mut r_start = 0usize;
    while r_start < order.len() {
        let x_key = order[r_start].0;
        let mut r_end = r_start + 1;
        while r_end < order.len() && order[r_end].0 == x_key {
            r_end += 1;
        }
        if r_end - r_start > 1 {
            order[r_start..r_end]
                .sort_unstable_by_key(|&(_, vid)| (f64_total_cmp_key(fy[vid as usize]), vid));
        }
        for &(_, vid_u32) in &order[r_start..r_end] {
            let vid = vid_u32 as usize;
            let x = fx[vid];
            let y = fy[vid];
            if ux
                .last()
                .is_none_or(|&lx| lx != x || *uy.last().unwrap() != y)
            {
                ux.push(x);
                uy.push(y);
            }
            vert_to_uniq[vid] = (ux.len() - 1) as u32;
        }
        r_start = r_end;
    }
    (ux, uy, vert_to_uniq)
}

pub(super) type CellRuns = (Vec<(i64, i64, u32)>, Vec<(i64, i64, usize, usize)>);

pub(super) fn build_cell_runs(
    ux: &[f64],
    uy: &[f64],
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
    eps: f64,
) -> CellRuns {
    let n_uniq = ux.len();
    let inv_eps = 1.0 / eps;
    let span_ok = inv_eps.is_finite()
        && ((max_x - min_x) * inv_eps) < (u32::MAX as f64 - 4.0)
        && ((max_y - min_y) * inv_eps) < (u32::MAX as f64 - 4.0);
    if span_ok {
        let mut packed: Vec<(u64, u32)> = Vec::with_capacity(n_uniq);
        let max_u32_f = (u32::MAX - 2) as f64;
        for u in 0..n_uniq {
            let gx = ((ux[u] - min_x) * inv_eps).floor().clamp(0.0, max_u32_f) as u64;
            let gy = ((uy[u] - min_y) * inv_eps).floor().clamp(0.0, max_u32_f) as u64;
            packed.push(((gy << 32) | gx, u as u32));
        }
        radix_sort_u64_u32(&mut packed);
        let cells: Vec<(i64, i64, u32)> = packed
            .iter()
            .map(|&(k, u)| ((k >> 32) as i64, (k & 0xFFFF_FFFF) as i64, u))
            .collect();
        let mut runs = Vec::new();
        let mut start = 0usize;
        while start < packed.len() {
            let key = packed[start].0;
            let mut end = start + 1;
            while end < packed.len() && packed[end].0 == key {
                end += 1;
            }
            runs.push(((key >> 32) as i64, (key & 0xFFFF_FFFF) as i64, start, end));
            start = end;
        }
        (cells, runs)
    } else {
        let lo_bound = (i64::MIN + 2) as f64;
        let hi_bound = (i64::MAX - 2) as f64;
        let mut cells: Vec<(i64, i64, u32)> = Vec::with_capacity(n_uniq);
        for u in 0..n_uniq {
            let gx = ((ux[u] - min_x) / eps).floor().clamp(lo_bound, hi_bound) as i64;
            let gy = ((uy[u] - min_y) / eps).floor().clamp(lo_bound, hi_bound) as i64;
            cells.push((gy, gx, u as u32));
        }
        cells.sort_unstable();
        let mut runs = Vec::new();
        let mut start = 0usize;
        while start < cells.len() {
            let (gy, gx, _) = cells[start];
            let mut end = start + 1;
            while end < cells.len() && cells[end].0 == gy && cells[end].1 == gx {
                end += 1;
            }
            runs.push((gy, gx, start, end));
            start = end;
        }
        (cells, runs)
    }
}

#[inline]
pub(super) fn f64_total_cmp_key(val: f64) -> u64 {
    let bits = val.to_bits();
    let mask = (((bits as i64) >> 63) as u64) | (1u64 << 63);
    bits ^ mask
}

/// Fast sorted-X nearest-centroid clearance index with exact `StaticKdTree` fallback for
/// pathological vertical columns.
pub(super) struct ClearanceIndex {
    diag: f64,
    cent_x: Vec<f64>,
    cent_y: Vec<f64>,
    sx: Vec<f64>,
    sy: Vec<f64>,
    pos_of_c: Vec<u32>,
    large_scan_hits: usize,
    fallback_tree: Option<FastKdTree2d>,
    kd_stack: Vec<u32>,
}

impl ClearanceIndex {
    pub(super) fn new(cent_x: Vec<f64>, cent_y: Vec<f64>, diag: f64) -> Self {
        let n = cent_x.len();
        let mut x_order: Vec<(u64, u32)> = Vec::with_capacity(n);
        for (c, &x) in cent_x.iter().enumerate() {
            x_order.push((f64_total_cmp_key(x), c as u32));
        }
        radix_sort_u64_u32(&mut x_order);

        let mut sx = Vec::with_capacity(n);
        let mut sy = Vec::with_capacity(n);
        let mut pos_of_c = vec![0u32; n];
        for (pos, &(_, c_u32)) in x_order.iter().enumerate() {
            let c = c_u32 as usize;
            sx.push(cent_x[c]);
            sy.push(cent_y[c]);
            pos_of_c[c] = pos as u32;
        }
        Self {
            diag,
            cent_x,
            cent_y,
            sx,
            sy,
            pos_of_c,
            large_scan_hits: 0,
            fallback_tree: None,
            kd_stack: Vec::new(),
        }
    }

    #[inline]
    pub(super) fn cent_x_at(&self, c: usize) -> f64 {
        self.cent_x[c]
    }

    #[inline]
    pub(super) fn cent_y_at(&self, c: usize) -> f64 {
        self.cent_y[c]
    }

    pub(super) fn nearest_clearance(&mut self, c: usize) -> CoreResult<f64> {
        let n = self.sx.len();
        if n <= 1 {
            return Ok(self.diag);
        }
        if let Some(tree) = &self.fallback_tree {
            return Ok(tree
                .nearest_excluding_self(
                    c as u32,
                    [self.cent_x[c], self.cent_y[c]],
                    &mut self.kd_stack,
                )
                .unwrap_or(self.diag));
        }

        const MAX_SCAN: usize = 4096;
        const FALLBACK_HIT_THRESHOLD: usize = 32;
        let pos = self.pos_of_c[c] as usize;
        let cx = self.sx[pos];
        let cy = self.sy[pos];
        let mut best_d = f64::INFINITY;
        let mut best_d2 = f64::INFINITY;

        // Seed with immediate left and right neighbors first to tighten `best_d` before scanning.
        if pos > 0 {
            let dx = (cx - self.sx[pos - 1]).abs();
            let dy = (cy - self.sy[pos - 1]).abs();
            let d2 = dx * dx + dy * dy;
            if d2.is_finite() {
                best_d2 = d2;
                best_d = d2.sqrt();
            } else {
                best_d = dx.hypot(dy);
            }
        }
        if pos + 1 < n {
            let dx = (self.sx[pos + 1] - cx).abs();
            let dy = (self.sy[pos + 1] - cy).abs();
            let d2 = dx * dx + dy * dy;
            if d2.is_finite() {
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_d = d2.sqrt();
                }
            } else {
                let d = dx.hypot(dy);
                if d < best_d {
                    best_d = d;
                    best_d2 = f64::INFINITY;
                }
            }
        }

        let mut hit_limit = false;
        let mut l = pos;
        let mut steps = 0usize;
        while l > 0 {
            l -= 1;
            let dx = (cx - self.sx[l]).abs();
            if dx >= best_d {
                break;
            }
            steps += 1;
            if steps > MAX_SCAN && self.large_scan_hits >= FALLBACK_HIT_THRESHOLD {
                hit_limit = true;
                break;
            }
            let dy = (cy - self.sy[l]).abs();
            let d2 = dx * dx + dy * dy;
            if d2.is_finite() {
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_d = d2.sqrt();
                }
            } else {
                let d = dx.hypot(dy);
                if d < best_d {
                    best_d = d;
                    best_d2 = f64::INFINITY;
                }
            }
        }

        if !hit_limit {
            let left_exceeded = steps > MAX_SCAN;
            let mut r = pos + 1;
            steps = 0;
            while r < n {
                let dx = (self.sx[r] - cx).abs();
                if dx >= best_d {
                    break;
                }
                steps += 1;
                if steps > MAX_SCAN
                    && (left_exceeded || self.large_scan_hits >= FALLBACK_HIT_THRESHOLD)
                {
                    hit_limit = true;
                    break;
                }
                let dy = (self.sy[r] - cy).abs();
                let d2 = dx * dx + dy * dy;
                if d2.is_finite() {
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_d = d2.sqrt();
                    }
                } else {
                    let d = dx.hypot(dy);
                    if d < best_d {
                        best_d = d;
                        best_d2 = f64::INFINITY;
                    }
                }
                r += 1;
            }
            if !hit_limit {
                if left_exceeded || steps > MAX_SCAN {
                    self.large_scan_hits += 1;
                }
                return Ok(best_d);
            }
        }

        let tree = FastKdTree2d::build(&self.cent_x, &self.cent_y);
        let res = tree
            .nearest_excluding_self(
                c as u32,
                [self.cent_x[c], self.cent_y[c]],
                &mut self.kd_stack,
            )
            .unwrap_or(self.diag);
        self.fallback_tree = Some(tree);
        Ok(res)
    }
}

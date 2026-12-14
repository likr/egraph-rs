pub(super) const TILE_B: usize = 8192;
const _: () = assert!(TILE_B <= 65536);

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct VTile {
    pub(super) single_u: Vec<u32>,
    pub(super) single_v: Vec<u16>,
    pub(super) pair_u: Vec<u32>,
    pub(super) pair_v: Vec<[u16; 2]>,
    pub(super) u_runs: Vec<(u32, u32)>,
    pub(super) v_local: Vec<u16>,
}

impl VTile {
    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.single_u.is_empty() && self.pair_u.is_empty() && self.v_local.is_empty()
    }
}

pub(super) fn bfs_locality_perm(n: usize, u1: &[u32], v1: &[u32]) -> (Vec<u32>, Vec<u32>) {
    assert!(u1.len() == v1.len());
    let mut deg = vec![0u32; n];
    // SAFETY: `u1`/`v1` vertices are `< n == deg.len()`.
    unsafe {
        let deg_ptr = deg.as_mut_ptr();
        for (&u, &v) in u1.iter().zip(v1.iter()) {
            *deg_ptr.add(u as usize) += 1;
            *deg_ptr.add(v as usize) += 1;
        }
    }
    let mut indptr = Vec::with_capacity(n + 1);
    indptr.push(0u32);
    let mut sum = 0u32;
    let mut cur = deg;
    for d in &mut cur {
        let cnt = *d;
        *d = sum;
        sum += cnt;
        indptr.push(sum);
    }
    let mut nbrs = vec![0u32; sum as usize];
    // SAFETY: `cur[ui]`/`cur[vi]` advance within `nbrs`.
    unsafe {
        let cur_ptr = cur.as_mut_ptr();
        let nbr_ptr = nbrs.as_mut_ptr();
        for (&u, &v) in u1.iter().zip(v1.iter()) {
            let ui = u as usize;
            let vi = v as usize;
            let pu = *cur_ptr.add(ui) as usize;
            *cur_ptr.add(ui) = (pu + 1) as u32;
            *nbr_ptr.add(pu) = v;
            let pv = *cur_ptr.add(vi) as usize;
            *cur_ptr.add(vi) = (pv + 1) as u32;
            *nbr_ptr.add(pv) = u;
        }
    }

    let mut perm = vec![u32::MAX; n];
    let mut inv_perm = Vec::with_capacity(n);
    let ind_ptr = indptr.as_ptr();
    let nbr_ptr = nbrs.as_ptr();
    let perm_ptr = perm.as_mut_ptr();
    let mut head = 0usize;
    for start in 0..n {
        if unsafe { *perm_ptr.add(start) } != u32::MAX {
            continue;
        }
        let next_rank = inv_perm.len() as u32;
        unsafe {
            *perm_ptr.add(start) = next_rank;
        }
        inv_perm.push(start as u32);
        while head < inv_perm.len() {
            let u = inv_perm[head] as usize;
            head += 1;
            // SAFETY: `u < n`, `indptr.len() == n + 1`, and `nbrs` elements are `< n`.
            unsafe {
                let s = *ind_ptr.add(u) as usize;
                let e = *ind_ptr.add(u + 1) as usize;
                for &v in std::slice::from_raw_parts(nbr_ptr.add(s), e - s) {
                    let slot = perm_ptr.add(v as usize);
                    if *slot == u32::MAX {
                        *slot = inv_perm.len() as u32;
                        inv_perm.push(v);
                    }
                }
            }
        }
    }
    (perm, inv_perm)
}

fn permute_half_csr_with_tile_counts(
    n: usize,
    u_slice: &[u32],
    v_slice: &[u32],
    perm: &[u32],
) -> (Vec<u32>, Vec<u32>, Vec<usize>) {
    assert!(u_slice.len() == v_slice.len() && perm.len() >= n);
    let num_tiles = n.div_ceil(TILE_B);
    let mut tile_counts = vec![0usize; num_tiles];
    let mut deg = vec![0u32; n];
    // SAFETY: `u_slice`/`v_slice` vertices are `< n <= perm.len() == deg.len()`.
    unsafe {
        let perm_ptr = perm.as_ptr();
        let deg_ptr = deg.as_mut_ptr();
        let tc_ptr = tile_counts.as_mut_ptr();
        let mut prev_u = u32::MAX;
        let mut prev_pa = 0u32;
        for (&u, &v) in u_slice.iter().zip(v_slice.iter()) {
            if u != prev_u {
                prev_u = u;
                prev_pa = *perm_ptr.add(u as usize);
            }
            let pb = *perm_ptr.add(v as usize);
            let (lo, hi) = if prev_pa < pb {
                (prev_pa, pb)
            } else {
                (pb, prev_pa)
            };
            *deg_ptr.add(lo as usize) += 1;
            *tc_ptr.add((hi as usize) / TILE_B) += 1;
        }
    }
    let mut indptr = Vec::with_capacity(n + 1);
    indptr.push(0u32);
    let mut sum = 0u32;
    let mut cur = deg;
    for d in &mut cur {
        let cnt = *d;
        *d = sum;
        sum += cnt;
        indptr.push(sum);
    }
    let mut p_nbrs: Vec<u32> = Vec::with_capacity(u_slice.len());
    // SAFETY: `cur[lo]` starts at `indptr[lo]` and increments `deg[lo]` times, initializing
    // every slot in `0..u_slice.len()` before `set_len`.
    unsafe {
        let perm_ptr = perm.as_ptr();
        let cur_ptr = cur.as_mut_ptr();
        let out_ptr = p_nbrs.as_mut_ptr();
        let mut prev_u = u32::MAX;
        let mut prev_pa = 0u32;
        for (&u, &v) in u_slice.iter().zip(v_slice.iter()) {
            if u != prev_u {
                prev_u = u;
                prev_pa = *perm_ptr.add(u as usize);
            }
            let a = prev_pa;
            let b = *perm_ptr.add(v as usize);
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            let pos = *cur_ptr.add(lo as usize) as usize;
            *out_ptr.add(pos) = hi;
            *cur_ptr.add(lo as usize) = (pos + 1) as u32;
        }
        p_nbrs.set_len(u_slice.len());
    }
    (indptr, p_nbrs, tile_counts)
}

#[derive(Clone, Copy)]
struct PendingRun {
    u: u32,
    cnt: u8,
    v0: u16,
    v1: u16,
}

#[inline(always)]
fn flush_pending(tile: &mut VTile, p: PendingRun) {
    match p.cnt {
        0 => {}
        1 => {
            tile.single_u.push(p.u);
            tile.single_v.push(p.v0);
        }
        2 => {
            tile.pair_u.push(p.u);
            tile.pair_v.push([p.v0, p.v1]);
        }
        _ => {
            tile.u_runs.push((p.u, tile.v_local.len() as u32));
        }
    }
}

#[inline(always)]
fn push_pending_edge(tile: &mut VTile, p: &mut PendingRun, a_u32: u32, lv: u16) {
    if p.u == a_u32 {
        if p.cnt == 1 {
            p.v1 = lv;
            p.cnt = 2;
        } else if p.cnt == 2 {
            tile.v_local.push(p.v0);
            tile.v_local.push(p.v1);
            tile.v_local.push(lv);
            p.cnt = 3;
        } else {
            tile.v_local.push(lv);
        }
    } else {
        flush_pending(tile, *p);
        *p = PendingRun {
            u: a_u32,
            cnt: 1,
            v0: lv,
            v1: 0,
        };
    }
}

fn new_tile_with_cap(cap: usize) -> VTile {
    VTile {
        single_u: Vec::with_capacity(cap / 8),
        single_v: Vec::with_capacity(cap / 8),
        pair_u: Vec::with_capacity(cap / 16),
        pair_v: Vec::with_capacity(cap / 16),
        u_runs: Vec::with_capacity((cap / 16).clamp(8, 8192)),
        v_local: Vec::with_capacity(cap / 2),
    }
}

fn build_vtiles_from_csr(
    n: usize,
    indptr: &[u32],
    p_nbrs: &[u32],
    tile_counts: &[usize],
) -> Vec<VTile> {
    if p_nbrs.is_empty() {
        return Vec::new();
    }
    let num_tiles = n.div_ceil(TILE_B);
    let mut tiles: Vec<VTile> = tile_counts
        .iter()
        .map(|&cnt| new_tile_with_cap(cnt))
        .collect();
    let mut pending = vec![
        PendingRun {
            u: u32::MAX,
            cnt: 0,
            v0: 0,
            v1: 0,
        };
        num_tiles
    ];

    if num_tiles == 1 {
        let tile = &mut tiles[0];
        let pend = &mut pending[0];
        for (a, win) in indptr.windows(2).enumerate() {
            let s = win[0] as usize;
            let e = win[1] as usize;
            let a_u32 = a as u32;
            for &b in &p_nbrs[s..e] {
                push_pending_edge(tile, pend, a_u32, b as u16);
            }
        }
    } else {
        for (a, win) in indptr.windows(2).enumerate() {
            let s = win[0] as usize;
            let e = win[1] as usize;
            let a_u32 = a as u32;
            for &b in &p_nbrs[s..e] {
                let bi = b as usize;
                let tb = bi / TILE_B;
                let lv = (bi - tb * TILE_B) as u16;
                push_pending_edge(&mut tiles[tb], &mut pending[tb], a_u32, lv);
            }
        }
    }
    for (tile, &p) in tiles.iter_mut().zip(pending.iter()) {
        flush_pending(tile, p);
    }
    tiles
}

fn build_vtiles_unbatched(n: usize, u_slice: &[u32], v_slice: &[u32], perm: &[u32]) -> Vec<VTile> {
    let (indptr, p_nbrs, tile_counts) =
        permute_half_csr_with_tile_counts(n, u_slice, v_slice, perm);
    build_vtiles_from_csr(n, &indptr, &p_nbrs, &tile_counts)
}

fn build_vtiles_batched(
    n: usize,
    u_slice: &[u32],
    v_slice: &[u32],
    perm: &[u32],
    num_batches: usize,
) -> Vec<VTile> {
    assert!(u_slice.len() == v_slice.len() && perm.len() >= n);
    let num_tiles = n.div_ceil(TILE_B);
    let mut tile_counts = vec![0usize; num_tiles];
    // SAFETY: `u_slice`/`v_slice` vertices are `< n <= perm.len()`, and `hi / TILE_B < num_tiles`.
    unsafe {
        let perm_ptr = perm.as_ptr();
        let tc_ptr = tile_counts.as_mut_ptr();
        let mut prev_u = u32::MAX;
        let mut prev_pa = 0u32;
        for (&u, &v) in u_slice.iter().zip(v_slice.iter()) {
            if u != prev_u {
                prev_u = u;
                prev_pa = *perm_ptr.add(u as usize);
            }
            let pb = *perm_ptr.add(v as usize);
            let hi = if prev_pa < pb { pb } else { prev_pa };
            *tc_ptr.add((hi as usize) / TILE_B) += 1;
        }
    }

    let tiles_per_batch = num_tiles.div_ceil(num_batches.max(1)).max(1);
    let mut tiles = Vec::with_capacity(num_tiles);
    let mut b0 = 0usize;
    while b0 < num_tiles {
        let b1 = (b0 + tiles_per_batch).min(num_tiles);
        let batch_edges: usize = tile_counts[b0..b1].iter().sum();
        if batch_edges == 0 {
            for _ in b0..b1 {
                tiles.push(new_tile_with_cap(0));
            }
            b0 = b1;
            continue;
        }

        let mut deg = vec![0u32; n];
        // SAFETY: `u_slice`/`v_slice` vertices are `< n <= perm.len() == deg.len()`.
        unsafe {
            let perm_ptr = perm.as_ptr();
            let deg_ptr = deg.as_mut_ptr();
            let mut prev_u = u32::MAX;
            let mut prev_pa = 0u32;
            for (&u, &v) in u_slice.iter().zip(v_slice.iter()) {
                if u != prev_u {
                    prev_u = u;
                    prev_pa = *perm_ptr.add(u as usize);
                }
                let pb = *perm_ptr.add(v as usize);
                let (lo, hi) = if prev_pa < pb {
                    (prev_pa, pb)
                } else {
                    (pb, prev_pa)
                };
                let tb = (hi as usize) / TILE_B;
                if tb >= b0 && tb < b1 {
                    *deg_ptr.add(lo as usize) += 1;
                }
            }
        }

        let mut indptr = Vec::with_capacity(n + 1);
        indptr.push(0u32);
        let mut sum = 0u32;
        let mut cur = deg;
        for d in &mut cur {
            let cnt = *d;
            *d = sum;
            sum += cnt;
            indptr.push(sum);
        }
        debug_assert_eq!(sum as usize, batch_edges);

        let mut p_nbrs: Vec<u32> = Vec::with_capacity(batch_edges);
        // SAFETY: `cur[lo]` starts at `indptr[lo]` and advances `deg[lo]` times, initializing
        // `0..batch_edges` before `set_len(batch_edges)`.
        unsafe {
            let perm_ptr = perm.as_ptr();
            let cur_ptr = cur.as_mut_ptr();
            let out_ptr = p_nbrs.as_mut_ptr();
            let mut prev_u = u32::MAX;
            let mut prev_pa = 0u32;
            for (&u, &v) in u_slice.iter().zip(v_slice.iter()) {
                if u != prev_u {
                    prev_u = u;
                    prev_pa = *perm_ptr.add(u as usize);
                }
                let pb = *perm_ptr.add(v as usize);
                let (lo, hi) = if prev_pa < pb {
                    (prev_pa, pb)
                } else {
                    (pb, prev_pa)
                };
                let tb = (hi as usize) / TILE_B;
                if tb >= b0 && tb < b1 {
                    let pos = *cur_ptr.add(lo as usize) as usize;
                    *out_ptr.add(pos) = hi;
                    *cur_ptr.add(lo as usize) = (pos + 1) as u32;
                }
            }
            p_nbrs.set_len(batch_edges);
        }
        drop(cur);

        let batch_tiles_len = b1 - b0;
        let mut batch_tiles: Vec<VTile> = tile_counts[b0..b1]
            .iter()
            .map(|&cnt| new_tile_with_cap(cnt))
            .collect();
        let mut pending = vec![
            PendingRun {
                u: u32::MAX,
                cnt: 0,
                v0: 0,
                v1: 0,
            };
            batch_tiles_len
        ];
        for (a, win) in indptr.windows(2).enumerate() {
            let s = win[0] as usize;
            let e = win[1] as usize;
            let a_u32 = a as u32;
            for &b in &p_nbrs[s..e] {
                let bi = b as usize;
                let tb = bi / TILE_B;
                let lv = (bi - tb * TILE_B) as u16;
                let rel_tb = tb - b0;
                push_pending_edge(&mut batch_tiles[rel_tb], &mut pending[rel_tb], a_u32, lv);
            }
        }
        for (tile, &p) in batch_tiles.iter_mut().zip(pending.iter()) {
            flush_pending(tile, p);
        }
        tiles.extend(batch_tiles);
        b0 = b1;
    }
    tiles
}

pub(super) fn build_vtiles(n: usize, u_slice: &[u32], v_slice: &[u32], perm: &[u32]) -> Vec<VTile> {
    if u_slice.is_empty() {
        return Vec::new();
    }
    let num_tiles = n.div_ceil(TILE_B);
    if u_slice.len() > 1_000_000 && num_tiles > 4 {
        build_vtiles_batched(n, u_slice, v_slice, perm, 4)
    } else {
        build_vtiles_unbatched(n, u_slice, v_slice, perm)
    }
}

pub(super) fn normalize_row_scale_into(
    row_scale: &[f64],
    inv_perm: &[u32],
    out: &mut [f32],
) -> f64 {
    assert!(out.len() >= inv_perm.len());
    let max_r = row_scale.iter().copied().fold(0.0_f64, f64::max);
    let norm = if max_r > 0.0 && max_r.is_finite() {
        max_r
    } else {
        1.0
    };
    let inv_norm = 1.0 / norm;
    for (dst, &orig) in out.iter_mut().zip(inv_perm.iter()) {
        *dst = (row_scale[orig as usize] * inv_norm) as f32;
    }
    norm
}

pub(super) fn permute_row_scale_f64_into(row_scale: &[f64], inv_perm: &[u32], out: &mut [f64]) {
    assert!(out.len() >= inv_perm.len());
    for (dst, &orig) in out.iter_mut().zip(inv_perm.iter()) {
        *dst = row_scale[orig as usize];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batched_build_vtiles_matches_unbatched_bit_for_bit() {
        let n = TILE_B * 5 + 17;
        let mut perm: Vec<u32> = (0..n as u32).collect();
        // Reverse permutation inside each block to scramble `(lo, hi)` across all 6 tiles.
        perm.reverse();

        let mut u_slice = Vec::new();
        let mut v_slice = Vec::new();
        for u in (0..n as u32).step_by(37) {
            for t in 0..6u32 {
                let v = ((t as usize * TILE_B + (u as usize % 97) + 1) % n) as u32;
                if u != v {
                    u_slice.push(u);
                    v_slice.push(v);
                }
            }
            // Add an extra run >= 3 inside tile 0 so `v_local` and `u_runs` are also exercised.
            for off in 1..=4u32 {
                let v = (u + off) % (n as u32);
                if u != v {
                    u_slice.push(u);
                    v_slice.push(v);
                }
            }
        }

        let unbatched = build_vtiles_unbatched(n, &u_slice, &v_slice, &perm);
        let batched = build_vtiles_batched(n, &u_slice, &v_slice, &perm, 4);
        assert_eq!(unbatched, batched);
    }
}

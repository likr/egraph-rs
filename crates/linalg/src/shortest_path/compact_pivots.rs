use egraph_core::{CoreError, CoreResult, DeterministicRng, Graph};

/// Compact pivot-major shortest-path distance storage returned by
/// [`select_maxmin_sp_pivots_with_compact_distances`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompactPivotDistances {
    /// Compact `u8` hop distances (`u8::MAX` for unreachable pairs) when all reachable distances `< 255`.
    U8(Vec<u8>),
    /// Full `u32` hop distances (`u32::MAX` for unreachable pairs) fallback when distances `>= 255`.
    U32(Vec<u32>),
}

fn pick_first_pivot_compact<W>(graph: &Graph<W>, seed: u64, min_degree: usize) -> u32 {
    let n = graph.num_nodes();
    let indptr = graph.indptr();
    let mut core_count = 0usize;
    let mut non_iso_count = 0usize;
    for u in 0..n {
        let deg = (indptr[u + 1] - indptr[u]) as usize;
        if deg >= min_degree {
            core_count += 1;
        }
        if deg > 0 {
            non_iso_count += 1;
        }
    }

    let mut rng = DeterministicRng::from_seed_u64(seed);
    if core_count > 0 {
        let mut pick = rng.gen_range_usize(core_count);
        for u in 0..n {
            if (indptr[u + 1] - indptr[u]) as usize >= min_degree {
                if pick == 0 {
                    return u as u32;
                }
                pick -= 1;
            }
        }
    } else if non_iso_count > 0 {
        let mut pick = rng.gen_range_usize(non_iso_count);
        for u in 0..n {
            if indptr[u + 1] > indptr[u] {
                if pick == 0 {
                    return u as u32;
                }
                pick -= 1;
            }
        }
    }
    rng.gen_range_usize(n) as u32
}

fn build_pivot_bitsets<W>(graph: &Graph<W>, min_degree: usize) -> (Vec<u64>, Vec<u64>, Vec<u64>) {
    let n = graph.num_nodes();
    let words = n.div_ceil(64);
    let chosen_bits = vec![0u64; words];
    let mut deg_ge_min = vec![0u64; words];
    let mut non_iso = vec![0u64; words];
    let indptr = graph.indptr();
    for w in 0..words {
        let base = w * 64;
        let end = (base + 64).min(n);
        let mut bm = 0u64;
        let mut bn = 0u64;
        for u in base..end {
            let deg = (indptr[u + 1] - indptr[u]) as usize;
            let bit = 1u64 << (u - base);
            if deg >= min_degree {
                bm |= bit;
            }
            if deg > 0 {
                bn |= bit;
            }
        }
        deg_ge_min[w] = bm;
        non_iso[w] = bn;
    }
    (chosen_bits, deg_ge_min, non_iso)
}

fn bfs_from_u8<W>(
    graph: &Graph<W>,
    source: usize,
    dist_out: &mut [u8],
    queue: &mut Vec<u32>,
    bits: &mut Vec<u64>,
) -> CoreResult<bool> {
    let n = graph.num_nodes();
    if u32::try_from(n).is_err() {
        return Err(CoreError::invalid_csr("num_nodes exceeds u32::MAX"));
    }
    if dist_out.len() != n {
        return Err(CoreError::dimension_mismatch(
            n,
            dist_out.len(),
            "bfs_from_u8::dist_out",
        ));
    }
    if source >= n {
        return Err(CoreError::index_out_of_bounds(
            source,
            n,
            "bfs_from_u8::source",
        ));
    }

    queue.clear();
    if queue.capacity() < n {
        queue.reserve(n - queue.capacity());
    }
    let words = n.div_ceil(64);
    if bits.len() < words {
        bits.resize(words, 0);
    } else {
        bits[..words].fill(0);
    }
    dist_out.fill(u8::MAX);
    if n == 0 {
        return Ok(true);
    }

    let indptr = graph.indptr();
    let indices = graph.indices();
    assert!(indptr.len() > n);
    // SAFETY: `queue` has capacity `>= n` and each vertex `< n` is enqueued at most once via
    // `bits`; `dist_out` has len `n` and `indptr` has len `> n`.
    unsafe {
        let bits_ptr = bits.as_mut_ptr();
        let dist_ptr = dist_out.as_mut_ptr();
        let q_ptr = queue.as_mut_ptr();
        let indptr_ptr = indptr.as_ptr();
        let indices_ptr = indices.as_ptr();

        *bits_ptr.add(source >> 6) |= 1u64 << (source & 63);
        *dist_ptr.add(source) = 0;
        *q_ptr = source as u32;
        let mut head = 0usize;
        let mut tail = 1usize;
        let mut level_end = 1usize;
        let mut next_dist = 1u32;
        while head < tail {
            while head < level_end {
                let u = *q_ptr.add(head) as usize;
                head += 1;
                let s = *indptr_ptr.add(u) as usize;
                let e = *indptr_ptr.add(u + 1) as usize;
                for &v in core::slice::from_raw_parts(indices_ptr.add(s), e - s) {
                    let vi = v as usize;
                    let word = vi >> 6;
                    let mask = 1u64 << (vi & 63);
                    let w = *bits_ptr.add(word);
                    if (w & mask) == 0 {
                        if next_dist >= u8::MAX as u32 {
                            return Ok(false);
                        }
                        *bits_ptr.add(word) = w | mask;
                        *dist_ptr.add(vi) = next_dist as u8;
                        *q_ptr.add(tail) = v;
                        tail += 1;
                        if tail == n {
                            return Ok(true);
                        }
                    }
                }
            }
            level_end = tail;
            next_dist += 1;
        }
    }
    Ok(true)
}

fn select_next_maxmin_pivot_bitsets_u8(
    chosen_bits: &[u64],
    deg_ge_min: &[u64],
    non_iso: &[u64],
    min_dist: &mut [u8],
    bfs_dist: &[u8],
) -> CoreResult<u32> {
    let mut best_core_u = 0usize;
    let mut best_core_d1 = 0u32;
    let mut best_non_iso_u = 0usize;
    let mut best_non_iso_d1 = 0u32;
    let mut best_any_u = 0usize;
    let mut best_any_d1 = 0u32;

    for (u, (md, &bd)) in min_dist.iter_mut().zip(bfs_dist.iter()).enumerate() {
        let d = (*md).min(bd);
        *md = d;
        let d1 = (d as u32) + 1;
        let thr = best_core_d1.min(best_non_iso_d1).min(best_any_d1);
        if d1 > thr {
            let word = u >> 6;
            let bit = 1u64 << (u & 63);
            if (chosen_bits[word] & bit) != 0 {
                continue;
            }
            if d1 > best_core_d1 && (deg_ge_min[word] & bit) != 0 {
                best_core_d1 = d1;
                best_core_u = u;
            }
            if d1 > best_non_iso_d1 && (non_iso[word] & bit) != 0 {
                best_non_iso_d1 = d1;
                best_non_iso_u = u;
            }
            if d1 > best_any_d1 {
                best_any_d1 = d1;
                best_any_u = u;
            }
        }
    }

    if best_core_d1 > 0 {
        Ok(best_core_u as u32)
    } else if best_non_iso_d1 > 0 {
        Ok(best_non_iso_u as u32)
    } else if best_any_d1 > 0 {
        Ok(best_any_u as u32)
    } else {
        Err(CoreError::numerical_breakdown(
            "no unchosen vertex available for MaxMin pivot",
        ))
    }
}

/// Selects up to `num_pivots` Core-First MaxMin shortest-path pivots while populating the
/// pivot-major `(k, n)` hop-distance matrix using `u8` storage whenever all reachable distances
/// are strictly less than `255`, falling back to `u32` otherwise.
pub fn select_maxmin_sp_pivots_with_compact_distances<W>(
    graph: &Graph<W>,
    num_pivots: usize,
    seed: u64,
    min_degree: usize,
) -> CoreResult<(Vec<u32>, CompactPivotDistances)> {
    let n = graph.num_nodes();
    if n == 0 || num_pivots == 0 {
        return Ok((Vec::new(), CompactPivotDistances::U8(Vec::new())));
    }
    let target = num_pivots.min(n);
    let total = n
        .checked_mul(target)
        .ok_or_else(|| CoreError::invalid_input("pivot_mds distance matrix size overflow"))?;
    let mut distances_kn = vec![u8::MAX; total];
    let mut queue = Vec::with_capacity(n);
    let mut bits = vec![0u64; n.div_ceil(64)];

    if target == n {
        let pivots: Vec<u32> = (0..n as u32).collect();
        for (col, &p) in pivots.iter().enumerate() {
            if !bfs_from_u8(
                graph,
                p as usize,
                &mut distances_kn[col * n..(col + 1) * n],
                &mut queue,
                &mut bits,
            )? {
                drop(distances_kn);
                let (pivots, d32) = super::select_maxmin_sp_pivots_with_distances_u32(
                    graph, num_pivots, seed, min_degree,
                )?;
                return Ok((pivots, CompactPivotDistances::U32(d32)));
            }
        }
        return Ok((pivots, CompactPivotDistances::U8(distances_kn)));
    }

    let first_pivot = pick_first_pivot_compact(graph, seed, min_degree);
    let mut pivots = Vec::with_capacity(target);
    let (mut chosen_bits, deg_ge_min, non_iso) = build_pivot_bitsets(graph, min_degree);
    let mut min_dist = vec![u8::MAX; n];

    pivots.push(first_pivot);
    let fp = first_pivot as usize;
    chosen_bits[fp >> 6] |= 1u64 << (fp & 63);
    let mut last = fp;

    for col in 0..(target - 1) {
        let bfs_slice = &mut distances_kn[col * n..(col + 1) * n];
        if !bfs_from_u8(graph, last, bfs_slice, &mut queue, &mut bits)? {
            drop(distances_kn);
            drop(min_dist);
            let (pivots, d32) = super::select_maxmin_sp_pivots_with_distances_u32(
                graph, num_pivots, seed, min_degree,
            )?;
            return Ok((pivots, CompactPivotDistances::U32(d32)));
        }
        let next_pivot = select_next_maxmin_pivot_bitsets_u8(
            &chosen_bits,
            &deg_ge_min,
            &non_iso,
            &mut min_dist,
            bfs_slice,
        )?;
        let np = next_pivot as usize;
        chosen_bits[np >> 6] |= 1u64 << (np & 63);
        pivots.push(next_pivot);
        last = np;
    }

    if let Some(&last_pivot) = pivots.last() {
        let last_col = pivots.len() - 1;
        if !bfs_from_u8(
            graph,
            last_pivot as usize,
            &mut distances_kn[last_col * n..(last_col + 1) * n],
            &mut queue,
            &mut bits,
        )? {
            drop(distances_kn);
            drop(min_dist);
            let (pivots, d32) = super::select_maxmin_sp_pivots_with_distances_u32(
                graph, num_pivots, seed, min_degree,
            )?;
            return Ok((pivots, CompactPivotDistances::U32(d32)));
        }
    }
    Ok((pivots, CompactPivotDistances::U8(distances_kn)))
}

#[cfg(test)]
mod tests {
    use egraph_core::Graph;

    use super::*;
    use crate::select_maxmin_sp_pivots_with_distances_u32;

    #[test]
    fn compact_pivots_match_u32_on_disconnected_graph() {
        let edges = [(0, 1), (1, 2), (2, 3), (4, 5), (5, 6)];
        let g = Graph::<()>::from_unweighted_edges(8, &edges, false, false).unwrap();
        let (p32, d32) = select_maxmin_sp_pivots_with_distances_u32(&g, 5, 42, 2).unwrap();
        let (p8, d8) = select_maxmin_sp_pivots_with_compact_distances(&g, 5, 42, 2).unwrap();
        assert_eq!(p8, p32);
        match d8 {
            CompactPivotDistances::U8(v) => {
                assert_eq!(v.len(), d32.len());
                for (a, b) in v.into_iter().zip(d32) {
                    if b == u32::MAX {
                        assert_eq!(a, u8::MAX);
                    } else {
                        assert_eq!(u32::from(a), b);
                    }
                }
            }
            CompactPivotDistances::U32(_) => panic!("expected U8 compact distances"),
        }
    }

    #[test]
    fn compact_pivots_fall_back_to_u32_on_diameter_ge_255() {
        let edges: Vec<(u32, u32)> = (0..260u32).map(|i| (i, i + 1)).collect();
        let g = Graph::<()>::from_unweighted_edges(261, &edges, false, false).unwrap();
        let (p32, d32) = select_maxmin_sp_pivots_with_distances_u32(&g, 4, 7, 2).unwrap();
        let (p8, d8) = select_maxmin_sp_pivots_with_compact_distances(&g, 4, 7, 2).unwrap();
        assert_eq!(p8, p32);
        assert_eq!(d8, CompactPivotDistances::U32(d32));
    }
}

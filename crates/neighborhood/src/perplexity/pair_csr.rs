//! Shared CSR pair validation, compaction, coarse 2-hop partitioning, and 3-way merge scatter
//! helpers for row-normalized 1+2-hop probability builders.

use egraph_core::{CoreError, CoreResult};

use super::probabilities::SparseProbabilities;

pub(super) fn validate_pair_slice(
    n_nodes: usize,
    u_slice: &[u32],
    v_slice: &[u32],
    context: &'static str,
) -> CoreResult<()> {
    if u_slice.len() != v_slice.len() {
        return Err(CoreError::dimension_mismatch(
            u_slice.len(),
            v_slice.len(),
            context,
        ));
    }
    let mut prev: Option<(u32, u32)> = None;
    for (&u, &v) in u_slice.iter().zip(v_slice.iter()) {
        if (u as usize) >= n_nodes {
            return Err(CoreError::index_out_of_bounds(u as usize, n_nodes, context));
        }
        if (v as usize) >= n_nodes {
            return Err(CoreError::index_out_of_bounds(v as usize, n_nodes, context));
        }
        if u >= v {
            return Err(CoreError::invalid_csr(format!(
                "{context}: pairs must satisfy u < v, got ({u}, {v})"
            )));
        }
        if let Some(p) = prev
            && p >= (u, v)
        {
            return Err(CoreError::invalid_csr(format!(
                "{context}: pairs must be strictly sorted and duplicate-free, got {p:?} before ({u}, {v})"
            )));
        }
        prev = Some((u, v));
    }
    Ok(())
}

pub(super) fn validate_disjoint_sorted_pairs(
    u1: &[u32],
    v1: &[u32],
    u2: &[u32],
    v2: &[u32],
    context: &'static str,
) -> CoreResult<()> {
    let mut i1 = 0usize;
    let mut i2 = 0usize;
    while i1 < u1.len() && i2 < u2.len() {
        let p1 = (u1[i1], v1[i1]);
        let p2 = (u2[i2], v2[i2]);
        if p1 == p2 {
            return Err(CoreError::invalid_input(format!(
                "{context}: 1-hop and 2-hop pairs must be disjoint, found duplicate {p1:?}"
            )));
        }
        if p1 < p2 {
            i1 += 1;
        } else {
            i2 += 1;
        }
    }
    Ok(())
}

pub(super) fn compact_csr_rows(
    n_nodes: usize,
    indptr: &[u32],
    cursor: &[usize],
    indices: &mut Vec<u32>,
    values: &mut Vec<f64>,
) -> Vec<u32> {
    let mut write = 0usize;
    let mut new_indptr = Vec::with_capacity(n_nodes + 1);
    new_indptr.push(0u32);
    for u in 0..n_nodes {
        let row_start = indptr[u] as usize;
        let row_end = cursor[u];
        let row_len = row_end - row_start;
        if write != row_start && row_len > 0 {
            indices.copy_within(row_start..row_end, write);
            values.copy_within(row_start..row_end, write);
        }
        write += row_len;
        new_indptr.push(write as u32);
    }
    indices.truncate(write);
    values.truncate(write);
    new_indptr
}

#[inline(always)]
fn edge_hash_u32(u: u32, v: u32) -> u32 {
    let mut z = ((u as u64) << 32) | (v as u64);
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 32) as u32
}

pub(super) fn partition_coarse_2hop(
    n: usize,
    u2: &mut [u32],
    v2: &mut [u32],
    coarse_max_2hop_per_node: usize,
) -> usize {
    let len2 = u2.len();
    assert!(v2.len() == len2);
    if len2 == 0 || coarse_max_2hop_per_node == 0 {
        return 0;
    }

    // `state[i]` initially holds total 2-hop degree, then packs `(row_prob_u32 << 32) | deg_coarse`.
    let mut state = vec![0u64; n];
    let mut row_end = vec![0u32; n];
    let mut idx = 0usize;
    let mut prev_u = 0usize;
    while idx < len2 {
        let u = u2[idx];
        let ui = u as usize;
        assert!(ui < n);
        while prev_u < ui {
            row_end[prev_u] = idx as u32;
            prev_u += 1;
        }
        let start = idx;
        while idx < len2 && u2[idx] == u {
            let vi = v2[idx] as usize;
            assert!(vi < n);
            state[vi] += 1;
            idx += 1;
        }
        state[ui] += (idx - start) as u64;
        row_end[ui] = idx as u32;
        prev_u = ui + 1;
    }
    while prev_u < n {
        row_end[prev_u] = len2 as u32;
        prev_u += 1;
    }
    let cap_u32 = coarse_max_2hop_per_node.min(u32::MAX as usize) as u32;
    let cap_u64 = cap_u32 as u64;
    if state.iter().all(|&d| d <= cap_u64) {
        return len2;
    }

    let cap_scaled = (coarse_max_2hop_per_node as f64) * 4_294_967_296.0_f64;
    for s in &mut state {
        let d = *s as u32;
        let p: u32 = if d <= cap_u32 {
            u32::MAX
        } else {
            let prob = cap_scaled / (d as f64);
            if prob >= (u32::MAX as f64) {
                u32::MAX
            } else {
                prob as u32
            }
        };
        *s = (p as u64) << 32;
    }

    let mut coarse_flags = vec![0u64; len2.div_ceil(64)];
    let mut coarse_len = 0usize;
    let mut retry_rows: Vec<(u32, usize, usize)> = Vec::new();
    let state_ptr = state.as_mut_ptr();
    let flags_ptr = coarse_flags.as_mut_ptr();
    let re_ptr = row_end.as_ptr();

    let mut idx = 0usize;
    // SAFETY: Pass 1 verified `u2.len() == v2.len() == len2` and every vertex index `< n == state.len()`.
    unsafe {
        while idx < len2 {
            let u = *u2.get_unchecked(idx);
            let ui = u as usize;
            let row_start = idx;
            let r_end = *re_ptr.add(ui) as usize;
            let su = *state_ptr.add(ui);
            let mut du = su as u32;
            let mut had_hash_skip = false;
            if du < cap_u32 {
                let p_u = (su >> 32) as u32;
                while idx < r_end {
                    let v = *v2.get_unchecked(idx);
                    let vi = v as usize;
                    let sv = *state_ptr.add(vi);
                    let dv = sv as u32;
                    if dv < cap_u32 {
                        let pv = (sv >> 32) as u32;
                        let p = p_u.min(pv);
                        if p == u32::MAX || edge_hash_u32(u, v) < p {
                            *flags_ptr.add(idx >> 6) |= 1u64 << (idx & 63);
                            du += 1;
                            *state_ptr.add(vi) = sv + 1;
                            coarse_len += 1;
                            if du >= cap_u32 {
                                break;
                            }
                        } else {
                            had_hash_skip = true;
                        }
                    }
                    idx += 1;
                }
                let su_now = *state_ptr.add(ui);
                *state_ptr.add(ui) = (su_now & !0xFFFF_FFFF_u64) | (du as u64);
                if du < cap_u32 && had_hash_skip {
                    retry_rows.push((u, row_start, r_end));
                }
            }
            idx = r_end;
        }

        for &(u, row_start, row_end) in &retry_rows {
            let ui = u as usize;
            let su = *state_ptr.add(ui);
            let mut du = su as u32;
            if du >= cap_u32 {
                continue;
            }
            for pos in row_start..row_end {
                let word = pos >> 6;
                let bit = 1u64 << (pos & 63);
                if (*flags_ptr.add(word) & bit) != 0 {
                    continue;
                }
                let vi = *v2.get_unchecked(pos) as usize;
                let sv = *state_ptr.add(vi);
                if (sv as u32) < cap_u32 {
                    *flags_ptr.add(word) |= bit;
                    du += 1;
                    *state_ptr.add(vi) = sv + 1;
                    coarse_len += 1;
                    if du >= cap_u32 {
                        break;
                    }
                }
            }
            let su_now = *state_ptr.add(ui);
            *state_ptr.add(ui) = (su_now & !0xFFFF_FFFF_u64) | (du as u64);
        }
    }

    if coarse_len == 0 || coarse_len == len2 {
        return coarse_len;
    }

    // Stable partition preserving sorted (u, v) order inside both [0..coarse_len] and [coarse_len..len2]
    // using at most min(coarse_len, len2 - coarse_len) <= len2 / 2 temporary storage.
    let fine_len = len2 - coarse_len;
    let full_words = len2 >> 6;
    if coarse_len <= fine_len {
        let mut tmp_u = Vec::with_capacity(coarse_len);
        let mut tmp_v = Vec::with_capacity(coarse_len);
        let mut write_fine = 0usize;
        // SAFETY: `full_words * 64 <= len2 == u2.len() == v2.len()` and `write_fine <= base`.
        unsafe {
            let u_ptr = u2.as_mut_ptr();
            let v_ptr = v2.as_mut_ptr();
            for (w_idx, &word) in coarse_flags[..full_words].iter().enumerate() {
                let base = w_idx << 6;
                if word == 0 {
                    if write_fine != base {
                        std::ptr::copy(u_ptr.add(base), u_ptr.add(write_fine), 64);
                        std::ptr::copy(v_ptr.add(base), v_ptr.add(write_fine), 64);
                    }
                    write_fine += 64;
                } else {
                    let mut m = word;
                    for k in 0..64 {
                        let pos = base + k;
                        let uu = *u_ptr.add(pos);
                        let vv = *v_ptr.add(pos);
                        if (m & 1) != 0 {
                            tmp_u.push(uu);
                            tmp_v.push(vv);
                        } else {
                            *u_ptr.add(write_fine) = uu;
                            *v_ptr.add(write_fine) = vv;
                            write_fine += 1;
                        }
                        m >>= 1;
                    }
                }
            }
            for idx in (full_words << 6)..len2 {
                let uu = *u_ptr.add(idx);
                let vv = *v_ptr.add(idx);
                if (*flags_ptr.add(idx >> 6) & (1u64 << (idx & 63))) != 0 {
                    tmp_u.push(uu);
                    tmp_v.push(vv);
                } else {
                    *u_ptr.add(write_fine) = uu;
                    *v_ptr.add(write_fine) = vv;
                    write_fine += 1;
                }
            }
        }
        u2.copy_within(0..write_fine, coarse_len);
        v2.copy_within(0..write_fine, coarse_len);
        u2[..coarse_len].copy_from_slice(&tmp_u);
        v2[..coarse_len].copy_from_slice(&tmp_v);
    } else {
        let mut tmp_u: Vec<u32> = Vec::with_capacity(fine_len);
        let mut tmp_v: Vec<u32> = Vec::with_capacity(fine_len);
        let mut write_coarse = 0usize;
        let mut write_fine = 0usize;
        // SAFETY: `full_words * 64 <= len2 == u2.len() == v2.len()`, `write_coarse <= coarse_len`,
        // and `write_fine <= fine_len == tmp_u.capacity() == tmp_v.capacity()`.
        unsafe {
            let u_ptr = u2.as_mut_ptr();
            let v_ptr = v2.as_mut_ptr();
            let tu_ptr = tmp_u.as_mut_ptr();
            let tv_ptr = tmp_v.as_mut_ptr();
            for (w_idx, &word) in coarse_flags[..full_words].iter().enumerate() {
                let base = w_idx << 6;
                if word == u64::MAX {
                    if write_coarse != base {
                        std::ptr::copy(u_ptr.add(base), u_ptr.add(write_coarse), 64);
                        std::ptr::copy(v_ptr.add(base), v_ptr.add(write_coarse), 64);
                    }
                    write_coarse += 64;
                } else if word == 0 {
                    std::ptr::copy_nonoverlapping(u_ptr.add(base), tu_ptr.add(write_fine), 64);
                    std::ptr::copy_nonoverlapping(v_ptr.add(base), tv_ptr.add(write_fine), 64);
                    write_fine += 64;
                } else {
                    let mut m = word;
                    for k in 0..64 {
                        let pos = base + k;
                        let uu = *u_ptr.add(pos);
                        let vv = *v_ptr.add(pos);
                        if (m & 1) != 0 {
                            *u_ptr.add(write_coarse) = uu;
                            *v_ptr.add(write_coarse) = vv;
                            write_coarse += 1;
                        } else {
                            *tu_ptr.add(write_fine) = uu;
                            *tv_ptr.add(write_fine) = vv;
                            write_fine += 1;
                        }
                        m >>= 1;
                    }
                }
            }
            for idx in (full_words << 6)..len2 {
                let (uu, vv) = (*u_ptr.add(idx), *v_ptr.add(idx));
                if (*flags_ptr.add(idx >> 6) & (1u64 << (idx & 63))) != 0 {
                    *u_ptr.add(write_coarse) = uu;
                    *v_ptr.add(write_coarse) = vv;
                    write_coarse += 1;
                } else {
                    *tu_ptr.add(write_fine) = uu;
                    *tv_ptr.add(write_fine) = vv;
                    write_fine += 1;
                }
            }
            tmp_u.set_len(write_fine);
            tmp_v.set_len(write_fine);
        }
        u2[coarse_len..].copy_from_slice(&tmp_u);
        v2[coarse_len..].copy_from_slice(&tmp_v);
    }

    coarse_len
}

#[allow(clippy::too_many_arguments)]
pub(super) fn expand_three_way_to_csr(
    n: usize,
    a_u: &[u32],
    a_v: &[u32],
    b_u: &[u32],
    b_v: &[u32],
    c_u: &[u32],
    c_v: &[u32],
    row_scale_1hop: &[f64],
    row_scale_2hop: &[f64],
    deg_scale: &[f64],
) -> CoreResult<SparseProbabilities> {
    let total_pairs = a_u
        .len()
        .saturating_add(b_u.len())
        .saturating_add(c_u.len());
    if n < 2 || total_pairs == 0 {
        return Ok(SparseProbabilities::empty(n));
    }
    let total_nnz = total_pairs.saturating_mul(2);
    if u32::try_from(total_nnz).is_err() {
        return Err(CoreError::invalid_csr(
            "SparseProbabilities nnz exceeds u32::MAX",
        ));
    }
    let mut deg = vec![0usize; n];
    for (us, vs) in [(a_u, a_v), (b_u, b_v), (c_u, c_v)] {
        for (&u, &v) in us.iter().zip(vs.iter()) {
            deg[u as usize] += 1;
            deg[v as usize] += 1;
        }
    }
    let mut indptr = Vec::with_capacity(n + 1);
    indptr.push(0u32);
    let mut running = 0usize;
    for &d in &deg {
        running += d;
        indptr.push(running as u32);
    }
    drop(deg);

    let mut cursor: Vec<usize> = indptr[..n].iter().map(|&p| p as usize).collect();
    let mut indices = vec![0u32; running];
    let mut values = vec![0.0_f64; running];
    let (mut ia, mut ib, mut ic, mut any_dropped) = (0usize, 0usize, 0usize, false);
    while ia < a_u.len() || ib < b_u.len() || ic < c_u.len() {
        let pa = if ia < a_u.len() {
            (a_u[ia], a_v[ia])
        } else {
            (u32::MAX, u32::MAX)
        };
        let pb = if ib < b_u.len() {
            (b_u[ib], b_v[ib])
        } else {
            (u32::MAX, u32::MAX)
        };
        let pc = if ic < c_u.len() {
            (c_u[ic], c_v[ic])
        } else {
            (u32::MAX, u32::MAX)
        };
        let (u, v, is_1hop) = if pa <= pb && pa <= pc {
            ia += 1;
            (pa.0, pa.1, true)
        } else if pb <= pc {
            ib += 1;
            (pb.0, pb.1, false)
        } else {
            ic += 1;
            (pc.0, pc.1, false)
        };

        let ui = u as usize;
        let vi = v as usize;
        let s_uv = if deg_scale.is_empty() {
            1.0
        } else {
            deg_scale[ui] * deg_scale[vi]
        };
        let rs = if is_1hop {
            row_scale_1hop
        } else {
            row_scale_2hop
        };
        let p_sym = s_uv * (rs[ui] + rs[vi]);
        if p_sym.is_finite() && p_sym > 0.0 {
            let pu = cursor[ui];
            indices[pu] = v;
            values[pu] = p_sym;
            cursor[ui] = pu + 1;

            let pv = cursor[vi];
            indices[pv] = u;
            values[pv] = p_sym;
            cursor[vi] = pv + 1;
        } else {
            any_dropped = true;
        }
    }

    if any_dropped {
        indptr = compact_csr_rows(n, &indptr, &cursor, &mut indices, &mut values);
    }

    Ok(SparseProbabilities::from_validated_parts(
        n, indptr, indices, values,
    ))
}

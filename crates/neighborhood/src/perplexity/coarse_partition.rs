#[inline(always)]
fn edge_hash_u32(u: u32, v: u32) -> u32 {
    let mut z = ((u as u64) << 32) | (v as u64);
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 32) as u32
}

unsafe fn finish_partition_small_coarse<const HAS_W: bool>(
    len2: usize,
    coarse_len: usize,
    coarse_flags: &[u64],
    u2: &mut [u32],
    v2: &mut [u32],
    mut w2: Option<&mut [f32]>,
) {
    let full_words = len2 >> 6;
    let mut tmp_u = Vec::with_capacity(coarse_len);
    let mut tmp_v = Vec::with_capacity(coarse_len);
    let mut tmp_w = if HAS_W {
        Vec::with_capacity(coarse_len)
    } else {
        Vec::new()
    };
    let mut write_fine = 0usize;
    let flags_ptr = coarse_flags.as_ptr();
    let u_ptr = u2.as_mut_ptr();
    let v_ptr = v2.as_mut_ptr();
    let w_ptr = w2
        .as_deref_mut()
        .map_or(std::ptr::null_mut(), <[f32]>::as_mut_ptr);

    // SAFETY: `full_words * 64 <= len2 == u2.len() == v2.len()` (and `w2.len()` if `HAS_W`) and `write_fine <= base`.
    unsafe {
        for (w_idx, &word) in coarse_flags[..full_words].iter().enumerate() {
            let base = w_idx << 6;
            if word == 0 {
                if write_fine != base {
                    std::ptr::copy(u_ptr.add(base), u_ptr.add(write_fine), 64);
                    std::ptr::copy(v_ptr.add(base), v_ptr.add(write_fine), 64);
                    if HAS_W {
                        std::ptr::copy(w_ptr.add(base), w_ptr.add(write_fine), 64);
                    }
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
                        if HAS_W {
                            tmp_w.push(*w_ptr.add(pos));
                        }
                    } else {
                        *u_ptr.add(write_fine) = uu;
                        *v_ptr.add(write_fine) = vv;
                        if HAS_W {
                            *w_ptr.add(write_fine) = *w_ptr.add(pos);
                        }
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
                if HAS_W {
                    tmp_w.push(*w_ptr.add(idx));
                }
            } else {
                *u_ptr.add(write_fine) = uu;
                *v_ptr.add(write_fine) = vv;
                if HAS_W {
                    *w_ptr.add(write_fine) = *w_ptr.add(idx);
                }
                write_fine += 1;
            }
        }
    }
    u2.copy_within(0..write_fine, coarse_len);
    v2.copy_within(0..write_fine, coarse_len);
    u2[..coarse_len].copy_from_slice(&tmp_u);
    v2[..coarse_len].copy_from_slice(&tmp_v);
    if let Some(w_slice) = w2 {
        w_slice.copy_within(0..write_fine, coarse_len);
        w_slice[..coarse_len].copy_from_slice(&tmp_w);
    }
}

unsafe fn finish_partition_large_coarse<const HAS_W: bool>(
    len2: usize,
    coarse_len: usize,
    coarse_flags: &[u64],
    u2: &mut [u32],
    v2: &mut [u32],
    mut w2: Option<&mut [f32]>,
) {
    let fine_len = len2 - coarse_len;
    let full_words = len2 >> 6;
    let mut tmp_u: Vec<u32> = Vec::with_capacity(fine_len);
    let mut tmp_v: Vec<u32> = Vec::with_capacity(fine_len);
    let mut tmp_w: Vec<f32> = if HAS_W {
        Vec::with_capacity(fine_len)
    } else {
        Vec::new()
    };
    let mut write_coarse = 0usize;
    let mut write_fine = 0usize;
    let flags_ptr = coarse_flags.as_ptr();
    let u_ptr = u2.as_mut_ptr();
    let v_ptr = v2.as_mut_ptr();
    let w_ptr = w2
        .as_deref_mut()
        .map_or(std::ptr::null_mut(), <[f32]>::as_mut_ptr);
    let tu_ptr = tmp_u.as_mut_ptr();
    let tv_ptr = tmp_v.as_mut_ptr();
    let tw_ptr = tmp_w.as_mut_ptr();

    // SAFETY: `full_words * 64 <= len2 == u2.len() == v2.len()` (and `w2.len()` if `HAS_W`),
    // `write_coarse <= coarse_len`, and `write_fine <= fine_len == tmp_u.capacity()`.
    unsafe {
        for (w_idx, &word) in coarse_flags[..full_words].iter().enumerate() {
            let base = w_idx << 6;
            if word == u64::MAX {
                if write_coarse != base {
                    std::ptr::copy(u_ptr.add(base), u_ptr.add(write_coarse), 64);
                    std::ptr::copy(v_ptr.add(base), v_ptr.add(write_coarse), 64);
                    if HAS_W {
                        std::ptr::copy(w_ptr.add(base), w_ptr.add(write_coarse), 64);
                    }
                }
                write_coarse += 64;
            } else if word == 0 {
                std::ptr::copy_nonoverlapping(u_ptr.add(base), tu_ptr.add(write_fine), 64);
                std::ptr::copy_nonoverlapping(v_ptr.add(base), tv_ptr.add(write_fine), 64);
                if HAS_W {
                    std::ptr::copy_nonoverlapping(w_ptr.add(base), tw_ptr.add(write_fine), 64);
                }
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
                        if HAS_W {
                            *w_ptr.add(write_coarse) = *w_ptr.add(pos);
                        }
                        write_coarse += 1;
                    } else {
                        *tu_ptr.add(write_fine) = uu;
                        *tv_ptr.add(write_fine) = vv;
                        if HAS_W {
                            *tw_ptr.add(write_fine) = *w_ptr.add(pos);
                        }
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
                if HAS_W {
                    *w_ptr.add(write_coarse) = *w_ptr.add(idx);
                }
                write_coarse += 1;
            } else {
                *tu_ptr.add(write_fine) = uu;
                *tv_ptr.add(write_fine) = vv;
                if HAS_W {
                    *tw_ptr.add(write_fine) = *w_ptr.add(idx);
                }
                write_fine += 1;
            }
        }
        tmp_u.set_len(write_fine);
        tmp_v.set_len(write_fine);
        if HAS_W {
            tmp_w.set_len(write_fine);
        }
    }
    u2[coarse_len..].copy_from_slice(&tmp_u);
    v2[coarse_len..].copy_from_slice(&tmp_v);
    if let Some(w_slice) = w2 {
        w_slice[coarse_len..].copy_from_slice(&tmp_w);
    }
}

/// Deterministic stable partition of `(u2, v2)` (and optional lockstep `weights_2hop`) into
/// a coarse prefix `[0..coarse_len]` with per-node coarse degree `<= coarse_max_2hop_per_node`
/// and a fine suffix `[coarse_len..len2]`, preserving sorted `(u, v)` order inside both halves.
pub(super) fn partition_coarse_2hop(
    n: usize,
    u2: &mut [u32],
    v2: &mut [u32],
    weights_2hop: Option<&mut [f32]>,
    coarse_max_2hop_per_node: usize,
) -> usize {
    let len2 = u2.len();
    assert!(v2.len() == len2);
    if let Some(ref w2) = weights_2hop {
        assert!(w2.len() == len2);
    }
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

    let fine_len = len2 - coarse_len;
    let has_w = weights_2hop.is_some();
    // SAFETY: `coarse_flags.len() * 64 >= len2 == u2.len() == v2.len()` (and `weights_2hop.len()`).
    unsafe {
        match (coarse_len <= fine_len, has_w) {
            (true, false) => finish_partition_small_coarse::<false>(
                len2,
                coarse_len,
                &coarse_flags,
                u2,
                v2,
                None,
            ),
            (true, true) => finish_partition_small_coarse::<true>(
                len2,
                coarse_len,
                &coarse_flags,
                u2,
                v2,
                weights_2hop,
            ),
            (false, false) => finish_partition_large_coarse::<false>(
                len2,
                coarse_len,
                &coarse_flags,
                u2,
                v2,
                None,
            ),
            (false, true) => finish_partition_large_coarse::<true>(
                len2,
                coarse_len,
                &coarse_flags,
                u2,
                v2,
                weights_2hop,
            ),
        }
    }

    coarse_len
}

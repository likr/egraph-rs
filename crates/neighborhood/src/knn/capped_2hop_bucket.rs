use super::super::graph::Sparse12HopPairs;

#[inline(always)]
unsafe fn sort_4_inline(p: *mut u32, len: usize) {
    // SAFETY: Caller guarantees `p` is valid for `len` elements and `1 <= len <= 4`.
    unsafe {
        match len {
            1 => {}
            2 => {
                let a = *p;
                let b = *p.add(1);
                if a > b {
                    *p = b;
                    *p.add(1) = a;
                }
            }
            3 => {
                let (mut a, mut b, mut c) = (*p, *p.add(1), *p.add(2));
                if a > b {
                    std::mem::swap(&mut a, &mut b);
                }
                if b > c {
                    std::mem::swap(&mut b, &mut c);
                }
                if a > b {
                    std::mem::swap(&mut a, &mut b);
                }
                *p = a;
                *p.add(1) = b;
                *p.add(2) = c;
            }
            4 => {
                let (mut a, mut b, mut c, mut d) = (*p, *p.add(1), *p.add(2), *p.add(3));
                if a > b {
                    std::mem::swap(&mut a, &mut b);
                }
                if c > d {
                    std::mem::swap(&mut c, &mut d);
                }
                if a > c {
                    std::mem::swap(&mut a, &mut c);
                }
                if b > d {
                    std::mem::swap(&mut b, &mut d);
                }
                if b > c {
                    std::mem::swap(&mut b, &mut c);
                }
                *p = a;
                *p.add(1) = b;
                *p.add(2) = c;
                *p.add(3) = d;
            }
            5..=20 => {
                for i in 1..len {
                    let key = *p.add(i);
                    let mut j = i;
                    while j > 0 {
                        let prev = *p.add(j - 1);
                        if prev <= key {
                            break;
                        }
                        *p.add(j) = prev;
                        j -= 1;
                    }
                    *p.add(j) = key;
                }
            }
            _ => std::slice::from_raw_parts_mut(p, len).sort_unstable(),
        }
    }
}

#[inline(always)]
unsafe fn sort_and_dedup_slice(p: *mut u32, len: usize) -> usize {
    // SAFETY: Caller guarantees `p` is valid for `len` elements (`len >= 1`).
    unsafe {
        if len == 1 {
            return 1;
        }
        if len == 2 {
            let mut a = *p;
            let mut b = *p.add(1);
            if a > b {
                std::mem::swap(&mut a, &mut b);
            }
            *p = a;
            if b != a {
                *p.add(1) = b;
                return 2;
            }
            return 1;
        }
        sort_4_inline(p, len);
        let mut prev = *p;
        let mut out = 1usize;
        for idx in 1..len {
            let v = *p.add(idx);
            if v != prev {
                *p.add(out) = v;
                out += 1;
                prev = v;
            }
        }
        out
    }
}

/// Buckets canonical `(u, v)` (`u < v < n`) 2-hop candidate pairs by row `u` in $O(N + M_2)$
/// time, sorts and deduplicates each row in place, and returns sorted duplicate-free `(u2, v2)`
/// aligned inside [`Sparse12HopPairs`].
pub(super) fn finish_2hop_pairs_bucketed(
    n: usize,
    u1: Vec<u32>,
    v1: Vec<u32>,
    raw_2hop: Vec<(u32, u32)>,
) -> Sparse12HopPairs {
    if raw_2hop.is_empty() {
        return Sparse12HopPairs::from_validated_parts(u1, v1, Vec::new(), Vec::new());
    }
    let raw_len = raw_2hop.len();
    if u32::try_from(raw_len).is_err() {
        let mut raw = raw_2hop;
        raw.sort_unstable();
        raw.dedup();
        let (u2, v2): (Vec<u32>, Vec<u32>) = raw.into_iter().unzip();
        return Sparse12HopPairs::from_validated_parts(u1, v1, u2, v2);
    }

    let mut indptr = vec![0u32; n + 1];
    // SAFETY: Every `u` in `raw_2hop` satisfies `(u as usize) < n`, so `u + 1 < indptr.len()`.
    unsafe {
        let ind_ptr = indptr.as_mut_ptr();
        for &(u, _) in &raw_2hop {
            let ui = u as usize;
            debug_assert!(ui < n);
            *ind_ptr.add(ui + 1) += 1;
        }
    }
    let mut running = 0u32;
    for slot in indptr.iter_mut().skip(1) {
        running += *slot;
        *slot = running;
    }
    let cols_len = running as usize;
    let mut cursor = indptr[..n].to_vec();
    let mut cols: Vec<u32> = Vec::with_capacity(cols_len);
    // SAFETY: `cols_len == raw_len` and each bucket `u` receives `indptr[u + 1] - indptr[u]`
    // entries, initializing `0..cols_len` before `set_len(cols_len)`.
    unsafe {
        let cur_ptr = cursor.as_mut_ptr();
        let cols_ptr = cols.as_mut_ptr();
        for &(u, v) in &raw_2hop {
            let ui = u as usize;
            debug_assert!(ui < n);
            let pos = *cur_ptr.add(ui) as usize;
            cols_ptr.add(pos).write(v);
            *cur_ptr.add(ui) = (pos + 1) as u32;
        }
        cols.set_len(cols_len);
    }
    drop(raw_2hop);
    drop(cursor);

    let mut u2: Vec<u32> = Vec::with_capacity(cols_len);
    let mut write = 0usize;
    // SAFETY: `write <= start` holds at every row `u`; `u2` has capacity `cols_len >= write`.
    unsafe {
        let u2_ptr = u2.as_mut_ptr();
        let cols_ptr = cols.as_mut_ptr();
        for u in 0..n {
            let start = *indptr.get_unchecked(u) as usize;
            let end = *indptr.get_unchecked(u + 1) as usize;
            if start >= end {
                continue;
            }
            let row_len = end - start;
            let u_u32 = u as u32;
            if start != write {
                std::ptr::copy(cols_ptr.add(start), cols_ptr.add(write), row_len);
            }
            let cnt = sort_and_dedup_slice(cols_ptr.add(write), row_len);
            std::slice::from_raw_parts_mut(u2_ptr.add(write), cnt).fill(u_u32);
            write += cnt;
        }
        cols.set_len(write);
        u2.set_len(write);
    }
    Sparse12HopPairs::from_validated_parts(u1, v1, u2, cols)
}

/// Finishes pre-grouped duplicate-free forward 2-hop neighbors `(u < v)` merged with backward
/// `(u < v)` edges emitted by later rows, skipping bucket scatter and deduplication on all rows
/// without backward arrivals.
pub(super) fn finish_fwd_back_2hop_pairs(
    n: usize,
    u1: Vec<u32>,
    v1: Vec<u32>,
    fwd_indptr: Vec<usize>,
    fwd_v: Vec<u32>,
    back_2hop: Vec<(u32, u32)>,
    back_deg: Vec<u32>,
) -> Sparse12HopPairs {
    let fwd_len = fwd_v.len();
    let back_len = back_2hop.len();
    if fwd_len == 0 && back_len == 0 {
        return Sparse12HopPairs::from_validated_parts(u1, v1, Vec::new(), Vec::new());
    }
    let total_cap = fwd_len.saturating_add(back_len);
    if u32::try_from(back_len).is_err() {
        let mut raw = Vec::with_capacity(total_cap);
        for u in 0..n {
            let u_u32 = u as u32;
            for &v in &fwd_v[fwd_indptr[u]..fwd_indptr[u + 1]] {
                raw.push((u_u32, v));
            }
        }
        raw.extend(back_2hop);
        raw.sort_unstable();
        raw.dedup();
        let (u2, v2): (Vec<u32>, Vec<u32>) = raw.into_iter().unzip();
        return Sparse12HopPairs::from_validated_parts(u1, v1, u2, v2);
    }

    let mut back_indptr = vec![0u32; n + 1];
    let mut running = 0u32;
    for (dst, &cnt) in back_indptr[1..].iter_mut().zip(back_deg.iter()) {
        running += cnt;
        *dst = running;
    }
    debug_assert_eq!(running as usize, back_len);
    drop(back_deg);

    let mut back_cursor = back_indptr[..n].to_vec();
    let mut back_cols: Vec<u32> = Vec::with_capacity(back_len);
    // SAFETY: Each `u` in `back_2hop` has `< n` and matches `back_deg[u]`.
    unsafe {
        let cur_ptr = back_cursor.as_mut_ptr();
        let bc_ptr = back_cols.as_mut_ptr();
        for &(u, v) in &back_2hop {
            let ui = u as usize;
            debug_assert!(ui < n);
            let pos = *cur_ptr.add(ui) as usize;
            bc_ptr.add(pos).write(v);
            *cur_ptr.add(ui) = (pos + 1) as u32;
        }
        back_cols.set_len(back_len);
    }
    drop(back_2hop);
    drop(back_cursor);

    let mut u2: Vec<u32> = Vec::with_capacity(total_cap);
    let mut v2: Vec<u32> = Vec::with_capacity(total_cap);
    let mut write = 0usize;
    // SAFETY: `write + flen + blen <= total_cap == u2.capacity() == v2.capacity()`.
    unsafe {
        let f_ind_ptr = fwd_indptr.as_ptr();
        let f_v_ptr = fwd_v.as_ptr();
        let b_ind_ptr = back_indptr.as_ptr();
        let b_c_ptr = back_cols.as_ptr();
        let u2_ptr = u2.as_mut_ptr();
        let v2_ptr = v2.as_mut_ptr();
        for u in 0..n {
            let fs = *f_ind_ptr.add(u);
            let fe = *f_ind_ptr.add(u + 1);
            let flen = fe - fs;
            let bs = *b_ind_ptr.add(u) as usize;
            let be = *b_ind_ptr.add(u + 1) as usize;
            let blen = be - bs;
            let row_len = flen + blen;
            if row_len == 0 {
                continue;
            }
            let u_u32 = u as u32;
            let dst = v2_ptr.add(write);
            if blen == 0 {
                std::ptr::copy_nonoverlapping(f_v_ptr.add(fs), dst, flen);
                sort_4_inline(dst, flen);
                std::slice::from_raw_parts_mut(u2_ptr.add(write), flen).fill(u_u32);
                write += flen;
            } else {
                if flen > 0 {
                    std::ptr::copy_nonoverlapping(f_v_ptr.add(fs), dst, flen);
                }
                std::ptr::copy_nonoverlapping(b_c_ptr.add(bs), dst.add(flen), blen);
                let cnt = sort_and_dedup_slice(dst, row_len);
                std::slice::from_raw_parts_mut(u2_ptr.add(write), cnt).fill(u_u32);
                write += cnt;
            }
        }
        u2.set_len(write);
        v2.set_len(write);
    }
    Sparse12HopPairs::from_validated_parts(u1, v1, u2, v2)
}

#[inline(always)]
pub(super) fn clamp_pos_f32(w: f64) -> f32 {
    if w.is_nan() {
        f32::MIN_POSITIVE
    } else if w >= f32::MAX as f64 {
        f32::MAX
    } else {
        (w as f32).max(f32::MIN_POSITIVE)
    }
}

#[inline]
pub(super) fn sort_lockstep_vw(vs: &mut [u32], ws: &mut [f32], scratch: &mut Vec<(u32, f32)>) {
    let len = vs.len();
    debug_assert_eq!(len, ws.len());
    if len <= 1 {
        return;
    }
    if len <= 20 {
        for i in 1..len {
            let kv = vs[i];
            let kw = ws[i];
            let mut j = i;
            while j > 0 && vs[j - 1] > kv {
                vs[j] = vs[j - 1];
                ws[j] = ws[j - 1];
                j -= 1;
            }
            vs[j] = kv;
            ws[j] = kw;
        }
        return;
    }
    scratch.clear();
    scratch.extend(vs.iter().copied().zip(ws.iter().copied()));
    scratch.sort_unstable_by_key(|&(v, _)| v);
    for (idx, &(v, w)) in scratch.iter().enumerate() {
        vs[idx] = v;
        ws[idx] = w;
    }
}

/// Finishes pre-grouped duplicate-free forward `(v, w)` neighbors (`u < v`) merged with backward
/// `((u, v), w)` edges emitted by later rows, averaging weights (`0.5 * (w_fwd + w_back)`) when
/// both directions are observed and clamping to positive finite `f32`.
#[allow(clippy::too_many_arguments)]
pub(super) fn finish_fwd_back_2hop_pairs_weighted(
    n: usize,
    u1: Vec<u32>,
    v1: Vec<u32>,
    fwd_indptr: Vec<usize>,
    fwd_v: Vec<u32>,
    fwd_w: Vec<f32>,
    back_2hop: Vec<(u32, u32)>,
    back_w: Vec<f32>,
    back_deg: Vec<u32>,
) -> (Sparse12HopPairs, Vec<f32>) {
    let fwd_len = fwd_v.len();
    let back_len = back_2hop.len();
    debug_assert_eq!(fwd_len, fwd_w.len());
    debug_assert_eq!(back_len, back_w.len());
    if fwd_len == 0 && back_len == 0 {
        return (
            Sparse12HopPairs::from_validated_parts(u1, v1, Vec::new(), Vec::new()),
            Vec::new(),
        );
    }
    let total_cap = fwd_len.saturating_add(back_len);
    if u32::try_from(back_len).is_err() {
        let mut raw: Vec<(u32, u32, f32)> = Vec::with_capacity(total_cap);
        for u in 0..n {
            let u_u32 = u as u32;
            let s = fwd_indptr[u];
            let e = fwd_indptr[u + 1];
            for (&v, &w) in fwd_v[s..e].iter().zip(fwd_w[s..e].iter()) {
                raw.push((u_u32, v, w));
            }
        }
        for (&(u, v), &w) in back_2hop.iter().zip(back_w.iter()) {
            raw.push((u, v, w));
        }
        raw.sort_unstable_by_key(|&(u, v, _)| (u, v));
        let mut u2 = Vec::with_capacity(raw.len());
        let mut v2 = Vec::with_capacity(raw.len());
        let mut w2 = Vec::with_capacity(raw.len());
        let mut i = 0usize;
        while i < raw.len() {
            let (u, v, first_w) = raw[i];
            if i + 1 < raw.len() && raw[i + 1].0 == u && raw[i + 1].1 == v {
                let avg = clamp_pos_f32(0.5 * ((first_w as f64) + (raw[i + 1].2 as f64)));
                u2.push(u);
                v2.push(v);
                w2.push(avg);
                i += 2;
            } else {
                u2.push(u);
                v2.push(v);
                w2.push(clamp_pos_f32(first_w as f64));
                i += 1;
            }
        }
        return (Sparse12HopPairs::from_validated_parts(u1, v1, u2, v2), w2);
    }

    let mut back_indptr = vec![0u32; n + 1];
    let mut running = 0u32;
    for (dst, &cnt) in back_indptr[1..].iter_mut().zip(back_deg.iter()) {
        running += cnt;
        *dst = running;
    }
    debug_assert_eq!(running as usize, back_len);
    drop(back_deg);

    let mut back_cursor = back_indptr[..n].to_vec();
    let mut back_cols = vec![0u32; back_len];
    let mut back_vals = vec![0.0_f32; back_len];
    for (&(u, v), &w) in back_2hop.iter().zip(back_w.iter()) {
        let ui = u as usize;
        let pos = back_cursor[ui] as usize;
        back_cols[pos] = v;
        back_vals[pos] = w;
        back_cursor[ui] = (pos + 1) as u32;
    }
    drop(back_2hop);
    drop(back_w);
    drop(back_cursor);

    let mut u2 = vec![0u32; total_cap];
    let mut v2 = vec![0u32; total_cap];
    let mut w2 = vec![0.0_f32; total_cap];
    let mut scratch: Vec<(u32, f32)> = Vec::new();
    let mut write = 0usize;

    for u in 0..n {
        let fs = fwd_indptr[u];
        let fe = fwd_indptr[u + 1];
        let flen = fe - fs;
        let bs = back_indptr[u] as usize;
        let be = back_indptr[u + 1] as usize;
        let blen = be - bs;
        let row_len = flen + blen;
        if row_len == 0 {
            continue;
        }
        let u_u32 = u as u32;
        if flen > 0 {
            v2[write..write + flen].copy_from_slice(&fwd_v[fs..fe]);
            w2[write..write + flen].copy_from_slice(&fwd_w[fs..fe]);
        }
        if blen > 0 {
            v2[write + flen..write + row_len].copy_from_slice(&back_cols[bs..be]);
            w2[write + flen..write + row_len].copy_from_slice(&back_vals[bs..be]);
        }
        sort_lockstep_vw(
            &mut v2[write..write + row_len],
            &mut w2[write..write + row_len],
            &mut scratch,
        );
        let cnt = if blen == 0 {
            row_len
        } else {
            let dst_v = &mut v2[write..write + row_len];
            let dst_w = &mut w2[write..write + row_len];
            let mut prev = dst_v[0];
            let mut out = 1usize;
            for idx in 1..row_len {
                let v = dst_v[idx];
                if v != prev {
                    dst_v[out] = v;
                    dst_w[out] = dst_w[idx];
                    out += 1;
                    prev = v;
                } else {
                    dst_w[out - 1] =
                        clamp_pos_f32(0.5 * ((dst_w[out - 1] as f64) + (dst_w[idx] as f64)));
                }
            }
            out
        };
        u2[write..write + cnt].fill(u_u32);
        write += cnt;
    }
    u2.truncate(write);
    v2.truncate(write);
    w2.truncate(write);
    (Sparse12HopPairs::from_validated_parts(u1, v1, u2, v2), w2)
}

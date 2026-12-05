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

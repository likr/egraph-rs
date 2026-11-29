//! Exact coordinate canonicalization and duplicate-row counting helpers.

use std::cmp::Ordering;

#[inline]
pub(super) fn canonical_f32(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

#[inline]
pub(super) fn canonical_f64(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

#[inline]
fn cmp_f32_rows(a: &[f32], b: &[f32]) -> Ordering {
    for d in 0..a.len() {
        let ord = a[d].to_bits().cmp(&b[d].to_bits());
        if ord != Ordering::Equal {
            return ord;
        }
    }
    Ordering::Equal
}

#[inline]
fn cmp_f64_rows(a: &[f64], b: &[f64]) -> Ordering {
    for d in 0..a.len() {
        let ord = a[d].to_bits().cmp(&b[d].to_bits());
        if ord != Ordering::Equal {
            return ord;
        }
    }
    Ordering::Equal
}

pub(super) fn count_row_duplicates(
    coords_64: &[f64],
    coords_32: &[f32],
    n: usize,
    dims: usize,
) -> (usize, usize, usize) {
    let mut order_32: Vec<usize> = (0..n).collect();
    order_32.sort_unstable_by(|&a, &b| {
        cmp_f32_rows(
            &coords_32[a * dims..(a + 1) * dims],
            &coords_32[b * dims..(b + 1) * dims],
        )
    });
    let mut dup_f32 = 0usize;
    let mut run = 1usize;
    for i in 1..n {
        let prev = &coords_32[order_32[i - 1] * dims..(order_32[i - 1] + 1) * dims];
        let curr = &coords_32[order_32[i] * dims..(order_32[i] + 1) * dims];
        if cmp_f32_rows(prev, curr) == Ordering::Equal {
            run += 1;
        } else {
            if run > 1 {
                dup_f32 += run;
            }
            run = 1;
        }
    }
    if run > 1 {
        dup_f32 += run;
    }

    let mut order_64: Vec<usize> = (0..n).collect();
    order_64.sort_unstable_by(|&a, &b| {
        cmp_f64_rows(
            &coords_64[a * dims..(a + 1) * dims],
            &coords_64[b * dims..(b + 1) * dims],
        )
    });
    let mut dup_f64 = 0usize;
    let mut excess_dup64 = 0usize;
    let mut run64 = 1usize;
    for i in 1..n {
        let prev = &coords_64[order_64[i - 1] * dims..(order_64[i - 1] + 1) * dims];
        let curr = &coords_64[order_64[i] * dims..(order_64[i] + 1) * dims];
        if cmp_f64_rows(prev, curr) == Ordering::Equal {
            run64 += 1;
        } else {
            if run64 > 1 {
                dup_f64 += run64;
                excess_dup64 += run64 - 1;
            }
            run64 = 1;
        }
    }
    if run64 > 1 {
        dup_f64 += run64;
        excess_dup64 += run64 - 1;
    }

    (dup_f32, dup_f64, excess_dup64)
}

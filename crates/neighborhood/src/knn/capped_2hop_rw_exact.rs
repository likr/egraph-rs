//! Exact 2-hop row emission and single-pass exact-first probe helpers for random-walk extraction.

use super::capped_2hop_bucket::clamp_pos_f32;

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_exact_row<const WEIGHTED: bool>(
    u_u32: u32,
    non_leaf: &[(u32, u32)],
    adj_indices: &[u32],
    marks: &mut [u8],
    epoch: u8,
    pos_in_row: &mut [u32],
    exact_buf: &mut Vec<u32>,
    row_weights: &mut Vec<f64>,
    any_truncated: bool,
    truncated_bits: &[u64],
    fwd_v: &mut Vec<u32>,
    fwd_w: &mut Vec<f32>,
    back_2hop: &mut Vec<(u32, u32)>,
    back_w: &mut Vec<f32>,
    back_deg: &mut [u32],
) {
    if !WEIGHTED {
        for &(ws, deg_w) in non_leaf {
            let s = ws as usize;
            for &v in &adj_indices[s..s + deg_w as usize] {
                let vi = v as usize;
                if v < u_u32 {
                    if !any_truncated || ((truncated_bits[vi >> 6] >> (vi & 63)) & 1) == 0 {
                        continue;
                    }
                } else if v == u_u32 {
                    continue;
                }
                if marks[vi] != epoch {
                    marks[vi] = epoch;
                    if u_u32 < v {
                        fwd_v.push(v);
                    } else {
                        back_2hop.push((v, u_u32));
                        back_deg[vi] += 1;
                    }
                }
            }
        }
        return;
    }

    let seen_mark = epoch + 1;
    exact_buf.clear();
    row_weights.clear();
    for &(ws, deg_w) in non_leaf {
        let s = ws as usize;
        let inv_w = 1.0_f64 / ((deg_w - 1) as f64);
        for &v in &adj_indices[s..s + deg_w as usize] {
            let vi = v as usize;
            if v < u_u32 {
                if !any_truncated || ((truncated_bits[vi >> 6] >> (vi & 63)) & 1) == 0 {
                    continue;
                }
            } else if v == u_u32 {
                continue;
            }
            let m = marks[vi];
            if m == epoch {
                continue;
            }
            if m == seen_mark {
                row_weights[pos_in_row[vi] as usize] += inv_w;
            } else {
                marks[vi] = seen_mark;
                pos_in_row[vi] = exact_buf.len() as u32;
                exact_buf.push(v);
                row_weights.push(inv_w);
            }
        }
    }
    flush_exact_buf::<true>(
        u_u32,
        exact_buf,
        row_weights,
        any_truncated,
        fwd_v,
        fwd_w,
        back_2hop,
        back_w,
        back_deg,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn probe_exact_first<const WEIGHTED: bool>(
    u_u32: u32,
    non_leaf: &[(u32, u32)],
    adj_indices: &[u32],
    marks: &mut [u8],
    epoch: u8,
    max_2hop_per_node: usize,
    pos_in_row: &mut [u32],
    exact_buf: &mut Vec<u32>,
    row_weights: &mut Vec<f64>,
    any_truncated: bool,
    truncated_bits: &[u64],
) -> bool {
    exact_buf.clear();
    if WEIGHTED {
        row_weights.clear();
    }
    let seen_mark = if WEIGHTED { epoch + 1 } else { epoch };
    let mut total_h2 = 0usize;
    for &(ws, deg_w) in non_leaf {
        let s = ws as usize;
        let inv_w = if WEIGHTED {
            1.0_f64 / ((deg_w - 1) as f64)
        } else {
            0.0
        };
        // SAFETY: `s + deg_w <= adj_indices.len()`, all `v < n`, and `pos_in_row`/`marks` have len `n`.
        unsafe {
            let base = adj_indices.as_ptr().add(s);
            let marks_ptr = marks.as_mut_ptr();
            let pos_ptr = pos_in_row.as_mut_ptr();
            let trunc_ptr = truncated_bits.as_ptr();
            for idx in 0..deg_w as usize {
                let v = *base.add(idx);
                let vi = v as usize;
                let m = *marks_ptr.add(vi);
                if m == epoch {
                    continue;
                }
                if u_u32 < v || (any_truncated && ((*trunc_ptr.add(vi >> 6) >> (vi & 63)) & 1) != 0)
                {
                    if WEIGHTED && m == seen_mark {
                        let p = *pos_ptr.add(vi) as usize;
                        *row_weights.get_unchecked_mut(p) += inv_w;
                    } else {
                        if total_h2 >= max_2hop_per_node {
                            return true;
                        }
                        total_h2 += 1;
                        *marks_ptr.add(vi) = seen_mark;
                        if WEIGHTED {
                            *pos_ptr.add(vi) = exact_buf.len() as u32;
                            row_weights.push(inv_w);
                        }
                        exact_buf.push(v);
                    }
                } else {
                    if total_h2 >= max_2hop_per_node {
                        return true;
                    }
                    total_h2 += 1;
                    *marks_ptr.add(vi) = epoch;
                }
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn flush_exact_buf<const WEIGHTED: bool>(
    u_u32: u32,
    exact_buf: &[u32],
    row_weights: &[f64],
    any_truncated: bool,
    fwd_v: &mut Vec<u32>,
    fwd_w: &mut Vec<f32>,
    back_2hop: &mut Vec<(u32, u32)>,
    back_w: &mut Vec<f32>,
    back_deg: &mut [u32],
) {
    if !any_truncated {
        fwd_v.extend_from_slice(exact_buf);
        if WEIGHTED {
            for &w in row_weights {
                fwd_w.push(clamp_pos_f32(w));
            }
        }
    } else {
        for (idx, &v) in exact_buf.iter().enumerate() {
            if u_u32 < v {
                fwd_v.push(v);
                if WEIGHTED {
                    fwd_w.push(clamp_pos_f32(row_weights[idx]));
                }
            } else {
                back_2hop.push((v, u_u32));
                if WEIGHTED {
                    back_w.push(clamp_pos_f32(row_weights[idx]));
                }
                back_deg[v as usize] += 1;
            }
        }
    }
}

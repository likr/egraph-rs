//! Bounded zero-bounce 2-step random-walk sampling kernels with optional consecutive-repeat
//! early stopping.

use egraph_core::DeterministicRng;

use super::capped_2hop_bucket::clamp_pos_f32;
use super::capped_2hop_extract::sample_non_u_neighbor;

#[allow(clippy::too_many_arguments)]
pub(super) fn sample_rw_unweighted(
    u_u32: u32,
    non_leaf: &[(u32, u32)],
    adj_indices: &[u32],
    marks: &mut [u8],
    epoch: u8,
    max_2hop_per_node: usize,
    max_draws: usize,
    repeat_miss_limit: Option<usize>,
    truncated_bits: &[u64],
    rng: &mut DeterministicRng,
    fwd_v: &mut Vec<u32>,
    back_2hop: &mut Vec<(u32, u32)>,
    back_deg: &mut [u32],
) {
    let mut collected = 0usize;
    if let Some(l_rep) = repeat_miss_limit {
        let seen_rw = epoch + 1;
        let mut consec_repeats = 0usize;
        for _ in 0..max_draws {
            let (ws, deg_w) = non_leaf[rng.gen_range_usize(non_leaf.len())];
            let n1_w = &adj_indices[ws as usize..ws as usize + deg_w as usize];
            let v = sample_non_u_neighbor(n1_w, u_u32, rng);
            let vi = v as usize;
            let m = marks[vi];
            if m == epoch {
                // Triangle or self-loop: leave `consec_repeats` untouched for p_Delta invariance.
                continue;
            }
            if m == seen_rw {
                consec_repeats += 1;
                if consec_repeats >= l_rep {
                    break;
                }
                continue;
            }
            marks[vi] = seen_rw;
            consec_repeats = 0;
            if u_u32 < v {
                fwd_v.push(v);
            } else if ((truncated_bits[vi >> 6] >> (vi & 63)) & 1) != 0 {
                back_2hop.push((v, u_u32));
                back_deg[vi] += 1;
            }
            collected += 1;
            if collected >= max_2hop_per_node {
                break;
            }
        }
        return;
    }

    for _ in 0..max_draws {
        let (ws, deg_w) = non_leaf[rng.gen_range_usize(non_leaf.len())];
        let n1_w = &adj_indices[ws as usize..ws as usize + deg_w as usize];
        let v = sample_non_u_neighbor(n1_w, u_u32, rng);
        let vi = v as usize;
        if marks[vi] != epoch {
            marks[vi] = epoch;
            if u_u32 < v {
                fwd_v.push(v);
            } else if ((truncated_bits[vi >> 6] >> (vi & 63)) & 1) != 0 {
                back_2hop.push((v, u_u32));
                back_deg[vi] += 1;
            }
            collected += 1;
            if collected >= max_2hop_per_node {
                break;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn sample_rw_weighted(
    u_u32: u32,
    non_leaf: &[(u32, u32)],
    adj_indices: &[u32],
    marks: &mut [u8],
    epoch: u8,
    pos_in_row: &mut [u32],
    exact_buf: &mut Vec<u32>,
    row_hits: &mut Vec<u32>,
    max_2hop_per_node: usize,
    max_draws: usize,
    repeat_miss_limit: Option<usize>,
    truncated_bits: &[u64],
    rng: &mut DeterministicRng,
    fwd_v: &mut Vec<u32>,
    fwd_w: &mut Vec<f32>,
    back_2hop: &mut Vec<(u32, u32)>,
    back_w: &mut Vec<f32>,
    back_deg: &mut [u32],
) {
    let seen_rw = epoch + 1;
    exact_buf.clear();
    row_hits.clear();
    let mut collected = 0usize;
    let mut consec_repeats = 0usize;
    let mut stopped_early = false;
    let nl_len = non_leaf.len();
    let mut draw = 0usize;

    // SAFETY: `nl_len >= 1`, all `(ws, deg_w)` in `non_leaf` satisfy `ws + deg_w <= adj_indices.len()`
    // and `deg_w >= 2`, and all `v` in `adj_indices` satisfy `(v as usize) < n`.
    unsafe {
        let nl_ptr = non_leaf.as_ptr();
        let adj_ptr = adj_indices.as_ptr();
        let marks_ptr = marks.as_mut_ptr();
        let pos_ptr = pos_in_row.as_mut_ptr();
        while draw < max_draws && collected < max_2hop_per_node {
            draw += 1;
            let b_idx = if nl_len == 1 {
                0
            } else {
                rng.gen_range_usize(nl_len)
            };
            let (ws, deg_w) = *nl_ptr.add(b_idx);
            let dw = deg_w as usize;
            let n1_w_ptr = adj_ptr.add(ws as usize);
            let v = if dw <= 2 {
                let c0 = *n1_w_ptr;
                if c0 == u_u32 && dw == 2 {
                    *n1_w_ptr.add(1)
                } else {
                    c0
                }
            } else {
                let j = rng.gen_range_usize(dw - 1);
                let cand = *n1_w_ptr.add(j);
                if cand == u_u32 {
                    *n1_w_ptr.add(dw - 1)
                } else {
                    cand
                }
            };
            let vi = v as usize;
            let m = *marks_ptr.add(vi);
            if m == epoch {
                continue;
            }
            if m == seen_rw {
                let p = *pos_ptr.add(vi) as usize;
                *row_hits.get_unchecked_mut(p) += 1;
                if let Some(l_rep) = repeat_miss_limit {
                    consec_repeats += 1;
                    if consec_repeats >= l_rep {
                        stopped_early = true;
                        break;
                    }
                }
            } else {
                *marks_ptr.add(vi) = seen_rw;
                *pos_ptr.add(vi) = exact_buf.len() as u32;
                exact_buf.push(v);
                row_hits.push(1);
                collected += 1;
                consec_repeats = 0;
            }
        }
        if !stopped_early {
            while draw < max_draws {
                draw += 1;
                let b_idx = if nl_len == 1 {
                    0
                } else {
                    rng.gen_range_usize(nl_len)
                };
                let (ws, deg_w) = *nl_ptr.add(b_idx);
                let dw = deg_w as usize;
                let n1_w_ptr = adj_ptr.add(ws as usize);
                let v = if dw <= 2 {
                    let c0 = *n1_w_ptr;
                    if c0 == u_u32 && dw == 2 {
                        *n1_w_ptr.add(1)
                    } else {
                        c0
                    }
                } else {
                    let j = rng.gen_range_usize(dw - 1);
                    let cand = *n1_w_ptr.add(j);
                    if cand == u_u32 {
                        *n1_w_ptr.add(dw - 1)
                    } else {
                        cand
                    }
                };
                let vi = v as usize;
                if *marks_ptr.add(vi) == seen_rw {
                    let p = *pos_ptr.add(vi) as usize;
                    *row_hits.get_unchecked_mut(p) += 1;
                }
            }
        }
    }

    if draw == 0 {
        return;
    }
    let scale = (nl_len as f64) / (draw as f64);
    for (&v, &hits) in exact_buf.iter().zip(row_hits.iter()) {
        let w32 = clamp_pos_f32((hits as f64) * scale);
        if u_u32 < v {
            fwd_v.push(v);
            fwd_w.push(w32);
        } else if ((truncated_bits[v as usize >> 6] >> (v as usize & 63)) & 1) != 0 {
            back_2hop.push((v, u_u32));
            back_w.push(w32);
            back_deg[v as usize] += 1;
        }
    }
}

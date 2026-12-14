//! Shared CSR pair validation, compaction, and 3-way merge scatter helpers for
//! row-normalized 1+2-hop probability builders.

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

pub(super) fn validate_weights_2hop(
    weights_2hop: &[f32],
    expected_len: usize,
    context: &'static str,
) -> CoreResult<()> {
    if weights_2hop.len() != expected_len {
        return Err(CoreError::dimension_mismatch(
            expected_len,
            weights_2hop.len(),
            context,
        ));
    }
    for &w in weights_2hop {
        if !w.is_finite() {
            return Err(CoreError::non_finite(context));
        }
        if w <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "{context}: weights_2hop entries must be > 0.0, got {w}"
            )));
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

#[allow(clippy::too_many_arguments)]
pub(super) fn expand_three_way_to_csr(
    n: usize,
    a_u: &[u32],
    a_v: &[u32],
    b_u: &[u32],
    b_v: &[u32],
    b_w2: &[f32],
    c_u: &[u32],
    c_v: &[u32],
    c_w2: &[f32],
    row_scale_1hop: &[f64],
    row_scale_2hop: &[f64],
    deg_scale: &[f64],
) -> CoreResult<SparseProbabilities> {
    debug_assert!(b_w2.is_empty() || b_w2.len() == b_u.len());
    debug_assert!(c_w2.is_empty() || c_w2.len() == c_u.len());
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
        let (u, v, is_1hop, w_2hop) = if pa <= pb && pa <= pc {
            ia += 1;
            (pa.0, pa.1, true, 1.0_f64)
        } else if pb <= pc {
            let w = if b_w2.is_empty() {
                1.0_f64
            } else {
                b_w2[ib] as f64
            };
            ib += 1;
            (pb.0, pb.1, false, w)
        } else {
            let w = if c_w2.is_empty() {
                1.0_f64
            } else {
                c_w2[ic] as f64
            };
            ic += 1;
            (pc.0, pc.1, false, w)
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
        let p_sym = s_uv * w_2hop * (rs[ui] + rs[vi]);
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

pub(super) fn symmetrize_directed_rows_to_probs(
    num_nodes: usize,
    directed_rows: &[Vec<(u32, f64)>],
) -> CoreResult<SparseProbabilities> {
    let total_directed: usize = directed_rows.iter().map(Vec::len).sum();
    if num_nodes < 2 || total_directed == 0 {
        return Ok(SparseProbabilities::empty(num_nodes));
    }

    let mut triplets: Vec<(u32, u32, bool, f64)> = Vec::with_capacity(total_directed);
    for (i, row) in directed_rows.iter().enumerate() {
        let iu = i as u32;
        for &(j, p_ji) in row {
            if j == iu || !p_ji.is_finite() || p_ji <= 0.0 {
                continue;
            }
            if iu < j {
                triplets.push((iu, j, true, p_ji));
            } else {
                triplets.push((j, iu, false, p_ji));
            }
        }
    }
    triplets.sort_unstable_by_key(|&(u, v, _, _)| ((u as u64) << 32) | (v as u64));

    let inv_two_n = 1.0 / (2.0 * (num_nodes as f64));
    let mut undir: Vec<(u32, u32, f64)> = Vec::with_capacity(triplets.len());
    let mut idx = 0usize;
    while idx < triplets.len() {
        let (u, v, _, _) = triplets[idx];
        let mut p_uv = 0.0_f64;
        let mut p_vu = 0.0_f64;
        while idx < triplets.len() && triplets[idx].0 == u && triplets[idx].1 == v {
            if triplets[idx].2 {
                p_uv += triplets[idx].3;
            } else {
                p_vu += triplets[idx].3;
            }
            idx += 1;
        }
        let w = (p_uv + p_vu) * inv_two_n;
        if w.is_finite() && w > 0.0 {
            undir.push((u, v, w));
        }
    }

    let total_nnz = undir.len().saturating_mul(2);
    if u32::try_from(total_nnz).is_err() {
        return Err(CoreError::invalid_csr(
            "SparseProbabilities nnz exceeds u32::MAX",
        ));
    }

    let mut counts = vec![0usize; num_nodes];
    for &(u, v, _) in &undir {
        counts[u as usize] += 1;
        counts[v as usize] += 1;
    }
    let mut indptr = Vec::with_capacity(num_nodes + 1);
    indptr.push(0u32);
    let mut running = 0usize;
    for &c in &counts {
        running += c;
        indptr.push(running as u32);
    }

    let mut indices = vec![0u32; running];
    let mut values = vec![0.0_f64; running];
    let mut cursor: Vec<usize> = indptr[..num_nodes].iter().map(|&p| p as usize).collect();
    for &(u, v, w) in &undir {
        let cu = cursor[u as usize];
        indices[cu] = v;
        values[cu] = w;
        cursor[u as usize] = cu + 1;

        let cv = cursor[v as usize];
        indices[cv] = u;
        values[cv] = w;
        cursor[v as usize] = cv + 1;
    }

    Ok(SparseProbabilities::from_validated_parts(
        num_nodes, indptr, indices, values,
    ))
}

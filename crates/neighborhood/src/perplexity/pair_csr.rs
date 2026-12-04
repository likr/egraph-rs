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

#[inline]
fn edge_hash_unit(u: u32, v: u32) -> f64 {
    let mut z = ((u as u64) << 32) | (v as u64);
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

pub(super) fn partition_coarse_2hop(
    n: usize,
    u2: &mut [u32],
    v2: &mut [u32],
    coarse_max_2hop_per_node: usize,
) -> usize {
    let len2 = u2.len();
    if len2 == 0 || coarse_max_2hop_per_node == 0 {
        return 0;
    }

    let mut deg2 = vec![0usize; n];
    for (&u, &v) in u2.iter().zip(v2.iter()) {
        deg2[u as usize] += 1;
        deg2[v as usize] += 1;
    }
    if deg2.iter().all(|&d| d <= coarse_max_2hop_per_node) {
        return len2;
    }

    let cap_f64 = coarse_max_2hop_per_node as f64;
    let mut coarse_flags = vec![0u64; len2.div_ceil(64)];
    let mut deg2_coarse = vec![0usize; n];
    let mut coarse_len = 0usize;

    for idx in 0..len2 {
        let u = u2[idx];
        let v = v2[idx];
        let ui = u as usize;
        let vi = v as usize;
        if deg2_coarse[ui] < coarse_max_2hop_per_node && deg2_coarse[vi] < coarse_max_2hop_per_node
        {
            let p = (cap_f64 / (deg2[ui] as f64)).min(cap_f64 / (deg2[vi] as f64));
            if p >= 1.0 || edge_hash_unit(u, v) < p {
                coarse_flags[idx >> 6] |= 1u64 << (idx & 63);
                deg2_coarse[ui] += 1;
                deg2_coarse[vi] += 1;
                coarse_len += 1;
            }
        }
    }

    for idx in 0..len2 {
        if (coarse_flags[idx >> 6] & (1u64 << (idx & 63))) == 0 {
            let ui = u2[idx] as usize;
            let vi = v2[idx] as usize;
            if deg2_coarse[ui] < coarse_max_2hop_per_node
                && deg2_coarse[vi] < coarse_max_2hop_per_node
            {
                coarse_flags[idx >> 6] |= 1u64 << (idx & 63);
                deg2_coarse[ui] += 1;
                deg2_coarse[vi] += 1;
                coarse_len += 1;
            }
        }
    }

    if coarse_len == 0 || coarse_len == len2 {
        return coarse_len;
    }

    // Stable partition preserving sorted (u, v) order inside both [0..coarse_len] and [coarse_len..len2]
    // using at most min(coarse_len, len2 - coarse_len) <= len2 / 2 temporary storage.
    let fine_len = len2 - coarse_len;
    if coarse_len <= fine_len {
        let mut tmp_u = Vec::with_capacity(coarse_len);
        let mut tmp_v = Vec::with_capacity(coarse_len);
        let mut write_fine = len2;
        for idx in (0..len2).rev() {
            if (coarse_flags[idx >> 6] & (1u64 << (idx & 63))) != 0 {
                tmp_u.push(u2[idx]);
                tmp_v.push(v2[idx]);
            } else {
                write_fine -= 1;
                u2[write_fine] = u2[idx];
                v2[write_fine] = v2[idx];
            }
        }
        for (dst, (&u, &v)) in tmp_u.iter().rev().zip(tmp_v.iter().rev()).enumerate() {
            u2[dst] = u;
            v2[dst] = v;
        }
    } else {
        let mut tmp_u = Vec::with_capacity(fine_len);
        let mut tmp_v = Vec::with_capacity(fine_len);
        let mut write_coarse = 0usize;
        for idx in 0..len2 {
            if (coarse_flags[idx >> 6] & (1u64 << (idx & 63))) != 0 {
                u2[write_coarse] = u2[idx];
                v2[write_coarse] = v2[idx];
                write_coarse += 1;
            } else {
                tmp_u.push(u2[idx]);
                tmp_v.push(v2[idx]);
            }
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
    w2: f64,
    row_scale: &[f64],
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

    let mut ia = 0usize;
    let mut ib = 0usize;
    let mut ic = 0usize;
    let mut any_dropped = false;

    while ia < a_u.len() || ib < b_u.len() || ic < c_u.len() {
        let ha = (ia < a_u.len()).then(|| (a_u[ia], a_v[ia]));
        let hb = (ib < b_u.len()).then(|| (b_u[ib], b_v[ib]));
        let hc = (ic < c_u.len()).then(|| (c_u[ic], c_v[ic]));
        let (u, v, is_1hop) = match (ha, hb, hc) {
            (Some(pa), Some(pb), Some(pc)) => {
                if pa <= pb && pa <= pc {
                    ia += 1;
                    (pa.0, pa.1, true)
                } else if pb <= pc {
                    ib += 1;
                    (pb.0, pb.1, false)
                } else {
                    ic += 1;
                    (pc.0, pc.1, false)
                }
            }
            (Some(pa), Some(pb), None) => {
                if pa <= pb {
                    ia += 1;
                    (pa.0, pa.1, true)
                } else {
                    ib += 1;
                    (pb.0, pb.1, false)
                }
            }
            (Some(pa), None, Some(pc)) => {
                if pa <= pc {
                    ia += 1;
                    (pa.0, pa.1, true)
                } else {
                    ic += 1;
                    (pc.0, pc.1, false)
                }
            }
            (None, Some(pb), Some(pc)) => {
                if pb <= pc {
                    ib += 1;
                    (pb.0, pb.1, false)
                } else {
                    ic += 1;
                    (pc.0, pc.1, false)
                }
            }
            (Some(pa), None, None) => {
                ia += 1;
                (pa.0, pa.1, true)
            }
            (None, Some(pb), None) => {
                ib += 1;
                (pb.0, pb.1, false)
            }
            (None, None, Some(pc)) => {
                ic += 1;
                (pc.0, pc.1, false)
            }
            (None, None, None) => unreachable!(),
        };

        let ui = u as usize;
        let vi = v as usize;
        let s_uv = if deg_scale.is_empty() {
            1.0
        } else {
            deg_scale[ui] * deg_scale[vi]
        };
        let w_uv = if is_1hop { s_uv } else { w2 * s_uv };
        let p_sym = w_uv * (row_scale[ui] + row_scale[vi]);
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

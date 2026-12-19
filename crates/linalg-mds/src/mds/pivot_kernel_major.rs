use egraph_core::{CoreError, CoreResult};

use super::pivot_config::{Evr2FormulaPolicy, PivotMdsSpectralPolicy};
use super::pivot_kernel::PivotMdsReport;
use super::pivot_spectral::{SpectralProjection, build_spectral_projection, finite_sq_or_fallback};

/// L1-tiled streaming MDS for pivot-major `(num_reps, num_nodes)` distance slices
/// (`distances_kn[k * num_nodes + i]`), reading source rows sequentially in `tile_nodes`-vertex
/// tiles without allocating a full transposed `(num_nodes, num_reps)` `f64` buffer.
#[allow(clippy::too_many_arguments)]
pub(super) fn mds_from_pivot_major_distances<D, C, W>(
    num_nodes: usize,
    num_reps: usize,
    dims: usize,
    tile_nodes: usize,
    pivot_rows: Option<&[usize]>,
    spectral_policy: PivotMdsSpectralPolicy,
    evr2_policy: Evr2FormulaPolicy,
    distances_kn: &[D],
    to_f64: C,
    mut write_row: W,
) -> CoreResult<PivotMdsReport>
where
    D: Copy,
    C: Fn(D) -> f64,
    W: FnMut(usize, &[f64]),
{
    if tile_nodes == 0 {
        return Err(CoreError::invalid_input("tile_nodes must be >= 1"));
    }
    if num_nodes <= 1 || num_reps == 0 {
        return Ok(PivotMdsReport::trivial());
    }

    let mut row_means = vec![0.0_f64; num_nodes];
    let mut col_means = vec![0.0_f64; num_reps];
    let mut col_inf_cnt = vec![0usize; num_reps];
    let mut max_finite_sq = 0.0_f64;
    let mut has_nonfinite = false;

    // Pass 1: sequential scan over each pivot row k (100% linear reads).
    let mut row_inf_cnt: Vec<u32> = Vec::new();
    for k in 0..num_reps {
        let src = &distances_kn[k * num_nodes..(k + 1) * num_nodes];
        let mut c_sum = 0.0_f64;
        let mut c_inf = 0usize;
        let mut c_max_sq = max_finite_sq;
        for (i, &raw) in src.iter().enumerate() {
            let d = to_f64(raw);
            if d.is_finite() && d >= 0.0 {
                let sq = d * d;
                if sq.is_finite() {
                    // SAFETY: `src.len() == num_nodes == row_means.len()`, so `i < row_means.len()`.
                    unsafe {
                        *row_means.get_unchecked_mut(i) += sq;
                    }
                    c_sum += sq;
                    if sq > c_max_sq {
                        c_max_sq = sq;
                    }
                    continue;
                }
            }
            if d.is_nan() || d == f64::NEG_INFINITY {
                return Err(CoreError::non_finite(
                    "mds_from_pivot_major_distances::distances",
                ));
            }
            if d < 0.0 {
                return Err(CoreError::invalid_input(
                    "mds_from_pivot_major_distances::distances must be >= 0",
                ));
            }
            if row_inf_cnt.is_empty() {
                row_inf_cnt.resize(num_nodes, 0);
            }
            row_inf_cnt[i] = row_inf_cnt[i].saturating_add(1);
            c_inf += 1;
            has_nonfinite = true;
        }
        max_finite_sq = c_max_sq;
        col_means[k] = c_sum;
        col_inf_cnt[k] = c_inf;
    }

    let total = num_nodes.saturating_mul(num_reps);
    let fallback_sq = if has_nonfinite {
        let denom = (total.max(1) * 4) as f64;
        let safe_cap = f64::MAX / denom;
        if max_finite_sq > 0.0 {
            (max_finite_sq * 4.0).min(safe_cap)
        } else {
            1.0
        }
    } else {
        0.0
    };

    let inv_cols = 1.0 / (num_reps as f64);
    let inv_rows = 1.0 / (num_nodes as f64);
    if has_nonfinite {
        for (rm, &cnt) in row_means.iter_mut().zip(row_inf_cnt.iter()) {
            if cnt > 0 {
                *rm += (cnt as f64) * fallback_sq;
            }
            *rm *= inv_cols;
        }
        for (cm, &cnt) in col_means.iter_mut().zip(col_inf_cnt.iter()) {
            if cnt > 0 {
                *cm += (cnt as f64) * fallback_sq;
            }
            *cm *= inv_rows;
        }
    } else {
        for rm in &mut row_means {
            *rm *= inv_cols;
        }
        for cm in &mut col_means {
            *cm *= inv_rows;
        }
    }
    let grand_mean = row_means.iter().sum::<f64>() * inv_rows;

    // Pass 2: L1-resident pivot-major block accumulation of C^T C in (num_reps x num_reps).
    const MDS_BLOCK: usize = 256;
    let block_cap = num_nodes.min(tile_nodes).min(MDS_BLOCK);
    let mut ct_c = vec![0.0_f64; num_reps * num_reps];
    let mut tile = vec![0.0_f64; block_cap * num_reps];
    let mut v_base = 0usize;
    while v_base < num_nodes {
        let tile_len = (num_nodes - v_base).min(block_cap);
        let rm = &row_means[v_base..v_base + tile_len];
        for k in 0..num_reps {
            let k_off = k * num_nodes + v_base;
            let src = &distances_kn[k_off..k_off + tile_len];
            let dst = &mut tile[k * tile_len..(k + 1) * tile_len];
            let cm = col_means[k];
            if !has_nonfinite {
                for local_v in 0..tile_len {
                    // SAFETY: `src.len() == rm.len() == dst.len() == tile_len`.
                    unsafe {
                        let d = to_f64(*src.get_unchecked(local_v));
                        let sq = d * d;
                        *dst.get_unchecked_mut(local_v) =
                            0.5 * (*rm.get_unchecked(local_v) + cm - sq - grand_mean);
                    }
                }
            } else {
                for local_v in 0..tile_len {
                    let d = to_f64(src[local_v]);
                    let delta_ij = if d.is_finite() {
                        let sq = d * d;
                        if sq.is_finite() { sq } else { fallback_sq }
                    } else {
                        fallback_sq
                    };
                    dst[local_v] = 0.5 * (rm[local_v] + cm - delta_ij - grand_mean);
                }
            }
        }
        // Accumulate upper triangle of C^T C with 2x4 unit-stride vectorizable inner loops.
        let mut a = 0usize;
        while a + 1 < num_reps {
            let ra0 = &tile[a * tile_len..(a + 1) * tile_len];
            let ra1 = &tile[(a + 1) * tile_len..(a + 2) * tile_len];
            let mut s00 = 0.0_f64;
            let mut s01 = 0.0_f64;
            let mut s11 = 0.0_f64;
            for v in 0..tile_len {
                // SAFETY: `ra0.len() == ra1.len() == tile_len`.
                unsafe {
                    let x0 = *ra0.get_unchecked(v);
                    let x1 = *ra1.get_unchecked(v);
                    s00 += x0 * x0;
                    s01 += x0 * x1;
                    s11 += x1 * x1;
                }
            }
            ct_c[a * num_reps + a] += s00;
            ct_c[a * num_reps + a + 1] += s01;
            ct_c[(a + 1) * num_reps + a + 1] += s11;

            let mut b = a + 2;
            while b + 3 < num_reps {
                let rb0 = &tile[b * tile_len..(b + 1) * tile_len];
                let rb1 = &tile[(b + 1) * tile_len..(b + 2) * tile_len];
                let rb2 = &tile[(b + 2) * tile_len..(b + 3) * tile_len];
                let rb3 = &tile[(b + 3) * tile_len..(b + 4) * tile_len];
                let (mut t00, mut t01, mut t02, mut t03) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
                let (mut t10, mut t11, mut t12, mut t13) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
                for v in 0..tile_len {
                    // SAFETY: all slices have length `tile_len`.
                    unsafe {
                        let x0 = *ra0.get_unchecked(v);
                        let x1 = *ra1.get_unchecked(v);
                        let y0 = *rb0.get_unchecked(v);
                        let y1 = *rb1.get_unchecked(v);
                        let y2 = *rb2.get_unchecked(v);
                        let y3 = *rb3.get_unchecked(v);
                        t00 += x0 * y0;
                        t01 += x0 * y1;
                        t02 += x0 * y2;
                        t03 += x0 * y3;
                        t10 += x1 * y0;
                        t11 += x1 * y1;
                        t12 += x1 * y2;
                        t13 += x1 * y3;
                    }
                }
                let off0 = a * num_reps + b;
                let off1 = (a + 1) * num_reps + b;
                ct_c[off0] += t00;
                ct_c[off0 + 1] += t01;
                ct_c[off0 + 2] += t02;
                ct_c[off0 + 3] += t03;
                ct_c[off1] += t10;
                ct_c[off1 + 1] += t11;
                ct_c[off1 + 2] += t12;
                ct_c[off1 + 3] += t13;
                b += 4;
            }
            while b < num_reps {
                let rb = &tile[b * tile_len..(b + 1) * tile_len];
                let (mut t0, mut t1) = (0.0_f64, 0.0_f64);
                for v in 0..tile_len {
                    unsafe {
                        let y = *rb.get_unchecked(v);
                        t0 += *ra0.get_unchecked(v) * y;
                        t1 += *ra1.get_unchecked(v) * y;
                    }
                }
                ct_c[a * num_reps + b] += t0;
                ct_c[(a + 1) * num_reps + b] += t1;
                b += 1;
            }
            a += 2;
        }
        if a < num_reps {
            let ra = &tile[a * tile_len..(a + 1) * tile_len];
            let mut s = 0.0_f64;
            for v in 0..tile_len {
                unsafe {
                    let x = *ra.get_unchecked(v);
                    s += x * x;
                }
            }
            ct_c[a * num_reps + a] += s;
        }
        v_base += tile_len;
    }
    for a in 0..num_reps {
        for b in 0..a {
            ct_c[a * num_reps + b] = ct_c[b * num_reps + a];
        }
    }

    let needs_b_pp = spectral_policy.requires_b_pp() || evr2_policy.requires_b_pp();
    let d_pp_sq = if needs_b_pp {
        let p_rows = pivot_rows.ok_or_else(|| {
            CoreError::invalid_input(
                "PivotMds spectral/evr2 policy requires pivot row indices (pass PivotMds::with_pivot_rows)",
            )
        })?;
        let mut block = vec![0.0_f64; num_reps * num_reps];
        for (a, &row_idx) in p_rows.iter().enumerate() {
            for b in 0..num_reps {
                let d = to_f64(distances_kn[b * num_nodes + row_idx]);
                block[a * num_reps + b] = finite_sq_or_fallback(d, fallback_sq);
            }
        }
        Some(block)
    } else {
        None
    };

    let used_dims = dims.min(num_reps);
    let SpectralProjection { proj, report } = build_spectral_projection(
        num_nodes,
        num_reps,
        used_dims,
        &ct_c,
        d_pp_sq.as_deref(),
        spectral_policy,
        evr2_policy,
    )?;

    // Pass 3: L1-blocked streaming projection directly from pivot-major distances (no transpose).
    if used_dims == 2 {
        let mut ox = [0.0_f64; MDS_BLOCK];
        let mut oy = [0.0_f64; MDS_BLOCK];
        v_base = 0;
        while v_base < num_nodes {
            let tile_len = (num_nodes - v_base).min(block_cap);
            ox[..tile_len].fill(0.0);
            oy[..tile_len].fill(0.0);
            let rm = &row_means[v_base..v_base + tile_len];
            for k in 0..num_reps {
                let k_off = k * num_nodes + v_base;
                let src = &distances_kn[k_off..k_off + tile_len];
                let cm = col_means[k];
                let px = proj[k * 2];
                let py = proj[k * 2 + 1];
                if !has_nonfinite {
                    for local_v in 0..tile_len {
                        // SAFETY: all slices have length >= `tile_len <= MDS_BLOCK`.
                        unsafe {
                            let d = to_f64(*src.get_unchecked(local_v));
                            let c = 0.5 * (*rm.get_unchecked(local_v) + cm - d * d - grand_mean);
                            *ox.get_unchecked_mut(local_v) += c * px;
                            *oy.get_unchecked_mut(local_v) += c * py;
                        }
                    }
                } else {
                    for local_v in 0..tile_len {
                        let d = to_f64(src[local_v]);
                        let delta_ij = if d.is_finite() {
                            let sq = d * d;
                            if sq.is_finite() { sq } else { fallback_sq }
                        } else {
                            fallback_sq
                        };
                        let c = 0.5 * (rm[local_v] + cm - delta_ij - grand_mean);
                        ox[local_v] += c * px;
                        oy[local_v] += c * py;
                    }
                }
            }
            for local_v in 0..tile_len {
                write_row(v_base + local_v, &[ox[local_v], oy[local_v]]);
            }
            v_base += tile_len;
        }
    } else {
        let mut out_block = vec![0.0_f64; block_cap * used_dims];
        v_base = 0;
        while v_base < num_nodes {
            let tile_len = (num_nodes - v_base).min(block_cap);
            out_block[..tile_len * used_dims].fill(0.0);
            let rm = &row_means[v_base..v_base + tile_len];
            for k in 0..num_reps {
                let k_off = k * num_nodes + v_base;
                let src = &distances_kn[k_off..k_off + tile_len];
                let cm = col_means[k];
                let p_row = &proj[k * used_dims..(k + 1) * used_dims];
                for local_v in 0..tile_len {
                    let d = to_f64(src[local_v]);
                    let delta_ij = if d.is_finite() {
                        let sq = d * d;
                        if sq.is_finite() { sq } else { fallback_sq }
                    } else {
                        fallback_sq
                    };
                    let c = 0.5 * (rm[local_v] + cm - delta_ij - grand_mean);
                    let dst_row = &mut out_block[local_v * used_dims..(local_v + 1) * used_dims];
                    for m in 0..used_dims {
                        dst_row[m] += c * p_row[m];
                    }
                }
            }
            for local_v in 0..tile_len {
                write_row(
                    v_base + local_v,
                    &out_block[local_v * used_dims..(local_v + 1) * used_dims],
                );
            }
            v_base += tile_len;
        }
    }

    Ok(report)
}

use egraph_core::CoreResult;

use super::super::pcg::SparsePcgWorkspace;

const AMG_HETEROGENEITY_THRESHOLD: f64 = 10.0;
const AMG_COARSEST_LIMIT: usize = 32;
const AMG_MAX_LEVELS: usize = 12;

pub(super) struct CoarseLevel {
    pub(super) n: usize,
    agg: Vec<u32>,
    diag: Vec<f64>,
    diag_inv: Vec<f64>,
    l_indptr: Vec<u32>,
    l_indices: Vec<u32>,
    l_values: Vec<f64>,
    u_indptr: Vec<u32>,
    u_indices: Vec<u32>,
    u_values: Vec<f64>,
    rx: Vec<f64>,
    ry: Vec<f64>,
    zx: Vec<f64>,
    zy: Vec<f64>,
}

pub(super) struct AmgHierarchy {
    levels: Vec<CoarseLevel>,
    agg0: Vec<u32>,
    coarse_pcg: SparsePcgWorkspace,
}

pub(super) fn should_use_amg(n: usize, l_values: &[f64]) -> bool {
    if n < 12 || l_values.is_empty() {
        return false;
    }
    let mut min_w = f64::INFINITY;
    let mut max_w = 0.0_f64;
    for &v in l_values {
        let w = v.abs();
        if w > 0.0 && w.is_finite() {
            min_w = min_w.min(w);
            max_w = max_w.max(w);
        }
    }
    min_w.is_finite() && min_w > 0.0 && (max_w / min_w) >= AMG_HETEROGENEITY_THRESHOLD
}

#[allow(clippy::too_many_arguments)]
fn coarsen_ldu(
    n: usize,
    diag: &[f64],
    l_indptr: &[u32],
    l_indices: &[u32],
    l_values: &[f64],
    u_indptr: &[u32],
    u_indices: &[u32],
    u_values: &[f64],
) -> Option<(Vec<u32>, CoarseLevel)> {
    let mut max_w = vec![0.0_f64; n];
    for i in 0..n {
        let mut mw = 0.0_f64;
        for &v in &l_values[l_indptr[i] as usize..l_indptr[i + 1] as usize] {
            mw = mw.max(v.abs());
        }
        for &v in &u_values[u_indptr[i] as usize..u_indptr[i + 1] as usize] {
            mw = mw.max(v.abs());
        }
        max_w[i] = mw;
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&a, &b| max_w[b].total_cmp(&max_w[a]).then_with(|| a.cmp(&b)));

    let mut agg = vec![u32::MAX; n];
    let mut nc = 0usize;
    for &u in &order {
        if agg[u] != u32::MAX {
            continue;
        }
        let thr = 0.25 * max_w[u];
        let mut best_v = usize::MAX;
        let mut best_w = 0.0_f64;
        for pos in l_indptr[u] as usize..l_indptr[u + 1] as usize {
            let v = l_indices[pos] as usize;
            let w = l_values[pos].abs();
            if agg[v] == u32::MAX && w >= thr && w > best_w {
                best_w = w;
                best_v = v;
            }
        }
        for pos in u_indptr[u] as usize..u_indptr[u + 1] as usize {
            let v = u_indices[pos] as usize;
            let w = u_values[pos].abs();
            if agg[v] == u32::MAX && w >= thr && w > best_w {
                best_w = w;
                best_v = v;
            }
        }
        let id = nc as u32;
        agg[u] = id;
        if best_v != usize::MAX {
            agg[best_v] = id;
        }
        nc += 1;
    }

    if nc == 0 || nc * 10 > n * 9 {
        return None;
    }

    let mut diag_c = vec![0.0_f64; nc];
    for i in 0..n {
        diag_c[agg[i] as usize] += diag[i];
    }
    let mut triples: Vec<(u32, u32, f64)> = Vec::new();
    for i in 0..n {
        let gi = agg[i];
        for pos in l_indptr[i] as usize..l_indptr[i + 1] as usize {
            let j = l_indices[pos] as usize;
            let v = l_values[pos];
            let gj = agg[j];
            if gi == gj {
                diag_c[gi as usize] += 2.0 * v;
            } else if gi < gj {
                triples.push((gi, gj, v));
            } else {
                triples.push((gj, gi, v));
            }
        }
    }

    triples.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut l_deg = vec![0u32; nc];
    let mut u_deg = vec![0u32; nc];
    let mut coalesced: Vec<(u32, u32, f64)> = Vec::new();
    let mut idx = 0usize;
    while idx < triples.len() {
        let (a, b, mut sum) = triples[idx];
        idx += 1;
        while idx < triples.len() && triples[idx].0 == a && triples[idx].1 == b {
            sum += triples[idx].2;
            idx += 1;
        }
        if sum != 0.0 {
            coalesced.push((a, b, sum));
            u_deg[a as usize] += 1;
            l_deg[b as usize] += 1;
        }
    }

    let mut l_indptr_c = vec![0u32; nc + 1];
    let mut u_indptr_c = vec![0u32; nc + 1];
    for i in 0..nc {
        l_indptr_c[i + 1] = l_indptr_c[i] + l_deg[i];
        u_indptr_c[i + 1] = u_indptr_c[i] + u_deg[i];
    }
    let nnz_half = coalesced.len();
    let mut l_cur = l_indptr_c[..nc].to_vec();
    let mut u_cur = u_indptr_c[..nc].to_vec();
    let mut l_indices_c = vec![0u32; nnz_half];
    let mut l_values_c = vec![0.0_f64; nnz_half];
    let mut u_indices_c = vec![0u32; nnz_half];
    let mut u_values_c = vec![0.0_f64; nnz_half];
    for &(a, b, v) in &coalesced {
        let up = u_cur[a as usize] as usize;
        u_indices_c[up] = b;
        u_values_c[up] = v;
        u_cur[a as usize] += 1;
        let lp = l_cur[b as usize] as usize;
        l_indices_c[lp] = a;
        l_values_c[lp] = v;
        l_cur[b as usize] += 1;
    }

    let diag_inv_c: Vec<f64> = diag_c
        .iter()
        .map(|&d| if d > 0.0 { 1.0 / d } else { 0.0 })
        .collect();

    Some((
        agg,
        CoarseLevel {
            n: nc,
            agg: Vec::new(),
            diag: diag_c,
            diag_inv: diag_inv_c,
            l_indptr: l_indptr_c,
            l_indices: l_indices_c,
            l_values: l_values_c,
            u_indptr: u_indptr_c,
            u_indices: u_indices_c,
            u_values: u_values_c,
            rx: vec![0.0; nc],
            ry: vec![0.0; nc],
            zx: vec![0.0; nc],
            zy: vec![0.0; nc],
        },
    ))
}

impl AmgHierarchy {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn build(
        n: usize,
        diag: &[f64],
        l_indptr: &[u32],
        l_indices: &[u32],
        l_values: &[f64],
        u_indptr: &[u32],
        u_indices: &[u32],
        u_values: &[f64],
    ) -> Option<Self> {
        let (agg0, first) = coarsen_ldu(
            n, diag, l_indptr, l_indices, l_values, u_indptr, u_indices, u_values,
        )?;
        let mut levels = vec![first];
        while levels.len() < AMG_MAX_LEVELS && levels.last().unwrap().n > AMG_COARSEST_LIMIT {
            let last = levels.last().unwrap();
            let Some((next_agg, next_lvl)) = coarsen_ldu(
                last.n,
                &last.diag,
                &last.l_indptr,
                &last.l_indices,
                &last.l_values,
                &last.u_indptr,
                &last.u_indices,
                &last.u_values,
            ) else {
                break;
            };
            levels.last_mut().unwrap().agg = next_agg;
            levels.push(next_lvl);
        }
        let max_coarse = levels.last().map_or(0, |l| l.n);
        Some(Self {
            levels,
            agg0,
            coarse_pcg: SparsePcgWorkspace::new(max_coarse),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn vcycle_2rhs(
        &mut self,
        diag0: &[f64],
        diag_inv0: &[f64],
        l_indptr0: &[u32],
        l_indices0: &[u32],
        l_values0: &[f64],
        u_indptr0: &[u32],
        u_indices0: &[u32],
        u_values0: &[f64],
        rx0: &[f64],
        ry0: &[f64],
        zx0: &mut [f64],
        zy0: &mut [f64],
    ) -> CoreResult<()> {
        let n = rx0.len();
        // Forward Gauss-Seidel pre-smooth: (D + L) z = r.
        for i in 0..n {
            let mut sx = 0.0_f64;
            let mut sy = 0.0_f64;
            for pos in l_indptr0[i] as usize..l_indptr0[i + 1] as usize {
                let j = l_indices0[pos] as usize;
                let v = l_values0[pos];
                sx += v * zx0[j];
                sy += v * zy0[j];
            }
            let dinv = diag_inv0[i];
            zx0[i] = dinv * (rx0[i] - sx);
            zy0[i] = dinv * (ry0[i] - sy);
        }

        // Residual r - A z and piecewise-constant restriction P^T r into level 0 coarse.
        self.levels[0].rx.fill(0.0);
        self.levels[0].ry.fill(0.0);
        for i in 0..n {
            let mut ax = diag0[i] * zx0[i];
            let mut ay = diag0[i] * zy0[i];
            for pos in l_indptr0[i] as usize..l_indptr0[i + 1] as usize {
                let j = l_indices0[pos] as usize;
                let v = l_values0[pos];
                ax += v * zx0[j];
                ay += v * zy0[j];
            }
            for pos in u_indptr0[i] as usize..u_indptr0[i + 1] as usize {
                let j = u_indices0[pos] as usize;
                let v = u_values0[pos];
                ax += v * zx0[j];
                ay += v * zy0[j];
            }
            let agg = self.agg0[i] as usize;
            self.levels[0].rx[agg] += rx0[i] - ax;
            self.levels[0].ry[agg] += ry0[i] - ay;
        }

        self.recurse_2rhs(0)?;

        // Prolongate coarse correction P e_c.
        for i in 0..n {
            let agg = self.agg0[i] as usize;
            zx0[i] += self.levels[0].zx[agg];
            zy0[i] += self.levels[0].zy[agg];
        }

        // Backward Gauss-Seidel post-smooth: (D + U) z_new = r - L z_old.
        for i in (0..n).rev() {
            let mut sx = 0.0_f64;
            let mut sy = 0.0_f64;
            for pos in l_indptr0[i] as usize..l_indptr0[i + 1] as usize {
                let j = l_indices0[pos] as usize;
                let v = l_values0[pos];
                sx += v * zx0[j];
                sy += v * zy0[j];
            }
            for pos in u_indptr0[i] as usize..u_indptr0[i + 1] as usize {
                let j = u_indices0[pos] as usize;
                let v = u_values0[pos];
                sx += v * zx0[j];
                sy += v * zy0[j];
            }
            let dinv = diag_inv0[i];
            zx0[i] = dinv * (rx0[i] - sx);
            zy0[i] = dinv * (ry0[i] - sy);
        }
        Ok(())
    }

    fn recurse_2rhs(&mut self, idx: usize) -> CoreResult<()> {
        if idx + 1 == self.levels.len() {
            let lvl = &mut self.levels[idx];
            lvl.zx.fill(0.0);
            lvl.zy.fill(0.0);
            let max_it = (lvl.n * 4).clamp(64, 256);
            self.coarse_pcg.solve_ldu_2rhs_ssor_plain(
                &lvl.diag,
                &lvl.diag_inv,
                &lvl.l_indptr,
                &lvl.l_indices,
                &lvl.l_values,
                &lvl.u_indptr,
                &lvl.u_indices,
                &lvl.u_values,
                &lvl.rx,
                &lvl.ry,
                &mut lvl.zx,
                &mut lvl.zy,
                1e-11,
                max_it,
                1.0,
            )?;
            return Ok(());
        }

        let (head, tail) = self.levels.split_at_mut(idx + 1);
        let cur = &mut head[idx];
        let next = &mut tail[0];
        let n = cur.n;

        for i in 0..n {
            let mut sx = 0.0_f64;
            let mut sy = 0.0_f64;
            for pos in cur.l_indptr[i] as usize..cur.l_indptr[i + 1] as usize {
                let j = cur.l_indices[pos] as usize;
                let v = cur.l_values[pos];
                sx += v * cur.zx[j];
                sy += v * cur.zy[j];
            }
            let dinv = cur.diag_inv[i];
            cur.zx[i] = dinv * (cur.rx[i] - sx);
            cur.zy[i] = dinv * (cur.ry[i] - sy);
        }

        next.rx.fill(0.0);
        next.ry.fill(0.0);
        for i in 0..n {
            let mut ax = cur.diag[i] * cur.zx[i];
            let mut ay = cur.diag[i] * cur.zy[i];
            for pos in cur.l_indptr[i] as usize..cur.l_indptr[i + 1] as usize {
                let j = cur.l_indices[pos] as usize;
                let v = cur.l_values[pos];
                ax += v * cur.zx[j];
                ay += v * cur.zy[j];
            }
            for pos in cur.u_indptr[i] as usize..cur.u_indptr[i + 1] as usize {
                let j = cur.u_indices[pos] as usize;
                let v = cur.u_values[pos];
                ax += v * cur.zx[j];
                ay += v * cur.zy[j];
            }
            let agg = cur.agg[i] as usize;
            next.rx[agg] += cur.rx[i] - ax;
            next.ry[agg] += cur.ry[i] - ay;
        }

        self.recurse_2rhs(idx + 1)?;

        let (head, tail) = self.levels.split_at_mut(idx + 1);
        let cur = &mut head[idx];
        let next = &tail[0];
        for i in 0..cur.n {
            let agg = cur.agg[i] as usize;
            cur.zx[i] += next.zx[agg];
            cur.zy[i] += next.zy[agg];
        }
        for i in (0..cur.n).rev() {
            let mut sx = 0.0_f64;
            let mut sy = 0.0_f64;
            for pos in cur.l_indptr[i] as usize..cur.l_indptr[i + 1] as usize {
                let j = cur.l_indices[pos] as usize;
                let v = cur.l_values[pos];
                sx += v * cur.zx[j];
                sy += v * cur.zy[j];
            }
            for pos in cur.u_indptr[i] as usize..cur.u_indptr[i + 1] as usize {
                let j = cur.u_indices[pos] as usize;
                let v = cur.u_values[pos];
                sx += v * cur.zx[j];
                sy += v * cur.zy[j];
            }
            let dinv = cur.diag_inv[i];
            cur.zx[i] = dinv * (cur.rx[i] - sx);
            cur.zy[i] = dinv * (cur.ry[i] - sy);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn vcycle_1rhs(
        &mut self,
        diag0: &[f64],
        diag_inv0: &[f64],
        l_indptr0: &[u32],
        l_indices0: &[u32],
        l_values0: &[f64],
        u_indptr0: &[u32],
        u_indices0: &[u32],
        u_values0: &[f64],
        r0: &[f64],
        zeros: &[f64],
        z0: &mut [f64],
        zy_scratch: &mut [f64],
    ) -> CoreResult<()> {
        zy_scratch.fill(0.0);
        self.vcycle_2rhs(
            diag0, diag_inv0, l_indptr0, l_indices0, l_values0, u_indptr0, u_indices0, u_values0,
            r0, zeros, z0, zy_scratch,
        )
    }
}

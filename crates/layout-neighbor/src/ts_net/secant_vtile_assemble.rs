//! BFS-permuted `VTile`-blocked secant-Laplacian assembly for factorized 1+2-hop affinities.

use super::edge_shard::TwoHopShardOrdering;
use super::secant_vtile::{SecantVTileCache, eval_attr_q};
use super::step2d_attraction_tiled_build::{TILE_B, VTile};

impl SecantVTileCache {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn assemble_secant_2d(
        &mut self,
        r1: &[f64],
        r2: &[f64],
        active_w2: f64,
        twohop_shard: Option<(usize, TwoHopShardOrdering, usize)>,
        x: &[f64],
        y: &[f64],
        scale_base: f64,
        attr_b: f64,
        attr_x: &mut [f64],
        attr_y: &mut [f64],
        edge_w_lap_1hop: &mut Vec<f64>,
        edge_w_lap_2hop: &mut Vec<f64>,
        diag_lap: &mut [f64],
    ) {
        let n = self.num_nodes;
        assert!(
            x.len() >= n
                && y.len() >= n
                && r1.len() >= n
                && r2.len() >= n
                && attr_x.len() >= n
                && attr_y.len() >= n
                && diag_lap.len() >= n
        );
        self.p_attr[..n].fill([0.0, 0.0]);
        self.p_diag[..n].fill(0.0);

        // SAFETY: Slice lengths `>= n` and bijection bounds on `inv_perm` / `perm` hold by construction.
        unsafe {
            let inv_ptr = self.inv_perm.as_ptr();
            let x_ptr = x.as_ptr();
            let y_ptr = y.as_ptr();
            let r1_ptr = r1.as_ptr();
            let xyr_ptr = self.p_xyr.as_mut_ptr();
            for p in 0..n {
                let orig = *inv_ptr.add(p) as usize;
                *xyr_ptr.add(p) = [*x_ptr.add(orig), *y_ptr.add(orig), *r1_ptr.add(orig)];
            }
        }

        if edge_w_lap_1hop.len() != self.edges_1hop {
            edge_w_lap_1hop.resize(self.edges_1hop, 0.0);
        }
        // Pass 1: 1-hop is ALWAYS unsharded (`1.0x`).
        assemble_secant_layer_vtiles(
            &self.tiles_1hop,
            &self.p_xyr,
            scale_base,
            attr_b,
            &mut self.p_attr,
            &mut self.p_diag,
            &mut self.t_attr,
            &mut self.t_diag,
            edge_w_lap_1hop,
        );

        let (edges_2hop_active, shard_scale) = match twohop_shard {
            Some((k, _, s)) => (self.edges_2hop_shards[s], k as f64),
            None => (self.edges_2hop, 1.0),
        };
        if active_w2 > 0.0 && edges_2hop_active > 0 {
            if edge_w_lap_2hop.len() != edges_2hop_active {
                edge_w_lap_2hop.resize(edges_2hop_active, 0.0);
            }
            // SAFETY: `inv_perm` values `< n <= r2.len(), p_xyr.len()`.
            unsafe {
                let inv_ptr = self.inv_perm.as_ptr();
                let r2_ptr = r2.as_ptr();
                let xyr_ptr = self.p_xyr.as_mut_ptr();
                for p in 0..n {
                    let orig = *inv_ptr.add(p) as usize;
                    (*xyr_ptr.add(p))[2] = *r2_ptr.add(orig);
                }
            }
            let tiles2: &[VTile] = match twohop_shard {
                Some((_, _, s)) => &self.tiles_2hop_shards[s],
                None => &self.tiles_2hop,
            };
            // Pass 2: ONLY 2-hop scales by `shard_scale` (`num_shards as f64` when sharded).
            assemble_secant_layer_vtiles(
                tiles2,
                &self.p_xyr,
                scale_base * shard_scale,
                attr_b,
                &mut self.p_attr,
                &mut self.p_diag,
                &mut self.t_attr,
                &mut self.t_diag,
                edge_w_lap_2hop,
            );
        } else {
            edge_w_lap_2hop.clear();
        }

        // SAFETY: `perm` values `< n`.
        unsafe {
            let perm_ptr = self.perm.as_ptr();
            let pa_ptr = self.p_attr.as_ptr();
            let pd_ptr = self.p_diag.as_ptr();
            for orig in 0..n {
                let p = *perm_ptr.add(orig) as usize;
                let a = *pa_ptr.add(p);
                *attr_x.get_unchecked_mut(orig) = a[0];
                *attr_y.get_unchecked_mut(orig) = a[1];
                *diag_lap.get_unchecked_mut(orig) = *pd_ptr.add(p);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn assemble_secant_layer_vtiles(
    tiles: &[VTile],
    p_xyr: &[[f64; 3]],
    scale: f64,
    attr_b: f64,
    p_attr: &mut [[f64; 2]],
    p_diag: &mut [f64],
    t_attr: &mut [[f64; 2]],
    t_diag: &mut [f64],
    edge_w_lap: &mut [f64],
) {
    let n = p_xyr.len();
    let num_tiles = n.div_ceil(TILE_B);
    let direct = num_tiles <= 1;
    let is_b1 = (attr_b - 1.0).abs() <= 1e-12;
    let mut cursor = 0usize;

    for (tb, tile) in tiles.iter().enumerate().take(num_tiles) {
        if tile.is_empty() {
            continue;
        }
        let v_start = tb * TILE_B;
        let v_end = (v_start + TILE_B).min(n);
        let len = v_end - v_start;
        let t_xyr = &p_xyr[v_start..v_end];
        if !direct {
            t_attr[..len].fill([0.0, 0.0]);
            t_diag[..len].fill(0.0);
        }

        for (&u, &lv) in tile.single_u.iter().zip(tile.single_v.iter()) {
            let ui = u as usize;
            let li = lv as usize;
            let au = p_xyr[ui];
            let b = t_xyr[li];
            let (dx, dy) = (au[0] - b[0], au[1] - b[1]);
            let q = eval_attr_q(dx * dx + dy * dy, attr_b, is_b1);
            let m = scale * (au[2] + b[2]) * q;
            let (fx, fy) = (m * dx, m * dy);
            let lw = (2.0 * attr_b - 1.0).max(1.0) * 4.0 * m;
            edge_w_lap[cursor] = lw;
            cursor += 1;
            p_attr[ui][0] += fx;
            p_attr[ui][1] += fy;
            p_diag[ui] += lw;
            if direct {
                p_attr[li][0] -= fx;
                p_attr[li][1] -= fy;
                p_diag[li] += lw;
            } else {
                t_attr[li][0] -= fx;
                t_attr[li][1] -= fy;
                t_diag[li] += lw;
            }
        }

        for (&u, &[l0_u, l1_u]) in tile.pair_u.iter().zip(tile.pair_v.iter()) {
            let ui = u as usize;
            let (l0, l1) = (l0_u as usize, l1_u as usize);
            let (au, b0, b1) = (p_xyr[ui], t_xyr[l0], t_xyr[l1]);
            let (dx0, dy0) = (au[0] - b0[0], au[1] - b0[1]);
            let (dx1, dy1) = (au[0] - b1[0], au[1] - b1[1]);
            let q0 = eval_attr_q(dx0 * dx0 + dy0 * dy0, attr_b, is_b1);
            let q1 = eval_attr_q(dx1 * dx1 + dy1 * dy1, attr_b, is_b1);
            let m0 = scale * (au[2] + b0[2]) * q0;
            let m1 = scale * (au[2] + b1[2]) * q1;
            let (fx0, fy0, fx1, fy1) = (m0 * dx0, m0 * dy0, m1 * dx1, m1 * dy1);
            let lw_factor = (2.0 * attr_b - 1.0).max(1.0) * 4.0;
            let (lw0, lw1) = (lw_factor * m0, lw_factor * m1);
            edge_w_lap[cursor] = lw0;
            edge_w_lap[cursor + 1] = lw1;
            cursor += 2;
            p_attr[ui][0] += fx0 + fx1;
            p_attr[ui][1] += fy0 + fy1;
            p_diag[ui] += lw0 + lw1;
            if direct {
                p_attr[l0][0] -= fx0;
                p_attr[l0][1] -= fy0;
                p_diag[l0] += lw0;
                p_attr[l1][0] -= fx1;
                p_attr[l1][1] -= fy1;
                p_diag[l1] += lw1;
            } else {
                t_attr[l0][0] -= fx0;
                t_attr[l0][1] -= fy0;
                t_diag[l0] += lw0;
                t_attr[l1][0] -= fx1;
                t_attr[l1][1] -= fy1;
                t_diag[l1] += lw1;
            }
        }

        let mut start = 0usize;
        for &(u, end_u32) in &tile.u_runs {
            let end = end_u32 as usize;
            let ui = u as usize;
            let au = p_xyr[ui];
            let (xu, yu, ru) = (au[0], au[1], au[2]);
            let (mut ax0, mut ay0, mut ax1, mut ay1) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            let mut du = 0.0_f64;
            let slice = &tile.v_local[start..end];
            let (chunks, rem) = slice.as_chunks::<4>();
            for ch in chunks {
                let (l0, l1, l2, l3) = (
                    ch[0] as usize,
                    ch[1] as usize,
                    ch[2] as usize,
                    ch[3] as usize,
                );
                let (b0, b1, b2, b3) = (t_xyr[l0], t_xyr[l1], t_xyr[l2], t_xyr[l3]);
                let (dx0, dy0) = (xu - b0[0], yu - b0[1]);
                let (dx1, dy1) = (xu - b1[0], yu - b1[1]);
                let (dx2, dy2) = (xu - b2[0], yu - b2[1]);
                let (dx3, dy3) = (xu - b3[0], yu - b3[1]);
                let m0 = scale * (ru + b0[2]) * eval_attr_q(dx0 * dx0 + dy0 * dy0, attr_b, is_b1);
                let m1 = scale * (ru + b1[2]) * eval_attr_q(dx1 * dx1 + dy1 * dy1, attr_b, is_b1);
                let m2 = scale * (ru + b2[2]) * eval_attr_q(dx2 * dx2 + dy2 * dy2, attr_b, is_b1);
                let m3 = scale * (ru + b3[2]) * eval_attr_q(dx3 * dx3 + dy3 * dy3, attr_b, is_b1);
                let (fx0, fy0, fx1, fy1) = (m0 * dx0, m0 * dy0, m1 * dx1, m1 * dy1);
                let (fx2, fy2, fx3, fy3) = (m2 * dx2, m2 * dy2, m3 * dx3, m3 * dy3);
                let lw_factor = (2.0 * attr_b - 1.0).max(1.0) * 4.0;
                let (lw0, lw1, lw2, lw3) = (
                    lw_factor * m0,
                    lw_factor * m1,
                    lw_factor * m2,
                    lw_factor * m3,
                );
                edge_w_lap[cursor] = lw0;
                edge_w_lap[cursor + 1] = lw1;
                edge_w_lap[cursor + 2] = lw2;
                edge_w_lap[cursor + 3] = lw3;
                cursor += 4;
                ax0 += fx0 + fx2;
                ay0 += fy0 + fy2;
                ax1 += fx1 + fx3;
                ay1 += fy1 + fy3;
                du += (lw0 + lw2) + (lw1 + lw3);
                let (dst_a, dst_d) = if direct {
                    (&mut *p_attr, &mut *p_diag)
                } else {
                    (&mut *t_attr, &mut *t_diag)
                };
                dst_a[l0][0] -= fx0;
                dst_a[l0][1] -= fy0;
                dst_d[l0] += lw0;
                dst_a[l1][0] -= fx1;
                dst_a[l1][1] -= fy1;
                dst_d[l1] += lw1;
                dst_a[l2][0] -= fx2;
                dst_a[l2][1] -= fy2;
                dst_d[l2] += lw2;
                dst_a[l3][0] -= fx3;
                dst_a[l3][1] -= fy3;
                dst_d[l3] += lw3;
            }
            for &lv in rem {
                let l = lv as usize;
                let b = t_xyr[l];
                let (dx, dy) = (xu - b[0], yu - b[1]);
                let m = scale * (ru + b[2]) * eval_attr_q(dx * dx + dy * dy, attr_b, is_b1);
                let (fx, fy) = (m * dx, m * dy);
                let lw = (2.0 * attr_b - 1.0).max(1.0) * 4.0 * m;
                edge_w_lap[cursor] = lw;
                cursor += 1;
                ax0 += fx;
                ay0 += fy;
                du += lw;
                let (dst_a, dst_d) = if direct {
                    (&mut *p_attr, &mut *p_diag)
                } else {
                    (&mut *t_attr, &mut *t_diag)
                };
                dst_a[l][0] -= fx;
                dst_a[l][1] -= fy;
                dst_d[l] += lw;
            }
            p_attr[ui][0] += ax0 + ax1;
            p_attr[ui][1] += ay0 + ay1;
            p_diag[ui] += du;
            start = end;
        }

        if !direct {
            for i in 0..len {
                p_attr[v_start + i][0] += t_attr[i][0];
                p_attr[v_start + i][1] += t_attr[i][1];
                p_diag[v_start + i] += t_diag[i];
            }
        }
    }
    debug_assert_eq!(cursor, edge_w_lap.len());
}

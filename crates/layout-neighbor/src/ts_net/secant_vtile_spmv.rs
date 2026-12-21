//! BFS-permuted `VTile`-blocked 2-RHS secant-Laplacian SpMV for factorized 1+2-hop affinities.

use super::edge_shard::TwoHopShardOrdering;
use super::secant_vtile::SecantVTileCache;
use super::step2d_attraction_tiled_build::{TILE_B, VTile};

impl SecantVTileCache {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn spmv_2rhs(
        &mut self,
        active_w2: f64,
        twohop_shard: Option<(usize, TwoHopShardOrdering, usize)>,
        edge_w_lap_1hop: &[f64],
        edge_w_lap_2hop: &[f64],
        diag_tot: &[f64],
        vx: &[f64],
        vy: &[f64],
        out_x: &mut [f64],
        out_y: &mut [f64],
    ) {
        let n = self.num_nodes;
        assert!(
            diag_tot.len() >= n
                && vx.len() >= n
                && vy.len() >= n
                && out_x.len() >= n
                && out_y.len() >= n
        );
        // SAFETY: Slice lengths `>= n` and bijection bounds verified above.
        unsafe {
            let inv_ptr = self.inv_perm.as_ptr();
            let vx_ptr = vx.as_ptr();
            let vy_ptr = vy.as_ptr();
            let dt_ptr = diag_tot.as_ptr();
            let pv_ptr = self.p_vxy.as_mut_ptr();
            let po_ptr = self.p_out.as_mut_ptr();
            for p in 0..n {
                let orig = *inv_ptr.add(p) as usize;
                let vxp = *vx_ptr.add(orig);
                let vyp = *vy_ptr.add(orig);
                let dt = *dt_ptr.add(orig);
                *pv_ptr.add(p) = [vxp, vyp];
                *po_ptr.add(p) = [dt * vxp, dt * vyp];
            }
        }

        spmv_secant_layer_vtiles(
            &self.tiles_1hop,
            edge_w_lap_1hop,
            &self.p_vxy,
            &mut self.p_out,
            &mut self.t_out,
        );

        if active_w2 > 0.0 && !edge_w_lap_2hop.is_empty() {
            let tiles2: &[VTile] = match twohop_shard {
                Some((_, _, s)) => &self.tiles_2hop_shards[s],
                None => &self.tiles_2hop,
            };
            spmv_secant_layer_vtiles(
                tiles2,
                edge_w_lap_2hop,
                &self.p_vxy,
                &mut self.p_out,
                &mut self.t_out,
            );
        }

        // SAFETY: `perm` values `< n`.
        unsafe {
            let perm_ptr = self.perm.as_ptr();
            let po_ptr = self.p_out.as_ptr();
            for orig in 0..n {
                let p = *perm_ptr.add(orig) as usize;
                let o = *po_ptr.add(p);
                *out_x.get_unchecked_mut(orig) = o[0];
                *out_y.get_unchecked_mut(orig) = o[1];
            }
        }
    }
}

fn spmv_secant_layer_vtiles(
    tiles: &[VTile],
    edge_w_lap: &[f64],
    p_vxy: &[[f64; 2]],
    p_out: &mut [[f64; 2]],
    t_out: &mut [[f64; 2]],
) {
    let n = p_vxy.len();
    let num_tiles = n.div_ceil(TILE_B);
    let direct = num_tiles <= 1;
    let mut cursor = 0usize;

    for (tb, tile) in tiles.iter().enumerate().take(num_tiles) {
        if tile.is_empty() {
            continue;
        }
        let v_start = tb * TILE_B;
        let v_end = (v_start + TILE_B).min(n);
        let len = v_end - v_start;
        let t_vxy = &p_vxy[v_start..v_end];
        if !direct {
            t_out[..len].fill([0.0, 0.0]);
        }

        for (&u, &lv) in tile.single_u.iter().zip(tile.single_v.iter()) {
            let ui = u as usize;
            let li = lv as usize;
            let w = edge_w_lap[cursor];
            cursor += 1;
            let vu = p_vxy[ui];
            let vb = t_vxy[li];
            p_out[ui][0] -= w * vb[0];
            p_out[ui][1] -= w * vb[1];
            if direct {
                p_out[li][0] -= w * vu[0];
                p_out[li][1] -= w * vu[1];
            } else {
                t_out[li][0] -= w * vu[0];
                t_out[li][1] -= w * vu[1];
            }
        }

        for (&u, &[l0_u, l1_u]) in tile.pair_u.iter().zip(tile.pair_v.iter()) {
            let ui = u as usize;
            let (l0, l1) = (l0_u as usize, l1_u as usize);
            let w0 = edge_w_lap[cursor];
            let w1 = edge_w_lap[cursor + 1];
            cursor += 2;
            let vu = p_vxy[ui];
            let vb0 = t_vxy[l0];
            let vb1 = t_vxy[l1];
            p_out[ui][0] -= w0 * vb0[0] + w1 * vb1[0];
            p_out[ui][1] -= w0 * vb0[1] + w1 * vb1[1];
            if direct {
                p_out[l0][0] -= w0 * vu[0];
                p_out[l0][1] -= w0 * vu[1];
                p_out[l1][0] -= w1 * vu[0];
                p_out[l1][1] -= w1 * vu[1];
            } else {
                t_out[l0][0] -= w0 * vu[0];
                t_out[l0][1] -= w0 * vu[1];
                t_out[l1][0] -= w1 * vu[0];
                t_out[l1][1] -= w1 * vu[1];
            }
        }

        let mut start = 0usize;
        for &(u, end_u32) in &tile.u_runs {
            let end = end_u32 as usize;
            let ui = u as usize;
            let vu = p_vxy[ui];
            let (vxu, vyu) = (vu[0], vu[1]);
            let (mut sx0, mut sy0, mut sx1, mut sy1) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            let slice = &tile.v_local[start..end];
            let (chunks, rem) = slice.as_chunks::<4>();
            for ch in chunks {
                let (l0, l1, l2, l3) = (
                    ch[0] as usize,
                    ch[1] as usize,
                    ch[2] as usize,
                    ch[3] as usize,
                );
                let (w0, w1, w2, w3) = (
                    edge_w_lap[cursor],
                    edge_w_lap[cursor + 1],
                    edge_w_lap[cursor + 2],
                    edge_w_lap[cursor + 3],
                );
                cursor += 4;
                let (b0, b1, b2, b3) = (t_vxy[l0], t_vxy[l1], t_vxy[l2], t_vxy[l3]);
                sx0 += w0 * b0[0] + w2 * b2[0];
                sy0 += w0 * b0[1] + w2 * b2[1];
                sx1 += w1 * b1[0] + w3 * b3[0];
                sy1 += w1 * b1[1] + w3 * b3[1];
                let dst = if direct { &mut *p_out } else { &mut *t_out };
                dst[l0][0] -= w0 * vxu;
                dst[l0][1] -= w0 * vyu;
                dst[l1][0] -= w1 * vxu;
                dst[l1][1] -= w1 * vyu;
                dst[l2][0] -= w2 * vxu;
                dst[l2][1] -= w2 * vyu;
                dst[l3][0] -= w3 * vxu;
                dst[l3][1] -= w3 * vyu;
            }
            for &lv in rem {
                let l = lv as usize;
                let w = edge_w_lap[cursor];
                cursor += 1;
                let b = t_vxy[l];
                sx0 += w * b[0];
                sy0 += w * b[1];
                let dst = if direct { &mut *p_out } else { &mut *t_out };
                dst[l][0] -= w * vxu;
                dst[l][1] -= w * vyu;
            }
            p_out[ui][0] -= sx0 + sx1;
            p_out[ui][1] -= sy0 + sy1;
            start = end;
        }

        if !direct {
            for i in 0..len {
                p_out[v_start + i][0] += t_out[i][0];
                p_out[v_start + i][1] += t_out[i][1];
            }
        }
    }
    debug_assert_eq!(cursor, edge_w_lap.len());
}

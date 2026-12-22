//! Secant-Laplacian assembly and 2-RHS SpMV across CSR and factorized 1+2-hop backings.

use egraph_neighborhood::RowNormalized12HopAffinities;

use super::edge_shard::TwoHopShardOrdering;
use super::scale_polish::scale_normalized_attr_factor;
use super::secant_vtile::{SecantVTileCache, should_use_secant_vtile};
use super::space::{TsNetAffinityBacking, TsNetCore};
use super::stage::TsNetStage;

#[allow(clippy::too_many_arguments)]
fn spmv_factorized_2rhs(
    aff: &RowNormalized12HopAffinities,
    active_w2: f64,
    active_use_coarse: bool,
    edge_w_lap_1hop: &[f64],
    edge_w_lap_2hop: &[f64],
    edge_w_lap_bridge: &[f64],
    diag_tot: &[f64],
    vx: &[f64],
    vy: &[f64],
    out_x: &mut [f64],
    out_y: &mut [f64],
) {
    let n = aff.num_nodes();
    for i in 0..n {
        out_x[i] = diag_tot[i] * vx[i];
        out_y[i] = diag_tot[i] * vy[i];
    }
    let u1 = aff.u1();
    let v1 = aff.v1();
    for e in 0..u1.len() {
        let u = u1[e] as usize;
        let v = v1[e] as usize;
        let w = edge_w_lap_1hop[e];
        out_x[u] -= w * vx[v];
        out_x[v] -= w * vx[u];
        out_y[u] -= w * vy[v];
        out_y[v] -= w * vy[u];
    }
    if active_w2 > 0.0 {
        let (u2, v2) = if active_use_coarse && let Some(split) = aff.coarse_2hop_len() {
            (&aff.u2()[..split], &aff.v2()[..split])
        } else {
            (aff.u2(), aff.v2())
        };
        for e in 0..u2.len() {
            let u = u2[e] as usize;
            let v = v2[e] as usize;
            let w = edge_w_lap_2hop[e];
            out_x[u] -= w * vx[v];
            out_x[v] -= w * vx[u];
            out_y[u] -= w * vy[v];
            out_y[v] -= w * vy[u];
        }
    }
    apply_bridge_spmv_residual(aff, edge_w_lap_bridge, vx, vy, out_x, out_y);
}

#[inline]
fn apply_bridge_spmv_residual(
    aff: &RowNormalized12HopAffinities,
    edge_w_lap_bridge: &[f64],
    vx: &[f64],
    vy: &[f64],
    out_x: &mut [f64],
    out_y: &mut [f64],
) {
    if edge_w_lap_bridge.is_empty() {
        return;
    }
    let u1 = aff.u1();
    let v1 = aff.v1();
    for (b_idx, &(e_idx, _)) in aff.bridge_boosts().iter().enumerate() {
        let e = e_idx as usize;
        let u = u1[e] as usize;
        let v = v1[e] as usize;
        let w = edge_w_lap_bridge[b_idx];
        out_x[u] -= w * vx[v];
        out_x[v] -= w * vx[u];
        out_y[u] -= w * vy[v];
        out_y[v] -= w * vy[u];
    }
}

#[allow(clippy::too_many_arguments)]
fn spmv_csr_raw_2rhs(
    n: usize,
    indptr: &[u32],
    indices: &[u32],
    edge_w_lap: &[f64],
    diag_tot: &[f64],
    vx: &[f64],
    vy: &[f64],
    out_x: &mut [f64],
    out_y: &mut [f64],
) {
    for i in 0..n {
        let mut ax = diag_tot[i] * vx[i];
        let mut ay = diag_tot[i] * vy[i];
        let start = indptr[i] as usize;
        let end = indptr[i + 1] as usize;
        for pos in start..end {
            let j = indices[pos] as usize;
            let w = edge_w_lap[pos];
            ax -= w * vx[j];
            ay -= w * vy[j];
        }
        out_x[i] = ax;
        out_y[i] = ay;
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn spmv_backing_2rhs(
    n: usize,
    backing: &TsNetAffinityBacking,
    active_w2: f64,
    active_use_coarse: bool,
    twohop_shard: Option<(usize, TwoHopShardOrdering, usize)>,
    vtile_cache: &mut Option<SecantVTileCache>,
    edge_w_lap_1hop: &[f64],
    edge_w_lap_2hop: &[f64],
    edge_w_lap_bridge: &[f64],
    diag_tot: &[f64],
    vx: &[f64],
    vy: &[f64],
    out_x: &mut [f64],
    out_y: &mut [f64],
) {
    match backing {
        TsNetAffinityBacking::WeightedCsr {
            indptr, indices, ..
        } => spmv_csr_raw_2rhs(
            n,
            indptr,
            indices,
            edge_w_lap_1hop,
            diag_tot,
            vx,
            vy,
            out_x,
            out_y,
        ),
        TsNetAffinityBacking::Factorized12Hop(aff) => {
            let active_u2_len = if active_w2 <= 0.0 {
                0
            } else if active_use_coarse && let Some(split) = aff.coarse_2hop_len() {
                split
            } else {
                aff.u2().len()
            };
            if let Some(cache) = vtile_cache.as_mut()
                && should_use_secant_vtile(aff, active_u2_len, twohop_shard)
            {
                cache.spmv_2rhs(
                    active_w2,
                    twohop_shard,
                    edge_w_lap_1hop,
                    edge_w_lap_2hop,
                    diag_tot,
                    vx,
                    vy,
                    out_x,
                    out_y,
                );
                apply_bridge_spmv_residual(aff, edge_w_lap_bridge, vx, vy, out_x, out_y);
            } else {
                spmv_factorized_2rhs(
                    aff,
                    active_w2,
                    active_use_coarse,
                    edge_w_lap_1hop,
                    edge_w_lap_2hop,
                    edge_w_lap_bridge,
                    diag_tot,
                    vx,
                    vy,
                    out_x,
                    out_y,
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn assemble_secant_laplacian_backing_2d(
    core: &TsNetCore,
    stage: &TsNetStage,
    x: &[f64],
    y: &[f64],
    attr_b: f64,
    vtile_cache: &mut Option<SecantVTileCache>,
    attr_x: &mut [f64],
    attr_y: &mut [f64],
    edge_w_lap_1hop: &mut Vec<f64>,
    edge_w_lap_2hop: &mut Vec<f64>,
    edge_w_lap_bridge: &mut Vec<f64>,
    diag_lap: &mut [f64],
) {
    let n = core.num_nodes;
    let exag = core.effective_exaggeration(stage);
    let attr_gamma = core.config.repulsion_kernel.attr_gamma();
    let (coer, spring) = core.effective_tether_weights(stage);
    let dz = stage.spring_deadzone;

    match &core.affinity {
        TsNetAffinityBacking::WeightedCsr {
            indptr,
            indices,
            p_vals,
        } => {
            if edge_w_lap_1hop.len() != p_vals.len() {
                edge_w_lap_1hop.resize(p_vals.len(), 0.0);
            }
            edge_w_lap_2hop.clear();
            edge_w_lap_bridge.clear();
            let tether = if coer > 0.0 || spring > 0.0 {
                core.edge_tether.as_deref()
            } else {
                None
            };
            let is_b1 = (attr_b - 1.0).abs() <= 1e-12;
            for i in 0..n {
                let xi = x[i];
                let yi = y[i];
                let start = indptr[i] as usize;
                let end = indptr[i + 1] as usize;
                let mut ax = 0.0_f64;
                let mut ay = 0.0_f64;
                let mut d_acc = 0.0_f64;
                for pos in start..end {
                    let j = indices[pos] as usize;
                    if j == i {
                        edge_w_lap_1hop[pos] = 0.0;
                        continue;
                    }
                    let dx = xi - x[j];
                    let dy = yi - y[j];
                    let r2 = dx * dx + dy * dy;
                    let mult = if is_b1 && let Some(t) = tether {
                        TsNetCore::attraction_edge_mult(
                            p_vals[pos],
                            exag,
                            attr_gamma,
                            r2,
                            t[pos] as f64,
                            coer,
                            spring,
                            dz,
                        )
                    } else {
                        let q = scale_normalized_attr_factor(r2, attr_b);
                        p_vals[pos] * exag * attr_gamma * q
                    };
                    ax += mult * dx;
                    ay += mult * dy;
                    let lw = (2.0 * attr_b - 1.0).max(1.0) * 4.0 * mult;
                    edge_w_lap_1hop[pos] = lw;
                    d_acc += lw;
                }
                attr_x[i] = ax;
                attr_y[i] = ay;
                diag_lap[i] = d_acc;
            }
        }
        TsNetAffinityBacking::Factorized12Hop(aff) => {
            let deg_scale = aff.deg_scale();
            let has_deg = !deg_scale.is_empty();
            let r1 = &core.active_row_scale_1hop;
            let u1 = aff.u1();
            let v1 = aff.v1();
            let (active_u2, active_v2, active_w2h) = if core.active_w2 <= 0.0 {
                (&[][..], &[][..], None)
            } else if core.active_use_coarse
                && let Some(split) = aff.coarse_2hop_len()
            {
                (
                    &aff.u2()[..split],
                    &aff.v2()[..split],
                    aff.weights_2hop().map(|w| &w[..split]),
                )
            } else {
                (aff.u2(), aff.v2(), aff.weights_2hop())
            };
            let twohop_shard = core
                .config
                .twohop_shard_policy
                .active_shard(core.stage_idx, core.stage_iter);

            if should_use_secant_vtile(aff, active_u2.len(), twohop_shard) {
                let cache = vtile_cache.get_or_insert_with(SecantVTileCache::default);
                cache.sync(
                    n,
                    u1,
                    v1,
                    active_u2,
                    active_v2,
                    twohop_shard.map(|(k, ordering, _)| (k, ordering)),
                );
                cache.assemble_secant_2d(
                    r1,
                    &core.active_row_scale_2hop,
                    core.active_w2,
                    twohop_shard,
                    x,
                    y,
                    exag * attr_gamma,
                    attr_b,
                    attr_x,
                    attr_y,
                    edge_w_lap_1hop,
                    edge_w_lap_2hop,
                    diag_lap,
                );
            } else {
                attr_x[..n].fill(0.0);
                attr_y[..n].fill(0.0);
                diag_lap[..n].fill(0.0);
                if edge_w_lap_1hop.len() != u1.len() {
                    edge_w_lap_1hop.resize(u1.len(), 0.0);
                }
                for e in 0..u1.len() {
                    let u = u1[e] as usize;
                    let v = v1[e] as usize;
                    let dx = x[u] - x[v];
                    let dy = y[u] - y[v];
                    let r2 = dx * dx + dy * dy;
                    let q = scale_normalized_attr_factor(r2, attr_b);
                    let mut p_uv = r1[u] + r1[v];
                    if has_deg {
                        p_uv *= deg_scale[u] * deg_scale[v];
                    }
                    let mult = p_uv * exag * attr_gamma * q;
                    let fx = mult * dx;
                    let fy = mult * dy;
                    attr_x[u] += fx;
                    attr_y[u] += fy;
                    attr_x[v] -= fx;
                    attr_y[v] -= fy;
                    let lw = (2.0 * attr_b - 1.0).max(1.0) * 4.0 * mult;
                    edge_w_lap_1hop[e] = lw;
                    diag_lap[u] += lw;
                    diag_lap[v] += lw;
                }
                if core.active_w2 > 0.0 && !active_u2.is_empty() {
                    if edge_w_lap_2hop.len() != active_u2.len() {
                        edge_w_lap_2hop.resize(active_u2.len(), 0.0);
                    }
                    let r2s = &core.active_row_scale_2hop;
                    for e in 0..active_u2.len() {
                        let u = active_u2[e] as usize;
                        let v = active_v2[e] as usize;
                        let dx = x[u] - x[v];
                        let dy = y[u] - y[v];
                        let r2 = dx * dx + dy * dy;
                        let q = scale_normalized_attr_factor(r2, attr_b);
                        let mut p_uv = r2s[u] + r2s[v];
                        if has_deg {
                            p_uv *= deg_scale[u] * deg_scale[v];
                        }
                        if let Some(w2h) = active_w2h {
                            p_uv *= w2h[e] as f64;
                        }
                        let mult = p_uv * exag * attr_gamma * q;
                        let fx = mult * dx;
                        let fy = mult * dy;
                        attr_x[u] += fx;
                        attr_y[u] += fy;
                        attr_x[v] -= fx;
                        attr_y[v] -= fy;
                        let lw = (2.0 * attr_b - 1.0).max(1.0) * 4.0 * mult;
                        edge_w_lap_2hop[e] = lw;
                        diag_lap[u] += lw;
                        diag_lap[v] += lw;
                    }
                } else {
                    edge_w_lap_2hop.clear();
                }
            }

            let bridge_boosts = aff.bridge_boosts();
            if bridge_boosts.is_empty() {
                edge_w_lap_bridge.clear();
            } else {
                if edge_w_lap_bridge.len() != bridge_boosts.len() {
                    edge_w_lap_bridge.resize(bridge_boosts.len(), 0.0);
                }
                for (b_idx, &(e_idx, mult)) in bridge_boosts.iter().enumerate() {
                    let e = e_idx as usize;
                    let u = u1[e] as usize;
                    let v = v1[e] as usize;
                    let dx = x[u] - x[v];
                    let dy = y[u] - y[v];
                    let r2 = dx * dx + dy * dy;
                    let q = scale_normalized_attr_factor(r2, attr_b);
                    let mut p_uv = r1[u] + r1[v];
                    if has_deg {
                        p_uv *= deg_scale[u] * deg_scale[v];
                    }
                    let delta_mult = (mult - 1.0) * p_uv * exag * attr_gamma * q;
                    let fx = delta_mult * dx;
                    let fy = delta_mult * dy;
                    attr_x[u] += fx;
                    attr_y[u] += fy;
                    attr_x[v] -= fx;
                    attr_y[v] -= fy;
                    let lw = (2.0 * attr_b - 1.0).max(1.0) * 4.0 * delta_mult;
                    edge_w_lap_bridge[b_idx] = lw;
                    diag_lap[u] += lw;
                    diag_lap[v] += lw;
                }
            }
        }
    }
}

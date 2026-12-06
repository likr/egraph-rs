use egraph_core::Scalar;

use super::config::TsNetStage;
use super::repulsion::TsNetAttractionGraph;
use super::space::{TsNetAffinityBacking, TsNetCore};
use super::step2d::TsNet2dWorkspace;
use super::step2d_attraction_tiled::compute_factorized_tiled_2d;

#[inline]
fn accumulate_k3_r3(
    u_slice: &[u32],
    v_slice: &[u32],
    scale: f64,
    xy_r: &[[f64; 3]],
    attr_x: &mut [f64],
    attr_y: &mut [f64],
) {
    let len = u_slice.len();
    let chunks = len / 4;
    let rem_start = chunks * 4;

    for k in 0..chunks {
        let base = k * 4;
        let u0 = u_slice[base] as usize;
        let v0 = v_slice[base] as usize;
        let u1 = u_slice[base + 1] as usize;
        let v1 = v_slice[base + 1] as usize;
        let u2 = u_slice[base + 2] as usize;
        let v2 = v_slice[base + 2] as usize;
        let u3 = u_slice[base + 3] as usize;
        let v3 = v_slice[base + 3] as usize;

        let a0 = xy_r[u0];
        let b0 = xy_r[v0];
        let a1 = xy_r[u1];
        let b1 = xy_r[v1];
        let a2 = xy_r[u2];
        let b2 = xy_r[v2];
        let a3 = xy_r[u3];
        let b3 = xy_r[v3];

        let dx0 = a0[0] - b0[0];
        let dy0 = a0[1] - b0[1];
        let dx1 = a1[0] - b1[0];
        let dy1 = a1[1] - b1[1];
        let dx2 = a2[0] - b2[0];
        let dy2 = a2[1] - b2[1];
        let dx3 = a3[0] - b3[0];
        let dy3 = a3[1] - b3[1];

        let m0 = scale * (a0[2] + b0[2]) / (1.0 + dx0 * dx0 + dy0 * dy0);
        let m1 = scale * (a1[2] + b1[2]) / (1.0 + dx1 * dx1 + dy1 * dy1);
        let m2 = scale * (a2[2] + b2[2]) / (1.0 + dx2 * dx2 + dy2 * dy2);
        let m3 = scale * (a3[2] + b3[2]) / (1.0 + dx3 * dx3 + dy3 * dy3);

        let fx0 = m0 * dx0;
        let fy0 = m0 * dy0;
        let fx1 = m1 * dx1;
        let fy1 = m1 * dy1;
        let fx2 = m2 * dx2;
        let fy2 = m2 * dy2;
        let fx3 = m3 * dx3;
        let fy3 = m3 * dy3;

        attr_x[u0] += fx0;
        attr_y[u0] += fy0;
        attr_x[v0] -= fx0;
        attr_y[v0] -= fy0;

        attr_x[u1] += fx1;
        attr_y[u1] += fy1;
        attr_x[v1] -= fx1;
        attr_y[v1] -= fy1;

        attr_x[u2] += fx2;
        attr_y[u2] += fy2;
        attr_x[v2] -= fx2;
        attr_y[v2] -= fy2;

        attr_x[u3] += fx3;
        attr_y[u3] += fy3;
        attr_x[v3] -= fx3;
        attr_y[v3] -= fy3;
    }

    for k in rem_start..len {
        let u = u_slice[k] as usize;
        let v = v_slice[k] as usize;
        let a = xy_r[u];
        let b = xy_r[v];
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        let m = scale * (a[2] + b[2]) / (1.0 + dx * dx + dy * dy);
        let fx = m * dx;
        let fy = m * dy;
        attr_x[u] += fx;
        attr_y[u] += fy;
        attr_x[v] -= fx;
        attr_y[v] -= fy;
    }
}

#[inline]
fn accumulate_k3_r4(
    u_slice: &[u32],
    v_slice: &[u32],
    scale: f64,
    xy_r: &[[f64; 4]],
    attr_x: &mut [f64],
    attr_y: &mut [f64],
) {
    let len = u_slice.len();
    let chunks = len / 4;
    let rem_start = chunks * 4;

    for k in 0..chunks {
        let base = k * 4;
        let u0 = u_slice[base] as usize;
        let v0 = v_slice[base] as usize;
        let u1 = u_slice[base + 1] as usize;
        let v1 = v_slice[base + 1] as usize;
        let u2 = u_slice[base + 2] as usize;
        let v2 = v_slice[base + 2] as usize;
        let u3 = u_slice[base + 3] as usize;
        let v3 = v_slice[base + 3] as usize;

        let a0 = xy_r[u0];
        let b0 = xy_r[v0];
        let a1 = xy_r[u1];
        let b1 = xy_r[v1];
        let a2 = xy_r[u2];
        let b2 = xy_r[v2];
        let a3 = xy_r[u3];
        let b3 = xy_r[v3];

        let dx0 = a0[0] - b0[0];
        let dy0 = a0[1] - b0[1];
        let dx1 = a1[0] - b1[0];
        let dy1 = a1[1] - b1[1];
        let dx2 = a2[0] - b2[0];
        let dy2 = a2[1] - b2[1];
        let dx3 = a3[0] - b3[0];
        let dy3 = a3[1] - b3[1];

        let m0 = scale * (a0[3] * b0[3]) * (a0[2] + b0[2]) / (1.0 + dx0 * dx0 + dy0 * dy0);
        let m1 = scale * (a1[3] * b1[3]) * (a1[2] + b1[2]) / (1.0 + dx1 * dx1 + dy1 * dy1);
        let m2 = scale * (a2[3] * b2[3]) * (a2[2] + b2[2]) / (1.0 + dx2 * dx2 + dy2 * dy2);
        let m3 = scale * (a3[3] * b3[3]) * (a3[2] + b3[2]) / (1.0 + dx3 * dx3 + dy3 * dy3);

        let fx0 = m0 * dx0;
        let fy0 = m0 * dy0;
        let fx1 = m1 * dx1;
        let fy1 = m1 * dy1;
        let fx2 = m2 * dx2;
        let fy2 = m2 * dy2;
        let fx3 = m3 * dx3;
        let fy3 = m3 * dy3;

        attr_x[u0] += fx0;
        attr_y[u0] += fy0;
        attr_x[v0] -= fx0;
        attr_y[v0] -= fy0;

        attr_x[u1] += fx1;
        attr_y[u1] += fy1;
        attr_x[v1] -= fx1;
        attr_y[v1] -= fy1;

        attr_x[u2] += fx2;
        attr_y[u2] += fy2;
        attr_x[v2] -= fx2;
        attr_y[v2] -= fy2;

        attr_x[u3] += fx3;
        attr_y[u3] += fy3;
        attr_x[v3] -= fx3;
        attr_y[v3] -= fy3;
    }

    for k in rem_start..len {
        let u = u_slice[k] as usize;
        let v = v_slice[k] as usize;
        let a = xy_r[u];
        let b = xy_r[v];
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        let m = scale * (a[3] * b[3]) * (a[2] + b[2]) / (1.0 + dx * dx + dy * dy);
        let fx = m * dx;
        let fy = m * dy;
        attr_x[u] += fx;
        attr_y[u] += fy;
        attr_x[v] -= fx;
        attr_y[v] -= fy;
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_k1_csr_2d<S: Scalar>(
    core: &TsNetCore,
    ws: &mut TsNet2dWorkspace,
    xs: &[S],
    ys: &[S],
    indptr: &[u32],
    indices: &[u32],
    p_vals: &[f64],
    edge_tether: Option<&[f32]>,
    stage: &TsNetStage,
    attr_gamma: f64,
) {
    let n = xs.len();
    ws.xy_pack.resize(n, [0.0; 2]);
    for i in 0..n {
        ws.xy_pack[i] = [xs[i].to_f64(), ys[i].to_f64()];
    }

    let exag = core.effective_exaggeration(stage);
    let (coer, spring) = core.effective_tether_weights(stage);
    let dz = stage.spring_deadzone;
    let tether = if coer > 0.0 || spring > 0.0 {
        edge_tether
    } else {
        None
    };

    if let Some(tether) = tether {
        for i in 0..n {
            let [xi, yi] = ws.xy_pack[i];
            let start = indptr[i] as usize;
            let end = indptr[i + 1] as usize;
            let mut ax = 0.0_f64;
            let mut ay = 0.0_f64;
            for pos in start..end {
                let j = indices[pos] as usize;
                if j == i {
                    continue;
                }
                let [xj, yj] = ws.xy_pack[j];
                let dx = xi - xj;
                let dy = yi - yj;
                let dist_sq = dx * dx + dy * dy;
                let mult = TsNetCore::attraction_edge_mult(
                    p_vals[pos],
                    exag,
                    attr_gamma,
                    dist_sq,
                    tether[pos] as f64,
                    coer,
                    spring,
                    dz,
                );
                ax += mult * dx;
                ay += mult * dy;
            }
            ws.attr_x[i] = ax;
            ws.attr_y[i] = ay;
        }
    } else {
        for i in 0..n {
            let [xi, yi] = ws.xy_pack[i];
            let start = indptr[i] as usize;
            let end = indptr[i + 1] as usize;
            let mut ax = 0.0_f64;
            let mut ay = 0.0_f64;
            for pos in start..end {
                let j = indices[pos] as usize;
                if j == i {
                    continue;
                }
                let [xj, yj] = ws.xy_pack[j];
                let dx = xi - xj;
                let dy = yi - yj;
                let dist_sq = dx * dx + dy * dy;
                let q_unnorm = 1.0 / (1.0 + dist_sq);
                let mult = if attr_gamma == 1.0 {
                    (p_vals[pos] * exag) * q_unnorm
                } else {
                    (p_vals[pos] * exag) * (attr_gamma * q_unnorm)
                };
                ax += mult * dx;
                ay += mult * dy;
            }
            ws.attr_x[i] = ax;
            ws.attr_y[i] = ay;
        }
    }
}

pub(super) fn compute_attractions_2d_soa<S: Scalar>(
    core: &TsNetCore,
    ws: &mut TsNet2dWorkspace,
    xs: &[S],
    ys: &[S],
    stage: &TsNetStage,
) {
    let attr_gamma = core.config.repulsion_kernel.attr_gamma();
    let eff_exag = core.effective_exaggeration(stage);
    if let TsNetAffinityBacking::Factorized12Hop(aff) = &core.affinity
        && aff.deg_scale().is_empty()
        && aff.num_nodes() >= 128
        && aff.num_undirected_1hop() + aff.num_undirected_2hop() >= 4096
    {
        compute_factorized_tiled_2d(ws, core, aff, xs, ys, eff_exag, attr_gamma);
        return;
    }
    match core.attraction_graph(stage) {
        TsNetAttractionGraph::SymmetricWeightedCsr {
            indptr,
            indices,
            p_vals,
        } => {
            compute_k1_csr_2d(
                core,
                ws,
                xs,
                ys,
                indptr,
                indices,
                p_vals,
                core.edge_tether.as_deref(),
                stage,
                attr_gamma,
            );
        }
        TsNetAttractionGraph::UndirectedFactorized12Hop {
            num_nodes,
            u1,
            v1,
            u2,
            v2,
            w2,
            row_scale,
            row_scale_2hop,
            deg_scale,
        } => {
            ws.attr_x.fill(0.0);
            ws.attr_y.fill(0.0);
            let exag_gamma = eff_exag * attr_gamma;
            if deg_scale.is_empty() {
                ws.xy_r3.resize(num_nodes, [0.0; 3]);
                for i in 0..num_nodes {
                    ws.xy_r3[i] = [xs[i].to_f64(), ys[i].to_f64(), row_scale[i] * exag_gamma];
                }
                accumulate_k3_r3(u1, v1, 1.0, &ws.xy_r3, &mut ws.attr_x, &mut ws.attr_y);
                if w2 > 0.0 && !u2.is_empty() {
                    for (dst, &r2) in ws.xy_r3[..num_nodes]
                        .iter_mut()
                        .zip(row_scale_2hop[..num_nodes].iter())
                    {
                        dst[2] = r2 * exag_gamma;
                    }
                    accumulate_k3_r3(u2, v2, 1.0, &ws.xy_r3, &mut ws.attr_x, &mut ws.attr_y);
                }
            } else {
                ws.xy_r4.resize(num_nodes, [0.0; 4]);
                for i in 0..num_nodes {
                    ws.xy_r4[i] = [
                        xs[i].to_f64(),
                        ys[i].to_f64(),
                        row_scale[i] * exag_gamma,
                        deg_scale[i],
                    ];
                }
                accumulate_k3_r4(u1, v1, 1.0, &ws.xy_r4, &mut ws.attr_x, &mut ws.attr_y);
                if w2 > 0.0 && !u2.is_empty() {
                    for (dst, &r2) in ws.xy_r4[..num_nodes]
                        .iter_mut()
                        .zip(row_scale_2hop[..num_nodes].iter())
                    {
                        dst[2] = r2 * exag_gamma;
                    }
                    accumulate_k3_r4(u2, v2, 1.0, &ws.xy_r4, &mut ws.attr_x, &mut ws.attr_y);
                }
            }
        }
    }
}

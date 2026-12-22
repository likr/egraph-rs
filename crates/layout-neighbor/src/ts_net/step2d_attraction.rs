use egraph_core::{CoreError, CoreResult, Scalar};

use super::edge_shard::validate_shard_descriptor;
use super::repulsion_params::{TsNetAttractionGraph, TsNetAttractionParams};
use super::space::TsNetCore;
use super::step2d_attraction_factorized::{
    accumulate_k3_r3, accumulate_k3_r3_weighted, accumulate_k3_r4, accumulate_k3_r4_weighted,
};
use super::step2d_attraction_tiled::compute_factorized_tiled_2d;
use super::step2d_kernels::BasicTsNet2dKernelState;

#[allow(clippy::too_many_arguments)]
fn compute_k1_csr_2d<S: Scalar>(
    state: &mut BasicTsNet2dKernelState,
    xs: &[S],
    ys: &[S],
    indptr: &[u32],
    indices: &[u32],
    p_vals: &[f64],
    params: &TsNetAttractionParams,
    attr_x: &mut [f64],
    attr_y: &mut [f64],
) -> CoreResult<()> {
    let n = xs.len();
    if indptr.len() != n + 1 {
        return Err(CoreError::dimension_mismatch(
            n + 1,
            indptr.len(),
            "BasicTsNetKernels(2d)::indptr",
        ));
    }
    if indices.len() != p_vals.len() {
        return Err(CoreError::dimension_mismatch(
            indices.len(),
            p_vals.len(),
            "BasicTsNetKernels(2d)::p_vals",
        ));
    }
    let exag = params.exaggeration;
    let attr_gamma = params.attr_gamma;
    let coer = params.coercive_1hop;
    let spring = params.spring_1hop;
    let dz = params.spring_deadzone;
    let tether = if coer > 0.0 || spring > 0.0 {
        let t = params.edge_tether.ok_or_else(|| {
            CoreError::invalid_input(
                "coercive_1hop or spring_1hop > 0 requires edge_tether weights",
            )
        })?;
        if t.len() != indices.len() {
            return Err(CoreError::dimension_mismatch(
                indices.len(),
                t.len(),
                "BasicTsNetKernels(2d)::edge_tether",
            ));
        }
        Some(t)
    } else {
        None
    };

    state.xy_pack.resize(n, [0.0; 2]);
    for i in 0..n {
        state.xy_pack[i] = [xs[i].to_f64(), ys[i].to_f64()];
    }

    if let Some(tether) = tether {
        for i in 0..n {
            let [xi, yi] = state.xy_pack[i];
            let start = indptr[i] as usize;
            let end = indptr[i + 1] as usize;
            let mut ax = 0.0_f64;
            let mut ay = 0.0_f64;
            for pos in start..end {
                let j = indices[pos] as usize;
                if j == i {
                    continue;
                }
                let [xj, yj] = state.xy_pack[j];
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
            attr_x[i] = ax;
            attr_y[i] = ay;
        }
    } else {
        for i in 0..n {
            let [xi, yi] = state.xy_pack[i];
            let start = indptr[i] as usize;
            let end = indptr[i + 1] as usize;
            let mut ax = 0.0_f64;
            let mut ay = 0.0_f64;
            for pos in start..end {
                let j = indices[pos] as usize;
                if j == i {
                    continue;
                }
                let [xj, yj] = state.xy_pack[j];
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
            attr_x[i] = ax;
            attr_y[i] = ay;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compute_attractions_2d_soa<S: Scalar>(
    state: &mut BasicTsNet2dKernelState,
    graph: TsNetAttractionGraph<'_>,
    params: &TsNetAttractionParams,
    xs: &[S],
    ys: &[S],
    attr_x: &mut [f64],
    attr_y: &mut [f64],
) -> CoreResult<()> {
    let n = xs.len();
    match graph {
        TsNetAttractionGraph::SymmetricWeightedCsr {
            indptr,
            indices,
            p_vals,
        } => compute_k1_csr_2d(
            state, xs, ys, indptr, indices, p_vals, params, attr_x, attr_y,
        ),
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
            weights_2hop,
        } => {
            if num_nodes != n {
                return Err(CoreError::dimension_mismatch(
                    n,
                    num_nodes,
                    "BasicTsNetKernels(2d)::num_nodes",
                ));
            }
            if u1.len() != v1.len() {
                return Err(CoreError::dimension_mismatch(
                    u1.len(),
                    v1.len(),
                    "BasicTsNetKernels(2d)::v1",
                ));
            }
            if u2.len() != v2.len() {
                return Err(CoreError::dimension_mismatch(
                    u2.len(),
                    v2.len(),
                    "BasicTsNetKernels(2d)::v2",
                ));
            }
            if row_scale.len() != n || row_scale_2hop.len() != n {
                return Err(CoreError::dimension_mismatch(
                    n,
                    row_scale.len().min(row_scale_2hop.len()),
                    "BasicTsNetKernels(2d)::row_scale",
                ));
            }
            if !deg_scale.is_empty() && deg_scale.len() != n {
                return Err(CoreError::dimension_mismatch(
                    n,
                    deg_scale.len(),
                    "BasicTsNetKernels(2d)::deg_scale",
                ));
            }
            if !weights_2hop.is_empty() && weights_2hop.len() != u2.len() {
                return Err(CoreError::dimension_mismatch(
                    u2.len(),
                    weights_2hop.len(),
                    "BasicTsNetKernels(2d)::weights_2hop",
                ));
            }

            if let Some(desc) = params.twohop_shard {
                validate_shard_descriptor(desc)?;
                if !deg_scale.is_empty() {
                    return Err(CoreError::invalid_input(
                        "TwoHopShardPolicy::UnbiasedCyclic requires empty deg_scale",
                    ));
                }
                if !weights_2hop.is_empty() {
                    return Err(CoreError::invalid_input(
                        "TwoHopShardPolicy::UnbiasedCyclic requires empty weights_2hop",
                    ));
                }
            }

            if deg_scale.is_empty()
                && weights_2hop.is_empty()
                && ((num_nodes >= 128 && (u1.len() + u2.len() >= 4096 || params.permuted_2d))
                    || params.twohop_shard.is_some())
            {
                compute_factorized_tiled_2d(
                    &mut state.factorized_cache,
                    num_nodes,
                    u1,
                    v1,
                    u2,
                    v2,
                    w2,
                    row_scale,
                    row_scale_2hop,
                    params.hop2_budget,
                    params.affinity_epoch,
                    params.permuted_2d,
                    params.twohop_shard,
                    xs,
                    ys,
                    params.exaggeration,
                    params.attr_gamma,
                    attr_x,
                    attr_y,
                );
                if !params.bridge_boosts.is_empty() {
                    let perm_opt = if params.permuted_2d {
                        state.factorized_cache.as_ref().map(|c| c.perm.as_slice())
                    } else {
                        None
                    };
                    let exag_gamma = params.exaggeration * params.attr_gamma;
                    for &(e_idx, mult) in params.bridge_boosts {
                        let e = e_idx as usize;
                        let (ui, vi) = match perm_opt {
                            Some(p) => (p[u1[e] as usize] as usize, p[v1[e] as usize] as usize),
                            None => (u1[e] as usize, v1[e] as usize),
                        };
                        let dx = xs[ui].to_f64() - xs[vi].to_f64();
                        let dy = ys[ui].to_f64() - ys[vi].to_f64();
                        let delta = (mult - 1.0) * (row_scale[ui] + row_scale[vi]) * exag_gamma
                            / (1.0 + dx * dx + dy * dy);
                        let fx = delta * dx;
                        let fy = delta * dy;
                        attr_x[ui] += fx;
                        attr_y[ui] += fy;
                        attr_x[vi] -= fx;
                        attr_y[vi] -= fy;
                    }
                }
                return Ok(());
            }

            attr_x[..n].fill(0.0);
            attr_y[..n].fill(0.0);
            let exag_gamma = params.exaggeration * params.attr_gamma;
            if deg_scale.is_empty() {
                state.xy_r3.resize(num_nodes, [0.0; 3]);
                for i in 0..num_nodes {
                    state.xy_r3[i] = [xs[i].to_f64(), ys[i].to_f64(), row_scale[i] * exag_gamma];
                }
                accumulate_k3_r3(u1, v1, 1.0, &state.xy_r3, attr_x, attr_y);
                if w2 > 0.0 && !u2.is_empty() {
                    for (dst, &r2) in state.xy_r3[..num_nodes]
                        .iter_mut()
                        .zip(row_scale_2hop[..num_nodes].iter())
                    {
                        dst[2] = r2 * exag_gamma;
                    }
                    if weights_2hop.is_empty() {
                        accumulate_k3_r3(u2, v2, 1.0, &state.xy_r3, attr_x, attr_y);
                    } else {
                        accumulate_k3_r3_weighted(
                            u2,
                            v2,
                            weights_2hop,
                            1.0,
                            &state.xy_r3,
                            attr_x,
                            attr_y,
                        );
                    }
                }
            } else {
                state.xy_r4.resize(num_nodes, [0.0; 4]);
                for i in 0..num_nodes {
                    state.xy_r4[i] = [
                        xs[i].to_f64(),
                        ys[i].to_f64(),
                        row_scale[i] * exag_gamma,
                        deg_scale[i],
                    ];
                }
                accumulate_k3_r4(u1, v1, 1.0, &state.xy_r4, attr_x, attr_y);
                if w2 > 0.0 && !u2.is_empty() {
                    for (dst, &r2) in state.xy_r4[..num_nodes]
                        .iter_mut()
                        .zip(row_scale_2hop[..num_nodes].iter())
                    {
                        dst[2] = r2 * exag_gamma;
                    }
                    if weights_2hop.is_empty() {
                        accumulate_k3_r4(u2, v2, 1.0, &state.xy_r4, attr_x, attr_y);
                    } else {
                        accumulate_k3_r4_weighted(
                            u2,
                            v2,
                            weights_2hop,
                            1.0,
                            &state.xy_r4,
                            attr_x,
                            attr_y,
                        );
                    }
                }
            }
            if !params.bridge_boosts.is_empty() {
                let has_deg = !deg_scale.is_empty();
                for &(e_idx, mult) in params.bridge_boosts {
                    let e = e_idx as usize;
                    let ui = u1[e] as usize;
                    let vi = v1[e] as usize;
                    let dx = xs[ui].to_f64() - xs[vi].to_f64();
                    let dy = ys[ui].to_f64() - ys[vi].to_f64();
                    let mut p_uv = row_scale[ui] + row_scale[vi];
                    if has_deg {
                        p_uv *= deg_scale[ui] * deg_scale[vi];
                    }
                    let delta = (mult - 1.0) * p_uv * exag_gamma / (1.0 + dx * dx + dy * dy);
                    let fx = delta * dx;
                    let fy = delta * dy;
                    attr_x[ui] += fx;
                    attr_y[ui] += fy;
                    attr_x[vi] -= fx;
                    attr_y[vi] -= fy;
                }
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::TsNetCore;

    #[test]
    fn t36_2_spring_1hop_eliminates_radial_saddle_above_one_eighth_threshold() {
        // V(r) = 0.5 * alpha_e * gamma * ln(1 + r^2) + 0.5 * k_s * r^2
        // has min radial curvature V''(sqrt(3)) = -alpha_e * gamma / 8 + k_s.
        let alpha_e = 1.6_f64;
        let gamma = 2.0_f64;
        let k_crit = 0.125 * alpha_e * gamma;
        let radial_force = |r: f64, k_s: f64| -> f64 {
            let mult =
                TsNetCore::attraction_edge_mult(1.0, alpha_e, gamma, r * r, 1.0, 0.0, k_s, 0.0);
            mult * r
        };
        let r0 = 3.0_f64.sqrt();
        let h = 1e-4_f64;
        let cur_sub =
            (radial_force(r0 + h, 0.5 * k_crit) - radial_force(r0 - h, 0.5 * k_crit)) / (2.0 * h);
        let cur_crit = (radial_force(r0 + h, k_crit) - radial_force(r0 - h, k_crit)) / (2.0 * h);
        let cur_sup =
            (radial_force(r0 + h, 1.2 * k_crit) - radial_force(r0 - h, 1.2 * k_crit)) / (2.0 * h);
        assert!(
            cur_sub < -0.1,
            "expected negative saddle curvature below k_crit"
        );
        assert!(
            cur_crit.abs() < 1e-8,
            "expected inflection at r=sqrt(3), k_s=k_crit"
        );
        assert!(cur_sup > 0.0, "expected strict convexity above k_crit");
    }
}

//! Factorized [`RowNormalized12HopAffinities`] Tarjan bridge detection and
//! escape-number-gated bridge affinity compensation.

use std::cmp::Ordering;

use egraph_core::{CoreError, CoreResult, EdgeWeight, Graph};

use super::bridge_comp::{
    BridgeCompConfig, BridgeCompReport, TarjanBridge, find_tarjan_bridges_with_adj,
};
use super::bridge_comp_reff::apply_escape_gated_bridge_compensation_factorized_with_config;
use super::factorized_12hop::RowNormalized12HopAffinities;
use super::hop_budget::compute_row_scales_into;

fn find_tarjan_bridges_from_pairs(num_nodes: usize, u1: &[u32], v1: &[u32]) -> Vec<TarjanBridge> {
    if num_nodes < 2 || u1.is_empty() {
        return Vec::new();
    }
    let mut deg = vec![0u32; num_nodes];
    for (&u, &v) in u1.iter().zip(v1.iter()) {
        deg[u as usize] += 1;
        deg[v as usize] += 1;
    }
    let mut indptr = Vec::with_capacity(num_nodes + 1);
    indptr.push(0u32);
    let mut sum = 0u32;
    let mut cur = deg;
    for d in &mut cur {
        let c = *d;
        *d = sum;
        sum += c;
        indptr.push(sum);
    }
    let mut nbrs = vec![0u32; sum as usize];
    for (&u, &v) in u1.iter().zip(v1.iter()) {
        let ui = u as usize;
        let vi = v as usize;
        let pu = cur[ui] as usize;
        cur[ui] += 1;
        nbrs[pu] = v;
        let pv = cur[vi] as usize;
        cur[vi] += 1;
        nbrs[pv] = u;
    }
    find_tarjan_bridges_with_adj(num_nodes, |u| {
        &nbrs[indptr[u] as usize..indptr[u + 1] as usize]
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn factorized_bridge_renorm_scale(
    num_nodes: usize,
    u1: &[u32],
    v1: &[u32],
    deg_scale: &[f64],
    s1: &[f64],
    s2: &[f64],
    bridge_boosts: &[(u32, f64)],
    r1: &[f64],
    r2: &[f64],
) -> f64 {
    if bridge_boosts.is_empty() || num_nodes < 2 {
        return 1.0;
    }
    let mut half_total = 0.0_f64;
    for i in 0..num_nodes {
        half_total += r1[i] * s1[i] + r2[i] * s2[i];
    }
    let p_total = 2.0 * half_total;
    if !p_total.is_finite() || p_total <= 0.0 {
        return 1.0;
    }
    let has_deg = !deg_scale.is_empty();
    let mut delta_half = 0.0_f64;
    for &(e_idx, mult) in bridge_boosts {
        let e = e_idx as usize;
        let ui = u1[e] as usize;
        let vi = v1[e] as usize;
        let mut p_uv = r1[ui] + r1[vi];
        if has_deg {
            p_uv *= deg_scale[ui] * deg_scale[vi];
        }
        delta_half += (mult - 1.0) * p_uv;
    }
    let total_w = p_total + 2.0 * delta_half;
    if total_w > 0.0 && total_w.is_finite() {
        p_total / total_w
    } else {
        1.0
    }
}

pub(super) fn reset_factorized_bridge_scales(aff: &mut RowNormalized12HopAffinities) {
    if aff.bridge_boosts.is_empty() {
        return;
    }
    let n = aff.num_nodes;
    aff.bridge_boosts.clear();
    aff.bridge_renorm_scale = 1.0;
    compute_row_scales_into(
        n,
        &aff.s1,
        &aff.s2_fine,
        aff.w2,
        aff.hop2_budget,
        &mut aff.row_scale,
        &mut aff.row_scale_2hop,
    );
    if aff.coarse_2hop_len.is_some() {
        compute_row_scales_into(
            n,
            &aff.s1,
            &aff.s2_coarse,
            aff.w2,
            aff.hop2_budget,
            &mut aff.coarse_row_scale,
            &mut aff.coarse_row_scale_2hop,
        );
    }
}

pub(super) fn apply_factorized_bridge_boosts(
    aff: &mut RowNormalized12HopAffinities,
    boosts: Vec<(u32, f64)>,
) {
    if boosts.is_empty() {
        return;
    }
    let n = aff.num_nodes;
    let renorm = factorized_bridge_renorm_scale(
        n,
        &aff.u1,
        &aff.v1,
        &aff.deg_scale,
        &aff.s1,
        &aff.s2_fine,
        &boosts,
        &aff.row_scale,
        &aff.row_scale_2hop,
    );
    for v in &mut aff.row_scale {
        *v *= renorm;
    }
    for v in &mut aff.row_scale_2hop {
        *v *= renorm;
    }
    if aff.coarse_2hop_len.is_some() {
        let coarse_renorm = factorized_bridge_renorm_scale(
            n,
            &aff.u1,
            &aff.v1,
            &aff.deg_scale,
            &aff.s1,
            &aff.s2_coarse,
            &boosts,
            &aff.coarse_row_scale,
            &aff.coarse_row_scale_2hop,
        );
        for v in &mut aff.coarse_row_scale {
            *v *= coarse_renorm;
        }
        for v in &mut aff.coarse_row_scale_2hop {
            *v *= coarse_renorm;
        }
    }
    aff.bridge_boosts = boosts;
    aff.bridge_renorm_scale = renorm;
}

/// Applies escape-number-gated Tarjan bridge affinity compensation to factorized
/// [`RowNormalized12HopAffinities`] in place.
///
/// Matches each undirected Tarjan bridge directly against the sorted canonical 1-hop pair list
/// `u1 < v1`, records sparse per-bridge boost multipliers `(edge_idx, mult)`, and renormalizes
/// `row_scale` / `row_scale_2hop` (and coarse scales when partitioned) so the total probability
/// mass sum is preserved identically.
///
/// Guarantees bit-exact `0.0` modification on 2-edge-connected graphs (`total_bridges == 0`) or
/// whenever no bridge exceeds `b_target` (`boosted_bridges == 0`).
pub fn apply_escape_gated_bridge_compensation_factorized(
    aff: &mut RowNormalized12HopAffinities,
    b_target: f64,
    max_mult: f64,
) -> CoreResult<BridgeCompReport> {
    if !b_target.is_finite() || b_target <= 0.0 {
        return Err(CoreError::invalid_input(format!(
            "apply_escape_gated_bridge_compensation_factorized requires finite b_target > 0.0, got {b_target}"
        )));
    }
    if !max_mult.is_finite() || max_mult < 1.0 {
        return Err(CoreError::invalid_input(format!(
            "apply_escape_gated_bridge_compensation_factorized requires finite max_mult >= 1.0, got {max_mult}"
        )));
    }

    let n = aff.num_nodes;
    let bridges = find_tarjan_bridges_from_pairs(n, &aff.u1, &aff.v1);
    let total_bridges = bridges.len();
    if total_bridges == 0 || aff.u1.is_empty() {
        reset_factorized_bridge_scales(aff);
        return Ok(BridgeCompReport {
            total_bridges,
            boosted_bridges: 0,
            max_applied_mult: 1.0,
        });
    }

    // Ensure uncompensated baseline scales before evaluating bridge escape ratios.
    reset_factorized_bridge_scales(aff);

    let mut half_total = 0.0_f64;
    for i in 0..n {
        half_total += aff.row_scale[i] * aff.s1[i] + aff.row_scale_2hop[i] * aff.s2_fine[i];
    }
    let p_total_raw = 2.0 * half_total;
    if !p_total_raw.is_finite() || p_total_raw <= 0.0 {
        return Ok(BridgeCompReport {
            total_bridges,
            boosted_bridges: 0,
            max_applied_mult: 1.0,
        });
    }

    let nf = n as f64;
    let ln_n = (1.0 + nf).ln().max(1.0);
    let inv_p_total = 1.0 / p_total_raw.max(1e-12);
    let has_deg = !aff.deg_scale.is_empty();

    let mut boosts: Vec<(u32, f64)> = Vec::new();
    let mut boosted_bridges = 0usize;
    let mut max_applied_mult = 1.0_f64;

    let mut b_idx = 0usize;
    let mut e_idx = 0usize;
    while b_idx < bridges.len() && e_idx < aff.u1.len() {
        let b = bridges[b_idx];
        let p_e = (aff.u1[e_idx], aff.v1[e_idx]);
        match p_e.cmp(&(b.u, b.v)) {
            Ordering::Less => e_idx += 1,
            Ordering::Greater => b_idx += 1,
            Ordering::Equal => {
                let ui = b.u as usize;
                let vi = b.v as usize;
                let mut p_uv = aff.row_scale[ui] + aff.row_scale[vi];
                if has_deg {
                    p_uv *= aff.deg_scale[ui] * aff.deg_scale[vi];
                }
                let c_cut = (2.0 * nf * (p_uv * inv_p_total)).max(1e-9);
                let b_est = (b.small_side as f64) / (c_cut * ln_n);
                if b_est > b_target {
                    let mult = (b_est / b_target).min(max_mult);
                    boosted_bridges += 1;
                    if mult > max_applied_mult {
                        max_applied_mult = mult;
                    }
                    if mult > 1.0 {
                        boosts.push((e_idx as u32, mult));
                    }
                }
                b_idx += 1;
                e_idx += 1;
            }
        }
    }

    apply_factorized_bridge_boosts(aff, boosts);

    Ok(BridgeCompReport {
        total_bridges,
        boosted_bridges,
        max_applied_mult,
    })
}

impl RowNormalized12HopAffinities {
    /// Applies escape-number-gated Tarjan bridge affinity compensation in place.
    ///
    /// Guarantees bit-exact `0.0` change on 2-edge-connected graphs (`total_bridges == 0`) or
    /// when no bridge exceeds `b_target`.
    #[inline]
    pub fn apply_escape_gated_bridge_compensation(
        &mut self,
        b_target: f64,
        max_mult: f64,
    ) -> CoreResult<BridgeCompReport> {
        apply_escape_gated_bridge_compensation_factorized(self, b_target, max_mult)
    }

    /// Applies [`BridgeCompConfig`]-configured bridge compensation (Tarjan-only when
    /// `cfg.r_eff_min` is `None`, or $R_{\mathrm{eff}}(e) \ge r_{\min}$-guarded across all 1-hop
    /// edges when `Some(r_min)`).
    #[inline]
    pub fn apply_escape_gated_bridge_compensation_with_config<W: EdgeWeight>(
        &mut self,
        graph: &Graph<W>,
        cfg: &BridgeCompConfig,
    ) -> CoreResult<BridgeCompReport> {
        apply_escape_gated_bridge_compensation_factorized_with_config(self, graph, cfg)
    }
}

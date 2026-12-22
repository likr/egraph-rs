//! Effective-resistance-guarded ($R_{\mathrm{eff}}(e) \ge r_{\min}$) escape compensation across all
//! 1-hop edges, extending Tarjan-only bridge compensation to weighted and non-Tarjan bottlenecks
//! while excluding low-$R_{\mathrm{eff}}$ mega-hub fan edges.

use std::cmp::Ordering;
use std::collections::HashMap;

use egraph_core::{CoreError, CoreResult, EdgeWeight, Graph};
use egraph_linalg_amg::{EffectiveResistanceConfig, compute_effective_resistances};

use super::bridge_comp::{
    BridgeCompConfig, BridgeCompReport, apply_escape_gated_bridge_compensation, find_tarjan_bridges,
};
use super::bridge_comp_factorized::{
    apply_escape_gated_bridge_compensation_factorized, apply_factorized_bridge_boosts,
    reset_factorized_bridge_scales,
};
use super::factorized_12hop::RowNormalized12HopAffinities;
use super::probabilities::SparseProbabilities;

#[inline]
fn escape_boost_mult(
    s_eff: f64,
    p_uv: f64,
    nf: f64,
    inv_p_total: f64,
    ln_n: f64,
    cfg: &BridgeCompConfig,
) -> Option<f64> {
    let c_cut = (2.0 * nf * (p_uv * inv_p_total)).max(1e-9);
    let b_est = s_eff / (c_cut * ln_n);
    (b_est > cfg.b_target).then(|| (b_est / cfg.b_target).min(cfg.max_mult))
}

#[derive(Debug, Clone, Copy)]
struct ReffCandidate {
    u: u32,
    v: u32,
    s_eff: f64,
}

fn collect_reff_candidates<W: EdgeWeight>(
    graph: &Graph<W>,
    r_min: f64,
) -> CoreResult<Vec<ReffCandidate>> {
    let n = graph.num_nodes();
    if n < 2 || graph.nnz() == 0 {
        return Ok(Vec::new());
    }

    let tarjan = find_tarjan_bridges(graph);
    let tarjan_map: HashMap<(u32, u32), usize> =
        tarjan.iter().map(|b| ((b.u, b.v), b.small_side)).collect();

    let er = compute_effective_resistances(graph, &EffectiveResistanceConfig::default())?;
    let mut deg = vec![0usize; n];
    for (&u, &v) in er.edge_u.iter().zip(er.edge_v.iter()) {
        deg[u as usize] += 1;
        deg[v as usize] += 1;
    }

    let unweighted = !graph.is_weighted();
    let mut candidates = Vec::new();
    for e in 0..er.num_edges {
        let (u, v) = (er.edge_u[e], er.edge_v[e]);
        let small_side = tarjan_map.get(&(u, v)).copied();
        let r_eff = if unweighted && small_side.is_some() {
            1.0
        } else {
            er.effective_resistances[e]
        };
        if !r_eff.is_finite() || r_eff < r_min {
            continue;
        }
        let s_eff = match small_side {
            Some(sz) => (sz as f64) * r_eff.max(1.0),
            None => {
                let (du, dv) = (deg[u as usize].max(1) as f64, deg[v as usize].max(1) as f64);
                r_eff * (2.0 * du * dv) / (du + dv)
            }
        };
        candidates.push(ReffCandidate { u, v, s_eff });
    }
    candidates.sort_unstable_by_key(|c| (c.u, c.v));
    Ok(candidates)
}

/// Applies [`BridgeCompConfig`]-configured escape-number-gated bridge compensation to symmetric
/// joint probabilities `probs` in place (`None` = Tarjan-only; `Some(r_min)` = $R_{\mathrm{eff}}(e) \ge r_{\min}$).
pub fn apply_escape_gated_bridge_compensation_with_config<W: EdgeWeight>(
    probs: &mut SparseProbabilities,
    graph: &Graph<W>,
    cfg: &BridgeCompConfig,
) -> CoreResult<BridgeCompReport> {
    cfg.validate()?;
    let n = graph.num_nodes();
    if probs.num_nodes() != n {
        return Err(CoreError::dimension_mismatch(
            n,
            probs.num_nodes(),
            "apply_escape_gated_bridge_compensation_with_config",
        ));
    }
    let Some(r_min) = cfg.r_eff_min else {
        return apply_escape_gated_bridge_compensation(probs, graph, cfg.b_target, cfg.max_mult);
    };

    let candidates = collect_reff_candidates(graph, r_min)?;
    let total_bridges = candidates.len();
    let p_total_raw: f64 = probs.values().iter().sum();
    if total_bridges == 0 || probs.is_empty() || !p_total_raw.is_finite() || p_total_raw <= 0.0 {
        return Ok(BridgeCompReport {
            total_bridges,
            boosted_bridges: 0,
            max_applied_mult: 1.0,
        });
    }

    let nf = n as f64;
    let ln_n = (1.0 + nf).ln().max(1.0);
    let inv_p_total = 1.0 / p_total_raw.max(1e-12);
    let cmap: HashMap<(u32, u32), f64> = candidates.iter().map(|c| ((c.u, c.v), c.s_eff)).collect();

    let old_probs = std::mem::replace(probs, SparseProbabilities::empty(0));
    let (_, indptr, indices, mut values) = old_probs.into_parts();
    let (mut boosted_arcs, mut max_applied_mult, mut total_w) = (0usize, 1.0_f64, 0.0_f64);

    for u in 0..n {
        for pos in (indptr[u] as usize)..(indptr[u + 1] as usize) {
            let v = indices[pos] as usize;
            let key = (u.min(v) as u32, u.max(v) as u32);
            if let Some(&s_eff) = cmap.get(&key)
                && let Some(mult) =
                    escape_boost_mult(s_eff, values[pos], nf, inv_p_total, ln_n, cfg)
            {
                values[pos] *= mult;
                boosted_arcs += 1;
                max_applied_mult = max_applied_mult.max(mult);
            }
            total_w += values[pos];
        }
    }

    if boosted_arcs > 0 && total_w > 0.0 {
        let scale = p_total_raw / total_w;
        for w in &mut values {
            *w *= scale;
        }
    }
    *probs = SparseProbabilities::from_validated_parts(n, indptr, indices, values);

    Ok(BridgeCompReport {
        total_bridges,
        boosted_bridges: boosted_arcs / 2,
        max_applied_mult,
    })
}

/// Applies [`BridgeCompConfig`]-configured escape-number-gated bridge compensation to factorized
/// [`RowNormalized12HopAffinities`] in place (`None` = Tarjan-only; `Some(r_min)` = $R_{\mathrm{eff}}(e) \ge r_{\min}$).
pub fn apply_escape_gated_bridge_compensation_factorized_with_config<W: EdgeWeight>(
    aff: &mut RowNormalized12HopAffinities,
    graph: &Graph<W>,
    cfg: &BridgeCompConfig,
) -> CoreResult<BridgeCompReport> {
    cfg.validate()?;
    let n = graph.num_nodes();
    if aff.num_nodes != n {
        return Err(CoreError::dimension_mismatch(
            n,
            aff.num_nodes,
            "apply_escape_gated_bridge_compensation_factorized_with_config",
        ));
    }
    let Some(r_min) = cfg.r_eff_min else {
        return apply_escape_gated_bridge_compensation_factorized(aff, cfg.b_target, cfg.max_mult);
    };

    let candidates = collect_reff_candidates(graph, r_min)?;
    let total_bridges = candidates.len();
    reset_factorized_bridge_scales(aff);
    if total_bridges == 0 || aff.u1.is_empty() {
        return Ok(BridgeCompReport {
            total_bridges,
            boosted_bridges: 0,
            max_applied_mult: 1.0,
        });
    }

    let p_total_raw: f64 = 2.0
        * (0..n)
            .map(|i| aff.row_scale[i] * aff.s1[i] + aff.row_scale_2hop[i] * aff.s2_fine[i])
            .sum::<f64>();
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
    let (mut boosts, mut boosted_bridges, mut max_applied_mult) = (Vec::new(), 0usize, 1.0_f64);

    let (mut c_idx, mut e_idx) = (0usize, 0usize);
    while c_idx < candidates.len() && e_idx < aff.u1.len() {
        let cand = candidates[c_idx];
        match (aff.u1[e_idx], aff.v1[e_idx]).cmp(&(cand.u, cand.v)) {
            Ordering::Less => e_idx += 1,
            Ordering::Greater => c_idx += 1,
            Ordering::Equal => {
                let (ui, vi) = (cand.u as usize, cand.v as usize);
                let mut p_uv = aff.row_scale[ui] + aff.row_scale[vi];
                if has_deg {
                    p_uv *= aff.deg_scale[ui] * aff.deg_scale[vi];
                }
                if let Some(mult) = escape_boost_mult(cand.s_eff, p_uv, nf, inv_p_total, ln_n, cfg)
                {
                    boosted_bridges += 1;
                    max_applied_mult = max_applied_mult.max(mult);
                    if mult > 1.0 {
                        boosts.push((e_idx as u32, mult));
                    }
                }
                c_idx += 1;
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

#[inline]
pub(super) fn apply_bridge_comp_for_12hop<W>(
    probs: &mut SparseProbabilities,
    graph: &Graph<W>,
    cfg: &BridgeCompConfig,
) -> CoreResult<BridgeCompReport> {
    cfg.validate()?;
    if cfg.r_eff_min.is_none() {
        return apply_escape_gated_bridge_compensation(probs, graph, cfg.b_target, cfg.max_mult);
    }
    let simple = graph.to_undirected_simple()?;
    apply_escape_gated_bridge_compensation_with_config(probs, &simple, cfg)
}

#[inline]
pub(super) fn apply_bridge_comp_factorized_for_12hop<W>(
    aff: &mut RowNormalized12HopAffinities,
    graph: &Graph<W>,
    cfg: &BridgeCompConfig,
) -> CoreResult<BridgeCompReport> {
    cfg.validate()?;
    if cfg.r_eff_min.is_none() {
        return apply_escape_gated_bridge_compensation_factorized(aff, cfg.b_target, cfg.max_mult);
    }
    let simple = graph.to_undirected_simple()?;
    apply_escape_gated_bridge_compensation_factorized_with_config(aff, &simple, cfg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perplexity::{
        RowNormalized12HopConfig, build_row_normalized_12hop_probabilities, find_tarjan_bridges,
        graph_12hop_row_normalized_probabilities,
    };

    fn barbell_with_bridges(c1: usize, c2: usize, num_bridges: usize) -> Graph<()> {
        let mut edges = Vec::new();
        for i in 0..c1 {
            for j in (i + 1)..c1 {
                edges.push((i as u32, j as u32));
            }
        }
        for i in c1..(c1 + c2) {
            for j in (i + 1)..(c1 + c2) {
                edges.push((i as u32, j as u32));
            }
        }
        for k in 0..num_bridges {
            edges.push(((c1 - 1 - k) as u32, (c1 + k) as u32));
        }
        Graph::from_unweighted_edges(c1 + c2, &edges, false, false).unwrap()
    }

    fn prob_at(probs: &SparseProbabilities, u: usize, v: u32) -> f64 {
        let s = probs.indptr()[u] as usize;
        let e = probs.indptr()[u + 1] as usize;
        let pos = (s..e).find(|&p| probs.indices()[p] == v).unwrap();
        probs.values()[pos]
    }

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn none_r_eff_min_matches_legacy_tarjan_bit_for_bit() {
        let barb = barbell_with_bridges(14, 14, 1);
        let cfg = BridgeCompConfig::default();
        assert_eq!(cfg.r_eff_min, None);

        let mut p_leg = graph_12hop_row_normalized_probabilities(&barb, 0.5, None, 42).unwrap();
        let mut p_cfg = p_leg.clone();
        let r_leg =
            apply_escape_gated_bridge_compensation(&mut p_leg, &barb, cfg.b_target, cfg.max_mult)
                .unwrap();
        let r_cfg =
            apply_escape_gated_bridge_compensation_with_config(&mut p_cfg, &barb, &cfg).unwrap();
        assert_eq!(r_cfg, r_leg);
        assert_eq!(bits(p_cfg.values()), bits(p_leg.values()));

        let rn_cfg = RowNormalized12HopConfig::new()
            .with_w2(0.5)
            .with_max_2hop_per_node(Some(64))
            .with_seed(42);
        let mut f_leg =
            RowNormalized12HopAffinities::from_graph_with_config(&barb, &rn_cfg).unwrap();
        let mut f_cfg = f_leg.clone();
        let rf_leg = apply_escape_gated_bridge_compensation_factorized(
            &mut f_leg,
            cfg.b_target,
            cfg.max_mult,
        )
        .unwrap();
        let rf_cfg =
            apply_escape_gated_bridge_compensation_factorized_with_config(&mut f_cfg, &barb, &cfg)
                .unwrap();
        assert_eq!(rf_cfg, rf_leg);
        assert_eq!(
            bits(f_cfg.to_sparse_probabilities().unwrap().values()),
            bits(f_leg.to_sparse_probabilities().unwrap().values())
        );
    }

    #[test]
    fn r_eff_min_boosts_non_tarjan_and_weighted_bottlenecks_and_excludes_hub_fans() {
        let db = barbell_with_bridges(20, 20, 2);
        assert!(find_tarjan_bridges(&db).is_empty());

        let base = graph_12hop_row_normalized_probabilities(&db, 0.5, None, 42).unwrap();
        let mut legacy = base.clone();
        assert_eq!(
            apply_escape_gated_bridge_compensation(&mut legacy, &db, 0.5, 12.0)
                .unwrap()
                .total_bridges,
            0
        );

        let cfg = BridgeCompConfig::new().with_r_eff_min(Some(0.5));
        let mut reff_probs = base.clone();
        let rep =
            apply_escape_gated_bridge_compensation_with_config(&mut reff_probs, &db, &cfg).unwrap();
        assert_eq!((rep.total_bridges, rep.boosted_bridges), (2, 2));
        assert!(rep.max_applied_mult > 1.5);
        assert!(prob_at(&reff_probs, 19, 20) > prob_at(&base, 19, 20) * 1.5);
        assert!(prob_at(&reff_probs, 18, 21) > prob_at(&base, 18, 21) * 1.5);
        assert!(prob_at(&reff_probs, 0, 1) < prob_at(&base, 0, 1));
        assert!((reff_probs.values().iter().sum::<f64>() - 1.0).abs() < 1e-12);

        // Factorized parity and RowNormalized12HopConfig integration on double-bridge barbell.
        let rn_cfg = RowNormalized12HopConfig::new()
            .with_w2(0.5)
            .with_max_2hop_per_node(None)
            .with_bridge_comp(Some(cfg));
        let aff = RowNormalized12HopAffinities::from_graph_with_config(&db, &rn_cfg).unwrap();
        assert_eq!(aff.bridge_boosts().len(), 2);
        for (&a, &b) in aff
            .to_sparse_probabilities()
            .unwrap()
            .values()
            .iter()
            .zip(reff_probs.values().iter())
        {
            assert!((a - b).abs() <= 1e-13, "factorized {a} != csr {b}");
        }

        // Mega-hub fan (hub 0 wired to dense K_24 core) has R_eff << 0.5 and must be excluded.
        let mut hub_edges = Vec::new();
        for i in 1..25u32 {
            hub_edges.push((0, i));
            for j in (i + 1)..25u32 {
                hub_edges.push((i, j));
            }
        }
        let hub_g = Graph::<()>::from_unweighted_edges(25, &hub_edges, false, false).unwrap();
        let hub_base = graph_12hop_row_normalized_probabilities(&hub_g, 0.5, None, 42).unwrap();
        let mut hub_comp = hub_base.clone();
        let hub_rep =
            apply_escape_gated_bridge_compensation_with_config(&mut hub_comp, &hub_g, &cfg)
                .unwrap();
        assert_eq!((hub_rep.total_bridges, hub_rep.boosted_bridges), (0, 0));
        assert_eq!(hub_comp.values(), hub_base.values());

        // Weighted C6: high-resistance bottleneck edge (length=10.0) boosted while normal edges excluded.
        let c6_edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 5)];
        let lengths = [1.0_f64, 1.0, 1.0, 1.0, 1.0, 10.0];
        let wg = Graph::<f64>::from_edges(6, &c6_edges, Some(&lengths), false, false).unwrap();
        let w_base = build_row_normalized_12hop_probabilities(
            &wg,
            &RowNormalized12HopConfig::new().with_w2(0.25),
        )
        .unwrap();
        let mut w_comp = w_base.clone();
        let w_rep = apply_escape_gated_bridge_compensation_with_config(
            &mut w_comp,
            &wg,
            &BridgeCompConfig::new().with_r_eff_min(Some(1.0)),
        )
        .unwrap();
        assert_eq!((w_rep.total_bridges, w_rep.boosted_bridges), (1, 1));
        assert!(prob_at(&w_comp, 0, 5) > prob_at(&w_base, 0, 5));
        assert!(prob_at(&w_comp, 0, 1) < prob_at(&w_base, 0, 1));
    }

    #[test]
    fn invalid_r_eff_min_fails_fast() {
        let g = barbell_with_bridges(4, 4, 1);
        let mut p = graph_12hop_row_normalized_probabilities(&g, 0.5, None, 42).unwrap();
        let mut aff = RowNormalized12HopAffinities::from_graph_with_config(
            &g,
            &RowNormalized12HopConfig::new().with_w2(0.5),
        )
        .unwrap();
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let cfg = BridgeCompConfig::new().with_r_eff_min(Some(bad));
            assert!(cfg.validate().is_err(), "expected validate err for {bad}");
            assert!(apply_escape_gated_bridge_compensation_with_config(&mut p, &g, &cfg).is_err());
            assert!(
                apply_escape_gated_bridge_compensation_factorized_with_config(&mut aff, &g, &cfg)
                    .is_err()
            );
        }
    }
}

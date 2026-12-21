//! Builder and symmetrization kernels for [`RowNormalized12HopConfig`]-driven 1+2-hop
//! [`SparseProbabilities`].

use std::cmp::Ordering;

use egraph_core::{CoreError, CoreResult, Graph, VisitStamp};

use crate::knn::canonical_unweighted_1hop;

use super::bridge_comp::apply_escape_gated_bridge_compensation;
use super::factorized_12hop::RowNormalized12HopAffinities;
use super::factorized_12hop_csr::extract_factorized_pairs_with_weighting_and_policies;
use super::hop_budget::{Hop2Budget, TwoHopWeightingMode, kl_barycenter_masses};
use super::pair_csr::symmetrize_directed_rows_to_probs;
use super::probabilities::SparseProbabilities;
use super::scored_12hop::{OneHopWeightingMode, RowNormalized12HopConfig, TwoHopScoringMode};

#[inline]
fn hash32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

#[inline]
fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

#[inline]
fn deterministic_stride(seed: u64, node_a: u32, node_b: u32, len: usize) -> (usize, usize) {
    if len <= 1 {
        return (0, 1);
    }
    let mixed = node_a.wrapping_add(seed as u32) ^ hash32(node_b.wrapping_add((seed >> 32) as u32));
    let h = hash32(mixed);
    let start = (h as usize) % len;
    let mut step =
        ((hash32(h.wrapping_add(node_a).wrapping_add(0x9e37_79b9)) as usize) % (len - 1)) + 1;
    while gcd_usize(step, len) != 1 {
        step += 1;
        if step >= len {
            step = 1;
        }
    }
    (start, step)
}

#[inline]
fn score_pair_structural(
    adj1: &Graph<f64>,
    i: usize,
    j: usize,
    mode: TwoHopScoringMode,
    max_bridge_degree: Option<usize>,
) -> f32 {
    let nbrs_i = adj1.neighbors(i);
    let nbrs_j = adj1.neighbors(j);
    let (mut ii, mut ij) = (0usize, 0usize);
    let mut raw = 0.0_f32;
    while ii < nbrs_i.len() && ij < nbrs_j.len() {
        let a = nbrs_i[ii];
        let b = nbrs_j[ij];
        if a < b {
            ii += 1;
        } else if b < a {
            ij += 1;
        } else {
            let dm = adj1.degree(a as usize);
            if dm > 1 && max_bridge_degree.is_none_or(|cap| dm <= cap) {
                raw += match mode {
                    TwoHopScoringMode::UnnormalizedLogDegree => {
                        1.0_f32 / ((dm as f32).ln_1p().max(1.0))
                    }
                    TwoHopScoringMode::AdamicAdar => 1.0_f32 / ((dm as f32).max(2.0).ln()),
                    TwoHopScoringMode::Jaccard => 1.0_f32,
                };
            }
            ii += 1;
            ij += 1;
        }
    }
    match mode {
        TwoHopScoringMode::UnnormalizedLogDegree => raw,
        TwoHopScoringMode::AdamicAdar => {
            let du = nbrs_i.len().max(1) as f64;
            let dv = nbrs_j.len().max(1) as f64;
            ((raw as f64) / (du * dv).sqrt()) as f32
        }
        TwoHopScoringMode::Jaccard => {
            let c_uv = (raw as f64).max(0.0);
            let du = nbrs_i.len() as f64;
            let dv = nbrs_j.len() as f64;
            let denom = (du + dv - c_uv).max(c_uv).max(1.0);
            (c_uv / denom).clamp(0.0, 1.0) as f32
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_normalized_row(
    adj1: &Graph<f64>,
    i: usize,
    cands_2hop: &[(u32, f32, f32)],
    config: &RowNormalized12HopConfig,
) -> Vec<(u32, f64)> {
    let nbrs_i = adj1.neighbors(i);
    let di_sym_factor = match config.onehop_weighting {
        OneHopWeightingMode::Uniform => 1.0,
        OneHopWeightingMode::EndpointSymNorm { exp } => {
            if exp == 0.0 {
                1.0
            } else {
                ((1 + nbrs_i.len()) as f64).powf(-0.5 * exp)
            }
        }
    };
    let di_beta_factor = if config.degree_beta == 0.0 {
        1.0
    } else {
        (nbrs_i.len().max(1) as f64).powf(-config.degree_beta)
    };

    let mut row = Vec::with_capacity(nbrs_i.len() + cands_2hop.len());
    let mut s1_sum = 0.0_f64;
    for &j in nbrs_i {
        let dj = adj1.degree(j as usize);
        let mut s = match config.onehop_weighting {
            OneHopWeightingMode::Uniform => {
                if config.deg_decay == 0.0 {
                    1.0
                } else {
                    ((1 + dj) as f64).powf(-config.deg_decay)
                }
            }
            OneHopWeightingMode::EndpointSymNorm { exp } => {
                if exp == 0.0 {
                    1.0
                } else {
                    di_sym_factor * ((1 + dj) as f64).powf(-0.5 * exp)
                }
            }
        };
        if config.degree_beta != 0.0 {
            s *= di_beta_factor * (dj.max(1) as f64).powf(-config.degree_beta);
        }
        row.push((j, s));
        s1_sum += s;
    }

    let hop1_len = row.len();
    let mut s2_sum = 0.0_f64;
    if config.w2 > 0.0 && !cands_2hop.is_empty() {
        let max_score = if config.use_2hop_path_scores {
            cands_2hop
                .iter()
                .fold(0.0_f32, |acc, &(_, _, sc)| acc.max(sc)) as f64
        } else {
            1.0
        };
        for &(j, emp_w, score) in cands_2hop {
            let dj = adj1.degree(j as usize);
            let path_scale = if config.use_2hop_path_scores && max_score > 0.0 {
                (score as f64) / max_score
            } else {
                1.0
            };
            let deg_factor = if config.deg_decay == 0.0 {
                1.0
            } else {
                ((1 + dj) as f64).powf(-config.deg_decay)
            };
            let mut s = config.w2 * (emp_w as f64) * path_scale * deg_factor;
            if config.degree_beta != 0.0 {
                s *= di_beta_factor * (dj.max(1) as f64).powf(-config.degree_beta);
            }
            row.push((j, s));
            s2_sum += s;
        }
    }

    match config.hop2_budget {
        Hop2Budget::Uncapped => {
            let total = s1_sum + s2_sum;
            if total > 0.0 {
                let inv = 1.0 / total;
                for (_, w) in &mut row {
                    *w *= inv;
                }
            }
        }
        Hop2Budget::Capped { alpha } => {
            if s1_sum > 0.0 && s2_sum > 0.0 {
                let max_s2 = (alpha / (1.0 - alpha)) * s1_sum;
                if s2_sum > max_s2 {
                    let scale2 = max_s2 / s2_sum;
                    for (_, w) in &mut row[hop1_len..] {
                        *w *= scale2;
                    }
                    s2_sum = max_s2;
                }
            }
            let total = s1_sum + s2_sum;
            if total > 0.0 {
                let inv = 1.0 / total;
                for (_, w) in &mut row {
                    *w *= inv;
                }
            }
        }
        Hop2Budget::Pure { alpha } => {
            if s1_sum > 0.0 && s2_sum > 0.0 {
                let inv1 = (1.0 - alpha) / s1_sum;
                let inv2 = alpha / s2_sum;
                for (_, w) in &mut row[..hop1_len] {
                    *w *= inv1;
                }
                for (_, w) in &mut row[hop1_len..] {
                    *w *= inv2;
                }
            } else if s1_sum > 0.0 {
                let inv1 = 1.0 / s1_sum;
                for (_, w) in &mut row[..hop1_len] {
                    *w *= inv1;
                }
            } else if s2_sum > 0.0 {
                let inv2 = 1.0 / s2_sum;
                for (_, w) in &mut row[hop1_len..] {
                    *w *= inv2;
                }
            }
        }
        Hop2Budget::KlBarycenter { alpha_max } => {
            if config.w2 == 0.0 || s2_sum <= 0.0 {
                if s1_sum > 0.0 {
                    let inv1 = 1.0 / s1_sum;
                    for (_, w) in &mut row[..hop1_len] {
                        *w *= inv1;
                    }
                }
            } else if s1_sum > 0.0 {
                let (one_minus_alpha, alpha_u) = kl_barycenter_masses(s1_sum, s2_sum, alpha_max);
                let inv1 = one_minus_alpha / s1_sum;
                let inv2 = alpha_u / s2_sum;
                for (_, w) in &mut row[..hop1_len] {
                    *w *= inv1;
                }
                for (_, w) in &mut row[hop1_len..] {
                    *w *= inv2;
                }
            } else {
                let inv2 = 1.0 / s2_sum;
                for (_, w) in &mut row[hop1_len..] {
                    *w *= inv2;
                }
            }
        }
    }

    row
}

/// Builds symmetric row-normalized 1+2-hop [`SparseProbabilities`] from `graph` honoring every
/// field of [`RowNormalized12HopConfig`].
///
/// - When [`RowNormalized12HopConfig::is_factorizable`] holds, delegates to
///   [`RowNormalized12HopAffinities::from_graph_with_config`] and expands cleanly.
/// - Otherwise executes deterministic per-row structural 2-hop scoring (`UnnormalizedLogDegree`,
///   `AdamicAdar`, `Jaccard`), 1-hop weighting (`Uniform`, `EndpointSymNorm`), optional empirical
///   2-hop weighting (`EmpiricalRandomWalk`), optional path-score scaling, and [`Hop2Budget`]
///   normalization before standard `(P(j|i) + P(i|j)) / (2 N)` symmetrization.
pub fn build_row_normalized_12hop_probabilities<W>(
    graph: &Graph<W>,
    config: &RowNormalized12HopConfig,
) -> CoreResult<SparseProbabilities> {
    config.validate()?;
    let n = graph.num_nodes();
    if u32::try_from(n).is_err() {
        return Err(CoreError::invalid_csr("num_nodes exceeds u32::MAX"));
    }
    if n < 2 {
        return Ok(SparseProbabilities::empty(n));
    }

    if config.is_factorizable() {
        let aff = RowNormalized12HopAffinities::from_graph_with_config(graph, config)?;
        return aff.to_sparse_probabilities();
    }

    let adj1 = canonical_unweighted_1hop(graph)?;
    let mut directed_rows: Vec<Vec<(u32, f64)>> = Vec::with_capacity(n);

    if config.twohop_weighting == TwoHopWeightingMode::EmpiricalRandomWalk {
        let (sp, w_opt) = extract_factorized_pairs_with_weighting_and_policies(
            graph,
            config.w2,
            config.max_2hop_per_node,
            config.sampling_mode,
            config.max_bridge_degree,
            config.twohop_weighting,
            config.exact_first_probe_policy,
            config.two_hop_early_stop_policy,
            config.seed,
        )?;
        let w2h = w_opt.unwrap_or_default();
        let mut per_row: Vec<Vec<(u32, f32, f32)>> = vec![Vec::new(); n];
        for ((&u, &v), &w) in sp.u2().iter().zip(sp.v2().iter()).zip(w2h.iter()) {
            let sc_u = if config.use_2hop_path_scores {
                score_pair_structural(
                    &adj1,
                    u as usize,
                    v as usize,
                    config.twohop_scoring,
                    config.max_bridge_degree,
                )
            } else {
                1.0
            };
            per_row[u as usize].push((v, w, sc_u));
            per_row[v as usize].push((u, w, sc_u));
        }
        for (i, row_cands) in per_row.iter_mut().enumerate() {
            row_cands.sort_unstable_by_key(|&(v, _, _)| v);
            directed_rows.push(build_normalized_row(&adj1, i, row_cands, config));
        }
        let mut probs = symmetrize_directed_rows_to_probs(n, &directed_rows)?;
        if let Some(bc) = config.bridge_comp {
            apply_escape_gated_bridge_compensation(&mut probs, graph, bc.b_target, bc.max_mult)?;
        }
        return Ok(probs);
    }

    let max_2hop = config.max_2hop_per_node.unwrap_or(usize::MAX);
    let mut one_hop_mark = VisitStamp::new(n);
    let mut cand_stamp = VisitStamp::new(n);
    let mut cand_pos = vec![0u32; n];
    let mut cands: Vec<(u32, f32)> = Vec::with_capacity(256);
    let mut row_cands: Vec<(u32, f32, f32)> = Vec::with_capacity(256);

    for i in 0..n {
        let nbrs_i = adj1.neighbors(i);
        one_hop_mark.clear();
        one_hop_mark.mark(i);
        for &u in nbrs_i {
            one_hop_mark.mark(u as usize);
        }

        cands.clear();
        if max_2hop > 0 && config.w2 > 0.0 && !nbrs_i.is_empty() {
            cand_stamp.clear();
            let walk_len = nbrs_i.len();
            let walk_limit = walk_len.min(config.max_1hop_walk);
            let (w_start, w_step) = if walk_len > walk_limit {
                deterministic_stride(
                    config.seed ^ 0xa5a5_5a5a,
                    i as u32,
                    walk_len as u32,
                    walk_len,
                )
            } else {
                (0, 1)
            };

            for step_idx in 0..walk_limit {
                let m_idx = if walk_len > walk_limit {
                    (w_start + step_idx * w_step) % walk_len
                } else {
                    step_idx
                };
                let m = nbrs_i[m_idx] as usize;
                let nbrs_m = adj1.neighbors(m);
                let dm = nbrs_m.len();
                if dm <= 1 {
                    continue;
                }
                if let Some(cap) = config.max_bridge_degree
                    && dm > cap
                {
                    continue;
                }
                let mid_weight = match config.twohop_scoring {
                    TwoHopScoringMode::UnnormalizedLogDegree => {
                        1.0_f32 / ((dm as f32).ln_1p().max(1.0))
                    }
                    TwoHopScoringMode::AdamicAdar => 1.0_f32 / ((dm as f32).max(2.0).ln()),
                    TwoHopScoringMode::Jaccard => 1.0_f32,
                };
                if dm <= config.max_mid_degree {
                    for &j in nbrs_m {
                        let ji = j as usize;
                        if one_hop_mark.is_visited(ji) {
                            continue;
                        }
                        if cand_stamp.visit(ji) {
                            cand_pos[ji] = cands.len() as u32;
                            cands.push((j, mid_weight));
                        } else {
                            cands[cand_pos[ji] as usize].1 += mid_weight;
                        }
                    }
                } else {
                    let samp = config.mid_hub_sample.min(dm).max(1);
                    let (s_start, s_step) =
                        deterministic_stride(config.seed, i as u32, m as u32, dm);
                    for s_idx in 0..samp {
                        let j = nbrs_m[(s_start + s_idx * s_step) % dm];
                        let ji = j as usize;
                        if one_hop_mark.is_visited(ji) {
                            continue;
                        }
                        if cand_stamp.visit(ji) {
                            cand_pos[ji] = cands.len() as u32;
                            cands.push((j, mid_weight));
                        } else {
                            cands[cand_pos[ji] as usize].1 += mid_weight;
                        }
                    }
                }
            }

            match config.twohop_scoring {
                TwoHopScoringMode::UnnormalizedLogDegree => {}
                TwoHopScoringMode::AdamicAdar => {
                    let du = adj1.degree(i).max(1) as f64;
                    for (j, sc) in &mut cands {
                        let dv = adj1.degree(*j as usize).max(1) as f64;
                        *sc = ((*sc as f64) / (du * dv).sqrt()) as f32;
                    }
                }
                TwoHopScoringMode::Jaccard => {
                    let du = adj1.degree(i) as f64;
                    for (j, sc) in &mut cands {
                        let c_uv = (*sc as f64).max(0.0);
                        let dv = adj1.degree(*j as usize) as f64;
                        let denom = (du + dv - c_uv).max(c_uv).max(1.0);
                        *sc = (c_uv / denom).clamp(0.0, 1.0) as f32;
                    }
                }
            }

            if cands.len() > max_2hop {
                let seed32 = (config.seed ^ (config.seed >> 32)) as u32;
                let i32_id = i as u32;
                cands.select_nth_unstable_by(max_2hop, |a, b| match b.1.total_cmp(&a.1) {
                    Ordering::Equal => {
                        let key = i32_id ^ seed32;
                        let ha = hash32(key ^ a.0.wrapping_mul(0x9e37_79b9));
                        let hb = hash32(key ^ b.0.wrapping_mul(0x9e37_79b9));
                        hb.cmp(&ha).then_with(|| a.0.cmp(&b.0))
                    }
                    ord => ord,
                });
                cands.truncate(max_2hop);
            }
            cands.sort_unstable_by_key(|&(v, _)| v);
        }

        row_cands.clear();
        row_cands.extend(cands.iter().map(|&(j, sc)| (j, 1.0_f32, sc)));
        directed_rows.push(build_normalized_row(&adj1, i, &row_cands, config));
    }

    let mut probs = symmetrize_directed_rows_to_probs(n, &directed_rows)?;
    if let Some(bc) = config.bridge_comp {
        apply_escape_gated_bridge_compensation(&mut probs, graph, bc.b_target, bc.max_mult)?;
    }
    Ok(probs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_stride_is_strictly_coprime_with_zero_duplicates() {
        assert_eq!(deterministic_stride(42, 0, 0, 0), (0, 1));
        assert_eq!(deterministic_stride(42, 7, 3, 1), (0, 1));
        for len in 2..=512usize {
            for &(seed, a, b) in &[(42u64, 0u32, 1u32), (12345, 17, 299), (99991, 300, 64)] {
                let (start, step) = deterministic_stride(seed, a, b, len);
                assert!(start < len, "start {start} out of bounds for len={len}");
                assert!(
                    step >= 1 && step < len,
                    "step {step} out of bounds for len={len}"
                );
                assert_eq!(
                    gcd_usize(step, len),
                    1,
                    "step {step} not coprime to len={len}"
                );
                let mut seen = vec![false; len];
                for k in 0..len {
                    let idx = (start + k * step) % len;
                    assert!(
                        !seen[idx],
                        "duplicate index {idx} at len={len}, step={step}"
                    );
                    seen[idx] = true;
                }
            }
        }
    }
}

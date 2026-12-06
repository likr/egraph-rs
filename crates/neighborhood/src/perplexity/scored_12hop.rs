//! Unified pluggable 1-hop weighting ([`OneHopWeightingMode`]), 2-hop structural scoring
//! ([`TwoHopScoringMode`]), and row-normalized 1+2-hop configuration ([`RowNormalized12HopConfig`]).

use std::cmp::Ordering;

use egraph_core::{CoreError, CoreResult, Graph, VisitStamp};

use crate::knn::{TwoHopSamplingMode, canonical_unweighted_1hop};

use super::factorized_12hop::RowNormalized12HopAffinities;
use super::hop_budget::Hop2Budget;
use super::probabilities::SparseProbabilities;

/// Weighting rule applied to 1-hop edges prior to joint 1+2-hop row normalization.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum OneHopWeightingMode {
    /// Uniform 1-hop edge priority (default).
    #[default]
    Uniform,
    /// Symmetric endpoint degree attenuation `((1 + deg(i)) * (1 + deg(j)))^(-0.5 * exp)`.
    EndpointSymNorm {
        /// Non-negative symmetric endpoint degree exponent (`>= 0.0`).
        exp: f64,
    },
}

impl OneHopWeightingMode {
    /// Validates mode parameters fail-fast.
    pub fn validate(self) -> CoreResult<()> {
        match self {
            Self::Uniform => Ok(()),
            Self::EndpointSymNorm { exp } => {
                if !exp.is_finite() {
                    return Err(CoreError::non_finite(
                        "OneHopWeightingMode::EndpointSymNorm::exp",
                    ));
                }
                if exp < 0.0 {
                    return Err(CoreError::invalid_input(format!(
                        "OneHopWeightingMode::EndpointSymNorm exp must be >= 0.0, got {exp}"
                    )));
                }
                Ok(())
            }
        }
    }
}

/// Structural candidate scoring mode used during scored 1+2-hop neighborhood extraction.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TwoHopScoringMode {
    /// Unnormalized intermediate-degree sum `sum_m 1 / max(ln(1 + deg(m)), 1)` (default).
    #[default]
    LegacyUnnorm,
    /// Symmetric endpoint-normalized Adamic-Adar score:
    /// `sum_m (1 / ln(max(deg(m), 2))) / sqrt(deg(u) * deg(v))`.
    AdamicAdar,
    /// Hub-subsampling-safe Jaccard similarity in `[0.0, 1.0]`:
    /// `c_uv / max(deg(u) + deg(v) - c_uv, c_uv, 1)`.
    Jaccard,
}

/// Pluggable configuration for row-normalized 1+2-hop neighborhood affinity construction.
///
/// Unifies factorized `RN-tsNET` affinities (`TwoStepRandomWalk` / `DegreeOrderedHubSuppressed`,
/// `Hop2Budget`, coarse-to-fine 2-hop partitioning) and scored `ConformalEVR` affinities
/// (`OneHopWeightingMode`, `TwoHopScoringMode`, `use_2hop_path_scores`, `deg_decay`).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct RowNormalized12HopConfig {
    /// Relative 2-hop weight $w_2 \ge 0.0$ (`default: 0.5`).
    pub w2: f64,
    /// Optional per-vertex 2-hop neighbor cap (`Some(256)` by default; `None` = exact uncapped).
    pub max_2hop_per_node: Option<usize>,
    /// Optional coarse-stage per-vertex 2-hop cap for factorized coarse-to-fine schedules (`None`).
    pub coarse_max_2hop_per_node: Option<usize>,
    /// 2-hop pair sampling strategy for unweighted factorized extraction (`TwoStepRandomWalk`).
    pub sampling_mode: TwoHopSamplingMode,
    /// Optional explicit upper bound on intermediate bridge vertex degree (`None` = unbounded).
    pub max_bridge_degree: Option<usize>,
    /// Symmetric endpoint degree-decay exponent `(max(deg_1(u), 1) * max(deg_1(v), 1))^-beta` (`0.0`).
    pub degree_beta: f64,
    /// Asymmetric target-endpoint degree-decay exponent `(1 + deg(j))^-deg_decay` for scored
    /// row normalization (`0.0`).
    pub deg_decay: f64,
    /// Per-vertex 2-hop conditional mass budget (`Uncapped`, `Capped { alpha }`, or `Pure { alpha }`).
    pub hop2_budget: Hop2Budget,
    /// 1-hop edge weighting rule prior to row normalization (`Uniform`).
    pub onehop_weighting: OneHopWeightingMode,
    /// 2-hop candidate structural scoring mode (`LegacyUnnorm`).
    pub twohop_scoring: TwoHopScoringMode,
    /// Whether to multiply each 2-hop weight by `score / max_row_score` (`false`).
    pub use_2hop_path_scores: bool,
    /// Maximum 1-hop neighbors walked per source vertex in scored extraction (`128`).
    pub max_1hop_walk: usize,
    /// Intermediate hub degree threshold above which scored extraction strided-samples (`256`).
    pub max_mid_degree: usize,
    /// Deterministic strided sample count for intermediate hubs in scored extraction (`64`).
    pub mid_hub_sample: usize,
    /// Deterministic explicit PRNG seed (`42`).
    pub seed: u64,
}

impl Default for RowNormalized12HopConfig {
    fn default() -> Self {
        Self {
            w2: 0.5,
            max_2hop_per_node: Some(256),
            coarse_max_2hop_per_node: None,
            sampling_mode: TwoHopSamplingMode::TwoStepRandomWalk,
            max_bridge_degree: None,
            degree_beta: 0.0,
            deg_decay: 0.0,
            hop2_budget: Hop2Budget::Uncapped,
            onehop_weighting: OneHopWeightingMode::Uniform,
            twohop_scoring: TwoHopScoringMode::LegacyUnnorm,
            use_2hop_path_scores: false,
            max_1hop_walk: 128,
            max_mid_degree: 256,
            mid_hub_sample: 64,
            seed: 42,
        }
    }
}

impl RowNormalized12HopConfig {
    /// Creates a new [`RowNormalized12HopConfig`] initialized with canonical `RN-tsNET` defaults.
    pub fn new() -> Self {
        Self::default()
    }

    /// Preset matching the `cand4` balanced scored configuration (`k2=16`, `w2=0.35`, `AdamicAdar`,
    /// `use_2hop_path_scores=true`, `OneHopWeightingMode::Uniform`, `deg_decay=0.0`).
    pub fn adamic_adar_scored() -> Self {
        Self {
            w2: 0.35,
            max_2hop_per_node: Some(16),
            twohop_scoring: TwoHopScoringMode::AdamicAdar,
            use_2hop_path_scores: true,
            ..Self::default()
        }
    }

    /// Sets `w2`.
    pub fn with_w2(mut self, w2: f64) -> Self {
        self.w2 = w2;
        self
    }

    /// Sets `max_2hop_per_node`.
    pub fn with_max_2hop_per_node(mut self, cap: Option<usize>) -> Self {
        self.max_2hop_per_node = cap;
        self
    }

    /// Sets `coarse_max_2hop_per_node`.
    pub fn with_coarse_max_2hop_per_node(mut self, cap: Option<usize>) -> Self {
        self.coarse_max_2hop_per_node = cap;
        self
    }

    /// Sets `sampling_mode`.
    pub fn with_sampling_mode(mut self, mode: TwoHopSamplingMode) -> Self {
        self.sampling_mode = mode;
        self
    }

    /// Sets `max_bridge_degree`.
    pub fn with_max_bridge_degree(mut self, cap: Option<usize>) -> Self {
        self.max_bridge_degree = cap;
        self
    }

    /// Sets symmetric `degree_beta`.
    pub fn with_degree_beta(mut self, degree_beta: f64) -> Self {
        self.degree_beta = degree_beta;
        self
    }

    /// Sets target-endpoint `deg_decay`.
    pub fn with_deg_decay(mut self, deg_decay: f64) -> Self {
        self.deg_decay = deg_decay;
        self
    }

    /// Sets [`Hop2Budget`].
    pub fn with_hop2_budget(mut self, hop2_budget: Hop2Budget) -> Self {
        self.hop2_budget = hop2_budget;
        self
    }

    /// Sets [`OneHopWeightingMode`].
    pub fn with_onehop_weighting(mut self, mode: OneHopWeightingMode) -> Self {
        self.onehop_weighting = mode;
        self
    }

    /// Sets [`TwoHopScoringMode`].
    pub fn with_twohop_scoring(mut self, mode: TwoHopScoringMode) -> Self {
        self.twohop_scoring = mode;
        self
    }

    /// Sets `use_2hop_path_scores`.
    pub fn with_use_2hop_path_scores(mut self, enable: bool) -> Self {
        self.use_2hop_path_scores = enable;
        self
    }

    /// Sets `max_1hop_walk`.
    pub fn with_max_1hop_walk(mut self, limit: usize) -> Self {
        self.max_1hop_walk = limit;
        self
    }

    /// Sets `max_mid_degree`.
    pub fn with_max_mid_degree(mut self, limit: usize) -> Self {
        self.max_mid_degree = limit;
        self
    }

    /// Sets `mid_hub_sample`.
    pub fn with_mid_hub_sample(mut self, count: usize) -> Self {
        self.mid_hub_sample = count;
        self
    }

    /// Sets deterministic `seed`.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Returns `true` when this configuration can be represented losslessly as factorized
    /// undirected half-storage ([`RowNormalized12HopAffinities`]).
    #[inline]
    pub fn is_factorizable(&self) -> bool {
        self.deg_decay == 0.0
            && self.onehop_weighting == OneHopWeightingMode::Uniform
            && self.twohop_scoring == TwoHopScoringMode::LegacyUnnorm
            && !self.use_2hop_path_scores
    }

    /// Validates all configuration parameters fail-fast.
    pub fn validate(&self) -> CoreResult<()> {
        if !self.w2.is_finite() {
            return Err(CoreError::non_finite("RowNormalized12HopConfig::w2"));
        }
        if self.w2 < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "w2 must be >= 0.0, got {}",
                self.w2
            )));
        }
        if !self.degree_beta.is_finite() {
            return Err(CoreError::non_finite(
                "RowNormalized12HopConfig::degree_beta",
            ));
        }
        if self.degree_beta < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "degree_beta must be >= 0.0, got {}",
                self.degree_beta
            )));
        }
        if !self.deg_decay.is_finite() {
            return Err(CoreError::non_finite("RowNormalized12HopConfig::deg_decay"));
        }
        if self.deg_decay < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "deg_decay must be >= 0.0, got {}",
                self.deg_decay
            )));
        }
        if self.max_1hop_walk == 0 {
            return Err(CoreError::invalid_input("max_1hop_walk must be >= 1"));
        }
        if self.mid_hub_sample == 0 {
            return Err(CoreError::invalid_input("mid_hub_sample must be >= 1"));
        }
        self.hop2_budget.validate()?;
        self.onehop_weighting.validate()?;
        Ok(())
    }
}

#[inline]
fn hash32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

#[inline]
fn deterministic_stride(seed: u64, node_a: u32, node_b: u32, len: usize) -> (usize, usize) {
    let mixed = node_a.wrapping_add(seed as u32) ^ hash32(node_b.wrapping_add((seed >> 32) as u32));
    let h = hash32(mixed);
    let start = (h as usize) % len;
    let step =
        ((hash32(h.wrapping_add(node_a).wrapping_add(0x9e37_79b9)) as usize) % len.max(1)).max(1);
    (start, step)
}

/// Builds symmetric row-normalized 1+2-hop [`SparseProbabilities`] from `graph` honoring every
/// field of [`RowNormalized12HopConfig`].
///
/// - When [`RowNormalized12HopConfig::is_factorizable`] holds, delegates to
///   [`RowNormalized12HopAffinities::from_graph_with_config`] and expands cleanly.
/// - Otherwise executes deterministic per-row structural 2-hop scoring (`LegacyUnnorm`,
///   `AdamicAdar`, `Jaccard`), 1-hop weighting (`Uniform`, `EndpointSymNorm`), optional path-score
///   scaling, and [`Hop2Budget`] normalization before standard `(P(j|i) + P(i|j)) / (2 N)`
///   symmetrization, matching `egraph-next-core` math 1:1.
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
    let max_2hop = config.max_2hop_per_node.unwrap_or(usize::MAX);
    let mut one_hop_mark = VisitStamp::new(n);
    let mut cand_stamp = VisitStamp::new(n);
    let mut cand_pos = vec![0u32; n];
    let mut cands: Vec<(u32, f32)> = Vec::with_capacity(256);
    let mut directed_rows: Vec<Vec<(u32, f64)>> = Vec::with_capacity(n);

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
                    TwoHopScoringMode::LegacyUnnorm => 1.0_f32 / ((dm as f32).ln_1p().max(1.0)),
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
                TwoHopScoringMode::LegacyUnnorm => {}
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

        let di_sym_factor = match config.onehop_weighting {
            OneHopWeightingMode::Uniform => 1.0,
            OneHopWeightingMode::EndpointSymNorm { exp } => {
                if exp == 0.0 {
                    1.0
                } else {
                    ((1 + adj1.degree(i)) as f64).powf(-0.5 * exp)
                }
            }
        };
        let di_beta_factor = if config.degree_beta == 0.0 {
            1.0
        } else {
            (adj1.degree(i).max(1) as f64).powf(-config.degree_beta)
        };

        let mut row = Vec::with_capacity(nbrs_i.len() + cands.len());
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
        if config.w2 > 0.0 && !cands.is_empty() {
            let max_score = if config.use_2hop_path_scores {
                cands.iter().fold(0.0_f32, |acc, &(_, sc)| acc.max(sc)) as f64
            } else {
                1.0
            };
            for &(j, score) in &cands {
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
                let mut s = config.w2 * path_scale * deg_factor;
                if config.degree_beta != 0.0 {
                    s *= di_beta_factor * (dj.max(1) as f64).powf(-config.degree_beta);
                }
                row.push((j, s));
                s2_sum += s;
            }
        }

        // Normalize row according to Hop2Budget.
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
        }

        directed_rows.push(row);
    }

    symmetrize_directed_rows_to_probs(n, &directed_rows)
}

pub(super) fn symmetrize_directed_rows_to_probs(
    num_nodes: usize,
    directed_rows: &[Vec<(u32, f64)>],
) -> CoreResult<SparseProbabilities> {
    let total_directed: usize = directed_rows.iter().map(Vec::len).sum();
    if num_nodes < 2 || total_directed == 0 {
        return Ok(SparseProbabilities::empty(num_nodes));
    }

    let mut triplets: Vec<(u32, u32, bool, f64)> = Vec::with_capacity(total_directed);
    for (i, row) in directed_rows.iter().enumerate() {
        let iu = i as u32;
        for &(j, p_ji) in row {
            if j == iu || !p_ji.is_finite() || p_ji <= 0.0 {
                continue;
            }
            if iu < j {
                triplets.push((iu, j, true, p_ji));
            } else {
                triplets.push((j, iu, false, p_ji));
            }
        }
    }
    triplets.sort_unstable_by_key(|&(u, v, _, _)| ((u as u64) << 32) | (v as u64));

    let inv_two_n = 1.0 / (2.0 * (num_nodes as f64));
    let mut undir: Vec<(u32, u32, f64)> = Vec::with_capacity(triplets.len());
    let mut idx = 0usize;
    while idx < triplets.len() {
        let (u, v, _, _) = triplets[idx];
        let mut p_uv = 0.0_f64;
        let mut p_vu = 0.0_f64;
        while idx < triplets.len() && triplets[idx].0 == u && triplets[idx].1 == v {
            if triplets[idx].2 {
                p_uv += triplets[idx].3;
            } else {
                p_vu += triplets[idx].3;
            }
            idx += 1;
        }
        let w = (p_uv + p_vu) * inv_two_n;
        if w.is_finite() && w > 0.0 {
            undir.push((u, v, w));
        }
    }

    let total_nnz = undir.len().saturating_mul(2);
    if u32::try_from(total_nnz).is_err() {
        return Err(CoreError::invalid_csr(
            "SparseProbabilities nnz exceeds u32::MAX",
        ));
    }

    let mut counts = vec![0usize; num_nodes];
    for &(u, v, _) in &undir {
        counts[u as usize] += 1;
        counts[v as usize] += 1;
    }
    let mut indptr = Vec::with_capacity(num_nodes + 1);
    indptr.push(0u32);
    let mut running = 0usize;
    for &c in &counts {
        running += c;
        indptr.push(running as u32);
    }

    let mut indices = vec![0u32; running];
    let mut values = vec![0.0_f64; running];
    let mut cursor: Vec<usize> = indptr[..num_nodes].iter().map(|&p| p as usize).collect();
    for &(u, v, w) in &undir {
        let cu = cursor[u as usize];
        indices[cu] = v;
        values[cu] = w;
        cursor[u as usize] = cu + 1;

        let cv = cursor[v as usize];
        indices[cv] = u;
        values[cv] = w;
        cursor[v as usize] = cv + 1;
    }

    Ok(SparseProbabilities::from_validated_parts(
        num_nodes, indptr, indices, values,
    ))
}

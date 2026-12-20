//! Hop-budget normalization modes ([`Hop2Budget`]), 2-hop pair weighting modes
//! ([`TwoHopWeightingMode`]), and per-hop row-scale helpers for row-normalized 1+2-hop joint
//! probabilities.

use egraph_core::{CoreError, CoreResult};

/// Controls how each vertex's 1-hop vs. 2-hop conditional probability mass is constrained or
/// partitioned in [`RowNormalized12HopAffinities`](super::RowNormalized12HopAffinities) and
/// scored 1+2-hop row-normalized builders.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Hop2Budget {
    /// No per-vertex 2-hop conditional mass cap (baseline direct row normalization).
    #[default]
    Uncapped,
    /// Caps 2-hop conditional probability mass per vertex at `alpha` in `[0.0, 1.0)`, clamping
    /// `w2_eff(u) <= (alpha / (1 - alpha)) * S1(u) / S2(u)` while leaving vertices whose 2-hop
    /// fraction is already `<= alpha` untouched (preserving regular meshes while preventing
    /// hub-adjacent 1-hop starvation).
    Capped {
        /// Upper bound on per-vertex 2-hop conditional probability mass in `[0.0, 1.0)`.
        alpha: f64,
    },
    /// Partitions conditional probability mass per vertex strictly into `1 - alpha` on 1-hop
    /// neighbors and `alpha` on 2-hop neighbors whenever both neighborhoods are non-empty.
    Pure {
        /// Exact per-vertex 2-hop conditional probability mass fraction in `[0.0, 1.0)`.
        alpha: f64,
    },
    /// Smooth generalized forward-KL barycenter (harmonic-odds composition):
    /// `w2_eff(u) = 1 / (1 / w2 + ((1 - alpha_max) / alpha_max) * S2(u) / S1(u))`,
    /// equivalently `alpha(u) = w2 * S2(u) / (S1(u) + (w2 / alpha_max) * S2(u))`.
    /// Uses caller's `w2` as the hub asymptote and `alpha_max` in `(0.0, 1.0)` as the leaf cap,
    /// avoiding the kink of [`Self::Capped`] and hub inversion of [`Self::Pure`].
    KlBarycenter {
        /// Strict open-interval upper bound on leaf 2-hop conditional mass in `(0.0, 1.0)`.
        alpha_max: f64,
    },
}

impl Hop2Budget {
    /// Constructs [`Self::KlBarycenter`] targeting symmetric star-limit 2-hop mass `alpha_sym`
    /// in `(0.0, 1.0)` via `alpha_max = alpha_sym / (2.0 - alpha_sym)`.
    pub fn kl_barycenter_for_symmetric_target(alpha_sym: f64) -> CoreResult<Self> {
        if !alpha_sym.is_finite() {
            return Err(CoreError::non_finite(
                "Hop2Budget::kl_barycenter_for_symmetric_target::alpha_sym",
            ));
        }
        if !(alpha_sym > 0.0 && alpha_sym < 1.0) {
            return Err(CoreError::invalid_input(format!(
                "Hop2Budget symmetric target alpha_sym must be in (0.0, 1.0), got {alpha_sym}"
            )));
        }
        Ok(Self::KlBarycenter {
            alpha_max: alpha_sym / (2.0 - alpha_sym),
        })
    }

    /// Validates budget parameters fail-fast (`alpha` in `[0.0, 1.0)`, `alpha_max` in `(0.0, 1.0)`).
    pub fn validate(self) -> CoreResult<()> {
        match self {
            Self::Uncapped => Ok(()),
            Self::Capped { alpha } | Self::Pure { alpha } => {
                if !alpha.is_finite() {
                    return Err(CoreError::non_finite("Hop2Budget::alpha"));
                }
                if !(0.0..1.0).contains(&alpha) {
                    return Err(CoreError::invalid_input(format!(
                        "Hop2Budget alpha must be finite and in [0.0, 1.0), got {alpha}"
                    )));
                }
                Ok(())
            }
            Self::KlBarycenter { alpha_max } => {
                if !alpha_max.is_finite() {
                    return Err(CoreError::non_finite("Hop2Budget::KlBarycenter::alpha_max"));
                }
                if !(alpha_max > 0.0 && alpha_max < 1.0) {
                    return Err(CoreError::invalid_input(format!(
                        "Hop2Budget::KlBarycenter alpha_max must be finite and in (0.0, 1.0), got {alpha_max}"
                    )));
                }
                Ok(())
            }
        }
    }

    /// Returns the configured budget fraction `Some(alpha)`, or `None` for [`Self::Uncapped`].
    #[inline]
    pub const fn alpha(self) -> Option<f64> {
        match self {
            Self::Uncapped => None,
            Self::Capped { alpha }
            | Self::Pure { alpha }
            | Self::KlBarycenter { alpha_max: alpha } => Some(alpha),
        }
    }

    /// Returns `true` when this budget requests strictly positive 2-hop mass (`alpha > 0.0`).
    #[inline]
    pub fn requests_positive_2hop(self) -> bool {
        match self {
            Self::Uncapped => false,
            Self::Capped { alpha }
            | Self::Pure { alpha }
            | Self::KlBarycenter { alpha_max: alpha } => alpha > 0.0,
        }
    }

    /// Bit-level equality helper for stage-transition cache invalidation.
    #[inline]
    pub fn to_bits_key(self) -> (u8, u64) {
        match self {
            Self::Uncapped => (0, 0),
            Self::Capped { alpha } => (1, alpha.to_bits()),
            Self::Pure { alpha } => (2, alpha.to_bits()),
            Self::KlBarycenter { alpha_max } => (3, alpha_max.to_bits()),
        }
    }
}

/// Computes `(1 - alpha_u, alpha_u)` for [`Hop2Budget::KlBarycenter`] given strictly positive
/// 1-hop row sum `s1`, weighted 2-hop row sum `w2_s2 = w2 * s2`, and `alpha_max` in `(0.0, 1.0)`.
#[inline]
pub(super) fn kl_barycenter_masses(s1: f64, w2_s2: f64, alpha_max: f64) -> (f64, f64) {
    let odds = (1.0 - alpha_max) / alpha_max;
    if !odds.is_finite() {
        let alpha_u = if s1 >= w2_s2 {
            (w2_s2 / s1).min(alpha_max)
        } else {
            alpha_max
        };
        return (1.0 - alpha_u, alpha_u);
    }
    let inv_alpha = 1.0 + odds;
    if s1 >= w2_s2 {
        let q = w2_s2 / s1;
        let denom = 1.0 + inv_alpha * q;
        if denom.is_finite() {
            ((1.0 + odds * q) / denom, q / denom)
        } else {
            (1.0 - alpha_max, alpha_max)
        }
    } else {
        let q = s1 / w2_s2;
        let denom = q + inv_alpha;
        if denom.is_finite() {
            ((q + odds) / denom, 1.0 / denom)
        } else {
            (1.0 - alpha_max, alpha_max)
        }
    }
}

/// Weighting rule applied to extracted 2-hop pairs prior to row normalization.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TwoHopWeightingMode {
    /// Unweighted uniform 2-hop pairs (`weights_2hop: None`, zero extra allocation; default).
    #[default]
    Uniform,
    /// Resource-Allocation multiplicity (`sum 1 / (deg(w) - 1)`) on exact rows and empirical
    /// random-walk hit multiplicity (`hits[v] * L_u / draws`) on sampled rows, symmetrized into
    /// canonical undirected half-storage (`weights_2hop: Some(...)`).
    EmpiricalRandomWalk,
}

/// Computes unnormalized 1-hop row sums $S_1(u) = \sum_{v \in N_1(u)} s_u s_v$.
pub(super) fn compute_1hop_row_sums(
    num_nodes: usize,
    u1: &[u32],
    v1: &[u32],
    deg_scale: &[f64],
) -> Vec<f64> {
    let mut s1 = vec![0.0_f64; num_nodes];
    if deg_scale.is_empty() {
        let mut deg1 = vec![0u32; num_nodes];
        for (&u, &v) in u1.iter().zip(v1.iter()) {
            deg1[u as usize] += 1;
            deg1[v as usize] += 1;
        }
        for (dst, &d) in s1.iter_mut().zip(deg1.iter()) {
            *dst = d as f64;
        }
    } else {
        for (&u, &v) in u1.iter().zip(v1.iter()) {
            let ui = u as usize;
            let vi = v as usize;
            let w_uv = deg_scale[ui] * deg_scale[vi];
            s1[ui] += w_uv;
            s1[vi] += w_uv;
        }
    }
    s1
}

/// Accumulates unweighted 2-hop incident weight sums $\sum_{v \in N_2(u)} s_u s_v$ into `s2`.
pub(super) fn accumulate_2hop_unweighted_sums(
    u2: &[u32],
    v2: &[u32],
    deg_scale: &[f64],
    s2: &mut [f64],
) {
    assert!(u2.len() == v2.len());
    if u2.is_empty() {
        return;
    }
    if deg_scale.is_empty() {
        let mut deg2 = vec![0u32; s2.len()];
        let len = u2.len();
        let mut idx = 0usize;
        while idx < len {
            let u = u2[idx];
            let start = idx;
            while idx < len && u2[idx] == u {
                deg2[v2[idx] as usize] += 1;
                idx += 1;
            }
            deg2[u as usize] += (idx - start) as u32;
        }
        for (dst, &d) in s2.iter_mut().zip(deg2.iter()) {
            if d != 0 {
                *dst += d as f64;
            }
        }
    } else {
        for (&u, &v) in u2.iter().zip(v2.iter()) {
            let ui = u as usize;
            let vi = v as usize;
            let w_uv = deg_scale[ui] * deg_scale[vi];
            s2[ui] += w_uv;
            s2[vi] += w_uv;
        }
    }
}

/// Accumulates weighted 2-hop incident weight sums $\sum_{v \in N_2(u)} s_u s_v w_{uv}^{(2)}$ into `s2`.
pub(super) fn accumulate_2hop_weighted_sums(
    u2: &[u32],
    v2: &[u32],
    weights_2hop: &[f32],
    deg_scale: &[f64],
    s2: &mut [f64],
) {
    assert!(u2.len() == v2.len() && u2.len() == weights_2hop.len());
    if u2.is_empty() {
        return;
    }
    if deg_scale.is_empty() {
        for ((&u, &v), &w2h) in u2.iter().zip(v2.iter()).zip(weights_2hop.iter()) {
            let w = w2h as f64;
            s2[u as usize] += w;
            s2[v as usize] += w;
        }
    } else {
        for ((&u, &v), &w2h) in u2.iter().zip(v2.iter()).zip(weights_2hop.iter()) {
            let ui = u as usize;
            let vi = v as usize;
            let w = (w2h as f64) * deg_scale[ui] * deg_scale[vi];
            s2[ui] += w;
            s2[vi] += w;
        }
    }
}

#[inline]
fn safe_inv_2n(denom: f64, n_f64: f64, numer: f64) -> f64 {
    if denom > 0.0 {
        let val = (0.5 * numer) / (denom * n_f64);
        if val.is_finite() { val } else { 0.0 }
    } else {
        0.0
    }
}

/// Computes per-vertex 1-hop (`out_r1`) and 2-hop (`out_r2`) row scales with `w2` and any
/// [`Hop2Budget`] constraint folded directly into `out_r2`.
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_row_scales_into(
    num_nodes: usize,
    s1: &[f64],
    s2: &[f64],
    w2: f64,
    hop2_budget: Hop2Budget,
    out_r1: &mut [f64],
    out_r2: &mut [f64],
) {
    assert!(s1.len() == num_nodes && s2.len() == num_nodes);
    assert!(out_r1.len() == num_nodes && out_r2.len() == num_nodes);
    let n_f64 = num_nodes as f64;

    match hop2_budget {
        Hop2Budget::Uncapped => {
            if w2 == 0.0 {
                for u in 0..num_nodes {
                    out_r1[u] = safe_inv_2n(s1[u], n_f64, 1.0);
                    out_r2[u] = 0.0;
                }
            } else {
                for u in 0..num_nodes {
                    let rs = s1[u] + w2 * s2[u];
                    let r1 = safe_inv_2n(rs, n_f64, 1.0);
                    out_r1[u] = r1;
                    out_r2[u] = w2 * r1;
                }
            }
        }
        Hop2Budget::Capped { alpha } => {
            let ratio = alpha / (1.0 - alpha);
            for u in 0..num_nodes {
                let s1u = s1[u];
                let s2u = s2[u];
                let (w2_eff, rs) = if w2 == 0.0 || s2u <= 0.0 {
                    (0.0, s1u)
                } else if s1u > 0.0 {
                    let w_eff = w2.min(ratio * (s1u / s2u));
                    (w_eff, s1u + w_eff * s2u)
                } else {
                    (w2, w2 * s2u)
                };
                let r1 = safe_inv_2n(rs, n_f64, 1.0);
                out_r1[u] = if s1u > 0.0 { r1 } else { 0.0 };
                out_r2[u] = if w2_eff > 0.0 { w2_eff * r1 } else { 0.0 };
            }
        }
        Hop2Budget::Pure { alpha } => {
            if w2 == 0.0 {
                for u in 0..num_nodes {
                    out_r1[u] = safe_inv_2n(s1[u], n_f64, 1.0);
                    out_r2[u] = 0.0;
                }
            } else {
                for u in 0..num_nodes {
                    let s1u = s1[u];
                    let s2u = s2[u];
                    if s1u > 0.0 && s2u > 0.0 {
                        out_r1[u] = safe_inv_2n(s1u, n_f64, 1.0 - alpha);
                        out_r2[u] = safe_inv_2n(s2u, n_f64, alpha);
                    } else if s1u > 0.0 {
                        out_r1[u] = safe_inv_2n(s1u, n_f64, 1.0);
                        out_r2[u] = 0.0;
                    } else if s2u > 0.0 {
                        out_r1[u] = 0.0;
                        out_r2[u] = safe_inv_2n(s2u, n_f64, 1.0);
                    } else {
                        out_r1[u] = 0.0;
                        out_r2[u] = 0.0;
                    }
                }
            }
        }
        Hop2Budget::KlBarycenter { alpha_max } => {
            for u in 0..num_nodes {
                let s1u = s1[u];
                let s2u = s2[u];
                if w2 == 0.0 || s2u <= 0.0 {
                    out_r1[u] = safe_inv_2n(s1u, n_f64, 1.0);
                    out_r2[u] = 0.0;
                } else if s1u <= 0.0 {
                    out_r1[u] = 0.0;
                    out_r2[u] = safe_inv_2n(s2u, n_f64, 1.0);
                } else {
                    let (one_minus_alpha, alpha_u) = kl_barycenter_masses(s1u, w2 * s2u, alpha_max);
                    out_r1[u] = safe_inv_2n(s1u, n_f64, one_minus_alpha);
                    out_r2[u] = safe_inv_2n(s2u, n_f64, alpha_u);
                }
            }
        }
    }
}

pub(super) fn validate_factorized_params(
    w2: f64,
    degree_beta: f64,
    num_nodes: usize,
    hop2_budget: Hop2Budget,
) -> CoreResult<()> {
    if !w2.is_finite() {
        return Err(CoreError::non_finite("RowNormalized12HopAffinities::w2"));
    }
    if w2 < 0.0 {
        return Err(CoreError::invalid_input(format!(
            "w2 must be >= 0.0, got {w2}"
        )));
    }
    if !degree_beta.is_finite() {
        return Err(CoreError::non_finite(
            "RowNormalized12HopAffinities::degree_beta",
        ));
    }
    if degree_beta < 0.0 {
        return Err(CoreError::invalid_input(format!(
            "degree_beta must be >= 0.0, got {degree_beta}"
        )));
    }
    hop2_budget.validate()?;
    if u32::try_from(num_nodes).is_err() {
        return Err(CoreError::invalid_csr("num_nodes exceeds u32::MAX"));
    }
    Ok(())
}

pub(super) struct FactorizedScales {
    pub(super) s1: Vec<f64>,
    pub(super) s2_fine: Vec<f64>,
    pub(super) s2_coarse: Vec<f64>,
    pub(super) row_scale: Vec<f64>,
    pub(super) row_scale_2hop: Vec<f64>,
    pub(super) coarse_row_scale: Vec<f64>,
    pub(super) coarse_row_scale_2hop: Vec<f64>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_factorized_scales(
    num_nodes: usize,
    u1: &[u32],
    v1: &[u32],
    u2: &[u32],
    v2: &[u32],
    weights_2hop: Option<&[f32]>,
    deg_scale: &[f64],
    coarse_2hop_len: Option<usize>,
    w2: f64,
    hop2_budget: Hop2Budget,
) -> FactorizedScales {
    let s1 = compute_1hop_row_sums(num_nodes, u1, v1, deg_scale);
    let (s2_coarse, s2_fine) = if let Some(split) = coarse_2hop_len {
        let mut sc = vec![0.0_f64; num_nodes];
        if let Some(w2h) = weights_2hop {
            accumulate_2hop_weighted_sums(
                &u2[..split],
                &v2[..split],
                &w2h[..split],
                deg_scale,
                &mut sc,
            );
        } else {
            accumulate_2hop_unweighted_sums(&u2[..split], &v2[..split], deg_scale, &mut sc);
        }
        let mut sf = sc.clone();
        if let Some(w2h) = weights_2hop {
            accumulate_2hop_weighted_sums(
                &u2[split..],
                &v2[split..],
                &w2h[split..],
                deg_scale,
                &mut sf,
            );
        } else {
            accumulate_2hop_unweighted_sums(&u2[split..], &v2[split..], deg_scale, &mut sf);
        }
        (sc, sf)
    } else {
        let mut sf = vec![0.0_f64; num_nodes];
        if let Some(w2h) = weights_2hop {
            accumulate_2hop_weighted_sums(u2, v2, w2h, deg_scale, &mut sf);
        } else {
            accumulate_2hop_unweighted_sums(u2, v2, deg_scale, &mut sf);
        }
        (Vec::new(), sf)
    };

    let mut row_scale = vec![0.0_f64; num_nodes];
    let mut row_scale_2hop = vec![0.0_f64; num_nodes];
    compute_row_scales_into(
        num_nodes,
        &s1,
        &s2_fine,
        w2,
        hop2_budget,
        &mut row_scale,
        &mut row_scale_2hop,
    );

    let (coarse_row_scale, coarse_row_scale_2hop) = if coarse_2hop_len.is_some() {
        let mut cr1 = vec![0.0_f64; num_nodes];
        let mut cr2 = vec![0.0_f64; num_nodes];
        compute_row_scales_into(
            num_nodes,
            &s1,
            &s2_coarse,
            w2,
            hop2_budget,
            &mut cr1,
            &mut cr2,
        );
        (cr1, cr2)
    } else {
        (Vec::new(), Vec::new())
    };

    FactorizedScales {
        s1,
        s2_fine,
        s2_coarse,
        row_scale,
        row_scale_2hop,
        coarse_row_scale,
        coarse_row_scale_2hop,
    }
}

//! Persistent scale-aligned metric skeleton anchor ([`UnifiedMetricAnchor`]) for conformal
//! [`TsNetSolver`](super::TsNetSolver) layouts.

use egraph_core::{CoreError, CoreResult};

use super::metric_anchor_forces::ActiveAnchorCsr;
use super::metric_anchor_weighting::HopAnchorDist;
pub use super::metric_anchor_weighting::MetricAnchorWeighting;

/// Scale-aligned persistent Self-Softened BSM global metric skeleton anchor.
///
/// Supports integer hop distances ([`from_hop_pivots`](Self::from_hop_pivots),
/// [`from_hop_pivots_u16`](Self::from_hop_pivots_u16),
/// [`from_hop_pivots_u8`](Self::from_hop_pivots_u8)), continuous floating-point pivot distances
/// ([`from_f64_pivots`](Self::from_f64_pivots)), and low-rank spectral/resistance embeddings
/// ([`from_embedding_pivots`](Self::from_embedding_pivots)).
#[derive(Debug, Clone)]
pub struct UnifiedMetricAnchor {
    pub(super) num_nodes: usize,
    pub(super) pivots: Vec<u32>,
    pub(super) piv_dists_f32: Vec<f32>,
    pub(super) weights: Vec<f32>,
    pub(super) active_csr: ActiveAnchorCsr,
    pub(super) soft_eps: f64,
    pub(super) scale_alpha: f64,
    pub(super) sum_wd2: f64,
    pub(super) active_fraction: f64,
}

fn validate_pivots(
    num_nodes: usize,
    pivots: &[u32],
    num_anchor_pivots: usize,
    ctx: &'static str,
) -> CoreResult<Vec<u32>> {
    if num_nodes == 0 || pivots.is_empty() {
        return Err(CoreError::invalid_input(format!(
            "{ctx}: num_nodes and pivots must be non-empty"
        )));
    }
    if num_anchor_pivots == 0 {
        return Err(CoreError::invalid_input(format!(
            "{ctx}: num_anchor_pivots must be >= 1"
        )));
    }
    let h = pivots.len().min(num_anchor_pivots);
    let mut seen = vec![false; num_nodes];
    let mut sub_pivots = Vec::with_capacity(h);
    for (idx, &p) in pivots.iter().enumerate() {
        let pi = p as usize;
        if pi >= num_nodes {
            return Err(CoreError::index_out_of_bounds(pi, num_nodes, ctx));
        }
        if idx < h {
            if seen[pi] {
                return Err(CoreError::invalid_input(format!(
                    "{ctx}: duplicate pivot index {p}"
                )));
            }
            seen[pi] = true;
            sub_pivots.push(p);
        }
    }
    Ok(sub_pivots)
}

fn check_pivot_dist_len(
    num_nodes: usize,
    total_pivots: usize,
    h: usize,
    actual: usize,
    ctx: &'static str,
) -> CoreResult<()> {
    let min_expected = h
        .checked_mul(num_nodes)
        .ok_or_else(|| CoreError::invalid_input("pivot distance table size overflow"))?;
    let full_expected = total_pivots
        .checked_mul(num_nodes)
        .ok_or_else(|| CoreError::invalid_input("pivot distance table size overflow"))?;
    if actual != min_expected && actual != full_expected {
        return Err(CoreError::dimension_mismatch(full_expected, actual, ctx));
    }
    Ok(())
}

impl UnifiedMetricAnchor {
    fn from_hop_pivots_generic<D: HopAnchorDist>(
        num_nodes: usize,
        pivots: &[u32],
        piv_dists: &[D],
        num_anchor_pivots: usize,
        weighting: MetricAnchorWeighting,
        soft_eps: f64,
        ctx: &'static str,
    ) -> CoreResult<Self> {
        weighting.validate()?;
        if !soft_eps.is_finite() || soft_eps <= 0.0 {
            return Err(CoreError::invalid_input(
                "UnifiedMetricAnchor soft_eps must be finite and > 0.0",
            ));
        }
        let sub_pivots = validate_pivots(num_nodes, pivots, num_anchor_pivots, ctx)?;
        let h = sub_pivots.len();
        check_pivot_dist_len(num_nodes, pivots.len(), h, piv_dists.len(), ctx)?;

        let active_slice = &piv_dists[..h * num_nodes];
        let resolved = weighting.resolve_for_hop_dists(active_slice);
        let mut dists_f32 = vec![0.0_f32; h * num_nodes];
        let mut raw_weights = vec![0.0_f64; h * num_nodes];
        let mut active_cnt = 0usize;

        for (k, &p) in sub_pivots.iter().enumerate() {
            let pi = p as usize;
            let row_off = k * num_nodes;
            for v in 0..num_nodes {
                let idx = row_off + v;
                let d = active_slice[idx];
                if v == pi || d == D::ZERO || d == D::UNREACHABLE {
                    continue;
                }
                let df = d.to_f64();
                let w = resolved.eval_weight(df);
                if w > 0.0 && w.is_finite() {
                    dists_f32[idx] = df as f32;
                    raw_weights[idx] = w;
                    active_cnt += 1;
                }
            }
        }
        Ok(Self::finalize(
            num_nodes,
            sub_pivots,
            dists_f32,
            &raw_weights,
            soft_eps,
            active_cnt,
        ))
    }

    /// Builds a [`UnifiedMetricAnchor`] from `u32` integer shortest-path pivot distances
    /// (`u32::MAX` marks unreachable pairs).
    pub fn from_hop_pivots(
        num_nodes: usize,
        pivots: &[u32],
        piv_dists: &[u32],
        num_anchor_pivots: usize,
        weighting: MetricAnchorWeighting,
        soft_eps: f64,
    ) -> CoreResult<Self> {
        Self::from_hop_pivots_generic(
            num_nodes,
            pivots,
            piv_dists,
            num_anchor_pivots,
            weighting,
            soft_eps,
            "UnifiedMetricAnchor::from_hop_pivots",
        )
    }

    /// Builds a [`UnifiedMetricAnchor`] from `u16` integer shortest-path pivot distances
    /// (`u16::MAX` marks unreachable pairs).
    pub fn from_hop_pivots_u16(
        num_nodes: usize,
        pivots: &[u32],
        piv_dists: &[u16],
        num_anchor_pivots: usize,
        weighting: MetricAnchorWeighting,
        soft_eps: f64,
    ) -> CoreResult<Self> {
        Self::from_hop_pivots_generic(
            num_nodes,
            pivots,
            piv_dists,
            num_anchor_pivots,
            weighting,
            soft_eps,
            "UnifiedMetricAnchor::from_hop_pivots_u16",
        )
    }

    /// Builds a [`UnifiedMetricAnchor`] from `u8` integer shortest-path pivot distances
    /// (`u8::MAX` marks unreachable pairs).
    pub fn from_hop_pivots_u8(
        num_nodes: usize,
        pivots: &[u32],
        piv_dists: &[u8],
        num_anchor_pivots: usize,
        weighting: MetricAnchorWeighting,
        soft_eps: f64,
    ) -> CoreResult<Self> {
        Self::from_hop_pivots_generic(
            num_nodes,
            pivots,
            piv_dists,
            num_anchor_pivots,
            weighting,
            soft_eps,
            "UnifiedMetricAnchor::from_hop_pivots_u8",
        )
    }

    /// Builds a [`UnifiedMetricAnchor`] from floating-point shortest-path pivot distances
    /// (`f64::INFINITY` marks unreachable pairs; `NaN` and negative distances are rejected).
    pub fn from_f64_pivots(
        num_nodes: usize,
        pivots: &[u32],
        piv_dists: &[f64],
        num_anchor_pivots: usize,
        weighting: MetricAnchorWeighting,
        soft_eps: f64,
    ) -> CoreResult<Self> {
        weighting.validate()?;
        if !soft_eps.is_finite() || soft_eps <= 0.0 {
            return Err(CoreError::invalid_input(
                "UnifiedMetricAnchor soft_eps must be finite and > 0.0",
            ));
        }
        let sub_pivots = validate_pivots(
            num_nodes,
            pivots,
            num_anchor_pivots,
            "UnifiedMetricAnchor::from_f64_pivots",
        )?;
        let h = sub_pivots.len();
        check_pivot_dist_len(
            num_nodes,
            pivots.len(),
            h,
            piv_dists.len(),
            "UnifiedMetricAnchor::from_f64_pivots",
        )?;

        let active_slice = &piv_dists[..h * num_nodes];
        for &d in active_slice {
            if d.is_nan() {
                return Err(CoreError::non_finite(
                    "UnifiedMetricAnchor::from_f64_pivots",
                ));
            }
            if d < 0.0 {
                return Err(CoreError::invalid_input(format!(
                    "pivot distances must be >= 0.0, got {d}"
                )));
            }
        }

        let resolved = weighting.resolve_for_dists_f64(active_slice);
        let mut dists_f32 = vec![0.0_f32; h * num_nodes];
        let mut raw_weights = vec![0.0_f64; h * num_nodes];
        let mut active_cnt = 0usize;

        for (k, &p) in sub_pivots.iter().enumerate() {
            let pi = p as usize;
            let row_off = k * num_nodes;
            for v in 0..num_nodes {
                let idx = row_off + v;
                let df = active_slice[idx];
                if v == pi || !df.is_finite() || df <= 0.0 {
                    continue;
                }
                let d_f32 = df as f32;
                if !d_f32.is_finite() {
                    return Err(CoreError::numerical_breakdown(
                        "UnifiedMetricAnchor::from_f64_pivots: distance overflows f32",
                    ));
                }
                let w = resolved.eval_weight(df);
                if w > 0.0 && w.is_finite() {
                    dists_f32[idx] = d_f32;
                    raw_weights[idx] = w;
                    active_cnt += 1;
                }
            }
        }
        Ok(Self::finalize(
            num_nodes,
            sub_pivots,
            dists_f32,
            &raw_weights,
            soft_eps,
            active_cnt,
        ))
    }

    /// Builds a [`UnifiedMetricAnchor`] from a row-major `(num_nodes, dim)` continuous embedding
    /// (such as low-rank spectral / resistance-distance coordinates) using Euclidean distances
    /// to `pivots` clamped below at `min_dist`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_embedding_pivots(
        num_nodes: usize,
        dim: usize,
        embedding_row_major: &[f64],
        pivots: &[u32],
        num_anchor_pivots: usize,
        min_dist: f64,
        power: f64,
        soft_eps: f64,
    ) -> CoreResult<Self> {
        if dim == 0 {
            return Err(CoreError::invalid_input(
                "UnifiedMetricAnchor::from_embedding_pivots: dim must be >= 1",
            ));
        }
        if !min_dist.is_finite() || min_dist < 0.0 {
            return Err(CoreError::invalid_input(
                "UnifiedMetricAnchor::from_embedding_pivots: min_dist must be finite and >= 0.0",
            ));
        }
        if !power.is_finite() || power <= 0.0 {
            return Err(CoreError::invalid_input(
                "UnifiedMetricAnchor::from_embedding_pivots: power must be finite and > 0.0",
            ));
        }
        if !soft_eps.is_finite() || soft_eps <= 0.0 {
            return Err(CoreError::invalid_input(
                "UnifiedMetricAnchor::from_embedding_pivots: soft_eps must be finite and > 0.0",
            ));
        }
        let sub_pivots = validate_pivots(
            num_nodes,
            pivots,
            num_anchor_pivots,
            "UnifiedMetricAnchor::from_embedding_pivots",
        )?;
        let expected = num_nodes
            .checked_mul(dim)
            .ok_or_else(|| CoreError::invalid_input("embedding table size overflow"))?;
        if embedding_row_major.len() != expected {
            return Err(CoreError::dimension_mismatch(
                expected,
                embedding_row_major.len(),
                "UnifiedMetricAnchor::from_embedding_pivots",
            ));
        }
        if embedding_row_major.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::non_finite(
                "UnifiedMetricAnchor::from_embedding_pivots",
            ));
        }

        let h = sub_pivots.len();
        let mut dists_f32 = vec![0.0_f32; h * num_nodes];
        let mut raw_weights = vec![0.0_f64; h * num_nodes];
        let mut active_cnt = 0usize;
        let eps_d = min_dist.max(1e-4);

        for (k, &p) in sub_pivots.iter().enumerate() {
            let pi = p as usize;
            let prow = &embedding_row_major[pi * dim..(pi + 1) * dim];
            let row_off = k * num_nodes;
            for v in 0..num_nodes {
                if v == pi {
                    continue;
                }
                let vrow = &embedding_row_major[v * dim..(v + 1) * dim];
                let mut sq = 0.0_f64;
                for c in 0..dim {
                    let diff = vrow[c] - prow[c];
                    sq += diff * diff;
                }
                let df = sq.sqrt().max(eps_d);
                let d_f32 = df as f32;
                if !d_f32.is_finite() {
                    return Err(CoreError::numerical_breakdown(
                        "UnifiedMetricAnchor::from_embedding_pivots: distance overflows f32",
                    ));
                }
                let w = 1.0 / df.powf(power);
                if w.is_finite() && w > 0.0 {
                    let idx = row_off + v;
                    dists_f32[idx] = d_f32;
                    raw_weights[idx] = w;
                    active_cnt += 1;
                }
            }
        }
        Ok(Self::finalize(
            num_nodes,
            sub_pivots,
            dists_f32,
            &raw_weights,
            soft_eps,
            active_cnt,
        ))
    }

    fn finalize(
        num_nodes: usize,
        pivots: Vec<u32>,
        piv_dists_f32: Vec<f32>,
        raw_weights: &[f64],
        soft_eps: f64,
        active_cnt: usize,
    ) -> Self {
        let max_w = raw_weights.iter().copied().fold(0.0_f64, f64::max);
        let mut weights = vec![0.0_f32; raw_weights.len()];
        let mut sum_wd2 = 0.0_f64;
        if max_w > 0.0 {
            // Scale by `1 / max_w` before summing so weights spanning extreme magnitudes
            // normalize cleanly in `f64` before narrowing to `f32`.
            let inv_max = 1.0 / max_w;
            let scaled_total: f64 = raw_weights.iter().map(|&w| w * inv_max).sum();
            let inv_scaled_total = if scaled_total > 0.0 && scaled_total.is_finite() {
                1.0 / scaled_total
            } else {
                0.0
            };
            for ((dst, &rw), &df32) in weights
                .iter_mut()
                .zip(raw_weights.iter())
                .zip(piv_dists_f32.iter())
            {
                if rw > 0.0 {
                    let wn = (rw * inv_max) * inv_scaled_total;
                    *dst = wn as f32;
                    let df = df32 as f64;
                    let term = wn * df * df;
                    if term.is_finite() {
                        sum_wd2 += term;
                    }
                }
            }
        }
        let h = pivots.len();
        let active_fraction = (active_cnt as f64) / ((h * num_nodes).max(1) as f64);
        let active_csr =
            ActiveAnchorCsr::from_dense(num_nodes, &pivots, &piv_dists_f32, &weights, active_cnt);
        Self {
            num_nodes,
            pivots,
            piv_dists_f32,
            weights,
            active_csr,
            soft_eps,
            scale_alpha: 1.0,
            sum_wd2: sum_wd2.max(1e-12),
            active_fraction,
        }
    }

    /// Returns the number of vertices this metric anchor targets.
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    /// Returns the selected anchor pivot vertex indices.
    #[inline]
    pub fn pivots(&self) -> &[u32] {
        &self.pivots
    }

    /// Returns the flat pivot-major (`pivots.len() * num_nodes`) ideal distances (`<= 0.0` inactive).
    #[inline]
    pub fn pivot_distances(&self) -> &[f32] {
        &self.piv_dists_f32
    }

    /// Returns the flat pivot-major (`pivots.len() * num_nodes`) normalized anchor weights.
    #[inline]
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }

    /// Returns the softening constant $\epsilon > 0$.
    #[inline]
    pub fn soft_eps(&self) -> f64 {
        self.soft_eps
    }

    /// Returns the current dynamic least-squares scale $\alpha^*$.
    #[inline]
    pub fn scale_alpha(&self) -> f64 {
        self.scale_alpha
    }

    /// Returns the cached normalized denominator $\sum w d^2$.
    #[inline]
    pub fn sum_wd2(&self) -> f64 {
        self.sum_wd2
    }

    /// Returns the fraction of `(pivot, vertex)` pairs with positive active weight.
    #[inline]
    pub fn active_fraction(&self) -> f64 {
        self.active_fraction
    }
}

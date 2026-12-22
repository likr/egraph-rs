//! Report structures and target weight helpers for Grid-based Cluster Area Faithfulness (`G-CAF`).

/// Summary report returned by [`super::cluster_area_faithfulness`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Default)]
pub struct ClusterAreaReport {
    /// Overall Cluster Area Faithfulness score in `[0.0, 1.0]` (`CAF_norm`).
    pub caf: f64,
    /// Unnormalized Pareto-monotone Cluster Area Faithfulness $\sum_k s_k \min(p_k, q_k)$ in `[0.0, 1.0]`.
    pub caf_raw: f64,
    /// Footprint-weighted adjusted purity $\sum_k q_k P_k$ in `[0.0, 1.0]`.
    pub purity_adj: f64,
    /// Visual area proportion agreement $1 - \frac{1}{2} \sum_k |p_k - q_k|$ in `[0.0, 1.0]`.
    pub prop_vis: f64,
    /// Target-weighted density resolution $\sum_k p_k E_k$ in `[0.0, 1.0]`.
    pub res_density: f64,
    /// Target-weighted deconvolution resolution $\sum_k p_k D_k$ in `[0.0, 1.0]`.
    pub res_deconv: f64,
    /// Target-weighted combined resolution $\sum_k p_k R_k$ in `[0.0, 1.0]`.
    pub res_combined: f64,
    /// Footprint-weighted 8-connected spatial coherence $C_{\mathrm{coh}}$ over active occupied cells in `[0.0, 1.0]`.
    pub spatial_coherence: f64,
    /// Fraction of vertices inside the effective radial evaluation disk `effective_boundary_r95 * R95`.
    pub in_frac: f64,
    /// Effective radial evaluation boundary in units of $R_{95}$ (`0.0` for degenerate early exits).
    pub effective_boundary_r95: f64,
    /// Effective grid resolution $g_{\mathrm{eff}}$ in cells per $R_{95}$ (`0` for degenerate early exits).
    pub g_eff: usize,
    /// Number of unique community labels $K$.
    pub num_clusters: usize,
    /// Total number of vertices $N$.
    pub num_nodes: usize,
}

/// Detailed report including per-cluster diagnostics returned by
/// [`super::cluster_area_faithfulness_detail`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Default)]
pub struct ClusterAreaDetail {
    /// Aggregate summary metrics.
    pub report: ClusterAreaReport,
    /// Sorted unique original community IDs of length `K`.
    pub cluster_ids: Vec<u32>,
    /// Total vertex counts $n_k$ per cluster of length `K`.
    pub counts: Vec<usize>,
    /// Target cluster weights $p_k^{(\gamma)}$ summing to `1.0` (length `K`).
    pub p: Vec<f64>,
    /// Observed visible area shares $q_k = A_k^{\mathrm{vis}} / A_{\mathrm{tot}}$ (length `K`).
    pub q: Vec<f64>,
    /// Per-cluster adjusted spatial purity $P_k$ (length `K`).
    pub purity: Vec<f64>,
    /// Per-cluster combined resolution $R_k = \min(E_k, D_k)$ (length `K`).
    pub resolution: Vec<f64>,
    /// Per-cluster density resolution $E_k$ (length `K`).
    pub res_density: Vec<f64>,
    /// Per-cluster deconvolution resolution $D_k$ (length `K`).
    pub res_deconv: Vec<f64>,
    /// Per-cluster contribution to `caf` divided by $p_k$ (length `K`).
    pub caf_per_cluster: Vec<f64>,
    /// Per-cluster 8-connected spatial coherence over active occupied cells (length `K`).
    pub coherence: Vec<f64>,
}

#[inline]
pub(super) fn degenerate_detail(
    cluster_ids: Vec<u32>,
    counts: Vec<usize>,
    p: Vec<f64>,
    n: usize,
    include_detail: bool,
) -> ClusterAreaDetail {
    let k_count = cluster_ids.len();
    let report = ClusterAreaReport {
        num_clusters: k_count,
        num_nodes: n,
        ..ClusterAreaReport::default()
    };
    if !include_detail {
        return ClusterAreaDetail {
            report,
            ..ClusterAreaDetail::default()
        };
    }
    ClusterAreaDetail {
        report,
        cluster_ids,
        counts,
        p,
        q: vec![0.0; k_count],
        purity: vec![0.0; k_count],
        resolution: vec![0.0; k_count],
        res_density: vec![0.0; k_count],
        res_deconv: vec![0.0; k_count],
        caf_per_cluster: vec![0.0; k_count],
        coherence: vec![0.0; k_count],
    }
}

#[inline]
fn compute_stevens_weights(counts: &[usize], gamma: f64) -> Vec<f64> {
    let k_count = counts.len();
    if k_count == 0 {
        return Vec::new();
    }
    let max_c = counts.iter().copied().max().unwrap_or(1).max(1) as f64;
    let mut w_vec = Vec::with_capacity(k_count);
    let mut w_sum = 0.0_f64;
    for &c in counts {
        // Normalize by max_c before exponentiating so large gamma never overflows f64.
        let w = if (gamma - 1.0).abs() == 0.0 {
            (c as f64) / max_c
        } else {
            ((c as f64) / max_c).powf(gamma)
        };
        w_vec.push(w);
        w_sum += w;
    }
    if w_sum > 0.0 && w_sum.is_finite() {
        for w in &mut w_vec {
            *w = (*w / w_sum).clamp(0.0, 1.0);
        }
    }
    w_vec
}

#[inline]
fn apply_stevens_gamma(p_raw: &[f64], gamma: f64) -> Vec<f64> {
    let k_count = p_raw.len();
    if k_count == 0 {
        return Vec::new();
    }
    let max_p = p_raw.iter().copied().fold(0.0_f64, f64::max);
    if max_p <= 0.0 || !max_p.is_finite() {
        return vec![0.0; k_count];
    }
    let mut w_vec = Vec::with_capacity(k_count);
    let mut w_sum = 0.0_f64;
    for &pk in p_raw {
        let w = if (gamma - 1.0).abs() == 0.0 {
            pk / max_p
        } else {
            (pk / max_p).powf(gamma)
        };
        w_vec.push(w);
        w_sum += w;
    }
    if w_sum > 0.0 && w_sum.is_finite() {
        for w in &mut w_vec {
            *w = (*w / w_sum).clamp(0.0, 1.0);
        }
    }
    w_vec
}

pub(super) fn compute_target_weights(
    inv: &[u32],
    k_count: usize,
    stevens_gamma: f64,
    node_weights: Option<&[f64]>,
    cluster_weights: Option<&[f64]>,
) -> (Vec<usize>, Vec<f64>, bool) {
    let n = inv.len();
    let mut counts = vec![0usize; k_count];
    for &c in inv {
        counts[c as usize] += 1;
    }
    let n_f = n as f64;
    let has_custom_weights = node_weights.is_some() || cluster_weights.is_some();
    let p_raw: Vec<f64> = if let Some(nw) = node_weights {
        let mut raw_w = vec![0.0_f64; k_count];
        for i in 0..n {
            raw_w[inv[i] as usize] += nw[i];
        }
        let mut sum_raw: f64 = raw_w.iter().sum();
        if !sum_raw.is_finite() || sum_raw <= 0.0 {
            let max_nw = nw.iter().copied().fold(0.0_f64, f64::max);
            raw_w.fill(0.0);
            for i in 0..n {
                raw_w[inv[i] as usize] += nw[i] / max_nw;
            }
            sum_raw = raw_w.iter().sum();
        }
        raw_w
            .into_iter()
            .map(|w| (w / sum_raw).clamp(0.0, 1.0))
            .collect()
    } else if let Some(cw) = cluster_weights {
        let mut raw_w = cw.to_vec();
        let mut sum_raw: f64 = raw_w.iter().sum();
        if !sum_raw.is_finite() || sum_raw <= 0.0 {
            let max_cw = cw.iter().copied().fold(0.0_f64, f64::max);
            for (slot, &w) in raw_w.iter_mut().zip(cw.iter()) {
                *slot = w / max_cw;
            }
            sum_raw = raw_w.iter().sum();
        }
        raw_w
            .into_iter()
            .map(|w| (w / sum_raw).clamp(0.0, 1.0))
            .collect()
    } else {
        counts
            .iter()
            .map(|&c| ((c as f64) / n_f).clamp(0.0, 1.0))
            .collect()
    };

    let p = if (stevens_gamma - 1.0).abs() == 0.0 {
        p_raw
    } else if has_custom_weights {
        apply_stevens_gamma(&p_raw, stevens_gamma)
    } else {
        compute_stevens_weights(&counts, stevens_gamma)
    };

    (counts, p, has_custom_weights)
}

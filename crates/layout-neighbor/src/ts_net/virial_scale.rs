//! 1D Parseval virial global scale projection (`virial_scale_init_2d`) with
//! zero-scatter / zero-gather / zero-IFFT Newton optimization, trust-region cap
//! `s_max = 20.0`, and strict monotonic KL energy guard.

use egraph_core::{CoreError, CoreResult, Layout2d, LayoutStorage, Scalar};
use egraph_neighborhood::SparseProbabilities;
use egraph_spatial_fft::IbFftConfig;

use super::space::TsNetAffinityBacking;
use super::virial_scale_eval::solve_virial_scale_f64;

/// Configuration for 1D Parseval virial scale initialization.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VirialScaleInitConfig {
    /// Exaggeration factor $\alpha_e > 0$ used in the virial balance $\alpha_e V_P(sX) = V_Q(sX)$ (`1.0`).
    pub exag: f64,
    /// Lower trust-region scale cap (`0.25`).
    pub s_min: f64,
    /// Upper trust-region scale cap (`20.0`, preventing planar-grid runaway scale drift).
    pub s_max: f64,
    /// Maximum damped log-scale Newton iterations (`6`).
    pub max_iters: usize,
}

impl Default for VirialScaleInitConfig {
    fn default() -> Self {
        Self {
            exag: 1.0,
            s_min: 0.25,
            s_max: 20.0,
            max_iters: 6,
        }
    }
}

impl VirialScaleInitConfig {
    /// Creates a new [`VirialScaleInitConfig`] with default parameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the exaggeration multiplier $\alpha_e > 0$.
    pub fn with_exag(mut self, exag: f64) -> Self {
        self.exag = exag;
        self
    }

    /// Sets the lower trust-region scale cap `s_min > 0`.
    pub fn with_s_min(mut self, s_min: f64) -> Self {
        self.s_min = s_min;
        self
    }

    /// Sets the upper trust-region scale cap `s_max >= s_min`.
    pub fn with_s_max(mut self, s_max: f64) -> Self {
        self.s_max = s_max;
        self
    }

    /// Sets the maximum damped log-scale Newton iterations (`>= 1`).
    pub fn with_max_iters(mut self, max_iters: usize) -> Self {
        self.max_iters = max_iters;
        self
    }

    /// Validates all parameters upfront with fail-fast errors.
    pub fn validate(&self) -> CoreResult<()> {
        if !self.exag.is_finite() || self.exag <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "VirialScaleInitConfig::exag must be finite and > 0.0, got {}",
                self.exag
            )));
        }
        if !self.s_min.is_finite()
            || !self.s_max.is_finite()
            || self.s_min <= 0.0
            || self.s_max < self.s_min
        {
            return Err(CoreError::invalid_input(format!(
                "VirialScaleInitConfig requires 0 < s_min <= s_max, got [{}, {}]",
                self.s_min, self.s_max
            )));
        }
        if self.max_iters == 0 {
            return Err(CoreError::invalid_input(
                "VirialScaleInitConfig::max_iters must be >= 1",
            ));
        }
        Ok(())
    }
}

/// Summary report returned by [`virial_scale_init_2d`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VirialScaleInitReport {
    /// Applied scale factor (`1.0` when skipped or rejected by the monotonic KL guard).
    pub scale_factor: f64,
    /// Number of Parseval Newton steps executed.
    pub newton_steps: usize,
    /// Final attractive virial $V_P(s^* X)$.
    pub v_p_final: f64,
    /// Final repulsive virial $V_Q(s^* X)$.
    pub v_q_final: f64,
    /// KL objective before scaling.
    pub kl_before: f64,
    /// KL objective after scaling (`kl_before` when rejected).
    pub kl_after: f64,
    /// Whether the candidate scale factor lowered the KL objective and was applied.
    pub accepted: bool,
}

/// Projects `layout` onto the optimal isotropic global scale $s^* \in [s_{\min}, s_{\max}]$
/// solving $\alpha_e V_P(s X) = V_Q(s X)$ via zero-scatter / zero-gather / zero-IFFT Parseval
/// Newton iterations, accepting `s*` strictly when `KL(s* X) < KL(X)`.
pub fn virial_scale_init_2d(
    layout: &mut Layout2d<f64>,
    probs: &SparseProbabilities,
    ibfft_cfg: &IbFftConfig,
    cfg: &VirialScaleInitConfig,
) -> CoreResult<VirialScaleInitReport> {
    cfg.validate()?;
    ibfft_cfg.validate()?;
    LayoutStorage::validate_finite(layout)?;
    let n = probs.num_nodes();
    if layout.len() != n {
        return Err(CoreError::dimension_mismatch(
            n,
            layout.len(),
            "virial_scale_init_2d",
        ));
    }
    if n < 2 || probs.is_empty() {
        return Ok(VirialScaleInitReport {
            scale_factor: 1.0,
            newton_steps: 0,
            v_p_final: 0.0,
            v_q_final: 0.0,
            kl_before: 0.0,
            kl_after: 0.0,
            accepted: false,
        });
    }

    let nnz = probs.nnz();
    let indptr = probs.indptr();
    let indices = probs.indices();
    let values = probs.values();
    let mut r2_edges = Vec::with_capacity(nnz);
    let mut edge_weights = Vec::with_capacity(nnz);
    let xs = layout.x();
    let ys = layout.y();
    for i in 0..n {
        let xi = xs[i];
        let yi = ys[i];
        let start = indptr[i] as usize;
        let end = indptr[i + 1] as usize;
        for pos in start..end {
            let j = indices[pos] as usize;
            if j == i {
                continue;
            }
            let dx = xi - xs[j];
            let dy = yi - ys[j];
            r2_edges.push(dx * dx + dy * dy);
            edge_weights.push(values[pos]);
        }
    }

    let report = solve_virial_scale_f64(xs, ys, &r2_edges, &edge_weights, ibfft_cfg, cfg)?;
    if report.accepted {
        let s = report.scale_factor;
        let (xm, ym) = layout.xy_mut();
        for v in xm.iter_mut() {
            *v *= s;
        }
        for v in ym.iter_mut() {
            *v *= s;
        }
    }
    Ok(report)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn virial_scale_init_backing_2d<S: Scalar>(
    layout: &mut Layout2d<S>,
    backing: &TsNetAffinityBacking,
    active_w2: f64,
    active_use_coarse: bool,
    r1: &[f64],
    r2: &[f64],
    ibfft_cfg: &IbFftConfig,
    cfg: &VirialScaleInitConfig,
) -> CoreResult<VirialScaleInitReport> {
    cfg.validate()?;
    ibfft_cfg.validate()?;
    LayoutStorage::validate_finite(layout)?;
    let n = layout.len();
    let xs_f64: Vec<f64> = layout.x().iter().map(|&v| v.to_f64()).collect();
    let ys_f64: Vec<f64> = layout.y().iter().map(|&v| v.to_f64()).collect();

    let (r2_edges, edge_weights) = match backing {
        TsNetAffinityBacking::WeightedCsr {
            indptr,
            indices,
            p_vals,
        } => {
            let mut r2_e = Vec::with_capacity(indices.len());
            let mut w_e = Vec::with_capacity(indices.len());
            for i in 0..n {
                let start = indptr[i] as usize;
                let end = indptr[i + 1] as usize;
                for pos in start..end {
                    let j = indices[pos] as usize;
                    if j == i {
                        continue;
                    }
                    let dx = xs_f64[i] - xs_f64[j];
                    let dy = ys_f64[i] - ys_f64[j];
                    r2_e.push(dx * dx + dy * dy);
                    w_e.push(p_vals[pos]);
                }
            }
            (r2_e, w_e)
        }
        TsNetAffinityBacking::Factorized12Hop(aff) => {
            let deg_scale = aff.deg_scale();
            let has_deg = !deg_scale.is_empty();
            let cap = aff.num_undirected_1hop() + aff.num_undirected_2hop();
            let mut r2_e = Vec::with_capacity(cap);
            let mut w_e = Vec::with_capacity(cap);
            for (&u, &v) in aff.u1().iter().zip(aff.v1().iter()) {
                let ui = u as usize;
                let vi = v as usize;
                let dx = xs_f64[ui] - xs_f64[vi];
                let dy = ys_f64[ui] - ys_f64[vi];
                let mut p_uv = r1[ui] + r1[vi];
                if has_deg {
                    p_uv *= deg_scale[ui] * deg_scale[vi];
                }
                r2_e.push(dx * dx + dy * dy);
                w_e.push(2.0 * p_uv);
            }
            if active_w2 > 0.0 {
                let (u2, v2, w2h) = if active_use_coarse && let Some(split) = aff.coarse_2hop_len()
                {
                    (
                        &aff.u2()[..split],
                        &aff.v2()[..split],
                        aff.weights_2hop().map(|w| &w[..split]),
                    )
                } else {
                    (aff.u2(), aff.v2(), aff.weights_2hop())
                };
                for (e, (&u, &v)) in u2.iter().zip(v2.iter()).enumerate() {
                    let ui = u as usize;
                    let vi = v as usize;
                    let dx = xs_f64[ui] - xs_f64[vi];
                    let dy = ys_f64[ui] - ys_f64[vi];
                    let mut p_uv = r2[ui] + r2[vi];
                    if has_deg {
                        p_uv *= deg_scale[ui] * deg_scale[vi];
                    }
                    if let Some(w2h) = w2h {
                        p_uv *= w2h[e] as f64;
                    }
                    r2_e.push(dx * dx + dy * dy);
                    w_e.push(2.0 * p_uv);
                }
            }
            for &(e_idx, mult) in aff.bridge_boosts() {
                let e = e_idx as usize;
                let ui = aff.u1()[e] as usize;
                let vi = aff.v1()[e] as usize;
                let dx = xs_f64[ui] - xs_f64[vi];
                let dy = ys_f64[ui] - ys_f64[vi];
                let mut p_uv = r1[ui] + r1[vi];
                if has_deg {
                    p_uv *= deg_scale[ui] * deg_scale[vi];
                }
                r2_e.push(dx * dx + dy * dy);
                w_e.push(2.0 * (mult - 1.0) * p_uv);
            }
            (r2_e, w_e)
        }
    };

    let report =
        solve_virial_scale_f64(&xs_f64, &ys_f64, &r2_edges, &edge_weights, ibfft_cfg, cfg)?;
    if report.accepted {
        let s = report.scale_factor;
        let (xm, ym) = layout.xy_mut();
        for i in 0..n {
            let nx = S::from_f64(xs_f64[i] * s);
            let ny = S::from_f64(ys_f64[i] * s);
            if !nx.is_finite() || !ny.is_finite() {
                return Err(CoreError::numerical_breakdown(
                    "virial_scale_init_backing_2d produced non-finite coordinates",
                ));
            }
            xm[i] = nx;
            ym[i] = ny;
        }
    }
    Ok(report)
}

//! Scale-normalized $(b, \gamma)$ variational late-stage polish
//! ([`ScaleNormalizedPolishConfig`], [`run_scale_normalized_polish_2d`]) and
//! explicit caller-side `EVR2`-gated `RelativeLongRangeGated` Soft-BSM / $\gamma$ helpers.

use egraph_core::{CoreError, CoreResult, Layout2d, LayoutStorage};
use egraph_neighborhood::SparseProbabilities;
use egraph_spatial_fft::{
    FieldRepulsionKernel, FitField2d, FitFieldConfig, FitFieldOutput, IbFftConfig, IbFftGridPolicy,
    InterpolationOrder,
};

use super::metric_anchor::MetricAnchorWeighting;
use super::secant_precond::det_sum_slice_f64_seq;

pub(super) const RECOMMENDED_GRID_COMP_COEFF: f64 = 0.35;

/// Scale-Normalized $(b, \gamma)$ Variational Late-Stage Polish configuration:
///
/// $$\mathcal{F}_{b,\gamma}(X) = \frac{1}{b}\sum_{i \neq j} P_{ij}\ln(1 + r_{ij}^{2b})
///   + \frac{1}{\gamma}\ln \sum_{i \neq j} (1 + r_{ij}^2)^{-\gamma}, \qquad b \ge 1,\; \gamma \ge 1.$$
///
/// Scales the repulsive gradient by `1 / gamma` (rather than scaling attractive gradients by
/// `gamma`), preserving dual-asymptotic scale coercivity against both twin collapse and
/// planar-grid expansion.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScaleNormalizedPolishConfig {
    /// Final attractive exponent $b_{\mathrm{end}} \in [1.0, 4.0]$ (`1.5` default).
    pub attr_b: f64,
    /// Final generalized-Cauchy repulsion tail exponent $\gamma_{\mathrm{end}} \in [1.0, 4.0]$ (`1.5` default).
    pub gamma_end: f64,
    /// Fraction of total optimization iterations devoted to the late polish ramp in `(0, 1]` (`0.15`).
    pub polish_frac: f64,
}

impl Default for ScaleNormalizedPolishConfig {
    fn default() -> Self {
        Self {
            attr_b: 1.5,
            gamma_end: 1.5,
            polish_frac: 0.15,
        }
    }
}

impl ScaleNormalizedPolishConfig {
    /// Creates a new [`ScaleNormalizedPolishConfig`] with default parameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the final attractive exponent $b_{\mathrm{end}} \in [1.0, 4.0]$.
    pub fn with_attr_b(mut self, attr_b: f64) -> Self {
        self.attr_b = attr_b;
        self
    }

    /// Sets the final generalized-Cauchy repulsion tail exponent $\gamma_{\mathrm{end}} \in [1.0, 4.0]$.
    pub fn with_gamma_end(mut self, gamma_end: f64) -> Self {
        self.gamma_end = gamma_end;
        self
    }

    /// Sets the fraction of total optimization iterations devoted to the late polish ramp in `(0.0, 1.0]`.
    pub fn with_polish_frac(mut self, polish_frac: f64) -> Self {
        self.polish_frac = polish_frac;
        self
    }

    /// Validates all polish hyperparameters fail-fast.
    pub fn validate(&self) -> CoreResult<()> {
        if !self.attr_b.is_finite() || self.attr_b < 1.0 || self.attr_b > 4.0 {
            return Err(CoreError::invalid_input(format!(
                "ScaleNormalizedPolishConfig::attr_b must be finite in [1.0, 4.0], got {}",
                self.attr_b
            )));
        }
        if !self.gamma_end.is_finite() || self.gamma_end < 1.0 || self.gamma_end > 4.0 {
            return Err(CoreError::invalid_input(format!(
                "ScaleNormalizedPolishConfig::gamma_end must be finite in [1.0, 4.0], got {}",
                self.gamma_end
            )));
        }
        if !self.polish_frac.is_finite() || self.polish_frac <= 0.0 || self.polish_frac > 1.0 {
            return Err(CoreError::invalid_input(format!(
                "ScaleNormalizedPolishConfig::polish_frac must be finite in (0.0, 1.0], got {}",
                self.polish_frac
            )));
        }
        Ok(())
    }

    /// Evaluates `(b_t, gamma_t, lr_mult_t)` at normalized polish progress `frac in [0, 1]`,
    /// ramping $b: 1 \to b_{\mathrm{end}}$, $\gamma: 1 \to \gamma_{\mathrm{end}}$, and cosine
    /// cooling the learning-rate multiplier $1.0 \to 0.5$.
    #[inline]
    pub fn ramp_at(&self, frac: f64) -> (f64, f64, f64) {
        let f = frac.clamp(0.0, 1.0);
        let b_t = 1.0 + (self.attr_b - 1.0) * f;
        let gamma_t = 1.0 + (self.gamma_end - 1.0) * f;
        let lr_mult = 1.0 - 0.25 * (1.0 - (std::f64::consts::PI * f).cos());
        (b_t, gamma_t, lr_mult)
    }

    /// Resolves the number of polish steps for a solver with `total_iters` iterations.
    #[inline]
    pub fn resolve_polish_steps(&self, total_iters: usize) -> usize {
        if total_iters == 0 {
            return 0;
        }
        ((total_iters as f64) * self.polish_frac)
            .round()
            .clamp(1.0, total_iters as f64) as usize
    }

    /// Returns a `Cubic` [`IbFftConfig`] adapted for `gamma_end` (scaling `SpanScaled`
    /// `intervals` by $\sqrt{\gamma_{\mathrm{end}}}$ when $\gamma_{\mathrm{end}} > 1$).
    pub fn resolve_ibfft_config(&self, base_cfg: &IbFftConfig) -> IbFftConfig {
        let mut cfg = base_cfg.clone().with_order(InterpolationOrder::Cubic);
        if self.gamma_end > 1.0
            && let IbFftGridPolicy::SpanScaled {
                intervals,
                min_grid_dim,
                max_grid_dim,
            } = cfg.grid_policy
        {
            let scaled = ((intervals as f64) * self.gamma_end.sqrt())
                .round()
                .max(1.0) as usize;
            cfg.grid_policy = IbFftGridPolicy::SpanScaled {
                intervals: scaled,
                min_grid_dim: min_grid_dim.max(32),
                max_grid_dim: max_grid_dim.max(32),
            };
        } else if let IbFftGridPolicy::SpanScaled {
            intervals,
            min_grid_dim,
            max_grid_dim,
        } = cfg.grid_policy
        {
            cfg.grid_policy = IbFftGridPolicy::SpanScaled {
                intervals,
                min_grid_dim: min_grid_dim.max(32),
                max_grid_dim: max_grid_dim.max(32),
            };
        }
        cfg
    }
}

/// Evaluates the exact scale-normalized attractive kernel factor
/// $q_b(r^2) = r^{2b-2} / (1 + r^{2b})$ (`1 / (1 + r^2)` at `b == 1`, `0.0` at `r == 0, b > 1`).
#[inline]
pub fn scale_normalized_attr_factor(r2: f64, attr_b: f64) -> f64 {
    if !r2.is_finite() {
        return 0.0;
    }
    if (attr_b - 1.0).abs() <= 1e-12 {
        1.0 / (1.0 + r2)
    } else if r2 <= 1e-18 {
        0.0
    } else {
        let r2b = r2.powf(attr_b);
        if !r2b.is_finite() {
            1.0 / r2
        } else {
            (r2b / r2) / (1.0 + r2b)
        }
    }
}

/// Returns the repulsive diagonal curvature constant $c_{\mathrm{rep}}(\gamma)$ used for
/// joint attraction-repulsion preconditioning.
#[inline]
pub(super) fn c_rep_curvature_bound(kernel: FieldRepulsionKernel, screen_inv_sq: f64) -> f64 {
    match kernel {
        FieldRepulsionKernel::Cauchy => 4.5,
        FieldRepulsionKernel::GeneralizedCauchy { gamma } => {
            gamma * (2.0 * gamma + 1.0) * (2.0 * gamma + 1.0) / (gamma + 1.0)
        }
        FieldRepulsionKernel::ScreenedCauchy { .. } => {
            let s = screen_inv_sq.max(0.0);
            4.5 * (1.0 + s) + 8.0 * s.sqrt()
        }
        _ => 4.5,
    }
}

/// Runs deterministic single-threaded Scale-Normalized $(b, \gamma)$ Variational Late-Stage Polish
/// on `layout` in place, using [`FitField2d`] (`Cubic`) and deterministic fixed-chunk recentering.
pub fn run_scale_normalized_polish_2d(
    layout: &mut Layout2d<f64>,
    probs: &SparseProbabilities,
    base_lr: f64,
    polish_iters: usize,
    cfg: &ScaleNormalizedPolishConfig,
    base_ibfft_cfg: &IbFftConfig,
) -> CoreResult<()> {
    cfg.validate()?;
    base_ibfft_cfg.validate()?;
    LayoutStorage::validate_finite(layout)?;
    if !base_lr.is_finite() || base_lr <= 0.0 {
        return Err(CoreError::invalid_input(format!(
            "run_scale_normalized_polish_2d requires finite base_lr > 0, got {base_lr}"
        )));
    }
    let n = probs.num_nodes();
    if layout.len() != n {
        return Err(CoreError::dimension_mismatch(
            n,
            layout.len(),
            "run_scale_normalized_polish_2d",
        ));
    }
    if n < 2 || polish_iters == 0 {
        return Ok(());
    }

    let nf = n as f64;
    let indptr = probs.indptr();
    let indices = probs.indices();
    let values = probs.values();
    let mut row_sums = vec![0.0_f64; n];
    for i in 0..n {
        let s = indptr[i] as usize;
        let e = indptr[i + 1] as usize;
        let mut acc = 0.0_f64;
        for pos in s..e {
            if indices[pos] as usize != i {
                acc += values[pos];
            }
        }
        row_sums[i] = acc;
    }

    let ib_cfg = cfg.resolve_ibfft_config(base_ibfft_cfg);
    let mut field = FitField2d::<f64>::new(
        FitFieldConfig::default()
            .with_ibfft(ib_cfg)
            .with_compute_entropy(false),
    )?;
    let mut field_out = FitFieldOutput::<f64>::new();
    let mut vel_x = vec![0.0_f64; n];
    let mut vel_y = vec![0.0_f64; n];
    let mut attr_x = vec![0.0_f64; n];
    let mut attr_y = vec![0.0_f64; n];
    let mut next_x = vec![0.0_f64; n];
    let mut next_y = vec![0.0_f64; n];

    let denom = polish_iters.saturating_sub(1).max(1) as f64;
    for step in 0..polish_iters {
        let frac = (step as f64) / denom;
        let (b_t, gamma_t, lr_mult) = cfg.ramp_at(frac);
        let s_lr = base_lr * lr_mult;
        let kernel = if (gamma_t - 1.0).abs() <= 1e-12 {
            FieldRepulsionKernel::Cauchy
        } else {
            FieldRepulsionKernel::GeneralizedCauchy { gamma: gamma_t }
        };

        {
            let xs = layout.x();
            let ys = layout.y();
            for i in 0..n {
                let xi = xs[i];
                let yi = ys[i];
                let s = indptr[i] as usize;
                let e = indptr[i + 1] as usize;
                let mut ax = 0.0_f64;
                let mut ay = 0.0_f64;
                for pos in s..e {
                    let j = indices[pos] as usize;
                    if j == i {
                        continue;
                    }
                    let dx = xi - xs[j];
                    let dy = yi - ys[j];
                    let r2 = dx * dx + dy * dy;
                    let q = scale_normalized_attr_factor(r2, b_t);
                    let mult = values[pos] * q;
                    ax += mult * dx;
                    ay += mult * dy;
                }
                attr_x[i] = ax;
                attr_y[i] = ay;
            }
        }

        field.set_repulsion_kernel(kernel)?;
        field.evaluate(layout, &mut field_out)?;
        let h_max = field.grid_spec().map_or(1.0, |spec| spec.hx.max(spec.hy));
        let inv_gamma = 1.0 / gamma_t;
        let use_pq = gamma_t > 1.01;
        let c_rep = c_rep_curvature_bound(kernel, 0.0);
        let rep_coeff = (c_rep / 8.0)
            * (1.0 + RECOMMENDED_GRID_COMP_COEFF * gamma_t * h_max * h_max)
            * inv_gamma;

        {
            let xs = layout.x();
            let ys = layout.y();
            for i in 0..n {
                let gx = 4.0 * (attr_x[i] - inv_gamma * field_out.kl_repulsion_x[i]);
                let gy = 4.0 * (attr_y[i] - inv_gamma * field_out.kl_repulsion_y[i]);
                let lr_i = if use_pq {
                    let d_ii = (nf * row_sums[i] + rep_coeff).max(1.0);
                    s_lr / d_ii
                } else {
                    s_lr
                };
                let vx = (0.5 * vel_x[i] - lr_i * gx).clamp(-1e4, 1e4);
                let vy = (0.5 * vel_y[i] - lr_i * gy).clamp(-1e4, 1e4);
                vel_x[i] = vx;
                vel_y[i] = vy;
                let nx = xs[i] + vx;
                let ny = ys[i] + vy;
                next_x[i] = if nx.is_finite() { nx } else { xs[i] };
                next_y[i] = if ny.is_finite() { ny } else { ys[i] };
            }
        }
        let mx = det_sum_slice_f64_seq(&next_x) / nf;
        let my = det_sum_slice_f64_seq(&next_y) / nf;
        let (xm, ym) = layout.xy_mut();
        for i in 0..n {
            xm[i] = next_x[i] - mx;
            ym[i] = next_y[i] - my;
        }
    }
    Ok(())
}

/// Explicit caller-side `EVR2`-gated `RelativeLongRangeGated` Soft-BSM schedule.
///
/// Computed strictly at the application layer from `Evr2FormulaPolicy::GhostFreeSqrt`
/// without hidden solver auto-tuning.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Evr2GatedBsmSchedule {
    /// Clamped linear gate in `[0.0, 1.0]`.
    pub gate: f64,
    /// Stage 0 Soft-BSM weight.
    pub lambda_s1: f64,
    /// Stage 1 Soft-BSM weight.
    pub lambda_s2: f64,
    /// Stage 2 Soft-BSM weight.
    pub lambda_s3: f64,
    /// Associated [`MetricAnchorWeighting::RelativeLongRangeGated`] configuration.
    pub weighting: MetricAnchorWeighting,
}

/// Computes the canonical `EVR2`-gated `RelativeLongRangeGated` Soft-BSM schedule:
/// `gate = clamp((evr2_ghost_free - 0.30) / 0.45, 0.0, 1.0)`,
/// `(lambda_s1, lambda_s2, lambda_s3) = (0.25, 0.12, 0.06) * gate`,
/// `RelativeLongRangeGated { median_frac: 0.4, power: 1.0 }`.
pub fn evr2_gated_bsm_schedule(evr2_ghost_free: f64) -> CoreResult<Evr2GatedBsmSchedule> {
    evr2_gated_bsm_schedule_with_params(evr2_ghost_free, 0.30, 0.45, [0.25, 0.12, 0.06], 0.4, 1.0)
}

/// Parameterized caller-side `EVR2`-gated `RelativeLongRangeGated` Soft-BSM helper.
pub fn evr2_gated_bsm_schedule_with_params(
    evr2_ghost_free: f64,
    low_evr2: f64,
    span_evr2: f64,
    max_lambdas: [f64; 3],
    median_frac: f64,
    power: f64,
) -> CoreResult<Evr2GatedBsmSchedule> {
    if !evr2_ghost_free.is_finite() || !(0.0..=1.0).contains(&evr2_ghost_free) {
        return Err(CoreError::invalid_input(format!(
            "evr2_ghost_free must be finite in [0.0, 1.0], got {evr2_ghost_free}"
        )));
    }
    if !low_evr2.is_finite() || !span_evr2.is_finite() || span_evr2 <= 0.0 {
        return Err(CoreError::invalid_input(format!(
            "evr2 gate requires finite low_evr2 and span_evr2 > 0, got ({low_evr2}, {span_evr2})"
        )));
    }
    if max_lambdas.iter().any(|&v| !v.is_finite() || v < 0.0) {
        return Err(CoreError::invalid_input(
            "evr2_gated_bsm_schedule max_lambdas must be finite and >= 0",
        ));
    }
    if !median_frac.is_finite() || median_frac < 0.0 || !power.is_finite() || power <= 0.0 {
        return Err(CoreError::invalid_input(format!(
            "invalid RelativeLongRangeGated params median_frac={median_frac}, power={power}"
        )));
    }
    let gate = ((evr2_ghost_free - low_evr2) / span_evr2).clamp(0.0, 1.0);
    Ok(Evr2GatedBsmSchedule {
        gate,
        lambda_s1: max_lambdas[0] * gate,
        lambda_s2: max_lambdas[1] * gate,
        lambda_s3: max_lambdas[2] * gate,
        weighting: MetricAnchorWeighting::RelativeLongRangeGated { median_frac, power },
    })
}

/// Explicit caller-side `EVR2`-gated late-stage repulsion tail exponent $\gamma_{\mathrm{end}}$:
/// `1.0 + 0.60 * clamp((evr2_ghost_free - 0.35) / 0.35, 0.0, 1.0)`.
pub fn evr2_gamma_target(evr2_ghost_free: f64) -> CoreResult<f64> {
    if !evr2_ghost_free.is_finite() || !(0.0..=1.0).contains(&evr2_ghost_free) {
        return Err(CoreError::invalid_input(format!(
            "evr2_gamma_target requires finite evr2_ghost_free in [0.0, 1.0], got {evr2_ghost_free}"
        )));
    }
    let g = ((evr2_ghost_free - 0.35) / 0.35).clamp(0.0, 1.0);
    Ok(1.0 + 0.60 * g)
}

//! Optimal constrained Langevin continuation schedules for [`TsNetStage`](super::TsNetStage).
//!
//! Holds the stage learning rate and momentum constant on `[0, t_s]` before applying a
//! hyperbolic inverse-time decay `u(t) = u_max / (1 + h_ref * u_max * (t - t_s))` (with optional
//! linear momentum annealing) determined in closed form via the negative branch Lambert `W_{-1}`
//! function so the expansion integral constraint `int_0^T u(t) dt = I*` is satisfied.

use egraph_core::{CoreError, CoreResult};

use super::stage::TsNetStage;

/// Explicit per-stage learning-rate and momentum continuation schedule.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum StageContinuationPolicy {
    /// Preserves the constant stage learning rate (or `final_lr_floor` cosine decay on the
    /// final non-zero stage).
    #[default]
    Constant,
    /// Constrained Langevin plateau-plus-hyperbolic continuation: holds `(stage_lr, momentum)`
    /// over `[0, t_s]`, then decays `u(t) = u_max / (1 + curvature_ref * u_max * (t - t_s))`
    /// with optional linear momentum annealing to `end_momentum`.
    PlateauHyperbolic {
        /// Target effective expansion integral `I* = sum beta_k / (Lambda * (1 - mu_k))`
        /// (for example `2500.0 / 3.0`, matching canonical `[250, 250, 500]` Stage 2).
        target_expansion_integral: f64,
        /// Reference mode curvature `h_ref > 0.0` (for example `0.05`).
        curvature_ref: f64,
        /// Optional terminal momentum in `[0.0, 1.0)` annealed linearly over `(t_s, T - 1]`
        /// (`None` keeps stage momentum constant).
        end_momentum: Option<f64>,
    },
}

impl StageContinuationPolicy {
    /// Validates continuation policy parameters independent of `num_nodes` and `stage_lr`.
    pub fn validate(&self, stage_iterations: usize) -> CoreResult<()> {
        match *self {
            Self::Constant => Ok(()),
            Self::PlateauHyperbolic {
                target_expansion_integral,
                curvature_ref,
                end_momentum,
            } => {
                if stage_iterations == 0 {
                    return Err(CoreError::invalid_input(
                        "StageContinuationPolicy::PlateauHyperbolic requires stage iterations >= 1",
                    ));
                }
                if !target_expansion_integral.is_finite() || target_expansion_integral <= 0.0 {
                    return Err(CoreError::invalid_input(format!(
                        "PlateauHyperbolic target_expansion_integral must be finite and > 0.0, got {target_expansion_integral}"
                    )));
                }
                if !curvature_ref.is_finite() || curvature_ref <= 0.0 {
                    return Err(CoreError::invalid_input(format!(
                        "PlateauHyperbolic curvature_ref must be finite and > 0.0, got {curvature_ref}"
                    )));
                }
                if let Some(m1) = end_momentum
                    && (!m1.is_finite() || !(0.0..1.0).contains(&m1))
                {
                    return Err(CoreError::invalid_input(format!(
                        "PlateauHyperbolic end_momentum must be finite and in [0.0, 1.0), got {m1}"
                    )));
                }
                Ok(())
            }
        }
    }
}

/// Precomputed plateau-plus-hyperbolic schedule parameters for a single optimization stage.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct PlateauHyperbolicSchedule {
    iterations: usize,
    stage_lr: f64,
    u_max: f64,
    curvature_ref: f64,
    plateau_end: f64,
    unconstrained_t0: Option<f64>,
    tail_param_x: f64,
    final_rate_fraction: f64,
    start_momentum: f64,
    end_momentum: f64,
    anneal_momentum: bool,
}

#[inline]
fn x_minus_ln1p(x: f64) -> f64 {
    if x < 0.25 {
        // Exact alternating series x^2 * sum_{m=0}^inf (-1)^m * x^m / (m + 2) avoids cancellation.
        let mut term = 1.0_f64;
        let mut sum = 0.0_f64;
        for m in 0..28u32 {
            sum += term / ((m + 2) as f64);
            term *= -x;
        }
        x * x * sum
    } else {
        x - x.ln_1p()
    }
}

/// Computes `x = -1 - W_{-1}(-exp(-1 - gap)) > 0`, the unique positive root of
/// `x - ln(1 + x) = gap` for `gap > 0`, avoiding exponential underflow for large `gap`.
pub(super) fn solve_lambert_wm1_gap(gap: f64) -> CoreResult<f64> {
    if !gap.is_finite() || gap <= 0.0 {
        return Err(CoreError::invalid_input(format!(
            "Lambert W_-1 gap must be finite and > 0.0, got {gap}"
        )));
    }
    let mut lo = (2.0 * gap).sqrt();
    while lo > 0.0 && x_minus_ln1p(lo) > gap {
        lo *= 0.5;
    }
    let mut hi = gap + gap.ln_1p() + 2.0;
    while x_minus_ln1p(hi) < gap {
        hi *= 2.0;
        if !hi.is_finite() {
            return Err(CoreError::numerical_breakdown(
                "Lambert W_-1 upper bracket overflowed",
            ));
        }
    }
    let mut x = (gap + gap.ln_1p()).clamp(lo, hi);
    for _ in 0..64 {
        let f = x_minus_ln1p(x) - gap;
        if f == 0.0 {
            return Ok(x);
        }
        if f < 0.0 {
            lo = lo.max(x);
        } else {
            hi = hi.min(x);
        }
        let fp = x / (1.0 + x);
        let cand = if fp > 0.0 {
            x - f / fp
        } else {
            0.5 * (lo + hi)
        };
        let next = if cand > lo && cand < hi {
            cand
        } else {
            0.5 * (lo + hi)
        };
        if (next - x).abs() <= 1e-15 * next.max(1e-15) || hi - lo <= 1e-15 * next.max(1e-15) {
            return Ok(next);
        }
        x = next;
    }
    Ok(x)
}

impl PlateauHyperbolicSchedule {
    /// Solves the exact closed-form plateau-plus-hyperbolic continuation schedule for `stage`.
    ///
    /// Fails fast if parameters are invalid, non-finite, or infeasible (`I* >= u_max * T`).
    #[allow(clippy::too_many_arguments)]
    pub fn solve(
        iterations: usize,
        stage_lr: f64,
        num_nodes: usize,
        lambda_sum: f64,
        start_momentum: f64,
        target_expansion_integral: f64,
        curvature_ref: f64,
        end_momentum: Option<f64>,
    ) -> CoreResult<Self> {
        StageContinuationPolicy::PlateauHyperbolic {
            target_expansion_integral,
            curvature_ref,
            end_momentum,
        }
        .validate(iterations)?;
        if num_nodes == 0 {
            return Err(CoreError::invalid_input(
                "PlateauHyperbolicSchedule requires num_nodes >= 1",
            ));
        }
        if !stage_lr.is_finite() || stage_lr <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "PlateauHyperbolic stage_lr must be finite and > 0.0, got {stage_lr}"
            )));
        }
        if !lambda_sum.is_finite() || lambda_sum <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "PlateauHyperbolic lambda_sum must be finite and > 0.0, got {lambda_sum}"
            )));
        }
        if !start_momentum.is_finite() || !(0.0..1.0).contains(&start_momentum) {
            return Err(CoreError::invalid_input(format!(
                "PlateauHyperbolic start_momentum must be finite and in [0.0, 1.0), got {start_momentum}"
            )));
        }

        let n_f64 = num_nodes as f64;
        let t_f = iterations as f64;
        let beta_0 = stage_lr / n_f64;
        let u_max = beta_0 / (lambda_sum * (1.0 - start_momentum));
        let max_integral = u_max * t_f;
        if !u_max.is_finite() || !max_integral.is_finite() || u_max <= 0.0 {
            return Err(CoreError::numerical_breakdown(
                "PlateauHyperbolic produced non-finite u_max or maximum expansion integral",
            ));
        }
        if target_expansion_integral >= max_integral * (1.0 - 1e-12) {
            return Err(CoreError::invalid_input(format!(
                "PlateauHyperbolic target_expansion_integral ({target_expansion_integral}) must be strictly less than u_max * iterations ({max_integral})"
            )));
        }

        let c = curvature_ref * u_max;
        let ct = c * t_f;
        let hi_val = curvature_ref * target_expansion_integral;
        if !c.is_finite() || !ct.is_finite() || !hi_val.is_finite() {
            return Err(CoreError::numerical_breakdown(
                "PlateauHyperbolic curvature product overflowed f64",
            ));
        }

        let (plateau_end, unconstrained_t0, tail_param_x, final_rate_fraction) = if hi_val
            <= ct.ln_1p()
        {
            let denom = hi_val.exp_m1();
            if !denom.is_finite() || denom <= 0.0 {
                return Err(CoreError::numerical_breakdown(
                    "PlateauHyperbolic unconstrained regime denominator is invalid",
                ));
            }
            let t0 = t_f / denom;
            let x = denom;
            let f_star = (-hi_val).exp();
            (0.0, Some(t0), x, f_star)
        } else {
            let gap = ct - hi_val;
            let x = solve_lambert_wm1_gap(gap)?;
            let t_s = t_f - x / c;
            if !t_s.is_finite() || t_s < 0.0 || t_s >= t_f {
                return Err(CoreError::numerical_breakdown(format!(
                    "PlateauHyperbolic solved invalid plateau endpoint t_s={t_s} for iterations={iterations}"
                )));
            }
            let f_star = 1.0 / (1.0 + x);
            (t_s, None, x, f_star)
        };

        let (mu1, anneal_momentum) = match end_momentum {
            Some(m1) => (m1, true),
            None => (start_momentum, false),
        };

        Ok(Self {
            iterations,
            stage_lr,
            u_max,
            curvature_ref,
            plateau_end,
            unconstrained_t0,
            tail_param_x,
            final_rate_fraction,
            start_momentum,
            end_momentum: mu1,
            anneal_momentum,
        })
    }

    /// Returns the number of iterations in the stage.
    #[inline]
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// Returns the peak effective rate `u_max = (stage_lr / N) / (lambda_sum * (1 - mu_0))`.
    #[inline]
    pub fn max_effective_rate(&self) -> f64 {
        self.u_max
    }

    /// Returns the continuous plateau endpoint `t_s in [0, T)`.
    #[inline]
    pub fn plateau_end(&self) -> f64 {
        self.plateau_end
    }

    /// Returns the Lambert parameter `x = -1 - W_{-1}(-exp(-1 - (c*T - h*I*)))`
    /// (or `expm1(h*I*)` in the unconstrained regime).
    #[inline]
    pub fn tail_param_x(&self) -> f64 {
        self.tail_param_x
    }

    /// Returns the terminal rate ratio `u(T) / u(0) = 1 / (1 + x)`.
    #[inline]
    pub fn final_rate_fraction(&self) -> f64 {
        self.final_rate_fraction
    }

    /// Returns the continuous effective step rate `u(step)` at 0-based stage iteration `step`.
    #[inline]
    pub fn rate_at(&self, step: usize) -> f64 {
        let k = step as f64;
        if let Some(t0) = self.unconstrained_t0 {
            return 1.0 / (self.curvature_ref * (k + t0));
        }
        if k <= self.plateau_end {
            self.u_max
        } else {
            let dt = k - self.plateau_end;
            self.u_max / (1.0 + self.curvature_ref * self.u_max * dt)
        }
    }

    /// Returns the momentum `mu(step)` at 0-based stage iteration `step`.
    #[inline]
    pub fn momentum_at(&self, step: usize) -> f64 {
        if !self.anneal_momentum {
            return self.start_momentum;
        }
        let k = step as f64;
        if k <= self.plateau_end {
            return self.start_momentum;
        }
        let t_last = self.iterations.saturating_sub(1) as f64;
        if t_last <= self.plateau_end {
            return self.end_momentum;
        }
        let frac = ((k - self.plateau_end) / (t_last - self.plateau_end)).clamp(0.0, 1.0);
        self.start_momentum + (self.end_momentum - self.start_momentum) * frac
    }

    /// Returns `(effective_lr, momentum)` at 0-based stage iteration `step`, applying
    /// `effective_lr(k) = u(k) * N * lambda_sum * (1 - mu(k))`.
    #[inline]
    pub fn effective_lr_and_momentum(
        &self,
        step: usize,
        num_nodes: usize,
        lambda_sum: f64,
    ) -> (f64, f64) {
        let k = step as f64;
        if self.unconstrained_t0.is_none() && k <= self.plateau_end {
            return (self.stage_lr, self.start_momentum);
        }
        let u_k = self.rate_at(step);
        let mu_k = self.momentum_at(step);
        let eff_lr = u_k * (num_nodes as f64) * lambda_sum * (1.0 - mu_k);
        (eff_lr, mu_k)
    }

    /// Returns the exact discrete Riemann sum `sum_{k=0}^{T-1} u(k)`.
    pub fn discrete_expansion_integral(&self) -> f64 {
        (0..self.iterations).map(|k| self.rate_at(k)).sum()
    }
}

/// Resolves the [`PlateauHyperbolicSchedule`] for `stage` if `stage.continuation` requests it.
pub(super) fn resolve_stage_continuation(
    stage: &TsNetStage,
    num_nodes: usize,
    stage_lr: f64,
    default_momentum: f64,
    min_lambda_sum: f64,
) -> CoreResult<Option<PlateauHyperbolicSchedule>> {
    match stage.continuation {
        StageContinuationPolicy::Constant => Ok(None),
        StageContinuationPolicy::PlateauHyperbolic {
            target_expansion_integral,
            curvature_ref,
            end_momentum,
        } => {
            let lambda_sum =
                (stage.lambda_kl + stage.lambda_c + stage.lambda_r).max(min_lambda_sum);
            let start_momentum = stage.momentum.unwrap_or(default_momentum);
            let sched = PlateauHyperbolicSchedule::solve(
                stage.iterations,
                stage_lr,
                num_nodes,
                lambda_sum,
                start_momentum,
                target_expansion_integral,
                curvature_ref,
                end_momentum,
            )?;
            Ok(Some(sched))
        }
    }
}

/// Validates config-level continuation compatibility (prevents double decay and stage-0 warmup
/// interference with the expansion integral constraint).
pub(super) fn validate_continuation_config(
    final_lr_floor: f64,
    lr_warmup_steps: usize,
    stages: &[TsNetStage],
) -> CoreResult<()> {
    let any_ph = stages.iter().any(|s| {
        matches!(
            s.continuation,
            StageContinuationPolicy::PlateauHyperbolic { .. }
        )
    });
    if any_ph && final_lr_floor < 1.0 {
        return Err(CoreError::invalid_input(format!(
            "StageContinuationPolicy::PlateauHyperbolic requires final_lr_floor == 1.0 to prevent double decay, got {final_lr_floor}"
        )));
    }
    if lr_warmup_steps > 0
        && let Some(first) = stages.first()
        && matches!(
            first.continuation,
            StageContinuationPolicy::PlateauHyperbolic { .. }
        )
    {
        return Err(CoreError::invalid_input(
            "StageContinuationPolicy::PlateauHyperbolic on stage 0 cannot be combined with lr_warmup_steps > 0",
        ));
    }
    Ok(())
}

/// Validates feasibility (`I* < u_max * T`) for every stage continuation once `num_nodes` is known.
pub(super) fn validate_solver_continuations(
    num_nodes: usize,
    base_lr: f64,
    default_momentum: f64,
    min_lambda_sum: f64,
    stages: &[TsNetStage],
) -> CoreResult<()> {
    if num_nodes == 0 {
        return Ok(());
    }
    for stage in stages {
        let stage_lr = stage.learning_rate.unwrap_or(base_lr);
        let _ = resolve_stage_continuation(
            stage,
            num_nodes,
            stage_lr,
            default_momentum,
            min_lambda_sum,
        )?;
    }
    Ok(())
}

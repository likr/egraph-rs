use egraph_core::{CoreError, CoreResult, Scalar};
use egraph_neighborhood::Hop2Budget;
use egraph_spatial_fft::FieldRepulsionKernel;

pub use super::continuation::StageContinuationPolicy;
use super::repulsion_fft::{
    amari_renyi_escort_exponents, amari_screen_inv_sq_2d, eval_amari_kernel_terms,
};
pub use super::virial_jump::VirialScaleJumpPolicy;

/// Hyperparameters governing a single optimization stage of [`TsNetSolver`](super::TsNetSolver).
///
/// Every parameter is strictly explicit: when `learning_rate` is `None`, the stage uses
/// `TsNetConfig::learning_rate` verbatim with zero hidden runtime clamping.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct TsNetStage {
    /// Number of gradient descent iterations in this stage (`default: 250`).
    pub iterations: usize,
    /// Early exaggeration multiplier applied to high-dimensional probabilities $P_{ij}$ (`default: 1.0`).
    pub exaggeration: f64,
    /// Weight of the KL divergence gradient term (`default: 1.0`).
    pub lambda_kl: f64,
    /// Weight of the quadratic origin-compression gradient term (`default: 0.0`).
    pub lambda_c: f64,
    /// Weight of the repulsive entropy gradient term (`default: 0.0`).
    pub lambda_r: f64,
    /// Weight of the persistent scale-aligned metric skeleton anchor term (`default: 0.0`).
    pub lambda_metric: f64,
    /// Pseudo-Huber coercive 1-hop attraction weight (`0.0` disables, `default: 0.0`).
    pub coercive_1hop: f64,
    /// Harmonic / slack-tether linear 1-hop spring weight (`0.0` disables, `default: 0.0`).
    pub spring_1hop: f64,
    /// Optional slack-tether deadzone radius $r_0 \ge 0$ for `spring_1hop` (`default: 0.0`).
    pub spring_deadzone: f64,
    /// Optional per-stage explicit learning rate override (`None` inherits `TsNetConfig::learning_rate` verbatim).
    pub learning_rate: Option<f64>,
    /// Optional per-stage momentum override in `[0.0, 1.0)` (`None` inherits `TsNetConfig::momentum`).
    pub momentum: Option<f64>,
    /// Whether this stage uses the coarse 2-hop subset when `coarse_max_2hop_per_node` is set
    /// (`default: false`).
    pub use_coarse_2hop: bool,
    /// Optional per-stage 2-hop affinity weight override $w_2 \ge 0.0$ for factorized
    /// row-normalized 1+2-hop solvers (`None` inherits the base affinity `w2`).
    pub w2: Option<f64>,
    /// Optional per-stage [`Hop2Budget`] override for factorized row-normalized 1+2-hop solvers
    /// (`None` inherits the base affinity `hop2_budget`).
    pub hop2_budget: Option<Hop2Budget>,
    /// Optional 0-FFT analytical virial scale-jump policy applied upon entering this stage
    /// (`VirialScaleJumpPolicy::None` by default; requires `lambda_c > 0.0`).
    pub virial_scale_jump: VirialScaleJumpPolicy,
    /// Optional per-stage learning-rate and momentum continuation schedule
    /// ([`StageContinuationPolicy::Constant`] by default).
    pub continuation: StageContinuationPolicy,
}

impl Default for TsNetStage {
    fn default() -> Self {
        Self {
            iterations: 250,
            exaggeration: 1.0,
            lambda_kl: 1.0,
            lambda_c: 0.0,
            lambda_r: 0.0,
            lambda_metric: 0.0,
            coercive_1hop: 0.0,
            spring_1hop: 0.0,
            spring_deadzone: 0.0,
            learning_rate: None,
            momentum: None,
            use_coarse_2hop: false,
            w2: None,
            hop2_budget: None,
            virial_scale_jump: VirialScaleJumpPolicy::None,
            continuation: StageContinuationPolicy::Constant,
        }
    }
}

impl TsNetStage {
    /// Creates a new [`TsNetStage`] initialized with default values.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the number of gradient descent iterations in this stage.
    pub fn with_iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    /// Sets the early exaggeration multiplier applied to high-dimensional probabilities $P_{ij}$.
    pub fn with_exaggeration(mut self, exaggeration: f64) -> Self {
        self.exaggeration = exaggeration;
        self
    }

    /// Sets the weight `lambda_kl` of the KL divergence gradient term.
    pub fn with_lambda_kl(mut self, lambda_kl: f64) -> Self {
        self.lambda_kl = lambda_kl;
        self
    }

    /// Sets the weight `lambda_c` of the origin-compression gradient term.
    pub fn with_lambda_c(mut self, lambda_c: f64) -> Self {
        self.lambda_c = lambda_c;
        self
    }

    /// Sets the weight `lambda_r` of the repulsive entropy gradient term.
    pub fn with_lambda_r(mut self, lambda_r: f64) -> Self {
        self.lambda_r = lambda_r;
        self
    }

    /// Sets the weight `lambda_metric` of the persistent scale-aligned metric skeleton term.
    pub fn with_lambda_metric(mut self, lambda_metric: f64) -> Self {
        self.lambda_metric = lambda_metric;
        self
    }

    /// Sets the Pseudo-Huber coercive 1-hop attraction weight `coercive_1hop`.
    pub fn with_coercive_1hop(mut self, coercive_1hop: f64) -> Self {
        self.coercive_1hop = coercive_1hop;
        self
    }

    /// Sets the harmonic / slack-tether linear 1-hop spring weight `spring_1hop`.
    pub fn with_spring_1hop(mut self, spring_1hop: f64) -> Self {
        self.spring_1hop = spring_1hop;
        self
    }

    /// Sets the slack-tether deadzone radius $r_0 \ge 0$ for `spring_1hop`.
    pub fn with_spring_deadzone(mut self, spring_deadzone: f64) -> Self {
        self.spring_deadzone = spring_deadzone;
        self
    }

    /// Sets an optional explicit per-stage learning rate (`> 0.0`).
    pub fn with_learning_rate(mut self, learning_rate: Option<f64>) -> Self {
        self.learning_rate = learning_rate;
        self
    }

    /// Returns the optional explicit per-stage learning rate override.
    #[inline]
    pub fn learning_rate(&self) -> Option<f64> {
        self.learning_rate
    }

    /// Sets an optional per-stage momentum override in `[0.0, 1.0)`.
    pub fn with_momentum(mut self, momentum: Option<f64>) -> Self {
        self.momentum = momentum;
        self
    }

    /// Returns the optional per-stage momentum override.
    #[inline]
    pub fn momentum(&self) -> Option<f64> {
        self.momentum
    }

    /// Sets whether this stage uses the coarse 2-hop subset when `coarse_max_2hop_per_node` is configured.
    pub fn with_coarse_2hop(mut self, use_coarse: bool) -> Self {
        self.use_coarse_2hop = use_coarse;
        self
    }

    /// Returns whether this stage uses the coarse 2-hop subset.
    #[inline]
    pub fn use_coarse_2hop(&self) -> bool {
        self.use_coarse_2hop
    }

    /// Sets an optional per-stage 2-hop affinity weight override `w2 >= 0.0`.
    pub fn with_w2(mut self, w2: Option<f64>) -> Self {
        self.w2 = w2;
        self
    }

    /// Returns the optional per-stage 2-hop affinity weight override.
    #[inline]
    pub fn w2(&self) -> Option<f64> {
        self.w2
    }

    /// Sets an optional per-stage [`Hop2Budget`] override.
    pub fn with_hop2_budget(mut self, hop2_budget: Option<Hop2Budget>) -> Self {
        self.hop2_budget = hop2_budget;
        self
    }

    /// Returns the optional per-stage [`Hop2Budget`] override.
    #[inline]
    pub fn hop2_budget(&self) -> Option<Hop2Budget> {
        self.hop2_budget
    }

    /// Sets the optional 0-FFT analytical virial scale-jump policy executed on stage entry.
    pub fn with_virial_scale_jump(mut self, policy: VirialScaleJumpPolicy) -> Self {
        self.virial_scale_jump = policy;
        self
    }

    /// Returns the stage-entry virial scale-jump policy.
    #[inline]
    pub fn virial_scale_jump(&self) -> VirialScaleJumpPolicy {
        self.virial_scale_jump
    }

    /// Sets the per-stage learning-rate and momentum continuation schedule.
    pub fn with_continuation(mut self, continuation: StageContinuationPolicy) -> Self {
        self.continuation = continuation;
        self
    }

    /// Returns the per-stage learning-rate and momentum continuation schedule.
    #[inline]
    pub fn continuation(&self) -> StageContinuationPolicy {
        self.continuation
    }

    /// Validates stage weights, exaggeration multiplier, and optional per-stage overrides.
    pub fn validate(&self) -> CoreResult<()> {
        if !self.exaggeration.is_finite() || self.exaggeration < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "stage exaggeration must be finite and >= 0.0, got {}",
                self.exaggeration
            )));
        }
        for (name, val) in [
            ("lambda_kl", self.lambda_kl),
            ("lambda_c", self.lambda_c),
            ("lambda_r", self.lambda_r),
            ("lambda_metric", self.lambda_metric),
            ("coercive_1hop", self.coercive_1hop),
            ("spring_1hop", self.spring_1hop),
            ("spring_deadzone", self.spring_deadzone),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(CoreError::invalid_input(format!(
                    "stage {name} must be finite and >= 0.0, got {val}"
                )));
            }
        }
        if let Some(lr) = self.learning_rate
            && (!lr.is_finite() || lr <= 0.0)
        {
            return Err(CoreError::invalid_input(format!(
                "stage learning_rate must be finite and > 0.0, got {lr}"
            )));
        }
        if let Some(m) = self.momentum
            && (!m.is_finite() || m < 0.0 || m >= 1.0)
        {
            return Err(CoreError::invalid_input(format!(
                "stage momentum must be finite and in [0.0, 1.0), got {m}"
            )));
        }
        if let Some(w2) = self.w2 {
            if !w2.is_finite() {
                return Err(CoreError::non_finite("TsNetStage::w2"));
            }
            if w2 < 0.0 {
                return Err(CoreError::invalid_input(format!(
                    "stage w2 must be >= 0.0, got {w2}"
                )));
            }
        }
        if let Some(budget) = self.hop2_budget {
            budget.validate()?;
        }
        self.virial_scale_jump.validate()?;
        if !matches!(self.virial_scale_jump, VirialScaleJumpPolicy::None) && self.lambda_c == 0.0 {
            return Err(CoreError::invalid_input(
                "TsNetStage virial_scale_jump requires lambda_c > 0.0",
            ));
        }
        self.continuation.validate(self.iterations)?;
        Ok(())
    }
}

/// Pure application-side helper computing linear node-scaled learning rate
/// $\max(\mathrm{min\_lr}, N / \mathrm{divisor})$.
///
/// Never invoked automatically by [`TsNetSolver`](super::TsNetSolver); call explicitly when
/// building a [`TsNetConfig`](super::TsNetConfig) or use explicit presets such as
/// [`TsNetConfig::rn_tsnet`](super::TsNetConfig::rn_tsnet).
#[inline]
pub fn tsnet_linear_lr(num_nodes: usize, divisor: f64, min_lr: f64) -> f64 {
    min_lr.max((num_nodes as f64) / divisor)
}

/// Pure application-side helper computing a quadratic-compression and small-graph stability-capped
/// learning rate for `stage`.
///
/// Never invoked automatically by [`TsNetSolver`](super::TsNetSolver); applications and explicit
/// presets may apply it when constructing stage schedules so the exact executed learning rate is
/// visible and tunable on every [`TsNetStage`].
#[inline]
pub fn tsnet_stability_capped_stage_lr(
    stage: &TsNetStage,
    num_nodes: usize,
    base_lr: f64,
    default_momentum: f64,
    min_lambda_sum: f64,
) -> f64 {
    let eff_mom = stage.momentum.unwrap_or(default_momentum);
    let n_f64 = (num_nodes.max(1)) as f64;
    let lambda_sum = (stage.lambda_kl + stage.lambda_c + stage.lambda_r).max(min_lambda_sum);
    let mut stage_lr = if stage.lambda_c > 0.0 {
        let max_stable_lr = (1.0 + eff_mom) * 0.85 * lambda_sum * n_f64 / stage.lambda_c;
        base_lr.min(max_stable_lr)
    } else {
        base_lr
    };
    if stage.lambda_c == 0.0 || num_nodes < 100 || stage.lambda_r > 0.0 {
        stage_lr = stage_lr.min(2.0 * n_f64);
    }
    stage_lr
}

/// Pure application-side helper intersecting [`tsnet_stability_capped_stage_lr`] with the
/// pairwise-Gershgorin Jury stability ceiling accounting for `stage.exaggeration` and
/// `stage.lambda_kl`:
/// $0.85 (1 + \mu) \Lambda N / (4 \alpha \lambda_{\mathrm{KL}} + 0.5 \lambda_c)$.
///
/// Never invoked automatically by [`TsNetSolver`](super::TsNetSolver); call explicitly via
/// [`TsNetConfig::with_exaggeration_capped_lrs`](super::TsNetConfig::with_exaggeration_capped_lrs)
/// or directly when constructing stage schedules.
#[inline]
pub fn tsnet_stability_capped_stage_lr_with_exaggeration(
    stage: &TsNetStage,
    num_nodes: usize,
    base_lr: f64,
    default_momentum: f64,
    min_lambda_sum: f64,
) -> f64 {
    let mut stage_lr = tsnet_stability_capped_stage_lr(
        stage,
        num_nodes,
        base_lr,
        default_momentum,
        min_lambda_sum,
    );
    let denom = 4.0 * stage.exaggeration * stage.lambda_kl + 0.5 * stage.lambda_c;
    if denom > 0.0 && denom.is_finite() {
        let eff_mom = stage.momentum.unwrap_or(default_momentum);
        let n_f64 = (num_nodes.max(1)) as f64;
        let lambda_sum = (stage.lambda_kl + stage.lambda_c + stage.lambda_r).max(min_lambda_sum);
        let max_kl_lr = (1.0 + eff_mom) * 0.85 * lambda_sum * n_f64 / denom;
        stage_lr = stage_lr.min(max_kl_lr);
    }
    stage_lr
}

/// Exact closed-form discrete integrator for the critically damped ($\zeta = 1$) second-order
/// release filter $\ddot{x} + 2\omega_0 \dot{x} + \omega_0^2(x - x_{\mathrm{target}}) = 0$
/// (`T121(c)`).
///
/// Because the $\zeta = 1$ impulse response $h(\tau) = \omega_0^2 \tau e^{-\omega_0 \tau} \ge 0$
/// is strictly non-negative for all $\tau \ge 0$ with unit integral, every monotone release
/// schedule $x_{\mathrm{target}}(t)$ evolves with strictly zero overshoot/recoil.
#[inline]
pub fn critically_damped_release_step(
    x: f64,
    v: f64,
    x_target: f64,
    omega0: f64,
    dt: f64,
) -> (f64, f64) {
    let e = x - x_target;
    let decay = (-omega0 * dt).exp();
    let e_new = decay * (e * (1.0 + omega0 * dt) + v * dt);
    let v_new = decay * (v * (1.0 - omega0 * dt) - e * (omega0 * omega0 * dt));
    (x_target + e_new, v_new)
}

#[inline]
pub(super) fn critically_damped_release_omega(stage_iterations: usize) -> f64 {
    (8.0 / (stage_iterations.max(1) as f64)).clamp(0.1, 0.8)
}

#[inline]
fn amari_factorized_pair_prob(
    ui: usize,
    vi: usize,
    e: usize,
    row_s: &[f64],
    deg_scale: &[f64],
    weights: &[f32],
    boosts: &[(usize, f64)],
) -> f64 {
    let mut p_uv = row_s[ui] + row_s[vi];
    if !deg_scale.is_empty() {
        p_uv *= deg_scale[ui] * deg_scale[vi];
    }
    if !weights.is_empty() {
        p_uv *= weights[e] as f64;
    }
    if !boosts.is_empty()
        && let Ok(bi) = boosts.binary_search_by_key(&e, |&(idx, _)| idx)
    {
        p_uv *= boosts[bi].1;
    }
    p_uv
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compute_amari_escort_factorized_2d<S: Scalar>(
    xs: &[S],
    ys: &[S],
    perm_opt: Option<&[u32]>,
    u1: &[u32],
    v1: &[u32],
    u2: &[u32],
    v2: &[u32],
    w2: f64,
    row_scale: &[f64],
    row_scale_2hop: &[f64],
    deg_scale: &[f64],
    weights_2hop: &[f32],
    bridge_boosts: &[(u32, f64)],
    kernel: FieldRepulsionKernel,
    alpha: f64,
    exag: f64,
    attr_x: &mut [f64],
    attr_y: &mut [f64],
) -> CoreResult<()> {
    let n = xs.len();
    let (p_pow, q_pow) = amari_renyi_escort_exponents(alpha)?;
    let screen_inv_sq = amari_screen_inv_sq_2d(xs, ys, kernel);
    let mut boosts: Vec<(usize, f64)> = bridge_boosts
        .iter()
        .map(|&(e, m)| (e as usize, m))
        .collect();
    boosts.sort_unstable_by_key(|&(e, _)| e);
    boosts.dedup_by_key(|b| b.0);
    let map_idx =
        |raw: u32| -> usize { perm_opt.map_or(raw as usize, |p| p[raw as usize] as usize) };

    let mut a_alpha = 0.0_f64;
    let mut pass_a = |us: &[u32], vs: &[u32], rs: &[f64], w: &[f32], b: &[(usize, f64)]| {
        for (e, (&u, &v)) in us.iter().zip(vs.iter()).enumerate() {
            let (ui, vi) = (map_idx(u), map_idx(v));
            let p_uv = amari_factorized_pair_prob(ui, vi, e, rs, deg_scale, w, b);
            if p_uv <= 0.0 {
                continue;
            }
            let dx = xs[ui].to_f64() - xs[vi].to_f64();
            let dy = ys[ui].to_f64() - ys[vi].to_f64();
            let (k1_q, _) =
                eval_amari_kernel_terms(kernel, dx * dx + dy * dy, screen_inv_sq, q_pow);
            a_alpha += 2.0 * p_uv.powf(p_pow) * k1_q;
        }
    };
    pass_a(u1, v1, row_scale, &[], &boosts);
    if w2 > 0.0 && !u2.is_empty() {
        pass_a(u2, v2, row_scale_2hop, weights_2hop, &[]);
    }
    attr_x[..n].fill(0.0);
    attr_y[..n].fill(0.0);
    if !a_alpha.is_finite() {
        return Err(CoreError::numerical_breakdown(
            "Amari escort normalization A_alpha became non-finite",
        ));
    }
    if a_alpha <= 0.0 {
        return Ok(());
    }
    let inv_a = 1.0 / a_alpha;
    let mut pass_f = |us: &[u32], vs: &[u32], rs: &[f64], w: &[f32], b: &[(usize, f64)]| {
        for (e, (&u, &v)) in us.iter().zip(vs.iter()).enumerate() {
            let (ui, vi) = (map_idx(u), map_idx(v));
            let p_uv = amari_factorized_pair_prob(ui, vi, e, rs, deg_scale, w, b);
            if p_uv <= 0.0 {
                continue;
            }
            let dx = xs[ui].to_f64() - xs[vi].to_f64();
            let dy = ys[ui].to_f64() - ys[vi].to_f64();
            let (k1_q, k2_k1) =
                eval_amari_kernel_terms(kernel, dx * dx + dy * dy, screen_inv_sq, q_pow);
            let mult = (p_uv.powf(p_pow) * k1_q * inv_a) * exag * k2_k1;
            let (fx, fy) = (mult * dx, mult * dy);
            attr_x[ui] += fx;
            attr_y[ui] += fy;
            attr_x[vi] -= fx;
            attr_y[vi] -= fy;
        }
    };
    pass_f(u1, v1, row_scale, &[], &boosts);
    if w2 > 0.0 && !u2.is_empty() {
        pass_f(u2, v2, row_scale_2hop, weights_2hop, &[]);
    }
    Ok(())
}

use egraph_core::{CoreError, CoreResult, Graph};
use egraph_linalg::{CsrMatrix, LanczosEigen, LinearOperator, symmetric_eigen_jacobi};
use egraph_neighborhood::SparseProbabilities;

use super::config::TsNetConfig;
use super::continuation::validate_continuation_config;
use super::space::{TsNetAffinityBacking, TsNetCore};
use super::stage::TsNetStage;

/// Explicit early-exaggeration schedule policy for [`TsNetConfig`].
///
/// Always opt-in: [`FixedStages`](Self::FixedStages) preserves `v6.0.0` stage multipliers
/// verbatim with zero implicit auto-tuning.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum ExaggerationSchedulePolicy {
    /// Uses the explicit `stage.exaggeration` values verbatim (`default`).
    #[default]
    FixedStages,
    /// Computes the exact spectral collapse threshold
    /// $\alpha_{\mathrm{crit}}(G) = \frac{1}{(N - 1)\lambda_2(L_P)}$ via `egraph-linalg` and
    /// sets $\alpha_{\mathrm{ee}} = (1 - \mathrm{margin}) \alpha_{\mathrm{crit}}(G)$ (`T99`).
    SpectralBelowCritical {
        /// Safety margin strictly in `(0.0, 1.0)` below $\alpha_{\mathrm{crit}}(G)$.
        margin: f64,
    },
}

impl ExaggerationSchedulePolicy {
    /// Validates exaggeration schedule parameters.
    pub fn validate(&self) -> CoreResult<()> {
        match *self {
            Self::FixedStages => Ok(()),
            Self::SpectralBelowCritical { margin } => {
                if !margin.is_finite() {
                    return Err(CoreError::non_finite(
                        "ExaggerationSchedulePolicy::SpectralBelowCritical::margin",
                    ));
                }
                if margin <= 0.0 || margin >= 1.0 {
                    return Err(CoreError::invalid_input(format!(
                        "SpectralBelowCritical margin must be in (0.0, 1.0), got {margin}"
                    )));
                }
                Ok(())
            }
        }
    }
}

/// Explicit stage-transition exaggeration release damping policy for [`TsNetConfig`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ExaggerationReleasePolicy {
    /// Applies the standard discontinuous or cosine-annealed stage exaggeration schedule (`default`).
    #[default]
    Standard,
    /// Applies the critically damped ($\zeta = 1$) second-order release filter over stage
    /// transitions, guaranteeing zero overshoot/recoil across arbitrary monotone releases (`T121(c)`).
    CriticallyDampedZetaOne,
}

impl ExaggerationReleasePolicy {
    /// Validates release damping policy parameters.
    pub fn validate(&self) -> CoreResult<()> {
        Ok(())
    }
}

struct DeflatedOnesOperator<'a> {
    mat: &'a CsrMatrix,
    shift: f64,
}

impl LinearOperator<f64> for DeflatedOnesOperator<'_> {
    fn dim(&self) -> usize {
        self.mat.num_nodes()
    }

    fn apply(&mut self, x: &[f64], y: &mut [f64]) -> CoreResult<()> {
        self.mat.apply(x, y)?;
        let n = x.len();
        if n > 0 {
            let mean = x.iter().sum::<f64>() / (n as f64);
            let delta = self.shift * mean;
            for yi in y.iter_mut() {
                *yi += delta;
            }
        }
        Ok(())
    }
}

/// Computes the exact spectral collapse critical exaggeration threshold
/// $\alpha_{\mathrm{crit}}(G) = \frac{1}{(N - 1)\lambda_2(L_P)}$ (`T99(a)`), where
/// $L_P = D_P - P$ is the combinatorial weighted Laplacian of the symmetric joint
/// probability matrix `probs`, using deterministic `egraph-linalg` spectral primitives.
///
/// Fails fast if `graph.num_nodes() != probs.num_nodes()`, `num_nodes < 2`, `probs` contains
/// non-finite/negative entries, or the graph is disconnected ($\lambda_2(L_P) \le 0$).
pub fn compute_critical_exaggeration<W>(
    graph: &Graph<W>,
    probs: &SparseProbabilities,
) -> CoreResult<f64> {
    let n = graph.num_nodes();
    if n != probs.num_nodes() {
        return Err(CoreError::dimension_mismatch(
            n,
            probs.num_nodes(),
            "compute_critical_exaggeration",
        ));
    }
    compute_critical_exaggeration_csr(n, probs.indptr(), probs.indices(), probs.values())
}

pub(super) fn compute_critical_exaggeration_csr(
    num_nodes: usize,
    indptr: &[u32],
    indices: &[u32],
    p_vals: &[f64],
) -> CoreResult<f64> {
    if num_nodes < 2 {
        return Err(CoreError::invalid_input(
            "compute_critical_exaggeration requires at least 2 vertices",
        ));
    }
    if indptr.len() != num_nodes + 1 {
        return Err(CoreError::dimension_mismatch(
            num_nodes + 1,
            indptr.len(),
            "compute_critical_exaggeration::indptr",
        ));
    }
    if indices.len() != p_vals.len() {
        return Err(CoreError::dimension_mismatch(
            indices.len(),
            p_vals.len(),
            "compute_critical_exaggeration::p_vals",
        ));
    }

    let mut row_deg = vec![0.0_f64; num_nodes];
    let mut max_diag = 0.0_f64;
    for (u, deg_u) in row_deg.iter_mut().enumerate() {
        let start = indptr[u] as usize;
        let end = indptr[u + 1] as usize;
        let mut acc = 0.0_f64;
        for pos in start..end {
            let v = indices[pos] as usize;
            let p = p_vals[pos];
            if !p.is_finite() {
                return Err(CoreError::non_finite(
                    "compute_critical_exaggeration::p_vals",
                ));
            }
            if p < 0.0 {
                return Err(CoreError::invalid_input(format!(
                    "probability entries must be >= 0.0, got {p}"
                )));
            }
            if v != u {
                acc += p;
            }
        }
        if acc <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "vertex {u} has zero affinity degree; critical exaggeration is undefined for disconnected graphs"
            )));
        }
        *deg_u = acc;
        if acc > max_diag {
            max_diag = acc;
        }
    }

    let inv_scale = 1.0 / max_diag;
    let mut lp_indptr = Vec::with_capacity(num_nodes + 1);
    lp_indptr.push(0u32);
    let mut lp_indices = Vec::with_capacity(indices.len() + num_nodes);
    let mut lp_values = Vec::with_capacity(p_vals.len() + num_nodes);

    for (u, &deg_u) in row_deg.iter().enumerate() {
        let u32_u = u as u32;
        let start = indptr[u] as usize;
        let end = indptr[u + 1] as usize;
        let mut diag_inserted = false;
        for pos in start..end {
            let v = indices[pos];
            if v == u32_u {
                continue;
            }
            if !diag_inserted && v > u32_u {
                lp_indices.push(u32_u);
                lp_values.push(deg_u * inv_scale);
                diag_inserted = true;
            }
            let p = p_vals[pos];
            if p > 0.0 {
                lp_indices.push(v);
                lp_values.push(-p * inv_scale);
            }
        }
        if !diag_inserted {
            lp_indices.push(u32_u);
            lp_values.push(deg_u * inv_scale);
        }
        let ptr = u32::try_from(lp_indices.len()).map_err(|_| {
            CoreError::invalid_csr("compute_critical_exaggeration CSR nnz exceeds u32::MAX")
        })?;
        lp_indptr.push(ptr);
    }

    let l_p_scaled = CsrMatrix::from_csr(num_nodes, lp_indptr, lp_indices, lp_values)?;
    let lambda2_scaled = if num_nodes <= 64 {
        let dense = l_p_scaled.to_dense()?;
        let (evals, _) = symmetric_eigen_jacobi(&dense, num_nodes, 120, 1e-13)?;
        evals[1]
    } else {
        // Gershgorin guarantees lambda_max(L_P / max_diag) <= 2.0, so shifting the constant
        // nullspace mode to 2.2 isolates lambda_2(L_P / max_diag) as the smallest eigenvalue.
        let mut op = DeflatedOnesOperator {
            mat: &l_p_scaled,
            shift: 2.2,
        };
        let lanczos = LanczosEigen::new(1e-12, 500, 42);
        let (evals, _) = lanczos.smallest_eigenpairs_operator(&mut op, 1, Some(2.5))?;
        evals[0]
    };

    let lambda2 = lambda2_scaled * max_diag;
    if !lambda2.is_finite() || lambda2 <= 1e-14 * max_diag {
        return Err(CoreError::numerical_breakdown(format!(
            "graph is disconnected or nearly disconnected (lambda_2(L_P) = {lambda2}); critical exaggeration is undefined"
        )));
    }
    let alpha_crit = 1.0 / (((num_nodes - 1) as f64) * lambda2);
    if !alpha_crit.is_finite() || alpha_crit <= 0.0 {
        return Err(CoreError::numerical_breakdown(
            "computed non-finite critical exaggeration",
        ));
    }
    Ok(alpha_crit)
}

pub(super) fn resolve_spectral_exag_for_core(
    core: &TsNetCore,
    cached: &mut Option<f64>,
    stage: &TsNetStage,
) -> CoreResult<f64> {
    match core.config.exaggeration_schedule {
        ExaggerationSchedulePolicy::FixedStages => Ok(stage.exaggeration),
        ExaggerationSchedulePolicy::SpectralBelowCritical { margin } => {
            let alpha_ee = if let Some(val) = *cached {
                val
            } else {
                let alpha_crit = match &core.affinity {
                    TsNetAffinityBacking::WeightedCsr {
                        indptr,
                        indices,
                        p_vals,
                    } => {
                        compute_critical_exaggeration_csr(core.num_nodes, indptr, indices, p_vals)?
                    }
                    TsNetAffinityBacking::Factorized12Hop(aff) => {
                        let sp = aff.to_sparse_probabilities()?;
                        compute_critical_exaggeration_csr(
                            core.num_nodes,
                            sp.indptr(),
                            sp.indices(),
                            sp.values(),
                        )?
                    }
                };
                let val = (1.0 - margin) * alpha_crit;
                *cached = Some(val);
                val
            };
            if core.stage_idx == 0 || stage.exaggeration > 1.0 {
                Ok(alpha_ee)
            } else {
                Ok(stage.exaggeration)
            }
        }
    }
}

pub(super) fn validate_tsnet_config(cfg: &TsNetConfig) -> CoreResult<()> {
    if !cfg.perplexity_c.is_finite() || cfg.perplexity_c <= 0.0 {
        return Err(CoreError::invalid_input(format!(
            "perplexity_c must be finite and > 0.0, got {}",
            cfg.perplexity_c
        )));
    }
    if !cfg.min_perplexity.is_finite() || cfg.min_perplexity <= 0.0 {
        return Err(CoreError::invalid_input(format!(
            "min_perplexity must be finite and > 0.0, got {}",
            cfg.min_perplexity
        )));
    }
    if !cfg.max_perplexity.is_finite() || cfg.max_perplexity < cfg.min_perplexity {
        return Err(CoreError::invalid_input(format!(
            "max_perplexity ({}) must be finite and >= min_perplexity ({})",
            cfg.max_perplexity, cfg.min_perplexity
        )));
    }
    if !cfg.power.is_finite() || cfg.power <= 0.0 {
        return Err(CoreError::invalid_input(format!(
            "power must be finite and > 0.0, got {}",
            cfg.power
        )));
    }
    if cfg.sigma_iters == 0 {
        return Err(CoreError::invalid_input("sigma_iters must be >= 1"));
    }
    if !cfg.sigma_tolerance.is_finite() || cfg.sigma_tolerance <= 0.0 {
        return Err(CoreError::invalid_input(format!(
            "sigma_tolerance must be finite and > 0.0, got {}",
            cfg.sigma_tolerance
        )));
    }
    for stage in &cfg.stages {
        stage.validate()?;
    }
    if !cfg.learning_rate.is_finite() || cfg.learning_rate <= 0.0 {
        return Err(CoreError::invalid_input(format!(
            "learning_rate must be finite and > 0.0, got {}",
            cfg.learning_rate
        )));
    }
    if !cfg.momentum.is_finite() || cfg.momentum < 0.0 || cfg.momentum >= 1.0 {
        return Err(CoreError::invalid_input(format!(
            "momentum must be finite and in [0.0, 1.0), got {}",
            cfg.momentum
        )));
    }
    if !cfg.epsilon_r.is_finite() || cfg.epsilon_r <= 0.0 {
        return Err(CoreError::invalid_input(format!(
            "epsilon_r must be finite and > 0.0, got {}",
            cfg.epsilon_r
        )));
    }
    cfg.repulsion_kernel.validate()?;
    if !cfg.final_lr_floor.is_finite() || cfg.final_lr_floor <= 0.0 || cfg.final_lr_floor > 1.0 {
        return Err(CoreError::invalid_input(format!(
            "final_lr_floor must be finite and in (0.0, 1.0], got {}",
            cfg.final_lr_floor
        )));
    }
    if cfg.alpha_update_interval == 0 {
        return Err(CoreError::invalid_input(
            "alpha_update_interval must be >= 1",
        ));
    }
    if !cfg.min_lambda_sum.is_finite() {
        return Err(CoreError::non_finite("TsNetConfig::min_lambda_sum"));
    }
    if cfg.min_lambda_sum <= 0.0 {
        return Err(CoreError::invalid_input(
            "min_lambda_sum must be finite and > 0.0",
        ));
    }
    if let Some(cap) = cfg.max_step_norm
        && (!cap.is_finite() || cap <= 0.0)
    {
        return Err(CoreError::invalid_input(format!(
            "max_step_norm must be finite and > 0.0, got {cap}"
        )));
    }
    if let Some(alpha) = cfg.amari_alpha {
        if !alpha.is_finite() {
            return Err(CoreError::non_finite("TsNetConfig::amari_alpha"));
        }
        if alpha >= 1.0 {
            return Err(CoreError::invalid_input(format!(
                "amari_alpha must be < 1.0, got {alpha}"
            )));
        }
    }
    cfg.exaggeration_schedule.validate()?;
    cfg.release_damping.validate()?;
    validate_continuation_config(cfg.final_lr_floor, cfg.lr_warmup_steps, &cfg.stages)?;
    cfg.twohop_shard_policy.validate()?;
    cfg.accel_policy.validate()?;
    if let Some(ref polish) = cfg.polish_config {
        polish.validate()?;
    }
    Ok(())
}

impl TsNetConfig {
    /// Returns the optional Amari $\alpha$-divergence parameter (`None` uses standard KL).
    #[inline]
    pub fn amari_alpha(&self) -> Option<f64> {
        self.amari_alpha
    }

    /// Returns the early-exaggeration schedule policy (`FixedStages` by default).
    #[inline]
    pub fn exaggeration_schedule(&self) -> ExaggerationSchedulePolicy {
        self.exaggeration_schedule
    }

    /// Returns the stage-transition exaggeration release damping policy (`Standard` by default).
    #[inline]
    pub fn release_damping(&self) -> ExaggerationReleasePolicy {
        self.release_damping
    }

    /// Sets the optional Amari $\alpha$-divergence parameter (`< 1.0`, `None` for standard KL, `T95(b)`).
    pub fn with_amari_alpha(mut self, amari_alpha: Option<f64>) -> Self {
        self.amari_alpha = amari_alpha;
        self
    }

    /// Sets the explicit early-exaggeration schedule policy (`T99`).
    pub fn with_exaggeration_schedule(
        mut self,
        exaggeration_schedule: ExaggerationSchedulePolicy,
    ) -> Self {
        self.exaggeration_schedule = exaggeration_schedule;
        self
    }

    /// Sets the stage-transition exaggeration release damping policy (`T121(c)`).
    pub fn with_release_damping(mut self, release_damping: ExaggerationReleasePolicy) -> Self {
        self.release_damping = release_damping;
        self
    }

    /// Explicitly resolves the spectral early exaggeration multiplier
    /// $(1 - \mathrm{margin})\alpha_{\mathrm{crit}}(G)$ when
    /// [`ExaggerationSchedulePolicy::SpectralBelowCritical`] is configured, or `None` for
    /// [`ExaggerationSchedulePolicy::FixedStages`].
    pub fn resolve_spectral_exaggeration<W>(
        &self,
        graph: &Graph<W>,
        probs: &SparseProbabilities,
    ) -> CoreResult<Option<f64>> {
        self.exaggeration_schedule.validate()?;
        match self.exaggeration_schedule {
            ExaggerationSchedulePolicy::FixedStages => Ok(None),
            ExaggerationSchedulePolicy::SpectralBelowCritical { margin } => {
                let alpha_crit = compute_critical_exaggeration(graph, probs)?;
                Ok(Some((1.0 - margin) * alpha_crit))
            }
        }
    }
}

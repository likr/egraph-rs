use std::marker::PhantomData;
use std::sync::Arc;

use egraph_core::{CoreError, CoreResult, RiemannianLayout, SolverStatus};
use egraph_neighborhood::{Hop2Budget, SparseProbabilities};
use egraph_spatial_fft::FieldRepulsionKernel;

use crate::validation::validate_sparse_probabilities;

use super::config::TsNetConfig;
use super::config_exag::{ExaggerationReleasePolicy, ExaggerationSchedulePolicy};
use super::continuation::validate_solver_continuations;
use super::edge_shard::TwoHopShardPolicy;
use super::metric_anchor::UnifiedMetricAnchor;
use super::repulsion::{
    DefaultTsNetBackend, TsNetCore, TsNetKernelInit, TsNetRepulsion, TsNetSpaceKind,
    TsNetStepKernels,
};
use super::solver::TsNetSolver;
use super::space::TsNetAffinityBacking;
use super::stage_affinities::validate_no_factorized_stage_overrides;

pub(super) fn validate_backend_and_kernels<
    L: RiemannianLayout + DefaultTsNetBackend,
    R: TsNetRepulsion<L>,
    K: TsNetStepKernels<L>,
>(
    config: &TsNetConfig,
    backend: &R,
    kernels: &K,
) -> CoreResult<()> {
    backend.validate()?;
    kernels.validate()?;
    if !backend.supports_repulsion_kernel(config.repulsion_kernel) {
        return Err(CoreError::unsupported(format!(
            "TsNet repulsion backend does not support repulsion_kernel {:?}",
            config.repulsion_kernel
        )));
    }
    if !backend.supports_entropy_kernel(config.entropy_kernel) {
        return Err(CoreError::unsupported(format!(
            "TsNet repulsion backend does not support entropy_kernel {:?}",
            config.entropy_kernel
        )));
    }
    Ok(())
}

impl<L, R, K> TsNetSolver<L, R, K>
where
    L: RiemannianLayout + DefaultTsNetBackend,
    R: TsNetRepulsion<L>,
    K: TsNetStepKernels<L>,
{
    /// Constructs a [`TsNetSolver`] from precomputed `probs`, `config`, `backend`, and `kernels`.
    #[inline]
    pub fn from_probabilities_with_backend_and_kernels(
        probs: SparseProbabilities,
        config: TsNetConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::from_probabilities_with_conformal_and_backend_and_kernels(
            probs, None, None, config, backend, kernels,
        )
    }

    /// Constructs a conformal [`TsNetSolver`] from precomputed `probs`, optional per-edge 1-hop
    /// slack-tether weights, optional persistent [`UnifiedMetricAnchor`], `config`, `backend`,
    /// and `kernels`.
    pub fn from_probabilities_with_conformal_and_backend_and_kernels(
        probs: SparseProbabilities,
        edge_tether: Option<Vec<f32>>,
        metric_anchor: Option<UnifiedMetricAnchor>,
        config: TsNetConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::from_probabilities_with_shared_conformal_and_backend_and_kernels(
            probs,
            edge_tether,
            metric_anchor.map(Arc::new),
            config,
            backend,
            kernels,
        )
    }

    /// Constructs a conformal [`TsNetSolver`] from precomputed `probs`, optional per-edge 1-hop
    /// slack-tether weights, optional shared `Arc<UnifiedMetricAnchor>`, `config`, `backend`,
    /// and `kernels`.
    pub fn from_probabilities_with_shared_conformal_and_backend_and_kernels(
        probs: SparseProbabilities,
        edge_tether: Option<Vec<f32>>,
        metric_anchor: Option<Arc<UnifiedMetricAnchor>>,
        config: TsNetConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        config.validate()?;
        validate_backend_and_kernels(&config, &backend, &kernels)?;
        validate_no_factorized_stage_overrides(&config)?;
        if config.coarse_max_2hop_per_node.is_some()
            || config.stages.iter().any(|s| s.use_coarse_2hop)
        {
            return Err(CoreError::invalid_input(
                "coarse_max_2hop_per_node and stage.use_coarse_2hop cannot be combined with CSR or conformal solvers",
            ));
        }
        validate_sparse_probabilities(&probs)?;

        let n = probs.num_nodes();
        let nnz = probs.indices().len();
        let has_active_tether = config
            .stages
            .iter()
            .any(|s| s.iterations > 0 && (s.coercive_1hop > 0.0 || s.spring_1hop > 0.0));
        if let Some(ref tether) = edge_tether {
            if tether.len() != nnz {
                return Err(CoreError::dimension_mismatch(
                    nnz,
                    tether.len(),
                    "TsNetSolver::from_probabilities_with_conformal::edge_tether",
                ));
            }
            if let Some((idx, &w)) = tether
                .iter()
                .enumerate()
                .find(|&(_, &w)| !w.is_finite() || w < 0.0)
            {
                return Err(CoreError::invalid_input(format!(
                    "edge_tether[{idx}]={w} must be finite and >= 0.0"
                )));
            }
        } else if has_active_tether && nnz > 0 {
            return Err(CoreError::invalid_input(
                "edge_tether must be provided when any active stage enables coercive_1hop or spring_1hop",
            ));
        }

        let has_active_metric = config
            .stages
            .iter()
            .any(|s| s.iterations > 0 && s.lambda_metric > 0.0);
        if let Some(ref anchor) = metric_anchor {
            if anchor.num_nodes() != n {
                return Err(CoreError::dimension_mismatch(
                    n,
                    anchor.num_nodes(),
                    "TsNetSolver::from_probabilities_with_conformal::metric_anchor",
                ));
            }
        } else if has_active_metric && n >= 2 {
            return Err(CoreError::invalid_input(
                "metric_anchor must be provided when any active stage enables lambda_metric > 0.0",
            ));
        }

        let (_n, indptr, indices, values) = probs.into_parts();
        let inv_jacobi = if config.jacobi_precondition {
            let n_f64 = n as f64;
            let mut diag = vec![1.0_f64; n];
            for i in 0..n {
                let start = indptr[i] as usize;
                let end = indptr[i + 1] as usize;
                let mut row_sum = 0.0_f64;
                for pos in start..end {
                    if indices[pos] as usize != i {
                        row_sum += values[pos];
                    }
                }
                let scale = (n_f64 * row_sum).max(1.0);
                if scale.is_finite() {
                    diag[i] = 1.0 / scale;
                }
            }
            diag
        } else {
            Vec::new()
        };

        Self::finish_init(
            n,
            TsNetAffinityBacking::WeightedCsr {
                indptr,
                indices,
                p_vals: values,
            },
            edge_tether,
            metric_anchor,
            inv_jacobi,
            0.0,
            Hop2Budget::Uncapped,
            false,
            Vec::new(),
            Vec::new(),
            config,
            backend,
            kernels,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish_init(
        n: usize,
        affinity: TsNetAffinityBacking,
        edge_tether: Option<Vec<f32>>,
        metric_anchor: Option<Arc<UnifiedMetricAnchor>>,
        inv_jacobi: Vec<f64>,
        active_w2: f64,
        active_hop2_budget: Hop2Budget,
        active_use_coarse: bool,
        active_row_scale_1hop: Vec<f64>,
        active_row_scale_2hop: Vec<f64>,
        config: TsNetConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        let total_iterations: usize = config
            .stages
            .iter()
            .try_fold(0usize, |acc, s| acc.checked_add(s.iterations))
            .ok_or_else(|| CoreError::invalid_input("total stage iterations overflow usize"))?;

        let first_active = config.stages.iter().position(|s| s.iterations > 0);
        let last_nonzero_stage = config
            .stages
            .iter()
            .rposition(|s| s.iterations > 0)
            .unwrap_or(0);
        let stage_idx = first_active.unwrap_or(0);
        let status = if total_iterations == 0 {
            SolverStatus::Completed
        } else {
            SolverStatus::Initialized
        };

        let any_entropy = config
            .stages
            .iter()
            .any(|s| s.iterations > 0 && s.lambda_r > 0.0);
        let init_entropy = first_active.is_some_and(|idx| config.stages[idx].lambda_r > 0.0);

        let backend_state = backend.init_state(
            n,
            config.epsilon_r,
            any_entropy,
            init_entropy,
            config.entropy_kernel,
        )?;
        let kernel_init = TsNetKernelInit::for_layout::<L>(n, L::tsnet_init_dims());
        let kernel_state = kernels.init_state(n, &kernel_init)?;
        let space = L::init_tsnet_workspace(n, any_entropy);
        if config.accel_policy.is_preconditioned_arn()
            && !matches!(space.0, TsNetSpaceKind::Euclidean2d(_))
        {
            return Err(CoreError::invalid_input(
                "FieldAccelPolicy preconditioned ARN is only supported on 2D Euclidean Layout2d targets",
            ));
        }
        if let Some(ref polish) = config.polish_config {
            if !matches!(space.0, TsNetSpaceKind::Euclidean2d(_)) {
                return Err(CoreError::invalid_input(
                    "ScaleNormalizedPolishConfig is only supported on 2D Euclidean Layout2d targets",
                ));
            }
            if polish.gamma_end > 1.0
                && !backend.supports_repulsion_kernel(FieldRepulsionKernel::GeneralizedCauchy {
                    gamma: polish.gamma_end,
                })
            {
                return Err(CoreError::unsupported(format!(
                    "TsNet repulsion backend does not support GeneralizedCauchy(gamma={}) required by ScaleNormalizedPolishConfig",
                    polish.gamma_end
                )));
            }
            backend.validate_polish_config(polish)?;
        }
        if !matches!(config.twohop_shard_policy, TwoHopShardPolicy::AllEdges) {
            if !matches!(space.0, TsNetSpaceKind::Euclidean2d(_)) {
                return Err(CoreError::invalid_input(
                    "TwoHopShardPolicy::UnbiasedCyclic is only supported on 2D Euclidean Layout2d targets",
                ));
            }
            if !matches!(affinity, TsNetAffinityBacking::Factorized12Hop(_)) {
                return Err(CoreError::invalid_input(
                    "TwoHopShardPolicy::UnbiasedCyclic is only supported on factorized row-normalized 1+2-hop solvers",
                ));
            }
        }
        let has_wave_d_optin = config.amari_alpha.is_some()
            || !matches!(
                config.exaggeration_schedule,
                ExaggerationSchedulePolicy::FixedStages
            )
            || !matches!(config.release_damping, ExaggerationReleasePolicy::Standard);
        if has_wave_d_optin {
            if !matches!(space.0, TsNetSpaceKind::Euclidean2d(_)) {
                return Err(CoreError::invalid_input(
                    "amari_alpha, exaggeration_schedule, and release_damping are only supported on 2D Euclidean Layout2d targets",
                ));
            }
            if config.accel_policy.is_preconditioned_arn() {
                return Err(CoreError::invalid_input(
                    "amari_alpha, exaggeration_schedule, and release_damping cannot be combined with FieldAccelPolicy preconditioned ARN",
                ));
            }
        }
        validate_solver_continuations(
            n,
            config.learning_rate,
            config.momentum,
            config.min_lambda_sum,
            &config.stages,
        )?;

        let base_lr = config.learning_rate;
        let initial_stage_lr = first_active
            .map(|idx| config.stage_lr(&config.stages[idx]))
            .unwrap_or(base_lr);

        let active_scale_alpha = metric_anchor.as_ref().map_or(1.0, |a| a.scale_alpha());
        let core = TsNetCore {
            config,
            num_nodes: n,
            affinity,
            edge_tether,
            metric_anchor,
            active_scale_alpha,
            inv_jacobi,
            status,
            iteration: 0,
            total_iterations,
            stage_idx,
            stage_iter: 0,
            last_nonzero_stage,
            stage_entered: false,
            prev_stage_lr: initial_stage_lr,
            active_stage_lr: initial_stage_lr,
            active_continuation: None,
            active_w2,
            active_hop2_budget,
            active_use_coarse,
            active_row_scale_1hop,
            active_row_scale_2hop,
            affinity_epoch: 1,
            permuted_2d: false,
        };

        Ok(Self {
            core,
            space,
            backend,
            backend_state,
            kernels,
            kernel_state,
            _target: PhantomData,
        })
    }
}

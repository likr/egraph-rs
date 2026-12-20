use egraph_spatial_fft::EntropyKernel;

use super::config::TsNetConfig;
use super::continuation::StageContinuationPolicy;
use super::stage::{
    TsNetStage, tsnet_linear_lr, tsnet_stability_capped_stage_lr_with_exaggeration,
};

const CANONICAL_STAGE2_EXPANSION_INTEGRAL: f64 = 2500.0 / 3.0;
const DEFAULT_CONTINUATION_CURVATURE_REF: f64 = 0.05;

fn build_plateau_hyperbolic_preset(
    num_nodes: usize,
    stage0_iters: usize,
    stage1_iters: usize,
    stage2_iters: usize,
    stage2_beta0: f64,
    stage2_momentum: f64,
    stage2_end_momentum: f64,
) -> TsNetConfig {
    let mut cfg = TsNetConfig::pure_2hop()
        .with_stages(vec![
            TsNetStage::new()
                .with_iterations(stage0_iters)
                .with_exaggeration(4.0)
                .with_lambda_kl(1.0)
                .with_lambda_c(0.1)
                .with_lambda_r(0.0)
                .with_coarse_2hop(true),
            TsNetStage::new()
                .with_iterations(stage1_iters)
                .with_exaggeration(1.0)
                .with_lambda_kl(1.0)
                .with_lambda_c(0.01)
                .with_lambda_r(0.0)
                .with_coarse_2hop(true),
            TsNetStage::new()
                .with_iterations(stage2_iters)
                .with_exaggeration(1.0)
                .with_lambda_kl(1.0)
                .with_lambda_c(0.0)
                .with_lambda_r(0.0)
                .with_coarse_2hop(false)
                .with_continuation(StageContinuationPolicy::PlateauHyperbolic {
                    target_expansion_integral: CANONICAL_STAGE2_EXPANSION_INTEGRAL,
                    curvature_ref: DEFAULT_CONTINUATION_CURVATURE_REF,
                    end_momentum: Some(stage2_end_momentum),
                }),
        ])
        .with_jacobi_precondition(true)
        .with_entropy_kernel(EntropyKernel::InverseSquaredSoftened)
        .with_lr_warmup_steps(25)
        .with_max_step_norm(Some(2.0))
        .with_final_lr_floor(1.0)
        .with_coarse_max_2hop_per_node(Some(64))
        .with_node_scaled_lrs(num_nodes, 2.0);
    cfg.stages[2].learning_rate = Some(stage2_beta0 * (num_nodes.max(1) as f64));
    cfg.stages[2].momentum = Some(stage2_momentum);
    cfg
}

impl TsNetConfig {
    /// Populates `self.learning_rate` with `tsnet_linear_lr(num_nodes, divisor, 10.0)` and sets
    /// each stage's explicit `stage.learning_rate` using
    /// [`tsnet_stability_capped_stage_lr_with_exaggeration`].
    ///
    /// Unlike [`with_node_scaled_lrs`](Self::with_node_scaled_lrs), this variant also applies the
    /// pairwise-Gershgorin Jury stability ceiling accounting for `stage.exaggeration` and
    /// `stage.lambda_kl`.
    pub fn with_exaggeration_capped_lrs(mut self, num_nodes: usize, divisor: f64) -> Self {
        let base_lr = tsnet_linear_lr(num_nodes, divisor, 10.0);
        self.learning_rate = base_lr;
        let default_mom = self.momentum;
        let min_ls = self.min_lambda_sum;
        for stage in &mut self.stages {
            stage.learning_rate = Some(tsnet_stability_capped_stage_lr_with_exaggeration(
                stage,
                num_nodes,
                base_lr,
                default_mom,
                min_ls,
            ));
        }
        self
    }

    /// Returns the opt-in entropy-free fast coarse-to-fine Row-Normalized 1+2-Hop `RN-tsNET`
    /// preset configuration for `num_nodes` vertices: 425 iterations across 3 stages
    /// `(125, 50, 250)` with `lambda_r = 0.0`, explicit stage LRs (`divisor = 2.0`),
    /// `final_lr_floor = 0.02`, and `coarse_max_2hop_per_node = Some(64)` on Stages 0..1.
    pub fn rn_tsnet_fast_entropy_free(num_nodes: usize) -> Self {
        Self::pure_2hop()
            .with_stages(vec![
                TsNetStage::new()
                    .with_iterations(125)
                    .with_exaggeration(4.0)
                    .with_lambda_kl(1.0)
                    .with_lambda_c(0.1)
                    .with_lambda_r(0.0)
                    .with_coarse_2hop(true),
                TsNetStage::new()
                    .with_iterations(50)
                    .with_exaggeration(1.0)
                    .with_lambda_kl(1.0)
                    .with_lambda_c(0.01)
                    .with_lambda_r(0.0)
                    .with_coarse_2hop(true),
                TsNetStage::new()
                    .with_iterations(250)
                    .with_exaggeration(1.0)
                    .with_lambda_kl(1.0)
                    .with_lambda_c(0.0)
                    .with_lambda_r(0.0)
                    .with_coarse_2hop(false),
            ])
            .with_jacobi_precondition(true)
            .with_entropy_kernel(EntropyKernel::InverseSquaredSoftened)
            .with_lr_warmup_steps(25)
            .with_max_step_norm(Some(2.0))
            .with_final_lr_floor(0.02)
            .with_coarse_max_2hop_per_node(Some(64))
            .with_node_scaled_lrs(num_nodes, 2.0)
    }

    /// Returns the opt-in 425-iteration entropy-free `RN-tsNET` preset using
    /// [`StageContinuationPolicy::PlateauHyperbolic`] on Stage 2:
    /// stages `(125, 50, 250)`, Stage 2 `beta_0 = 0.50`, momentum annealed `0.88 -> 0.80`,
    /// target expansion integral `2500/3`, reference curvature `0.05`, `final_lr_floor = 1.0`,
    /// and `coarse_max_2hop_per_node = Some(64)` on Stages 0..1.
    pub fn rn_tsnet_plateau_hyperbolic_425(num_nodes: usize) -> Self {
        build_plateau_hyperbolic_preset(num_nodes, 125, 50, 250, 0.50, 0.88, 0.80)
    }

    /// Returns the opt-in 450-iteration entropy-free `RN-tsNET` preset using
    /// [`StageContinuationPolicy::PlateauHyperbolic`] on Stage 2:
    /// stages `(100, 50, 300)`, Stage 2 `beta_0 = 0.50`, momentum annealed `0.85 -> 0.80`,
    /// target expansion integral `2500/3`, reference curvature `0.05`, `final_lr_floor = 1.0`,
    /// and `coarse_max_2hop_per_node = Some(64)` on Stages 0..1.
    pub fn rn_tsnet_plateau_hyperbolic_450(num_nodes: usize) -> Self {
        build_plateau_hyperbolic_preset(num_nodes, 100, 50, 300, 0.50, 0.85, 0.80)
    }

    /// Returns the opt-in 450-iteration Jury-margin entropy-free `RN-tsNET` preset using
    /// [`StageContinuationPolicy::PlateauHyperbolic`] on Stage 2:
    /// stages `(100, 50, 300)`, Stage 2 `beta_0 = 0.40375` (85% pairwise-Gershgorin Jury margin),
    /// momentum annealed `0.90 -> 0.80`, target expansion integral `2500/3`, reference curvature
    /// `0.05`, `final_lr_floor = 1.0`, and `coarse_max_2hop_per_node = Some(64)` on Stages 0..1.
    pub fn rn_tsnet_jury_hyperbolic_450(num_nodes: usize) -> Self {
        build_plateau_hyperbolic_preset(num_nodes, 100, 50, 300, 0.40375, 0.90, 0.80)
    }
}

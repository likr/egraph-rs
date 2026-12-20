use egraph_spatial_fft::EntropyKernel;

use super::config::TsNetConfig;
use super::stage::{
    TsNetStage, tsnet_linear_lr, tsnet_stability_capped_stage_lr_with_exaggeration,
};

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
}

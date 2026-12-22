use egraph_core::CoreResult;
use egraph_neighborhood::SymmetrizationMode;
use egraph_spatial_fft::{EntropyKernel, FieldRepulsionKernel};

use super::config::{
    ExaggerationReleasePolicy, ExaggerationSchedulePolicy, TsNetConfig, TsNetStage,
};
use super::edge_shard::TwoHopShardPolicy;
use super::scale_polish::ScaleNormalizedPolishConfig;
use super::secant_precond::FieldAccelPolicy;

impl TsNetConfig {
    /// Validates and updates `perplexity_c`, rolling back on error.
    pub fn set_perplexity_c(&mut self, perplexity_c: f64) -> CoreResult<&mut Self> {
        let prev = self.perplexity_c;
        self.perplexity_c = perplexity_c;
        if let Err(err) = self.validate() {
            self.perplexity_c = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `min_perplexity`, rolling back on error.
    pub fn set_min_perplexity(&mut self, min_perplexity: f64) -> CoreResult<&mut Self> {
        let prev = self.min_perplexity;
        self.min_perplexity = min_perplexity;
        if let Err(err) = self.validate() {
            self.min_perplexity = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `max_perplexity`, rolling back on error.
    pub fn set_max_perplexity(&mut self, max_perplexity: f64) -> CoreResult<&mut Self> {
        let prev = self.max_perplexity;
        self.max_perplexity = max_perplexity;
        if let Err(err) = self.validate() {
            self.max_perplexity = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `power`, rolling back on error.
    pub fn set_power(&mut self, power: f64) -> CoreResult<&mut Self> {
        let prev = self.power;
        self.power = power;
        if let Err(err) = self.validate() {
            self.power = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `sigma_iters`, rolling back on error.
    pub fn set_sigma_iters(&mut self, sigma_iters: usize) -> CoreResult<&mut Self> {
        let prev = self.sigma_iters;
        self.sigma_iters = sigma_iters;
        if let Err(err) = self.validate() {
            self.sigma_iters = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `sigma_tolerance`, rolling back on error.
    pub fn set_sigma_tolerance(&mut self, sigma_tolerance: f64) -> CoreResult<&mut Self> {
        let prev = self.sigma_tolerance;
        self.sigma_tolerance = sigma_tolerance;
        if let Err(err) = self.validate() {
            self.sigma_tolerance = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `symmetrization`, rolling back on error.
    pub fn set_symmetrization(
        &mut self,
        symmetrization: SymmetrizationMode,
    ) -> CoreResult<&mut Self> {
        let prev = self.symmetrization;
        self.symmetrization = symmetrization;
        if let Err(err) = self.validate() {
            self.symmetrization = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `stages`, rolling back on error.
    pub fn set_stages(&mut self, stages: Vec<TsNetStage>) -> CoreResult<&mut Self> {
        let prev = std::mem::replace(&mut self.stages, stages);
        if let Err(err) = self.validate() {
            self.stages = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `learning_rate`, rolling back on error.
    pub fn set_learning_rate(&mut self, learning_rate: f64) -> CoreResult<&mut Self> {
        let prev = self.learning_rate;
        self.learning_rate = learning_rate;
        if let Err(err) = self.validate() {
            self.learning_rate = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `jacobi_precondition`, rolling back on error.
    pub fn set_jacobi_precondition(&mut self, jacobi_precondition: bool) -> CoreResult<&mut Self> {
        let prev = self.jacobi_precondition;
        self.jacobi_precondition = jacobi_precondition;
        if let Err(err) = self.validate() {
            self.jacobi_precondition = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `momentum`, rolling back on error.
    pub fn set_momentum(&mut self, momentum: f64) -> CoreResult<&mut Self> {
        let prev = self.momentum;
        self.momentum = momentum;
        if let Err(err) = self.validate() {
            self.momentum = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `epsilon_r`, rolling back on error.
    pub fn set_epsilon_r(&mut self, epsilon_r: f64) -> CoreResult<&mut Self> {
        let prev = self.epsilon_r;
        self.epsilon_r = epsilon_r;
        if let Err(err) = self.validate() {
            self.epsilon_r = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `repulsion_kernel`, rolling back on error.
    pub fn set_repulsion_kernel(
        &mut self,
        repulsion_kernel: FieldRepulsionKernel,
    ) -> CoreResult<&mut Self> {
        let prev = self.repulsion_kernel;
        self.repulsion_kernel = repulsion_kernel;
        if let Err(err) = self.validate() {
            self.repulsion_kernel = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `entropy_kernel`, rolling back on error.
    pub fn set_entropy_kernel(&mut self, entropy_kernel: EntropyKernel) -> CoreResult<&mut Self> {
        let prev = self.entropy_kernel;
        self.entropy_kernel = entropy_kernel;
        if let Err(err) = self.validate() {
            self.entropy_kernel = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `final_lr_floor`, rolling back on error.
    pub fn set_final_lr_floor(&mut self, final_lr_floor: f64) -> CoreResult<&mut Self> {
        let prev = self.final_lr_floor;
        self.final_lr_floor = final_lr_floor;
        if let Err(err) = self.validate() {
            self.final_lr_floor = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `continuous_exag_cosine`, rolling back on error.
    pub fn set_continuous_exag_cosine(
        &mut self,
        continuous_exag_cosine: bool,
    ) -> CoreResult<&mut Self> {
        let prev = self.continuous_exag_cosine;
        self.continuous_exag_cosine = continuous_exag_cosine;
        if let Err(err) = self.validate() {
            self.continuous_exag_cosine = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `stage3_decay_tether_to_zero`, rolling back on error.
    pub fn set_stage3_decay_tether_to_zero(
        &mut self,
        stage3_decay_tether_to_zero: bool,
    ) -> CoreResult<&mut Self> {
        let prev = self.stage3_decay_tether_to_zero;
        self.stage3_decay_tether_to_zero = stage3_decay_tether_to_zero;
        if let Err(err) = self.validate() {
            self.stage3_decay_tether_to_zero = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `alpha_update_interval`, rolling back on error.
    pub fn set_alpha_update_interval(
        &mut self,
        alpha_update_interval: usize,
    ) -> CoreResult<&mut Self> {
        let prev = self.alpha_update_interval;
        self.alpha_update_interval = alpha_update_interval;
        if let Err(err) = self.validate() {
            self.alpha_update_interval = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `min_lambda_sum`, rolling back on error.
    pub fn set_min_lambda_sum(&mut self, min_lambda_sum: f64) -> CoreResult<&mut Self> {
        let prev = self.min_lambda_sum;
        self.min_lambda_sum = min_lambda_sum;
        if let Err(err) = self.validate() {
            self.min_lambda_sum = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `lr_warmup_steps`, rolling back on error.
    pub fn set_lr_warmup_steps(&mut self, lr_warmup_steps: usize) -> CoreResult<&mut Self> {
        let prev = self.lr_warmup_steps;
        self.lr_warmup_steps = lr_warmup_steps;
        if let Err(err) = self.validate() {
            self.lr_warmup_steps = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `max_step_norm`, rolling back on error.
    pub fn set_max_step_norm(&mut self, max_step_norm: Option<f64>) -> CoreResult<&mut Self> {
        let prev = self.max_step_norm;
        self.max_step_norm = max_step_norm;
        if let Err(err) = self.validate() {
            self.max_step_norm = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `adaptive_gains`, rolling back on error.
    pub fn set_adaptive_gains(&mut self, adaptive_gains: bool) -> CoreResult<&mut Self> {
        let prev = self.adaptive_gains;
        self.adaptive_gains = adaptive_gains;
        if let Err(err) = self.validate() {
            self.adaptive_gains = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `coarse_max_2hop_per_node`, rolling back on error.
    pub fn set_coarse_max_2hop_per_node(
        &mut self,
        coarse_max_2hop_per_node: Option<usize>,
    ) -> CoreResult<&mut Self> {
        let prev = self.coarse_max_2hop_per_node;
        self.coarse_max_2hop_per_node = coarse_max_2hop_per_node;
        if let Err(err) = self.validate() {
            self.coarse_max_2hop_per_node = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `twohop_shard_policy`, rolling back on error.
    pub fn set_twohop_shard_policy(
        &mut self,
        twohop_shard_policy: TwoHopShardPolicy,
    ) -> CoreResult<&mut Self> {
        let prev = self.twohop_shard_policy;
        self.twohop_shard_policy = twohop_shard_policy;
        if let Err(err) = self.validate() {
            self.twohop_shard_policy = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `accel_policy`, rolling back on error.
    pub fn set_accel_policy(&mut self, accel_policy: FieldAccelPolicy) -> CoreResult<&mut Self> {
        let prev = self.accel_policy;
        self.accel_policy = accel_policy;
        if let Err(err) = self.validate() {
            self.accel_policy = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `polish_config`, rolling back on error.
    pub fn set_scale_normalized_polish(
        &mut self,
        polish_config: Option<ScaleNormalizedPolishConfig>,
    ) -> CoreResult<&mut Self> {
        let prev = self.polish_config;
        self.polish_config = polish_config;
        if let Err(err) = self.validate() {
            self.polish_config = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `amari_alpha`, rolling back on error.
    pub fn set_amari_alpha(&mut self, amari_alpha: Option<f64>) -> CoreResult<&mut Self> {
        let prev = self.amari_alpha;
        self.amari_alpha = amari_alpha;
        if let Err(err) = self.validate() {
            self.amari_alpha = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `exaggeration_schedule`, rolling back on error.
    pub fn set_exaggeration_schedule(
        &mut self,
        exaggeration_schedule: ExaggerationSchedulePolicy,
    ) -> CoreResult<&mut Self> {
        let prev = self.exaggeration_schedule;
        self.exaggeration_schedule = exaggeration_schedule;
        if let Err(err) = self.validate() {
            self.exaggeration_schedule = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `release_damping`, rolling back on error.
    pub fn set_release_damping(
        &mut self,
        release_damping: ExaggerationReleasePolicy,
    ) -> CoreResult<&mut Self> {
        let prev = self.release_damping;
        self.release_damping = release_damping;
        if let Err(err) = self.validate() {
            self.release_damping = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `seed`, rolling back on error.
    pub fn set_seed(&mut self, seed: u64) -> CoreResult<&mut Self> {
        let prev = self.seed;
        self.seed = seed;
        if let Err(err) = self.validate() {
            self.seed = prev;
            return Err(err);
        }
        Ok(self)
    }
}

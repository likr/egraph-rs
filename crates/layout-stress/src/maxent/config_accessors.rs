//! Getters and checked setters for [`MaxentStressConfig`].

use egraph_core::CoreResult;

use super::config::MaxentStressConfig;

impl MaxentStressConfig {
    /// Returns the optional explicit repulsion exponent `q > -2.0`.
    #[inline]
    pub fn q(&self) -> Option<f64> {
        self.q
    }

    /// Returns the initial annealing repulsion weight `alpha_init >= 0.0`.
    #[inline]
    pub fn alpha_init(&self) -> f64 {
        self.alpha_init
    }

    /// Returns the multiplicative annealing decay factor in `(0.0, 1.0]`.
    #[inline]
    pub fn alpha_decay(&self) -> f64 {
        self.alpha_decay
    }

    /// Returns the minimum floor `alpha_min >= 0.0` for annealing repulsion weight.
    #[inline]
    pub fn alpha_min(&self) -> f64 {
        self.alpha_min
    }

    /// Returns the number of outer annealing stages.
    #[inline]
    pub fn stages(&self) -> usize {
        self.stages
    }

    /// Returns the maximum majorization steps per annealing stage.
    #[inline]
    pub fn steps_per_stage(&self) -> usize {
        self.steps_per_stage
    }

    /// Returns the relative position change convergence tolerance `tol`.
    #[inline]
    pub fn tol(&self) -> f64 {
        self.tol
    }

    /// Returns the relative residual tolerance passed to `AmgPcgSolver`.
    #[inline]
    pub fn cg_tol(&self) -> f64 {
        self.cg_tol
    }

    /// Returns the maximum PCG iterations per linear solve.
    #[inline]
    pub fn cg_max_iters(&self) -> usize {
        self.cg_max_iters
    }

    /// Returns the softening squared distance `eps_sq > 0.0`.
    #[inline]
    pub fn eps_sq(&self) -> f64 {
        self.eps_sq
    }

    /// Returns the span threshold below which an initial layout is treated as collapsed.
    #[inline]
    pub fn collapsed_span_eps(&self) -> f64 {
        self.collapsed_span_eps
    }

    /// Returns the minimum norm floor for the relative step-change denominator.
    #[inline]
    pub fn min_norm_sq_sum(&self) -> f64 {
        self.min_norm_sq_sum
    }

    /// Returns the deterministic PRNG seed.
    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Validates and sets `q`, rolling back on error.
    pub fn set_q(&mut self, q: Option<f64>) -> CoreResult<&mut Self> {
        let prev = self.q;
        self.q = q;
        if let Err(err) = self.validate() {
            self.q = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `alpha_init`, rolling back on error.
    pub fn set_alpha_init(&mut self, alpha_init: f64) -> CoreResult<&mut Self> {
        let prev = self.alpha_init;
        self.alpha_init = alpha_init;
        if let Err(err) = self.validate() {
            self.alpha_init = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `alpha_decay`, rolling back on error.
    pub fn set_alpha_decay(&mut self, alpha_decay: f64) -> CoreResult<&mut Self> {
        let prev = self.alpha_decay;
        self.alpha_decay = alpha_decay;
        if let Err(err) = self.validate() {
            self.alpha_decay = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `alpha_min`, rolling back on error.
    pub fn set_alpha_min(&mut self, alpha_min: f64) -> CoreResult<&mut Self> {
        let prev = self.alpha_min;
        self.alpha_min = alpha_min;
        if let Err(err) = self.validate() {
            self.alpha_min = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `stages`, rolling back on error.
    pub fn set_stages(&mut self, stages: usize) -> CoreResult<&mut Self> {
        let prev = self.stages;
        self.stages = stages;
        if let Err(err) = self.validate() {
            self.stages = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `steps_per_stage`, rolling back on error.
    pub fn set_steps_per_stage(&mut self, steps_per_stage: usize) -> CoreResult<&mut Self> {
        let prev = self.steps_per_stage;
        self.steps_per_stage = steps_per_stage;
        if let Err(err) = self.validate() {
            self.steps_per_stage = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `tol`, rolling back on error.
    pub fn set_tol(&mut self, tol: f64) -> CoreResult<&mut Self> {
        let prev = self.tol;
        self.tol = tol;
        if let Err(err) = self.validate() {
            self.tol = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `cg_tol`, rolling back on error.
    pub fn set_cg_tol(&mut self, cg_tol: f64) -> CoreResult<&mut Self> {
        let prev = self.cg_tol;
        self.cg_tol = cg_tol;
        if let Err(err) = self.validate() {
            self.cg_tol = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `cg_max_iters`, rolling back on error.
    pub fn set_cg_max_iters(&mut self, cg_max_iters: usize) -> CoreResult<&mut Self> {
        let prev = self.cg_max_iters;
        self.cg_max_iters = cg_max_iters;
        if let Err(err) = self.validate() {
            self.cg_max_iters = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `eps_sq`, rolling back on error.
    pub fn set_eps_sq(&mut self, eps_sq: f64) -> CoreResult<&mut Self> {
        let prev = self.eps_sq;
        self.eps_sq = eps_sq;
        if let Err(err) = self.validate() {
            self.eps_sq = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `collapsed_span_eps`, rolling back on error.
    pub fn set_collapsed_span_eps(&mut self, collapsed_span_eps: f64) -> CoreResult<&mut Self> {
        let prev = self.collapsed_span_eps;
        self.collapsed_span_eps = collapsed_span_eps;
        if let Err(err) = self.validate() {
            self.collapsed_span_eps = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `min_norm_sq_sum`, rolling back on error.
    pub fn set_min_norm_sq_sum(&mut self, min_norm_sq_sum: f64) -> CoreResult<&mut Self> {
        let prev = self.min_norm_sq_sum;
        self.min_norm_sq_sum = min_norm_sq_sum;
        if let Err(err) = self.validate() {
            self.min_norm_sq_sum = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `seed`, rolling back on error.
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

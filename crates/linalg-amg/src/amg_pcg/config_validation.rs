use egraph_core::{CoreError, CoreResult};

use super::config::{AmgCyclePolicy, AmgPcgConfig};

impl AmgPcgConfig {
    /// Validates and sets `rel_tol`, rolling back on error.
    pub fn set_rel_tol(&mut self, v: f64) -> CoreResult<&mut Self> {
        let p = self.rel_tol;
        self.rel_tol = v;
        if let Err(e) = self.validate() {
            self.rel_tol = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates and sets `abs_tol`, rolling back on error.
    pub fn set_abs_tol(&mut self, v: f64) -> CoreResult<&mut Self> {
        let p = self.abs_tol;
        self.abs_tol = v;
        if let Err(e) = self.validate() {
            self.abs_tol = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates and sets `max_iterations`, rolling back on error.
    pub fn set_max_iterations(&mut self, v: usize) -> CoreResult<&mut Self> {
        let p = self.max_iterations;
        self.max_iterations = v;
        if let Err(e) = self.validate() {
            self.max_iterations = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates and sets `theta`, rolling back on error.
    pub fn set_theta(&mut self, v: f64) -> CoreResult<&mut Self> {
        let p = self.theta;
        self.theta = v;
        if let Err(e) = self.validate() {
            self.theta = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates and sets `max_levels`, rolling back on error.
    pub fn set_max_levels(&mut self, v: usize) -> CoreResult<&mut Self> {
        let p = self.max_levels;
        self.max_levels = v;
        if let Err(e) = self.validate() {
            self.max_levels = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates and sets `max_coarse_size`, rolling back on error.
    pub fn set_max_coarse_size(&mut self, v: usize) -> CoreResult<&mut Self> {
        let p = self.max_coarse_size;
        self.max_coarse_size = v;
        if let Err(e) = self.validate() {
            self.max_coarse_size = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates and sets `pre_sweeps`, rolling back on error.
    pub fn set_pre_sweeps(&mut self, v: usize) -> CoreResult<&mut Self> {
        let p = self.pre_sweeps;
        self.pre_sweeps = v;
        if let Err(e) = self.validate() {
            self.pre_sweeps = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates and sets `post_sweeps`, rolling back on error.
    pub fn set_post_sweeps(&mut self, v: usize) -> CoreResult<&mut Self> {
        let p = self.post_sweeps;
        self.post_sweeps = v;
        if let Err(e) = self.validate() {
            self.post_sweeps = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates and sets `max_agg_size`, rolling back on error.
    pub fn set_max_agg_size(&mut self, v: usize) -> CoreResult<&mut Self> {
        let p = self.max_agg_size;
        self.max_agg_size = v;
        if let Err(e) = self.validate() {
            self.max_agg_size = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates and sets `diag_eps`, rolling back on error.
    pub fn set_diag_eps(&mut self, v: f64) -> CoreResult<&mut Self> {
        let p = self.diag_eps;
        self.diag_eps = v;
        if let Err(e) = self.validate() {
            self.diag_eps = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates and sets `eig_eps`, rolling back on error.
    pub fn set_eig_eps(&mut self, v: f64) -> CoreResult<&mut Self> {
        let p = self.eig_eps;
        self.eig_eps = v;
        if let Err(e) = self.validate() {
            self.eig_eps = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates and sets `sym_tol`, rolling back on error.
    pub fn set_sym_tol(&mut self, v: f64) -> CoreResult<&mut Self> {
        let p = self.sym_tol;
        self.sym_tol = v;
        if let Err(e) = self.validate() {
            self.sym_tol = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates configuration and sets `seed`, rolling back on error.
    pub fn set_seed(&mut self, v: u64) -> CoreResult<&mut Self> {
        let p = self.seed;
        self.seed = v;
        if let Err(e) = self.validate() {
            self.seed = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates configuration and sets `randomize_ties`, rolling back on error.
    pub fn set_randomize_ties(&mut self, v: bool) -> CoreResult<&mut Self> {
        let p = self.randomize_ties;
        self.randomize_ties = v;
        if let Err(e) = self.validate() {
            self.randomize_ties = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates and sets `residual_recompute_interval`, rolling back on error.
    pub fn set_residual_recompute_interval(&mut self, v: usize) -> CoreResult<&mut Self> {
        let p = self.residual_recompute_interval;
        self.residual_recompute_interval = v;
        if let Err(e) = self.validate() {
            self.residual_recompute_interval = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates and sets `stalled_coarsest_sgs_sweeps`, rolling back on error.
    pub fn set_stalled_coarsest_sgs_sweeps(&mut self, v: usize) -> CoreResult<&mut Self> {
        let p = self.stalled_coarsest_sgs_sweeps;
        self.stalled_coarsest_sgs_sweeps = v;
        if let Err(e) = self.validate() {
            self.stalled_coarsest_sgs_sweeps = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates and sets `smoother_diag_eps`, rolling back on error.
    pub fn set_smoother_diag_eps(&mut self, v: f64) -> CoreResult<&mut Self> {
        let p = self.smoother_diag_eps;
        self.smoother_diag_eps = v;
        if let Err(e) = self.validate() {
            self.smoother_diag_eps = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates and sets `jacobi_coarsest_max_sweeps`, rolling back on error.
    pub fn set_jacobi_coarsest_max_sweeps(&mut self, v: usize) -> CoreResult<&mut Self> {
        let p = self.jacobi_coarsest_max_sweeps;
        self.jacobi_coarsest_max_sweeps = v;
        if let Err(e) = self.validate() {
            self.jacobi_coarsest_max_sweeps = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates and sets `jacobi_coarsest_tol`, rolling back on error.
    pub fn set_jacobi_coarsest_tol(&mut self, v: f64) -> CoreResult<&mut Self> {
        let p = self.jacobi_coarsest_tol;
        self.jacobi_coarsest_tol = v;
        if let Err(e) = self.validate() {
            self.jacobi_coarsest_tol = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates configuration and sets `cycle_policy`, rolling back on error.
    pub fn set_cycle_policy(&mut self, v: AmgCyclePolicy) -> CoreResult<&mut Self> {
        let p = self.cycle_policy;
        self.cycle_policy = v;
        if let Err(e) = self.validate() {
            self.cycle_policy = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates all AMG-PCG configuration hyperparameters.
    pub fn validate(&self) -> CoreResult<()> {
        if !self.rel_tol.is_finite() {
            return Err(CoreError::non_finite("AmgPcgConfig::rel_tol"));
        }
        if self.rel_tol < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "rel_tol must be >= 0.0, got {}",
                self.rel_tol
            )));
        }
        if !self.abs_tol.is_finite() {
            return Err(CoreError::non_finite("AmgPcgConfig::abs_tol"));
        }
        if self.abs_tol < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "abs_tol must be >= 0.0, got {}",
                self.abs_tol
            )));
        }
        if self.max_iterations == 0 {
            return Err(CoreError::invalid_input("max_iterations must be >= 1"));
        }
        if !self.theta.is_finite() {
            return Err(CoreError::non_finite("AmgPcgConfig::theta"));
        }
        if !(0.0..1.0).contains(&self.theta) {
            return Err(CoreError::invalid_input(format!(
                "theta must be in [0.0, 1.0), got {}",
                self.theta
            )));
        }
        if self.max_levels == 0 {
            return Err(CoreError::invalid_input("max_levels must be >= 1"));
        }
        if self.max_coarse_size == 0 {
            return Err(CoreError::invalid_input("max_coarse_size must be >= 1"));
        }
        if self.max_agg_size < 2 {
            return Err(CoreError::invalid_input(format!(
                "max_agg_size must be >= 2, got {}",
                self.max_agg_size
            )));
        }
        if !self.diag_eps.is_finite() || self.diag_eps < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "diag_eps must be finite and >= 0.0, got {}",
                self.diag_eps
            )));
        }
        if !self.eig_eps.is_finite() || self.eig_eps < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "eig_eps must be finite and >= 0.0, got {}",
                self.eig_eps
            )));
        }
        if !self.sym_tol.is_finite() || self.sym_tol < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "sym_tol must be finite and >= 0.0, got {}",
                self.sym_tol
            )));
        }
        if self.residual_recompute_interval == 0 {
            return Err(CoreError::invalid_input(
                "residual_recompute_interval must be >= 1",
            ));
        }
        if self.stalled_coarsest_sgs_sweeps == 0 {
            return Err(CoreError::invalid_input(
                "stalled_coarsest_sgs_sweeps must be >= 1",
            ));
        }
        if !self.smoother_diag_eps.is_finite() {
            return Err(CoreError::non_finite("AmgPcgConfig::smoother_diag_eps"));
        }
        if self.smoother_diag_eps < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "smoother_diag_eps must be finite and >= 0.0, got {}",
                self.smoother_diag_eps
            )));
        }
        if self.jacobi_coarsest_max_sweeps == 0 {
            return Err(CoreError::invalid_input(
                "jacobi_coarsest_max_sweeps must be >= 1",
            ));
        }
        if !self.jacobi_coarsest_tol.is_finite() {
            return Err(CoreError::non_finite("AmgPcgConfig::jacobi_coarsest_tol"));
        }
        if self.jacobi_coarsest_tol <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "jacobi_coarsest_tol must be finite and > 0.0, got {}",
                self.jacobi_coarsest_tol
            )));
        }
        Ok(())
    }
}

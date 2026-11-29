use egraph_core::CoreResult;

use super::config_snap::SnapTFdpConfig;

impl SnapTFdpConfig {
    /// Returns the total optimization iterations.
    #[inline]
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// Returns the uniform random negative sample budget per edge.
    #[inline]
    pub fn negatives_per_edge(&self) -> usize {
        self.negatives_per_edge
    }

    /// Returns the initial learning rate.
    #[inline]
    pub fn learning_rate(&self) -> f64 {
        self.learning_rate
    }

    /// Returns the bounded $t$-FDP edge attraction scale `alpha`.
    #[inline]
    pub fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Returns the Student-$t$ repulsion multiplier `repulsion_scale`.
    #[inline]
    pub fn repulsion_scale(&self) -> f64 {
        self.repulsion_scale
    }

    /// Returns the initial repulsion annealing weight `rho_start`.
    #[inline]
    pub fn rho_start(&self) -> f64 {
        self.rho_start
    }

    /// Returns the final repulsion annealing weight `rho_end`.
    #[inline]
    pub fn rho_end(&self) -> f64 {
        self.rho_end
    }

    /// Returns the annealing exponent `rho_power`.
    #[inline]
    pub fn rho_power(&self) -> f64 {
        self.rho_power
    }

    /// Returns the degree-attenuation exponent `degree_beta`.
    #[inline]
    pub fn degree_beta(&self) -> f64 {
        self.degree_beta
    }

    /// Returns whether bounded edge attraction (`8 / (1 + d^2)`) is enabled.
    #[inline]
    pub fn bounded_attraction(&self) -> bool {
        self.bounded_attraction
    }

    /// Returns the explicit deterministic RNG seed.
    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Returns the maximum attractive step coefficient `max_attr_step`.
    #[inline]
    pub fn max_attr_step(&self) -> f64 {
        self.max_attr_step
    }

    /// Returns the maximum repulsive step coefficient `max_rep_step`.
    #[inline]
    pub fn max_rep_step(&self) -> f64 {
        self.max_rep_step
    }

    /// Validates and sets `iterations`, rolling back on error.
    pub fn set_iterations(&mut self, iterations: usize) -> CoreResult<&mut Self> {
        let prev = self.iterations;
        self.iterations = iterations;
        if let Err(err) = self.validate() {
            self.iterations = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `negatives_per_edge`, rolling back on error.
    pub fn set_negatives_per_edge(&mut self, negatives_per_edge: usize) -> CoreResult<&mut Self> {
        let prev = self.negatives_per_edge;
        self.negatives_per_edge = negatives_per_edge;
        if let Err(err) = self.validate() {
            self.negatives_per_edge = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `learning_rate`, rolling back on error.
    pub fn set_learning_rate(&mut self, learning_rate: f64) -> CoreResult<&mut Self> {
        let prev = self.learning_rate;
        self.learning_rate = learning_rate;
        if let Err(err) = self.validate() {
            self.learning_rate = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `alpha`, rolling back on error.
    pub fn set_alpha(&mut self, alpha: f64) -> CoreResult<&mut Self> {
        let prev = self.alpha;
        self.alpha = alpha;
        if let Err(err) = self.validate() {
            self.alpha = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `repulsion_scale`, rolling back on error.
    pub fn set_repulsion_scale(&mut self, repulsion_scale: f64) -> CoreResult<&mut Self> {
        let prev = self.repulsion_scale;
        self.repulsion_scale = repulsion_scale;
        if let Err(err) = self.validate() {
            self.repulsion_scale = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `rho_start`, rolling back on error.
    pub fn set_rho_start(&mut self, rho_start: f64) -> CoreResult<&mut Self> {
        let prev = self.rho_start;
        self.rho_start = rho_start;
        if let Err(err) = self.validate() {
            self.rho_start = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `rho_end`, rolling back on error.
    pub fn set_rho_end(&mut self, rho_end: f64) -> CoreResult<&mut Self> {
        let prev = self.rho_end;
        self.rho_end = rho_end;
        if let Err(err) = self.validate() {
            self.rho_end = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `rho_power`, rolling back on error.
    pub fn set_rho_power(&mut self, rho_power: f64) -> CoreResult<&mut Self> {
        let prev = self.rho_power;
        self.rho_power = rho_power;
        if let Err(err) = self.validate() {
            self.rho_power = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `degree_beta`, rolling back on error.
    pub fn set_degree_beta(&mut self, degree_beta: f64) -> CoreResult<&mut Self> {
        let prev = self.degree_beta;
        self.degree_beta = degree_beta;
        if let Err(err) = self.validate() {
            self.degree_beta = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `bounded_attraction`, rolling back on error.
    pub fn set_bounded_attraction(&mut self, bounded_attraction: bool) -> CoreResult<&mut Self> {
        let prev = self.bounded_attraction;
        self.bounded_attraction = bounded_attraction;
        if let Err(err) = self.validate() {
            self.bounded_attraction = prev;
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

    /// Validates and sets `max_attr_step`, rolling back on error.
    pub fn set_max_attr_step(&mut self, max_attr_step: f64) -> CoreResult<&mut Self> {
        let prev = self.max_attr_step;
        self.max_attr_step = max_attr_step;
        if let Err(err) = self.validate() {
            self.max_attr_step = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `max_rep_step`, rolling back on error.
    pub fn set_max_rep_step(&mut self, max_rep_step: f64) -> CoreResult<&mut Self> {
        let prev = self.max_rep_step;
        self.max_rep_step = max_rep_step;
        if let Err(err) = self.validate() {
            self.max_rep_step = prev;
            return Err(err);
        }
        Ok(self)
    }
}

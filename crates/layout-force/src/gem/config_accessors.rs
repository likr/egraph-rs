//! Getters, builders, and checked setters for [`GemConfig`].

use egraph_core::CoreResult;

use super::config::GemConfig;

impl GemConfig {
    /// Returns the desired ideal edge length.
    #[inline]
    pub fn edge_length(&self) -> f64 {
        self.edge_length
    }

    /// Returns the gravitational attraction coefficient toward the barycenter.
    #[inline]
    pub fn gravity(&self) -> f64 {
        self.gravity
    }

    /// Returns the initial per-vertex local temperature `t_init`.
    #[inline]
    pub fn t_init(&self) -> f64 {
        self.t_init
    }

    /// Returns the maximum per-vertex local temperature `t_max`.
    #[inline]
    pub fn t_max(&self) -> f64 {
        self.t_max
    }

    /// Returns the global mean-temperature convergence threshold `t_min`.
    #[inline]
    pub fn t_min(&self) -> f64 {
        self.t_min
    }

    /// Returns the optional maximum iteration cap.
    #[inline]
    pub fn max_iterations(&self) -> Option<usize> {
        self.max_iterations
    }

    /// Returns the oscillation detection opening angle in `(0, PI]`.
    #[inline]
    pub fn oscillation_angle(&self) -> f64 {
        self.oscillation_angle
    }

    /// Returns the rotation detection opening angle in `(0, PI]`.
    #[inline]
    pub fn rotation_angle(&self) -> f64 {
        self.rotation_angle
    }

    /// Returns the oscillation sensitivity `sigma_o >= 0`.
    #[inline]
    pub fn oscillation_sensitivity(&self) -> f64 {
        self.oscillation_sensitivity
    }

    /// Returns the optional rotation sensitivity `sigma_r >= 0`.
    #[inline]
    pub fn rotation_sensitivity(&self) -> Option<f64> {
        self.rotation_sensitivity
    }

    /// Returns the random impulse perturbation magnitude.
    #[inline]
    pub fn perturbation(&self) -> f64 {
        self.perturbation
    }

    /// Returns the minimum squared pairwise distance threshold.
    #[inline]
    pub fn min_dist_sq(&self) -> f64 {
        self.min_dist_sq
    }

    /// Returns the minimum impulse norm threshold.
    #[inline]
    pub fn min_norm(&self) -> f64 {
        self.min_norm
    }

    /// Returns the explicit deterministic RNG seed.
    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Sets the desired ideal edge length.
    pub fn with_edge_length(mut self, edge_length: f64) -> Self {
        self.edge_length = edge_length;
        self
    }

    /// Sets the gravitational attraction coefficient toward the barycenter.
    pub fn with_gravity(mut self, gravity: f64) -> Self {
        self.gravity = gravity;
        self
    }

    /// Sets the initial per-vertex local temperature `t_init`.
    pub fn with_t_init(mut self, t_init: f64) -> Self {
        self.t_init = t_init;
        self
    }

    /// Sets the maximum per-vertex local temperature `t_max`.
    pub fn with_t_max(mut self, t_max: f64) -> Self {
        self.t_max = t_max;
        self
    }

    /// Sets the global mean-temperature convergence threshold `t_min`.
    pub fn with_t_min(mut self, t_min: f64) -> Self {
        self.t_min = t_min;
        self
    }

    /// Sets an optional maximum iteration cap.
    pub fn with_max_iterations(mut self, max_iterations: Option<usize>) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Sets the oscillation detection opening angle in `(0, PI]`.
    pub fn with_oscillation_angle(mut self, oscillation_angle: f64) -> Self {
        self.oscillation_angle = oscillation_angle;
        self
    }

    /// Sets the rotation detection opening angle in `(0, PI]`.
    pub fn with_rotation_angle(mut self, rotation_angle: f64) -> Self {
        self.rotation_angle = rotation_angle;
        self
    }

    /// Sets the oscillation sensitivity `sigma_o >= 0`.
    pub fn with_oscillation_sensitivity(mut self, oscillation_sensitivity: f64) -> Self {
        self.oscillation_sensitivity = oscillation_sensitivity;
        self
    }

    /// Sets the optional rotation sensitivity `sigma_r >= 0`.
    pub fn with_rotation_sensitivity(mut self, rotation_sensitivity: Option<f64>) -> Self {
        self.rotation_sensitivity = rotation_sensitivity;
        self
    }

    /// Sets the random impulse perturbation magnitude.
    pub fn with_perturbation(mut self, perturbation: f64) -> Self {
        self.perturbation = perturbation;
        self
    }

    /// Sets the minimum squared pairwise distance threshold.
    pub fn with_min_dist_sq(mut self, min_dist_sq: f64) -> Self {
        self.min_dist_sq = min_dist_sq;
        self
    }

    /// Sets the minimum impulse norm threshold.
    pub fn with_min_norm(mut self, min_norm: f64) -> Self {
        self.min_norm = min_norm;
        self
    }

    /// Sets the explicit deterministic RNG seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Validates and sets `edge_length`, rolling back on error.
    pub fn set_edge_length(&mut self, edge_length: f64) -> CoreResult<&mut Self> {
        let prev = self.edge_length;
        self.edge_length = edge_length;
        if let Err(err) = self.validate() {
            self.edge_length = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `gravity`, rolling back on error.
    pub fn set_gravity(&mut self, gravity: f64) -> CoreResult<&mut Self> {
        let prev = self.gravity;
        self.gravity = gravity;
        if let Err(err) = self.validate() {
            self.gravity = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `t_init`, rolling back on error.
    pub fn set_t_init(&mut self, t_init: f64) -> CoreResult<&mut Self> {
        let prev = self.t_init;
        self.t_init = t_init;
        if let Err(err) = self.validate() {
            self.t_init = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `t_max`, rolling back on error.
    pub fn set_t_max(&mut self, t_max: f64) -> CoreResult<&mut Self> {
        let prev = self.t_max;
        self.t_max = t_max;
        if let Err(err) = self.validate() {
            self.t_max = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `t_min`, rolling back on error.
    pub fn set_t_min(&mut self, t_min: f64) -> CoreResult<&mut Self> {
        let prev = self.t_min;
        self.t_min = t_min;
        if let Err(err) = self.validate() {
            self.t_min = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `max_iterations`, rolling back on error.
    pub fn set_max_iterations(&mut self, max_iterations: Option<usize>) -> CoreResult<&mut Self> {
        let prev = self.max_iterations;
        self.max_iterations = max_iterations;
        if let Err(err) = self.validate() {
            self.max_iterations = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `oscillation_angle`, rolling back on error.
    pub fn set_oscillation_angle(&mut self, oscillation_angle: f64) -> CoreResult<&mut Self> {
        let prev = self.oscillation_angle;
        self.oscillation_angle = oscillation_angle;
        if let Err(err) = self.validate() {
            self.oscillation_angle = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `rotation_angle`, rolling back on error.
    pub fn set_rotation_angle(&mut self, rotation_angle: f64) -> CoreResult<&mut Self> {
        let prev = self.rotation_angle;
        self.rotation_angle = rotation_angle;
        if let Err(err) = self.validate() {
            self.rotation_angle = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `oscillation_sensitivity`, rolling back on error.
    pub fn set_oscillation_sensitivity(
        &mut self,
        oscillation_sensitivity: f64,
    ) -> CoreResult<&mut Self> {
        let prev = self.oscillation_sensitivity;
        self.oscillation_sensitivity = oscillation_sensitivity;
        if let Err(err) = self.validate() {
            self.oscillation_sensitivity = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `rotation_sensitivity`, rolling back on error.
    pub fn set_rotation_sensitivity(
        &mut self,
        rotation_sensitivity: Option<f64>,
    ) -> CoreResult<&mut Self> {
        let prev = self.rotation_sensitivity;
        self.rotation_sensitivity = rotation_sensitivity;
        if let Err(err) = self.validate() {
            self.rotation_sensitivity = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `perturbation`, rolling back on error.
    pub fn set_perturbation(&mut self, perturbation: f64) -> CoreResult<&mut Self> {
        let prev = self.perturbation;
        self.perturbation = perturbation;
        if let Err(err) = self.validate() {
            self.perturbation = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `min_dist_sq`, rolling back on error.
    pub fn set_min_dist_sq(&mut self, min_dist_sq: f64) -> CoreResult<&mut Self> {
        let prev = self.min_dist_sq;
        self.min_dist_sq = min_dist_sq;
        if let Err(err) = self.validate() {
            self.min_dist_sq = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `min_norm`, rolling back on error.
    pub fn set_min_norm(&mut self, min_norm: f64) -> CoreResult<&mut Self> {
        let prev = self.min_norm;
        self.min_norm = min_norm;
        if let Err(err) = self.validate() {
            self.min_norm = prev;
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

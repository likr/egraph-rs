//! Getters and checked setters for [`KamadaKawaiConfig`].

use egraph_core::CoreResult;

use super::config::KamadaKawaiConfig;

impl KamadaKawaiConfig {
    /// Returns the outer gradient-norm convergence threshold `eps > 0`.
    #[inline]
    pub fn eps(&self) -> f64 {
        self.eps
    }

    /// Returns the maximum Newton-Raphson inner iterations per selected node.
    #[inline]
    pub fn max_inner_iters(&self) -> usize {
        self.max_inner_iters
    }

    /// Returns the optional cap on outer node-selection steps.
    #[inline]
    pub fn max_iterations(&self) -> Option<usize> {
        self.max_iterations
    }

    /// Returns the minimum tangent Hessian determinant/pivot tolerance.
    #[inline]
    pub fn hessian_det_tol(&self) -> f64 {
        self.hessian_det_tol
    }

    /// Returns the minimum pairwise geodesic separation threshold.
    #[inline]
    pub fn min_separation(&self) -> f64 {
        self.min_separation
    }

    /// Returns the maximum Newton step norm per inner iteration.
    #[inline]
    pub fn max_newton_step(&self) -> f64 {
        self.max_newton_step
    }

    /// Validates and sets `eps`, rolling back on error.
    pub fn set_eps(&mut self, eps: f64) -> CoreResult<&mut Self> {
        let prev = self.eps;
        self.eps = eps;
        if let Err(err) = self.validate() {
            self.eps = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `max_inner_iters`, rolling back on error.
    pub fn set_max_inner_iters(&mut self, max_inner_iters: usize) -> CoreResult<&mut Self> {
        let prev = self.max_inner_iters;
        self.max_inner_iters = max_inner_iters;
        if let Err(err) = self.validate() {
            self.max_inner_iters = prev;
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

    /// Validates and sets `hessian_det_tol`, rolling back on error.
    pub fn set_hessian_det_tol(&mut self, hessian_det_tol: f64) -> CoreResult<&mut Self> {
        let prev = self.hessian_det_tol;
        self.hessian_det_tol = hessian_det_tol;
        if let Err(err) = self.validate() {
            self.hessian_det_tol = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `min_separation`, rolling back on error.
    pub fn set_min_separation(&mut self, min_separation: f64) -> CoreResult<&mut Self> {
        let prev = self.min_separation;
        self.min_separation = min_separation;
        if let Err(err) = self.validate() {
            self.min_separation = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `max_newton_step`, rolling back on error.
    pub fn set_max_newton_step(&mut self, max_newton_step: f64) -> CoreResult<&mut Self> {
        let prev = self.max_newton_step;
        self.max_newton_step = max_newton_step;
        if let Err(err) = self.validate() {
            self.max_newton_step = prev;
            return Err(err);
        }
        Ok(self)
    }
}

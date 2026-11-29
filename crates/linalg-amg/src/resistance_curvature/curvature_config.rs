use egraph_core::{CoreError, CoreResult};

use super::resistance_config::EffectiveResistanceConfig;

/// Configuration for [`resistance_curvature_flow`](super::resistance_curvature_flow).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct ResistanceCurvatureConfig {
    /// Number of curvature-flow reweighting iterations (`default: 2`).
    pub steps: usize,
    /// Exponential step size $\eta \ge 0$ (`default: 0.2`).
    pub eta: f64,
    /// Symmetric clamp $\kappa_{\max} > 0$ on link curvatures during length updates (`default: 2.0`).
    pub kappa_max: f64,
    /// Positive floor enforced on edge lengths before mean normalization (`default: 1e-6`).
    pub min_edge_length: f64,
    /// Effective resistance solver configuration.
    pub resistance: EffectiveResistanceConfig,
    /// Threshold below which mean link curvature classifies as hyperbolic (`default: -0.05`).
    pub hyperbolic_threshold: f64,
    /// Threshold above which mean link curvature classifies as spherical (`default: 0.2`).
    pub spherical_threshold: f64,
    /// Maximum link-curvature standard deviation for flat regular graphs to classify as torus (`default: 0.05`).
    pub torus_std_threshold: f64,
    /// Maximum vertex degree coefficient of variation for flat closed graphs to qualify as torus (`>= 0.0`, default `0.02`).
    pub torus_deg_cv_threshold: f64,
}

impl Default for ResistanceCurvatureConfig {
    fn default() -> Self {
        Self {
            steps: 2,
            eta: 0.2,
            kappa_max: 2.0,
            min_edge_length: 1e-6,
            resistance: EffectiveResistanceConfig::default(),
            hyperbolic_threshold: -0.05,
            spherical_threshold: 0.2,
            torus_std_threshold: 0.05,
            torus_deg_cv_threshold: 0.02,
        }
    }
}

impl ResistanceCurvatureConfig {
    /// Creates a new [`ResistanceCurvatureConfig`] initialized with default parameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of curvature-flow reweighting iterations `steps`.
    #[inline]
    pub fn steps(&self) -> usize {
        self.steps
    }

    /// Returns the exponential step size `eta`.
    #[inline]
    pub fn eta(&self) -> f64 {
        self.eta
    }

    /// Returns the symmetric link-curvature clamp `kappa_max`.
    #[inline]
    pub fn kappa_max(&self) -> f64 {
        self.kappa_max
    }

    /// Returns the positive edge-length floor `min_edge_length`.
    #[inline]
    pub fn min_edge_length(&self) -> f64 {
        self.min_edge_length
    }

    /// Returns the effective resistance solver configuration `resistance`.
    #[inline]
    pub fn resistance(&self) -> &EffectiveResistanceConfig {
        &self.resistance
    }

    /// Returns the hyperbolic link-curvature classification threshold `hyperbolic_threshold`.
    #[inline]
    pub fn hyperbolic_threshold(&self) -> f64 {
        self.hyperbolic_threshold
    }

    /// Returns the spherical link-curvature classification threshold `spherical_threshold`.
    #[inline]
    pub fn spherical_threshold(&self) -> f64 {
        self.spherical_threshold
    }

    /// Returns the maximum link-curvature standard deviation for torus classification.
    #[inline]
    pub fn torus_std_threshold(&self) -> f64 {
        self.torus_std_threshold
    }

    /// Returns the maximum vertex degree coefficient of variation for torus classification.
    #[inline]
    pub fn torus_deg_cv_threshold(&self) -> f64 {
        self.torus_deg_cv_threshold
    }

    /// Sets the number of curvature-flow reweighting iterations `steps`.
    pub fn with_steps(mut self, steps: usize) -> Self {
        self.steps = steps;
        self
    }

    /// Sets the exponential step size `eta`.
    pub fn with_eta(mut self, eta: f64) -> Self {
        self.eta = eta;
        self
    }

    /// Sets the symmetric link-curvature clamp `kappa_max`.
    pub fn with_kappa_max(mut self, kappa_max: f64) -> Self {
        self.kappa_max = kappa_max;
        self
    }

    /// Sets the positive edge-length floor `min_edge_length`.
    pub fn with_min_edge_length(mut self, min_edge_length: f64) -> Self {
        self.min_edge_length = min_edge_length;
        self
    }

    /// Sets the effective resistance solver configuration `resistance`.
    pub fn with_resistance(mut self, resistance: EffectiveResistanceConfig) -> Self {
        self.resistance = resistance;
        self
    }

    /// Sets the hyperbolic link-curvature classification threshold `hyperbolic_threshold`.
    pub fn with_hyperbolic_threshold(mut self, hyperbolic_threshold: f64) -> Self {
        self.hyperbolic_threshold = hyperbolic_threshold;
        self
    }

    /// Sets the spherical link-curvature classification threshold `spherical_threshold`.
    pub fn with_spherical_threshold(mut self, spherical_threshold: f64) -> Self {
        self.spherical_threshold = spherical_threshold;
        self
    }

    /// Sets the maximum link-curvature standard deviation for torus classification `torus_std_threshold`.
    pub fn with_torus_std_threshold(mut self, torus_std_threshold: f64) -> Self {
        self.torus_std_threshold = torus_std_threshold;
        self
    }

    /// Sets the maximum vertex degree coefficient of variation for torus classification.
    pub fn with_torus_deg_cv_threshold(mut self, torus_deg_cv_threshold: f64) -> Self {
        self.torus_deg_cv_threshold = torus_deg_cv_threshold;
        self
    }

    /// Validates configuration and sets `steps`, rolling back on error.
    pub fn set_steps(&mut self, v: usize) -> CoreResult<&mut Self> {
        let p = self.steps;
        self.steps = v;
        if let Err(e) = self.validate() {
            self.steps = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates and sets `eta`, rolling back on error.
    pub fn set_eta(&mut self, v: f64) -> CoreResult<&mut Self> {
        let p = self.eta;
        self.eta = v;
        if let Err(e) = self.validate() {
            self.eta = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates and sets `kappa_max`, rolling back on error.
    pub fn set_kappa_max(&mut self, v: f64) -> CoreResult<&mut Self> {
        let p = self.kappa_max;
        self.kappa_max = v;
        if let Err(e) = self.validate() {
            self.kappa_max = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates and sets `min_edge_length`, rolling back on error.
    pub fn set_min_edge_length(&mut self, v: f64) -> CoreResult<&mut Self> {
        let p = self.min_edge_length;
        self.min_edge_length = v;
        if let Err(e) = self.validate() {
            self.min_edge_length = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates and sets `resistance`, rolling back on error.
    pub fn set_resistance(&mut self, v: EffectiveResistanceConfig) -> CoreResult<&mut Self> {
        let p = self.resistance.clone();
        self.resistance = v;
        if let Err(e) = self.validate() {
            self.resistance = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates and sets `hyperbolic_threshold`, rolling back on error.
    pub fn set_hyperbolic_threshold(&mut self, v: f64) -> CoreResult<&mut Self> {
        let p = self.hyperbolic_threshold;
        self.hyperbolic_threshold = v;
        if let Err(e) = self.validate() {
            self.hyperbolic_threshold = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates and sets `spherical_threshold`, rolling back on error.
    pub fn set_spherical_threshold(&mut self, v: f64) -> CoreResult<&mut Self> {
        let p = self.spherical_threshold;
        self.spherical_threshold = v;
        if let Err(e) = self.validate() {
            self.spherical_threshold = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates and sets `torus_std_threshold`, rolling back on error.
    pub fn set_torus_std_threshold(&mut self, v: f64) -> CoreResult<&mut Self> {
        let p = self.torus_std_threshold;
        self.torus_std_threshold = v;
        if let Err(e) = self.validate() {
            self.torus_std_threshold = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates and sets `torus_deg_cv_threshold`, rolling back on error.
    pub fn set_torus_deg_cv_threshold(&mut self, v: f64) -> CoreResult<&mut Self> {
        let p = self.torus_deg_cv_threshold;
        self.torus_deg_cv_threshold = v;
        if let Err(e) = self.validate() {
            self.torus_deg_cv_threshold = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates all resistance curvature flow parameters.
    pub fn validate(&self) -> CoreResult<()> {
        if !self.eta.is_finite() || self.eta < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "eta must be finite and >= 0.0, got {}",
                self.eta
            )));
        }
        if !self.kappa_max.is_finite() || self.kappa_max <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "kappa_max must be finite and > 0.0, got {}",
                self.kappa_max
            )));
        }
        if !self.min_edge_length.is_finite() || self.min_edge_length <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "min_edge_length must be finite and > 0.0, got {}",
                self.min_edge_length
            )));
        }
        if !self.hyperbolic_threshold.is_finite() {
            return Err(CoreError::non_finite(
                "ResistanceCurvatureConfig::hyperbolic_threshold",
            ));
        }
        if !self.spherical_threshold.is_finite() {
            return Err(CoreError::non_finite(
                "ResistanceCurvatureConfig::spherical_threshold",
            ));
        }
        if self.hyperbolic_threshold > self.spherical_threshold {
            return Err(CoreError::invalid_input(format!(
                "hyperbolic_threshold ({}) must be <= spherical_threshold ({})",
                self.hyperbolic_threshold, self.spherical_threshold
            )));
        }
        if !self.torus_std_threshold.is_finite() || self.torus_std_threshold < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "torus_std_threshold must be finite and >= 0.0, got {}",
                self.torus_std_threshold
            )));
        }
        if !self.torus_deg_cv_threshold.is_finite() {
            return Err(CoreError::non_finite(
                "ResistanceCurvatureConfig::torus_deg_cv_threshold",
            ));
        }
        if self.torus_deg_cv_threshold < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "torus_deg_cv_threshold must be finite and >= 0.0, got {}",
                self.torus_deg_cv_threshold
            )));
        }
        self.resistance.validate()
    }
}

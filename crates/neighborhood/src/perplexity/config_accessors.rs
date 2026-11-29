//! Validation, checked setters, and 2-hop adaptive perplexity helpers for [`PerplexityConfig`].

use egraph_core::{CoreError, CoreResult, Graph};

use super::config::{PerplexityConfig, SymmetrizationMode};

impl PerplexityConfig {
    /// Validates and sets `power`, rolling back on error.
    pub fn set_power(&mut self, power: f64) -> CoreResult<&mut Self> {
        let prev = self.power;
        self.power = power;
        if let Err(err) = self.validate() {
            self.power = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `sigma_iters`, rolling back on error.
    pub fn set_sigma_iters(&mut self, sigma_iters: usize) -> CoreResult<&mut Self> {
        let prev = self.sigma_iters;
        self.sigma_iters = sigma_iters;
        if let Err(err) = self.validate() {
            self.sigma_iters = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `sigma_tolerance`, rolling back on error.
    pub fn set_sigma_tolerance(&mut self, sigma_tolerance: f64) -> CoreResult<&mut Self> {
        let prev = self.sigma_tolerance;
        self.sigma_tolerance = sigma_tolerance;
        if let Err(err) = self.validate() {
            self.sigma_tolerance = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates configuration and sets `symmetrization`, rolling back on error.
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

    /// Validates and sets `nodewise_c`, rolling back on error.
    pub fn set_nodewise_c(&mut self, nodewise_c: f64) -> CoreResult<&mut Self> {
        let prev = self.nodewise_c;
        self.nodewise_c = nodewise_c;
        if let Err(err) = self.validate() {
            self.nodewise_c = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `nodewise_min_perplexity`, rolling back on error.
    pub fn set_nodewise_min_perplexity(
        &mut self,
        nodewise_min_perplexity: f64,
    ) -> CoreResult<&mut Self> {
        let prev = self.nodewise_min_perplexity;
        self.nodewise_min_perplexity = nodewise_min_perplexity;
        if let Err(err) = self.validate() {
            self.nodewise_min_perplexity = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `median_c`, rolling back on error.
    pub fn set_median_c(&mut self, median_c: f64) -> CoreResult<&mut Self> {
        let prev = self.median_c;
        self.median_c = median_c;
        if let Err(err) = self.validate() {
            self.median_c = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `median_min_perplexity`, rolling back on error.
    pub fn set_median_min_perplexity(
        &mut self,
        median_min_perplexity: f64,
    ) -> CoreResult<&mut Self> {
        let prev = self.median_min_perplexity;
        self.median_min_perplexity = median_min_perplexity;
        if let Err(err) = self.validate() {
            self.median_min_perplexity = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `max_perplexity`, rolling back on error.
    pub fn set_max_perplexity(&mut self, max_perplexity: f64) -> CoreResult<&mut Self> {
        let prev = self.max_perplexity;
        self.max_perplexity = max_perplexity;
        if let Err(err) = self.validate() {
            self.max_perplexity = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `min_prob_sum`, rolling back on error.
    pub fn set_min_prob_sum(&mut self, min_prob_sum: f64) -> CoreResult<&mut Self> {
        let prev = self.min_prob_sum;
        self.min_prob_sum = min_prob_sum;
        if let Err(err) = self.validate() {
            self.min_prob_sum = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `perplexity_margin`, rolling back on error.
    pub fn set_perplexity_margin(&mut self, perplexity_margin: f64) -> CoreResult<&mut Self> {
        let prev = self.perplexity_margin;
        self.perplexity_margin = perplexity_margin;
        if let Err(err) = self.validate() {
            self.perplexity_margin = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `fuzzy_threshold`, rolling back on error.
    pub fn set_fuzzy_threshold(&mut self, fuzzy_threshold: f64) -> CoreResult<&mut Self> {
        let prev = self.fuzzy_threshold;
        self.fuzzy_threshold = fuzzy_threshold;
        if let Err(err) = self.validate() {
            self.fuzzy_threshold = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `ab_fit_num_samples`, rolling back on error.
    pub fn set_ab_fit_num_samples(&mut self, ab_fit_num_samples: usize) -> CoreResult<&mut Self> {
        let prev = self.ab_fit_num_samples;
        self.ab_fit_num_samples = ab_fit_num_samples;
        if let Err(err) = self.validate() {
            self.ab_fit_num_samples = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates all fields of [`PerplexityConfig`].
    pub fn validate(&self) -> CoreResult<()> {
        if !self.power.is_finite() {
            return Err(CoreError::non_finite("PerplexityConfig::power"));
        }
        if self.power <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "PerplexityConfig::power must be > 0, got {}",
                self.power
            )));
        }
        if self.sigma_iters == 0 {
            return Err(CoreError::invalid_input(
                "PerplexityConfig::sigma_iters must be >= 1",
            ));
        }
        if !self.sigma_tolerance.is_finite() {
            return Err(CoreError::non_finite("PerplexityConfig::sigma_tolerance"));
        }
        if self.sigma_tolerance <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "PerplexityConfig::sigma_tolerance must be > 0, got {}",
                self.sigma_tolerance
            )));
        }
        if !self.nodewise_c.is_finite() {
            return Err(CoreError::non_finite("PerplexityConfig::nodewise_c"));
        }
        if self.nodewise_c <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "PerplexityConfig::nodewise_c must be > 0, got {}",
                self.nodewise_c
            )));
        }
        if !self.nodewise_min_perplexity.is_finite() {
            return Err(CoreError::non_finite(
                "PerplexityConfig::nodewise_min_perplexity",
            ));
        }
        if self.nodewise_min_perplexity <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "PerplexityConfig::nodewise_min_perplexity must be > 0, got {}",
                self.nodewise_min_perplexity
            )));
        }
        if !self.median_c.is_finite() {
            return Err(CoreError::non_finite("PerplexityConfig::median_c"));
        }
        if self.median_c <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "PerplexityConfig::median_c must be > 0, got {}",
                self.median_c
            )));
        }
        if !self.median_min_perplexity.is_finite() {
            return Err(CoreError::non_finite(
                "PerplexityConfig::median_min_perplexity",
            ));
        }
        if self.median_min_perplexity <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "PerplexityConfig::median_min_perplexity must be > 0, got {}",
                self.median_min_perplexity
            )));
        }
        if !self.max_perplexity.is_finite() {
            return Err(CoreError::non_finite("PerplexityConfig::max_perplexity"));
        }
        if self.max_perplexity < self.nodewise_min_perplexity {
            return Err(CoreError::invalid_input(format!(
                "PerplexityConfig::max_perplexity ({}) must be >= nodewise_min_perplexity ({})",
                self.max_perplexity, self.nodewise_min_perplexity
            )));
        }
        if self.max_perplexity < self.median_min_perplexity {
            return Err(CoreError::invalid_input(format!(
                "PerplexityConfig::max_perplexity ({}) must be >= median_min_perplexity ({})",
                self.max_perplexity, self.median_min_perplexity
            )));
        }
        if !self.min_prob_sum.is_finite() {
            return Err(CoreError::non_finite("PerplexityConfig::min_prob_sum"));
        }
        if self.min_prob_sum <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "PerplexityConfig::min_prob_sum must be > 0, got {}",
                self.min_prob_sum
            )));
        }
        if !self.perplexity_margin.is_finite() {
            return Err(CoreError::non_finite("PerplexityConfig::perplexity_margin"));
        }
        if self.perplexity_margin < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "PerplexityConfig::perplexity_margin must be >= 0, got {}",
                self.perplexity_margin
            )));
        }
        if !self.fuzzy_threshold.is_finite() {
            return Err(CoreError::non_finite("PerplexityConfig::fuzzy_threshold"));
        }
        if !(0.0..=1.0).contains(&self.fuzzy_threshold) {
            return Err(CoreError::invalid_input(format!(
                "PerplexityConfig::fuzzy_threshold must be in [0.0, 1.0], got {}",
                self.fuzzy_threshold
            )));
        }
        if self.ab_fit_num_samples == 0 {
            return Err(CoreError::invalid_input(
                "PerplexityConfig::ab_fit_num_samples must be >= 1",
            ));
        }
        Ok(())
    }

    /// Computes per-node 2-hop adaptive perplexities using `nodewise_c`,
    /// `nodewise_min_perplexity`, and `max_perplexity`.
    pub fn compute_nodewise_2hop_perplexities<W>(&self, graph: &Graph<W>) -> CoreResult<Vec<f64>> {
        self.validate()?;
        super::two_hop::compute_nodewise_2hop_perplexities(
            graph,
            self.nodewise_c,
            self.nodewise_min_perplexity,
            self.max_perplexity,
        )
    }

    /// Computes the scalar median 2-hop adaptive perplexity using `median_c`,
    /// `median_min_perplexity`, and `max_perplexity`.
    pub fn compute_median_2hop_perplexity<W>(&self, graph: &Graph<W>) -> CoreResult<f64> {
        self.validate()?;
        super::two_hop::compute_median_2hop_perplexity(
            graph,
            self.median_c,
            self.median_min_perplexity,
            self.max_perplexity,
        )
    }
}

//! Perplexity configuration and symmetrization strategies for sparse probability computation.

/// Symmetrization strategy applied to directed conditional probabilities or graph affinities.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SymmetrizationMode {
    /// Standard t-SNE joint normalization: $P_{ij} = (p_{j|i} + p_{i|j}) / (2 N)$.
    #[default]
    StandardTsne,
    /// Explicit row-normalized symmetrization: $P = (D_{\mathrm{row}}^{-1} A + A^T D_{\mathrm{row}}^{-1}) / (2 N)$.
    RowNormalized,
}

/// Configuration for perplexity-based sparse probability and fuzzy simplicial set computation.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct PerplexityConfig {
    /// Power exponent applied to normalized distances `(d / max_d)^power` (`default: 2.0`).
    pub power: f64,
    /// Maximum binary-search iterations for conditional entropy matching (`default: 50`).
    pub sigma_iters: usize,
    /// Entropy convergence tolerance (`default: 1e-5`).
    pub sigma_tolerance: f64,
    /// Symmetrization strategy (`default: SymmetrizationMode::StandardTsne`).
    pub symmetrization: SymmetrizationMode,
    /// Multiplier $c$ for node-wise 2-hop adaptive perplexity (`default: 0.9`).
    pub nodewise_c: f64,
    /// Lower clamp for node-wise 2-hop adaptive perplexity (`default: 5.0`).
    pub nodewise_min_perplexity: f64,
    /// Multiplier $c$ for median 2-hop adaptive perplexity (`default: 1.5`).
    pub median_c: f64,
    /// Lower clamp for median 2-hop adaptive perplexity (`default: 15.0`).
    pub median_min_perplexity: f64,
    /// Upper clamp for 2-hop adaptive perplexity (`default: 1200.0`).
    pub max_perplexity: f64,
    /// Minimum probability weight sum floor in entropy binary search (`default: 1e-12`).
    pub min_prob_sum: f64,
    /// Safety margin subtracted from row degree when clamping target perplexity (`default: 0.01`).
    pub perplexity_margin: f64,
    /// Edge threshold below which fuzzy simplicial set probabilities are dropped (`default: 1e-7`).
    pub fuzzy_threshold: f64,
    /// Number of distance samples used by Levenberg-Marquardt `(a, b)` curve fitting (`default: 300`).
    pub ab_fit_num_samples: usize,
}

impl Default for PerplexityConfig {
    fn default() -> Self {
        Self {
            power: 2.0,
            sigma_iters: 50,
            sigma_tolerance: 1e-5,
            symmetrization: SymmetrizationMode::StandardTsne,
            nodewise_c: 0.9,
            nodewise_min_perplexity: 5.0,
            median_c: 1.5,
            median_min_perplexity: 15.0,
            max_perplexity: 1200.0,
            min_prob_sum: 1e-12,
            perplexity_margin: 0.01,
            fuzzy_threshold: 1e-7,
            ab_fit_num_samples: 300,
        }
    }
}

impl PerplexityConfig {
    /// Creates a new [`PerplexityConfig`] initialized with default values.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the distance power exponent `power`.
    #[inline]
    pub fn power(&self) -> f64 {
        self.power
    }

    /// Returns the maximum conditional entropy binary-search iterations `sigma_iters`.
    #[inline]
    pub fn sigma_iters(&self) -> usize {
        self.sigma_iters
    }

    /// Returns the conditional entropy convergence tolerance `sigma_tolerance`.
    #[inline]
    pub fn sigma_tolerance(&self) -> f64 {
        self.sigma_tolerance
    }

    /// Returns the symmetrization strategy `symmetrization`.
    #[inline]
    pub fn symmetrization(&self) -> SymmetrizationMode {
        self.symmetrization
    }

    /// Returns the node-wise 2-hop adaptive perplexity multiplier `nodewise_c`.
    #[inline]
    pub fn nodewise_c(&self) -> f64 {
        self.nodewise_c
    }

    /// Returns the lower clamp for node-wise 2-hop adaptive perplexity `nodewise_min_perplexity`.
    #[inline]
    pub fn nodewise_min_perplexity(&self) -> f64 {
        self.nodewise_min_perplexity
    }

    /// Returns the median 2-hop adaptive perplexity multiplier `median_c`.
    #[inline]
    pub fn median_c(&self) -> f64 {
        self.median_c
    }

    /// Returns the lower clamp for median 2-hop adaptive perplexity `median_min_perplexity`.
    #[inline]
    pub fn median_min_perplexity(&self) -> f64 {
        self.median_min_perplexity
    }

    /// Returns the upper clamp for 2-hop adaptive perplexity `max_perplexity`.
    #[inline]
    pub fn max_perplexity(&self) -> f64 {
        self.max_perplexity
    }

    /// Returns the minimum probability sum floor `min_prob_sum`.
    #[inline]
    pub fn min_prob_sum(&self) -> f64 {
        self.min_prob_sum
    }

    /// Returns the row-degree perplexity clamp margin `perplexity_margin`.
    #[inline]
    pub fn perplexity_margin(&self) -> f64 {
        self.perplexity_margin
    }

    /// Returns the fuzzy simplicial set edge pruning threshold `fuzzy_threshold`.
    #[inline]
    pub fn fuzzy_threshold(&self) -> f64 {
        self.fuzzy_threshold
    }

    /// Returns the sample count used by `(a, b)` curve fitting `ab_fit_num_samples`.
    #[inline]
    pub fn ab_fit_num_samples(&self) -> usize {
        self.ab_fit_num_samples
    }

    /// Sets the distance power exponent `power`.
    pub fn with_power(mut self, power: f64) -> Self {
        self.power = power;
        self
    }

    /// Sets the maximum conditional entropy binary-search iterations `sigma_iters`.
    pub fn with_sigma_iters(mut self, sigma_iters: usize) -> Self {
        self.sigma_iters = sigma_iters;
        self
    }

    /// Sets the conditional entropy convergence tolerance `sigma_tolerance`.
    pub fn with_sigma_tolerance(mut self, sigma_tolerance: f64) -> Self {
        self.sigma_tolerance = sigma_tolerance;
        self
    }

    /// Sets the symmetrization strategy `symmetrization`.
    pub fn with_symmetrization(mut self, symmetrization: SymmetrizationMode) -> Self {
        self.symmetrization = symmetrization;
        self
    }

    /// Sets the node-wise 2-hop adaptive perplexity multiplier `nodewise_c`.
    pub fn with_nodewise_c(mut self, nodewise_c: f64) -> Self {
        self.nodewise_c = nodewise_c;
        self
    }

    /// Sets the lower clamp for node-wise 2-hop adaptive perplexity `nodewise_min_perplexity`.
    pub fn with_nodewise_min_perplexity(mut self, nodewise_min_perplexity: f64) -> Self {
        self.nodewise_min_perplexity = nodewise_min_perplexity;
        self
    }

    /// Sets the median 2-hop adaptive perplexity multiplier `median_c`.
    pub fn with_median_c(mut self, median_c: f64) -> Self {
        self.median_c = median_c;
        self
    }

    /// Sets the lower clamp for median 2-hop adaptive perplexity `median_min_perplexity`.
    pub fn with_median_min_perplexity(mut self, median_min_perplexity: f64) -> Self {
        self.median_min_perplexity = median_min_perplexity;
        self
    }

    /// Sets the upper clamp for 2-hop adaptive perplexity `max_perplexity`.
    pub fn with_max_perplexity(mut self, max_perplexity: f64) -> Self {
        self.max_perplexity = max_perplexity;
        self
    }

    /// Sets the minimum probability sum floor `min_prob_sum`.
    pub fn with_min_prob_sum(mut self, min_prob_sum: f64) -> Self {
        self.min_prob_sum = min_prob_sum;
        self
    }

    /// Sets the row-degree perplexity clamp margin `perplexity_margin`.
    pub fn with_perplexity_margin(mut self, perplexity_margin: f64) -> Self {
        self.perplexity_margin = perplexity_margin;
        self
    }

    /// Sets the fuzzy simplicial set edge pruning threshold `fuzzy_threshold`.
    pub fn with_fuzzy_threshold(mut self, fuzzy_threshold: f64) -> Self {
        self.fuzzy_threshold = fuzzy_threshold;
        self
    }

    /// Sets the sample count used by `(a, b)` curve fitting `ab_fit_num_samples`.
    pub fn with_ab_fit_num_samples(mut self, ab_fit_num_samples: usize) -> Self {
        self.ab_fit_num_samples = ab_fit_num_samples;
        self
    }
}

//! Configuration for hybrid 1+2-hop and 2-stage spectral rerank $k$-NN construction.

use egraph_core::{CoreError, CoreResult};

/// Configuration for [`build_hybrid_adaptive_knn`](super::build_hybrid_adaptive_knn).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct HybridKnnConfig {
    /// Target budget multiplier `round(k_factor * perplexity[i])` when `k_override` is `None` (`default: 3.0`).
    pub k_factor: f64,
    /// Optional explicit uniform target neighbor budget overriding `k_factor * perplexity[i]`.
    pub k_override: Option<usize>,
    /// Relative distance gap enforced between 1+2-hop neighbors and non-2-hop residual fills (`default: 0.1`).
    pub margin_gap: f64,
    /// Coarse KD-tree dimension in `1..=12` for Stage 1 candidate filtering (`default: 10`).
    pub coarse_dim: usize,
    /// Oversampling multiplier for Stage 2 full-dimensional reranking (`default: 16`).
    pub rerank_factor: usize,
    /// Optional hard cap per row (`None` preserves every 1-hop and 2-hop neighbor without truncation).
    pub max_row_k: Option<usize>,
}

impl Default for HybridKnnConfig {
    fn default() -> Self {
        Self {
            k_factor: 3.0,
            k_override: None,
            margin_gap: 0.1,
            coarse_dim: 10,
            rerank_factor: 16,
            max_row_k: None,
        }
    }
}

impl HybridKnnConfig {
    /// Creates a new [`HybridKnnConfig`] initialized with default values.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the target budget multiplier `k_factor`.
    #[inline]
    pub fn k_factor(&self) -> f64 {
        self.k_factor
    }

    /// Returns the optional uniform target neighbor budget `k_override`.
    #[inline]
    pub fn k_override(&self) -> Option<usize> {
        self.k_override
    }

    /// Returns the relative margin gap `margin_gap`.
    #[inline]
    pub fn margin_gap(&self) -> f64 {
        self.margin_gap
    }

    /// Returns the coarse KD-tree dimension `coarse_dim`.
    #[inline]
    pub fn coarse_dim(&self) -> usize {
        self.coarse_dim
    }

    /// Returns the Stage 2 full-dimensional rerank oversampling multiplier `rerank_factor`.
    #[inline]
    pub fn rerank_factor(&self) -> usize {
        self.rerank_factor
    }

    /// Returns the optional hard cap per row `max_row_k`.
    #[inline]
    pub fn max_row_k(&self) -> Option<usize> {
        self.max_row_k
    }

    /// Sets the target budget multiplier `k_factor`.
    pub fn with_k_factor(mut self, k_factor: f64) -> Self {
        self.k_factor = k_factor;
        self
    }

    /// Sets the optional uniform target neighbor budget `k_override`.
    pub fn with_k_override(mut self, k_override: Option<usize>) -> Self {
        self.k_override = k_override;
        self
    }

    /// Sets the relative margin gap `margin_gap`.
    pub fn with_margin_gap(mut self, margin_gap: f64) -> Self {
        self.margin_gap = margin_gap;
        self
    }

    /// Sets the coarse KD-tree dimension `coarse_dim`.
    pub fn with_coarse_dim(mut self, coarse_dim: usize) -> Self {
        self.coarse_dim = coarse_dim;
        self
    }

    /// Sets the Stage 2 full-dimensional rerank oversampling multiplier `rerank_factor`.
    pub fn with_rerank_factor(mut self, rerank_factor: usize) -> Self {
        self.rerank_factor = rerank_factor;
        self
    }

    /// Sets the optional hard cap per row `max_row_k`.
    pub fn with_max_row_k(mut self, max_row_k: Option<usize>) -> Self {
        self.max_row_k = max_row_k;
        self
    }

    /// Validates and sets `k_factor`, rolling back on error.
    pub fn set_k_factor(&mut self, k_factor: f64) -> CoreResult<&mut Self> {
        let prev = self.k_factor;
        self.k_factor = k_factor;
        if let Err(err) = self.validate() {
            self.k_factor = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `k_override`, rolling back on error.
    pub fn set_k_override(&mut self, k_override: Option<usize>) -> CoreResult<&mut Self> {
        let prev = self.k_override;
        self.k_override = k_override;
        if let Err(err) = self.validate() {
            self.k_override = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `margin_gap`, rolling back on error.
    pub fn set_margin_gap(&mut self, margin_gap: f64) -> CoreResult<&mut Self> {
        let prev = self.margin_gap;
        self.margin_gap = margin_gap;
        if let Err(err) = self.validate() {
            self.margin_gap = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `coarse_dim`, rolling back on error.
    pub fn set_coarse_dim(&mut self, coarse_dim: usize) -> CoreResult<&mut Self> {
        let prev = self.coarse_dim;
        self.coarse_dim = coarse_dim;
        if let Err(err) = self.validate() {
            self.coarse_dim = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `rerank_factor`, rolling back on error.
    pub fn set_rerank_factor(&mut self, rerank_factor: usize) -> CoreResult<&mut Self> {
        let prev = self.rerank_factor;
        self.rerank_factor = rerank_factor;
        if let Err(err) = self.validate() {
            self.rerank_factor = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `max_row_k`, rolling back on error.
    pub fn set_max_row_k(&mut self, max_row_k: Option<usize>) -> CoreResult<&mut Self> {
        let prev = self.max_row_k;
        self.max_row_k = max_row_k;
        if let Err(err) = self.validate() {
            self.max_row_k = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates all fields of [`HybridKnnConfig`].
    pub fn validate(&self) -> CoreResult<()> {
        if !self.k_factor.is_finite() {
            return Err(CoreError::non_finite("HybridKnnConfig::k_factor"));
        }
        if self.k_factor <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "k_factor must be > 0, got {}",
                self.k_factor
            )));
        }
        if let Some(k_ov) = self.k_override
            && k_ov == 0
        {
            return Err(CoreError::invalid_input("k_override must be >= 1"));
        }
        if !self.margin_gap.is_finite() {
            return Err(CoreError::non_finite("HybridKnnConfig::margin_gap"));
        }
        if self.margin_gap < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "margin_gap must be >= 0, got {}",
                self.margin_gap
            )));
        }
        if self.coarse_dim == 0 {
            return Err(CoreError::invalid_input("coarse_dim must be >= 1"));
        }
        if self.rerank_factor == 0 {
            return Err(CoreError::invalid_input("rerank_factor must be >= 1"));
        }
        if let Some(cap) = self.max_row_k
            && cap == 0
        {
            return Err(CoreError::invalid_input("max_row_k must be >= 1"));
        }
        Ok(())
    }
}

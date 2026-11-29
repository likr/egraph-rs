use egraph_core::{CoreError, CoreResult};

/// Space-filling curve mapping family for [`SfcLayout`](super::SfcLayout).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SfcCurveKind {
    /// Locality-preserving 2D Hilbert curve.
    #[default]
    Hilbert,
    /// Z-order (Morton) bit-interleaved 2D curve.
    Morton,
}

/// Hyperparameters for [`SfcLayout`](super::SfcLayout).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct SfcConfig {
    /// Space-filling curve family (`default: SfcCurveKind::Hilbert`).
    pub curve: SfcCurveKind,
    /// Target bounding square side length in `[-scale / 2, scale / 2]^2` (`default: 100.0`).
    pub scale: f64,
    /// Optional explicit curve resolution order $k \in [1, \text{max\_order}]$ yielding a $2^k \times 2^k$ grid
    /// (`default: None`, automatically choosing the smallest $k \ge 1$ with $2^{2k} \ge N$).
    pub resolution_order: Option<u32>,
    /// Maximum allowed space-filling curve order $k \in [1, 15]$ (`default: 15`).
    pub max_order: u32,
    /// Deterministic PRNG seed passed to Louvain community coarsening (`default: 42`).
    pub seed: u64,
}

impl Default for SfcConfig {
    fn default() -> Self {
        Self {
            curve: SfcCurveKind::Hilbert,
            scale: 100.0,
            resolution_order: None,
            max_order: 15,
            seed: 42,
        }
    }
}

impl SfcConfig {
    /// Creates a new [`SfcConfig`] initialized to [`Self::default`].
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the space-filling curve family `curve`.
    #[inline]
    pub fn curve(&self) -> SfcCurveKind {
        self.curve
    }

    /// Returns the target bounding square side length `scale`.
    #[inline]
    pub fn scale(&self) -> f64 {
        self.scale
    }

    /// Returns the optional explicit curve resolution order `resolution_order`.
    #[inline]
    pub fn resolution_order(&self) -> Option<u32> {
        self.resolution_order
    }

    /// Returns the maximum allowed space-filling curve order `max_order`.
    #[inline]
    pub fn max_order(&self) -> u32 {
        self.max_order
    }

    /// Returns the deterministic PRNG seed `seed`.
    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Sets the space-filling curve family `curve`.
    #[inline]
    pub fn with_curve(mut self, curve: SfcCurveKind) -> Self {
        self.curve = curve;
        self
    }

    /// Sets the target bounding square side length `scale`.
    #[inline]
    pub fn with_scale(mut self, scale: f64) -> Self {
        self.scale = scale;
        self
    }

    /// Sets the optional explicit curve resolution order `resolution_order`.
    #[inline]
    pub fn with_resolution_order(mut self, resolution_order: Option<u32>) -> Self {
        self.resolution_order = resolution_order;
        self
    }

    /// Sets the maximum allowed space-filling curve order `max_order` in `[1, 15]`.
    #[inline]
    pub fn with_max_order(mut self, max_order: u32) -> Self {
        self.max_order = max_order;
        self
    }

    /// Sets the deterministic PRNG seed `seed`.
    #[inline]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Validates and sets `curve`, rolling back on error.
    pub fn set_curve(&mut self, curve: SfcCurveKind) -> CoreResult<&mut Self> {
        let prev = self.curve;
        self.curve = curve;
        if let Err(err) = self.validate() {
            self.curve = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `scale`, rolling back on error.
    pub fn set_scale(&mut self, scale: f64) -> CoreResult<&mut Self> {
        let prev = self.scale;
        self.scale = scale;
        if let Err(err) = self.validate() {
            self.scale = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `resolution_order`, rolling back on error.
    pub fn set_resolution_order(&mut self, resolution_order: Option<u32>) -> CoreResult<&mut Self> {
        let prev = self.resolution_order;
        self.resolution_order = resolution_order;
        if let Err(err) = self.validate() {
            self.resolution_order = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `max_order`, rolling back on error.
    pub fn set_max_order(&mut self, max_order: u32) -> CoreResult<&mut Self> {
        let prev = self.max_order;
        self.max_order = max_order;
        if let Err(err) = self.validate() {
            self.max_order = prev;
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

    /// Validates all space-filling curve layout parameters.
    pub fn validate(&self) -> CoreResult<()> {
        if !self.scale.is_finite() {
            return Err(CoreError::non_finite("SfcConfig::scale"));
        }
        if self.scale <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "SfcConfig::scale must be > 0.0, got {}",
                self.scale
            )));
        }
        if !(1..=15).contains(&self.max_order) {
            return Err(CoreError::invalid_input(format!(
                "SfcConfig::max_order must be in [1, 15], got {}",
                self.max_order
            )));
        }
        if let Some(ord) = self.resolution_order
            && !(1..=self.max_order).contains(&ord)
        {
            return Err(CoreError::invalid_input(format!(
                "SfcConfig::resolution_order must be in [1, {}], got {ord}",
                self.max_order
            )));
        }
        Ok(())
    }
}

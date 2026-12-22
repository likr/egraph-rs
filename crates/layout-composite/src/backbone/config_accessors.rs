//! Getters and checked setters for [`BackboneConfig`].

use egraph_core::CoreResult;

use super::config::{BackboneConfig, BackboneLayoutMode, SimmelianBackbonePolicy};

impl BackboneConfig {
    /// Returns the fraction of top-ranked edges retained beyond `E_UMST`.
    #[inline]
    pub fn retain_ratio(&self) -> f64 {
        self.retain_ratio
    }

    /// Returns the layout edge weight scale assigned to `E_UMST` edges.
    #[inline]
    pub fn umst_weight_scale(&self) -> f64 {
        self.umst_weight_scale
    }

    /// Returns the layout edge weight scale assigned to non-backbone edges.
    #[inline]
    pub fn non_backbone_weight_scale(&self) -> f64 {
        self.non_backbone_weight_scale
    }

    /// Returns whether input edge weights are incorporated into Simmelian ranking and UMST priority.
    #[inline]
    pub fn use_weights(&self) -> bool {
        self.use_weights
    }

    /// Returns the layout optimization backend.
    #[inline]
    pub fn layout_mode(&self) -> BackboneLayoutMode {
        self.layout_mode
    }

    /// Returns the maximum layout optimization iterations.
    #[inline]
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// Returns the deterministic RNG seed used in SGD layout mode.
    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Returns the floating-point tie tolerance `weight_tie_eps`.
    #[inline]
    pub fn weight_tie_eps(&self) -> f64 {
        self.weight_tie_eps
    }

    /// Returns the Simmelian edge scoring policy.
    #[inline]
    pub fn simmelian_policy(&self) -> SimmelianBackbonePolicy {
        self.simmelian_policy
    }

    /// Validates and sets `retain_ratio`, rolling back on error.
    pub fn set_retain_ratio(&mut self, retain_ratio: f64) -> CoreResult<&mut Self> {
        let prev = self.retain_ratio;
        self.retain_ratio = retain_ratio;
        if let Err(err) = self.validate() {
            self.retain_ratio = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `umst_weight_scale`, rolling back on error.
    pub fn set_umst_weight_scale(&mut self, umst_weight_scale: f64) -> CoreResult<&mut Self> {
        let prev = self.umst_weight_scale;
        self.umst_weight_scale = umst_weight_scale;
        if let Err(err) = self.validate() {
            self.umst_weight_scale = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `non_backbone_weight_scale`, rolling back on error.
    pub fn set_non_backbone_weight_scale(
        &mut self,
        non_backbone_weight_scale: f64,
    ) -> CoreResult<&mut Self> {
        let prev = self.non_backbone_weight_scale;
        self.non_backbone_weight_scale = non_backbone_weight_scale;
        if let Err(err) = self.validate() {
            self.non_backbone_weight_scale = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `use_weights`, rolling back on error.
    pub fn set_use_weights(&mut self, use_weights: bool) -> CoreResult<&mut Self> {
        let prev = self.use_weights;
        self.use_weights = use_weights;
        if let Err(err) = self.validate() {
            self.use_weights = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `layout_mode`, rolling back on error.
    pub fn set_layout_mode(&mut self, layout_mode: BackboneLayoutMode) -> CoreResult<&mut Self> {
        let prev = self.layout_mode;
        self.layout_mode = layout_mode;
        if let Err(err) = self.validate() {
            self.layout_mode = prev;
            return Err(err);
        }
        Ok(self)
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

    /// Validates and sets `weight_tie_eps`, rolling back on error.
    pub fn set_weight_tie_eps(&mut self, weight_tie_eps: f64) -> CoreResult<&mut Self> {
        let prev = self.weight_tie_eps;
        self.weight_tie_eps = weight_tie_eps;
        if let Err(err) = self.validate() {
            self.weight_tie_eps = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `simmelian_policy`, rolling back on error.
    pub fn set_simmelian_policy(
        &mut self,
        simmelian_policy: SimmelianBackbonePolicy,
    ) -> CoreResult<&mut Self> {
        let prev = self.simmelian_policy;
        self.simmelian_policy = simmelian_policy;
        if let Err(err) = self.validate() {
            self.simmelian_policy = prev;
            return Err(err);
        }
        Ok(self)
    }
}

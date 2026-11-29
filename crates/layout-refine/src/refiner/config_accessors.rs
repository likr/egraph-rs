//! Getters and checked setters for [`SpatialRefinerConfig`].

use egraph_core::CoreResult;

use super::config::SpatialRefinerConfig;

impl SpatialRefinerConfig {
    /// Returns the maximum number of outer active-set refinement iterations.
    #[inline]
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// Returns the per-node spatial $k$-NN cap.
    #[inline]
    pub fn k_cap(&self) -> usize {
        self.k_cap
    }

    /// Returns the repulsive hinge target multiplier `margin_scale`.
    #[inline]
    pub fn margin_scale(&self) -> f64 {
        self.margin_scale
    }

    /// Returns the Tier 1 (1-hop anchor) spring weight multiplier `w_anchor`.
    #[inline]
    pub fn w_anchor(&self) -> f64 {
        self.w_anchor
    }

    /// Returns the Tier 1/2 (2-hop anchor) spring weight multiplier `w_anchor2`.
    #[inline]
    pub fn w_anchor2(&self) -> f64 {
        self.w_anchor2
    }

    /// Returns the Tier 2 (false negative) spring weight multiplier `w_fn`.
    #[inline]
    pub fn w_fn(&self) -> f64 {
        self.w_fn
    }

    /// Returns the Tier 3 (>2-hop spatial false positive) weight multiplier `w_fp`.
    #[inline]
    pub fn w_fp(&self) -> f64 {
        self.w_fp
    }

    /// Returns the target shrinkage factor `fn_shrink`.
    #[inline]
    pub fn fn_shrink(&self) -> f64 {
        self.fn_shrink
    }

    /// Returns the multiplicative step-scale decay `round_decay`.
    #[inline]
    pub fn round_decay(&self) -> f64 {
        self.round_decay
    }

    /// Returns the per-round multiplicative decay `k_cap_decay`.
    #[inline]
    pub fn k_cap_decay(&self) -> f64 {
        self.k_cap_decay
    }

    /// Returns the minimum lower bound `k_cap_min` for decayed `k_cap`.
    #[inline]
    pub fn k_cap_min(&self) -> usize {
        self.k_cap_min
    }

    /// Returns the inner `SgdSolver` iterations per active round.
    #[inline]
    pub fn sgd_iterations(&self) -> usize {
        self.sgd_iterations
    }

    /// Returns the exponential scheduler minimum learning rate ratio `eps`.
    #[inline]
    pub fn eps(&self) -> f64 {
        self.eps
    }

    /// Returns whether Tier 3 FPs use one-sided hinge repulsion (`hinge_fp`).
    #[inline]
    pub fn hinge_fp(&self) -> bool {
        self.hinge_fp
    }

    /// Returns the opt-in minimum separation threshold `min_sep_ratio`.
    #[inline]
    pub fn min_sep_ratio(&self) -> f64 {
        self.min_sep_ratio
    }

    /// Returns the opt-in short-range separation hinge weight multiplier `w_sep`.
    #[inline]
    pub fn w_sep(&self) -> f64 {
        self.w_sep
    }

    /// Returns the explicit deterministic PRNG seed `seed`.
    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Returns the maximum conditioned pair weight ratio `max_weight_ratio`.
    #[inline]
    pub fn max_weight_ratio(&self) -> f64 {
        self.max_weight_ratio
    }

    /// Returns the minimum 2-hop work budget threshold `exact_2hop_floor_work`.
    #[inline]
    pub fn exact_2hop_floor_work(&self) -> u128 {
        self.exact_2hop_floor_work
    }

    /// Returns the linear per-node 2-hop work budget multiplier `exact_2hop_linear_factor`.
    #[inline]
    pub fn exact_2hop_linear_factor(&self) -> u128 {
        self.exact_2hop_linear_factor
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

    /// Validates and sets `k_cap`, rolling back on error.
    pub fn set_k_cap(&mut self, k_cap: usize) -> CoreResult<&mut Self> {
        let prev = self.k_cap;
        self.k_cap = k_cap;
        if let Err(err) = self.validate() {
            self.k_cap = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `margin_scale`, rolling back on error.
    pub fn set_margin_scale(&mut self, margin_scale: f64) -> CoreResult<&mut Self> {
        let prev = self.margin_scale;
        self.margin_scale = margin_scale;
        if let Err(err) = self.validate() {
            self.margin_scale = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `w_anchor`, rolling back on error.
    pub fn set_w_anchor(&mut self, w_anchor: f64) -> CoreResult<&mut Self> {
        let prev = self.w_anchor;
        self.w_anchor = w_anchor;
        if let Err(err) = self.validate() {
            self.w_anchor = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `w_anchor2`, rolling back on error.
    pub fn set_w_anchor2(&mut self, w_anchor2: f64) -> CoreResult<&mut Self> {
        let prev = self.w_anchor2;
        self.w_anchor2 = w_anchor2;
        if let Err(err) = self.validate() {
            self.w_anchor2 = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `w_fn`, rolling back on error.
    pub fn set_w_fn(&mut self, w_fn: f64) -> CoreResult<&mut Self> {
        let prev = self.w_fn;
        self.w_fn = w_fn;
        if let Err(err) = self.validate() {
            self.w_fn = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `w_fp`, rolling back on error.
    pub fn set_w_fp(&mut self, w_fp: f64) -> CoreResult<&mut Self> {
        let prev = self.w_fp;
        self.w_fp = w_fp;
        if let Err(err) = self.validate() {
            self.w_fp = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `fn_shrink`, rolling back on error.
    pub fn set_fn_shrink(&mut self, fn_shrink: f64) -> CoreResult<&mut Self> {
        let prev = self.fn_shrink;
        self.fn_shrink = fn_shrink;
        if let Err(err) = self.validate() {
            self.fn_shrink = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `round_decay`, rolling back on error.
    pub fn set_round_decay(&mut self, round_decay: f64) -> CoreResult<&mut Self> {
        let prev = self.round_decay;
        self.round_decay = round_decay;
        if let Err(err) = self.validate() {
            self.round_decay = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `k_cap_decay`, rolling back on error.
    pub fn set_k_cap_decay(&mut self, k_cap_decay: f64) -> CoreResult<&mut Self> {
        let prev = self.k_cap_decay;
        self.k_cap_decay = k_cap_decay;
        if let Err(err) = self.validate() {
            self.k_cap_decay = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `k_cap_min`, rolling back on error.
    pub fn set_k_cap_min(&mut self, k_cap_min: usize) -> CoreResult<&mut Self> {
        let prev = self.k_cap_min;
        self.k_cap_min = k_cap_min;
        if let Err(err) = self.validate() {
            self.k_cap_min = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `sgd_iterations`, rolling back on error.
    pub fn set_sgd_iterations(&mut self, sgd_iterations: usize) -> CoreResult<&mut Self> {
        let prev = self.sgd_iterations;
        self.sgd_iterations = sgd_iterations;
        if let Err(err) = self.validate() {
            self.sgd_iterations = prev;
            return Err(err);
        }
        Ok(self)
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

    /// Validates and sets `hinge_fp`, rolling back on error.
    pub fn set_hinge_fp(&mut self, hinge_fp: bool) -> CoreResult<&mut Self> {
        let prev = self.hinge_fp;
        self.hinge_fp = hinge_fp;
        if let Err(err) = self.validate() {
            self.hinge_fp = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `min_sep_ratio`, rolling back on error.
    pub fn set_min_sep_ratio(&mut self, min_sep_ratio: f64) -> CoreResult<&mut Self> {
        let prev = self.min_sep_ratio;
        self.min_sep_ratio = min_sep_ratio;
        if let Err(err) = self.validate() {
            self.min_sep_ratio = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `w_sep`, rolling back on error.
    pub fn set_w_sep(&mut self, w_sep: f64) -> CoreResult<&mut Self> {
        let prev = self.w_sep;
        self.w_sep = w_sep;
        if let Err(err) = self.validate() {
            self.w_sep = prev;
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

    /// Validates and sets `max_weight_ratio`, rolling back on error.
    pub fn set_max_weight_ratio(&mut self, max_weight_ratio: f64) -> CoreResult<&mut Self> {
        let prev = self.max_weight_ratio;
        self.max_weight_ratio = max_weight_ratio;
        if let Err(err) = self.validate() {
            self.max_weight_ratio = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `exact_2hop_floor_work`, rolling back on error.
    pub fn set_exact_2hop_floor_work(
        &mut self,
        exact_2hop_floor_work: u128,
    ) -> CoreResult<&mut Self> {
        let prev = self.exact_2hop_floor_work;
        self.exact_2hop_floor_work = exact_2hop_floor_work;
        if let Err(err) = self.validate() {
            self.exact_2hop_floor_work = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `exact_2hop_linear_factor`, rolling back on error.
    pub fn set_exact_2hop_linear_factor(
        &mut self,
        exact_2hop_linear_factor: u128,
    ) -> CoreResult<&mut Self> {
        let prev = self.exact_2hop_linear_factor;
        self.exact_2hop_linear_factor = exact_2hop_linear_factor;
        if let Err(err) = self.validate() {
            self.exact_2hop_linear_factor = prev;
            return Err(err);
        }
        Ok(self)
    }
}

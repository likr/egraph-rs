use egraph_core::CoreResult;

use super::ib_umap_config::{IbUmapConfig, IbUmapHubDamping};

impl IbUmapConfig {
    /// Returns the total optimization iterations.
    #[inline]
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// Returns the initial learning rate $\alpha_0$.
    #[inline]
    pub fn learning_rate(&self) -> f64 {
        self.learning_rate
    }

    /// Returns the target minimum separation `min_dist`.
    #[inline]
    pub fn min_dist(&self) -> f64 {
        self.min_dist
    }

    /// Returns the effective scale/spread parameter `spread`.
    #[inline]
    pub fn spread(&self) -> f64 {
        self.spread
    }

    /// Returns optional explicit UMAP curve parameter `a`.
    #[inline]
    pub fn a(&self) -> Option<f64> {
        self.a
    }

    /// Returns optional explicit UMAP curve parameter `b`.
    #[inline]
    pub fn b(&self) -> Option<f64> {
        self.b
    }

    /// Returns the repulsion calibration constant `c_k`.
    #[inline]
    pub fn c_k(&self) -> f64 {
        self.c_k
    }

    /// Returns the repulsive distance-squared softening `repulsive_eps`.
    #[inline]
    pub fn repulsive_eps(&self) -> f64 {
        self.repulsive_eps
    }

    /// Returns the per-node step clipping multiplier `tau_scale`.
    #[inline]
    pub fn tau_scale(&self) -> f64 {
        self.tau_scale
    }

    /// Returns whether hub damping is enabled.
    #[inline]
    pub fn hub_damping(&self) -> bool {
        self.hub_damping
    }

    /// Returns the configured hub-damping policy.
    #[inline]
    pub fn hub_damping_mode(&self) -> &IbUmapHubDamping {
        &self.hub_damping_mode
    }

    /// Returns whether CSR attractive forces are normalized by `1 / median_positive_row_sum`.
    #[inline]
    pub fn normalize_attraction_by_median_row_sum(&self) -> bool {
        self.normalize_attraction_by_median_row_sum
    }

    /// Returns the default per-node 2-hop cap used by `new` / `new_with_backend`.
    #[inline]
    pub fn max_2hop_per_node(&self) -> usize {
        self.max_2hop_per_node
    }

    /// Returns the perplexity / fuzzy-set binary-search iteration budget `sigma_iters`.
    #[inline]
    pub fn sigma_iters(&self) -> usize {
        self.sigma_iters
    }

    /// Returns the fuzzy-set binary-search tolerance `sigma_tolerance`.
    #[inline]
    pub fn sigma_tolerance(&self) -> f64 {
        self.sigma_tolerance
    }

    /// Returns the 2-hop priority CSR margin `tier2_margin`.
    #[inline]
    pub fn tier2_margin(&self) -> f64 {
        self.tier2_margin
    }

    /// Returns the minimum squared-distance floor `min_dist_sq_clamp`.
    #[inline]
    pub fn min_dist_sq_clamp(&self) -> f64 {
        self.min_dist_sq_clamp
    }

    /// Returns the minimum landmark distance floor `eps_dist`.
    #[inline]
    pub fn eps_dist(&self) -> f64 {
        self.eps_dist
    }

    /// Returns the deterministic RNG seed.
    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Sets total optimization iterations.
    pub fn with_iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    /// Sets the initial learning rate $\alpha_0$.
    pub fn with_learning_rate(mut self, learning_rate: f64) -> Self {
        self.learning_rate = learning_rate;
        self
    }

    /// Sets the target minimum separation `min_dist`.
    pub fn with_min_dist(mut self, min_dist: f64) -> Self {
        self.min_dist = min_dist;
        self
    }

    /// Sets the effective scale/spread parameter `spread`.
    pub fn with_spread(mut self, spread: f64) -> Self {
        self.spread = spread;
        self
    }

    /// Sets optional explicit UMAP curve parameter `a`.
    pub fn with_a(mut self, a: Option<f64>) -> Self {
        self.a = a;
        self
    }

    /// Sets optional explicit UMAP curve parameter `b`.
    pub fn with_b(mut self, b: Option<f64>) -> Self {
        self.b = b;
        self
    }

    /// Sets the repulsion calibration constant `c_k`.
    pub fn with_c_k(mut self, c_k: f64) -> Self {
        self.c_k = c_k;
        self
    }

    /// Sets the repulsive distance-squared softening `repulsive_eps`.
    pub fn with_repulsive_eps(mut self, repulsive_eps: f64) -> Self {
        self.repulsive_eps = repulsive_eps;
        self
    }

    /// Sets the per-node step clipping multiplier `tau_scale`.
    pub fn with_tau_scale(mut self, tau_scale: f64) -> Self {
        self.tau_scale = tau_scale;
        self
    }

    /// Enables or disables hub damping.
    ///
    /// Disabling sets `hub_damping_mode` to [`IbUmapHubDamping::None`]; re-enabling when
    /// currently `None` restores [`IbUmapHubDamping::InverseDegree`].
    pub fn with_hub_damping(mut self, hub_damping: bool) -> Self {
        self.hub_damping = hub_damping;
        if !hub_damping {
            self.hub_damping_mode = IbUmapHubDamping::None;
        } else if matches!(self.hub_damping_mode, IbUmapHubDamping::None) {
            self.hub_damping_mode = IbUmapHubDamping::InverseDegree;
        }
        self
    }

    /// Sets the hub-damping policy and synchronizes [`hub_damping`](Self::hub_damping).
    pub fn with_hub_damping_mode(mut self, mode: IbUmapHubDamping) -> Self {
        self.hub_damping = !matches!(mode, IbUmapHubDamping::None);
        self.hub_damping_mode = mode;
        self
    }

    /// Sets explicit per-vertex hub damping factors $\eta_i$ via [`IbUmapHubDamping::Explicit`].
    pub fn with_hub_eta(self, hub_eta: Vec<f64>) -> Self {
        self.with_hub_damping_mode(IbUmapHubDamping::Explicit(hub_eta))
    }

    /// Enables or disables normalizing CSR attractive forces by `1 / median_positive_row_sum`.
    pub fn with_normalize_attraction_by_median_row_sum(mut self, enable: bool) -> Self {
        self.normalize_attraction_by_median_row_sum = enable;
        self
    }

    /// Sets the default per-node 2-hop cap used by `new` / `new_with_backend`.
    pub fn with_max_2hop_per_node(mut self, max_2hop_per_node: usize) -> Self {
        self.max_2hop_per_node = max_2hop_per_node;
        self
    }

    /// Sets the fuzzy-set binary-search iteration budget `sigma_iters`.
    pub fn with_sigma_iters(mut self, sigma_iters: usize) -> Self {
        self.sigma_iters = sigma_iters;
        self
    }

    /// Sets the fuzzy-set binary-search tolerance `sigma_tolerance`.
    pub fn with_sigma_tolerance(mut self, sigma_tolerance: f64) -> Self {
        self.sigma_tolerance = sigma_tolerance;
        self
    }

    /// Sets the 2-hop priority CSR margin `tier2_margin`.
    pub fn with_tier2_margin(mut self, tier2_margin: f64) -> Self {
        self.tier2_margin = tier2_margin;
        self
    }

    /// Sets the minimum squared-distance floor `min_dist_sq_clamp`.
    pub fn with_min_dist_sq_clamp(mut self, min_dist_sq_clamp: f64) -> Self {
        self.min_dist_sq_clamp = min_dist_sq_clamp;
        self
    }

    /// Sets the minimum landmark distance floor `eps_dist`.
    pub fn with_eps_dist(mut self, eps_dist: f64) -> Self {
        self.eps_dist = eps_dist;
        self
    }

    /// Sets the deterministic RNG seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Validates and updates `iterations`, rolling back on error.
    pub fn set_iterations(&mut self, iterations: usize) -> CoreResult<&mut Self> {
        let prev = self.iterations;
        self.iterations = iterations;
        if let Err(err) = self.validate() {
            self.iterations = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `learning_rate`, rolling back on error.
    pub fn set_learning_rate(&mut self, learning_rate: f64) -> CoreResult<&mut Self> {
        let prev = self.learning_rate;
        self.learning_rate = learning_rate;
        if let Err(err) = self.validate() {
            self.learning_rate = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `min_dist`, rolling back on error.
    pub fn set_min_dist(&mut self, min_dist: f64) -> CoreResult<&mut Self> {
        let prev = self.min_dist;
        self.min_dist = min_dist;
        if let Err(err) = self.validate() {
            self.min_dist = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `spread`, rolling back on error.
    pub fn set_spread(&mut self, spread: f64) -> CoreResult<&mut Self> {
        let prev = self.spread;
        self.spread = spread;
        if let Err(err) = self.validate() {
            self.spread = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `a`, rolling back on error.
    pub fn set_a(&mut self, a: Option<f64>) -> CoreResult<&mut Self> {
        let prev = self.a;
        self.a = a;
        if let Err(err) = self.validate() {
            self.a = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `b`, rolling back on error.
    pub fn set_b(&mut self, b: Option<f64>) -> CoreResult<&mut Self> {
        let prev = self.b;
        self.b = b;
        if let Err(err) = self.validate() {
            self.b = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `c_k`, rolling back on error.
    pub fn set_c_k(&mut self, c_k: f64) -> CoreResult<&mut Self> {
        let prev = self.c_k;
        self.c_k = c_k;
        if let Err(err) = self.validate() {
            self.c_k = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `repulsive_eps`, rolling back on error.
    pub fn set_repulsive_eps(&mut self, repulsive_eps: f64) -> CoreResult<&mut Self> {
        let prev = self.repulsive_eps;
        self.repulsive_eps = repulsive_eps;
        if let Err(err) = self.validate() {
            self.repulsive_eps = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `tau_scale`, rolling back on error.
    pub fn set_tau_scale(&mut self, tau_scale: f64) -> CoreResult<&mut Self> {
        let prev = self.tau_scale;
        self.tau_scale = tau_scale;
        if let Err(err) = self.validate() {
            self.tau_scale = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `hub_damping` (synchronizing `hub_damping_mode`), rolling back on error.
    pub fn set_hub_damping(&mut self, hub_damping: bool) -> CoreResult<&mut Self> {
        let prev_flag = self.hub_damping;
        let prev_mode = self.hub_damping_mode.clone();
        self.hub_damping = hub_damping;
        if !hub_damping {
            self.hub_damping_mode = IbUmapHubDamping::None;
        } else if matches!(self.hub_damping_mode, IbUmapHubDamping::None) {
            self.hub_damping_mode = IbUmapHubDamping::InverseDegree;
        }
        if let Err(err) = self.validate() {
            self.hub_damping = prev_flag;
            self.hub_damping_mode = prev_mode;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `hub_damping_mode` (synchronizing `hub_damping`), rolling back on error.
    pub fn set_hub_damping_mode(&mut self, mode: IbUmapHubDamping) -> CoreResult<&mut Self> {
        let prev_flag = self.hub_damping;
        let prev_mode = std::mem::replace(&mut self.hub_damping_mode, mode);
        self.hub_damping = !matches!(self.hub_damping_mode, IbUmapHubDamping::None);
        if let Err(err) = self.validate() {
            self.hub_damping = prev_flag;
            self.hub_damping_mode = prev_mode;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates explicit per-vertex hub damping factors, rolling back on error.
    pub fn set_hub_eta(&mut self, hub_eta: Vec<f64>) -> CoreResult<&mut Self> {
        self.set_hub_damping_mode(IbUmapHubDamping::Explicit(hub_eta))
    }

    /// Validates and updates `normalize_attraction_by_median_row_sum`, rolling back on error.
    pub fn set_normalize_attraction_by_median_row_sum(
        &mut self,
        enable: bool,
    ) -> CoreResult<&mut Self> {
        let prev = self.normalize_attraction_by_median_row_sum;
        self.normalize_attraction_by_median_row_sum = enable;
        if let Err(err) = self.validate() {
            self.normalize_attraction_by_median_row_sum = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `max_2hop_per_node`, rolling back on error.
    pub fn set_max_2hop_per_node(&mut self, max_2hop_per_node: usize) -> CoreResult<&mut Self> {
        let prev = self.max_2hop_per_node;
        self.max_2hop_per_node = max_2hop_per_node;
        if let Err(err) = self.validate() {
            self.max_2hop_per_node = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `sigma_iters`, rolling back on error.
    pub fn set_sigma_iters(&mut self, sigma_iters: usize) -> CoreResult<&mut Self> {
        let prev = self.sigma_iters;
        self.sigma_iters = sigma_iters;
        if let Err(err) = self.validate() {
            self.sigma_iters = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `sigma_tolerance`, rolling back on error.
    pub fn set_sigma_tolerance(&mut self, sigma_tolerance: f64) -> CoreResult<&mut Self> {
        let prev = self.sigma_tolerance;
        self.sigma_tolerance = sigma_tolerance;
        if let Err(err) = self.validate() {
            self.sigma_tolerance = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `tier2_margin`, rolling back on error.
    pub fn set_tier2_margin(&mut self, tier2_margin: f64) -> CoreResult<&mut Self> {
        let prev = self.tier2_margin;
        self.tier2_margin = tier2_margin;
        if let Err(err) = self.validate() {
            self.tier2_margin = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `min_dist_sq_clamp`, rolling back on error.
    pub fn set_min_dist_sq_clamp(&mut self, min_dist_sq_clamp: f64) -> CoreResult<&mut Self> {
        let prev = self.min_dist_sq_clamp;
        self.min_dist_sq_clamp = min_dist_sq_clamp;
        if let Err(err) = self.validate() {
            self.min_dist_sq_clamp = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `eps_dist`, rolling back on error.
    pub fn set_eps_dist(&mut self, eps_dist: f64) -> CoreResult<&mut Self> {
        let prev = self.eps_dist;
        self.eps_dist = eps_dist;
        if let Err(err) = self.validate() {
            self.eps_dist = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `seed`, rolling back on error.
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

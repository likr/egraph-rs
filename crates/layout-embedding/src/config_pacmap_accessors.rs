use egraph_core::CoreResult;

use super::config_pacmap::PacmapGraphConfig;

impl PacmapGraphConfig {
    /// Returns the target number of Near (`NB`) neighbors per vertex.
    #[inline]
    pub fn n_neighbors(&self) -> usize {
        self.n_neighbors
    }

    /// Returns the ratio of Mid-Near (`MN`) pairs relative to `n_neighbors`.
    #[inline]
    pub fn mn_ratio(&self) -> f64 {
        self.mn_ratio
    }

    /// Returns the ratio of Further (`FP`) repulsive pairs relative to `n_neighbors`.
    #[inline]
    pub fn fp_ratio(&self) -> f64 {
        self.fp_ratio
    }

    /// Returns the 3-phase iteration counts `[phase1, phase2, phase3]`.
    #[inline]
    pub fn phase_iterations(&self) -> [usize; 3] {
        self.phase_iterations
    }

    /// Returns the Adam optimizer learning rate.
    #[inline]
    pub fn learning_rate(&self) -> f64 {
        self.learning_rate
    }

    /// Returns the explicit deterministic RNG seed.
    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Returns whether all 1-hop edges are retained even when degree exceeds `n_neighbors`.
    #[inline]
    pub fn keep_all_1hop(&self) -> bool {
        self.keep_all_1hop
    }

    /// Returns the optional per-node cap on selected 1-hop neighbors.
    #[inline]
    pub fn max_1hop_per_node(&self) -> Option<usize> {
        self.max_1hop_per_node
    }

    /// Returns the degree-attenuation exponent `degree_weight_beta`.
    #[inline]
    pub fn degree_weight_beta(&self) -> f64 {
        self.degree_weight_beta
    }

    /// Returns the number of internal BFS landmarks.
    #[inline]
    pub fn num_landmarks(&self) -> usize {
        self.num_landmarks
    }

    /// Returns the Adam first-moment decay factor `adam_beta1`.
    #[inline]
    pub fn adam_beta1(&self) -> f64 {
        self.adam_beta1
    }

    /// Returns the Adam second-moment decay factor `adam_beta2`.
    #[inline]
    pub fn adam_beta2(&self) -> f64 {
        self.adam_beta2
    }

    /// Returns the Adam numerical stability constant `adam_eps`.
    #[inline]
    pub fn adam_eps(&self) -> f64 {
        self.adam_eps
    }

    /// Validates and sets `n_neighbors`, rolling back on error.
    pub fn set_n_neighbors(&mut self, n_neighbors: usize) -> CoreResult<&mut Self> {
        let prev = self.n_neighbors;
        self.n_neighbors = n_neighbors;
        if let Err(err) = self.validate() {
            self.n_neighbors = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `mn_ratio`, rolling back on error.
    pub fn set_mn_ratio(&mut self, mn_ratio: f64) -> CoreResult<&mut Self> {
        let prev = self.mn_ratio;
        self.mn_ratio = mn_ratio;
        if let Err(err) = self.validate() {
            self.mn_ratio = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `fp_ratio`, rolling back on error.
    pub fn set_fp_ratio(&mut self, fp_ratio: f64) -> CoreResult<&mut Self> {
        let prev = self.fp_ratio;
        self.fp_ratio = fp_ratio;
        if let Err(err) = self.validate() {
            self.fp_ratio = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `phase_iterations`, rolling back on error.
    pub fn set_phase_iterations(&mut self, phase_iterations: [usize; 3]) -> CoreResult<&mut Self> {
        let prev = self.phase_iterations;
        self.phase_iterations = phase_iterations;
        if let Err(err) = self.validate() {
            self.phase_iterations = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `learning_rate`, rolling back on error.
    pub fn set_learning_rate(&mut self, learning_rate: f64) -> CoreResult<&mut Self> {
        let prev = self.learning_rate;
        self.learning_rate = learning_rate;
        if let Err(err) = self.validate() {
            self.learning_rate = prev;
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

    /// Validates and sets `keep_all_1hop`, rolling back on error.
    pub fn set_keep_all_1hop(&mut self, keep_all_1hop: bool) -> CoreResult<&mut Self> {
        let prev = self.keep_all_1hop;
        self.keep_all_1hop = keep_all_1hop;
        if let Err(err) = self.validate() {
            self.keep_all_1hop = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `max_1hop_per_node`, rolling back on error.
    pub fn set_max_1hop_per_node(
        &mut self,
        max_1hop_per_node: Option<usize>,
    ) -> CoreResult<&mut Self> {
        let prev = self.max_1hop_per_node;
        self.max_1hop_per_node = max_1hop_per_node;
        if let Err(err) = self.validate() {
            self.max_1hop_per_node = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `degree_weight_beta`, rolling back on error.
    pub fn set_degree_weight_beta(&mut self, degree_weight_beta: f64) -> CoreResult<&mut Self> {
        let prev = self.degree_weight_beta;
        self.degree_weight_beta = degree_weight_beta;
        if let Err(err) = self.validate() {
            self.degree_weight_beta = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `num_landmarks`, rolling back on error.
    pub fn set_num_landmarks(&mut self, num_landmarks: usize) -> CoreResult<&mut Self> {
        let prev = self.num_landmarks;
        self.num_landmarks = num_landmarks;
        if let Err(err) = self.validate() {
            self.num_landmarks = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `adam_beta1`, rolling back on error.
    pub fn set_adam_beta1(&mut self, adam_beta1: f64) -> CoreResult<&mut Self> {
        let prev = self.adam_beta1;
        self.adam_beta1 = adam_beta1;
        if let Err(err) = self.validate() {
            self.adam_beta1 = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `adam_beta2`, rolling back on error.
    pub fn set_adam_beta2(&mut self, adam_beta2: f64) -> CoreResult<&mut Self> {
        let prev = self.adam_beta2;
        self.adam_beta2 = adam_beta2;
        if let Err(err) = self.validate() {
            self.adam_beta2 = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `adam_eps`, rolling back on error.
    pub fn set_adam_eps(&mut self, adam_eps: f64) -> CoreResult<&mut Self> {
        let prev = self.adam_eps;
        self.adam_eps = adam_eps;
        if let Err(err) = self.validate() {
            self.adam_eps = prev;
            return Err(err);
        }
        Ok(self)
    }
}

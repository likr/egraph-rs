use egraph_core::{CoreError, CoreResult};

/// Hyperparameters for [`FruchtermanReingoldSolver`](super::FruchtermanReingoldSolver).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct FruchtermanReingoldConfig {
    /// Total number of iterations (`default: 200`).
    pub iterations: usize,
    /// Optional optimal pairwise distance $k$ (`None` uses $\sqrt{\text{area} / N}$, `default: None`).
    pub k: Option<f64>,
    /// Optional canvas area (`None` uses $N$ or $k^2 N$ if `k` is specified, `default: None`).
    pub area: Option<f64>,
    /// Optional initial temperature (`None` uses $0.1 \sqrt{\text{area}}$, `default: None`).
    pub initial_temperature: Option<f64>,
    /// Optional central gravity coefficient pulling vertices toward the layout barycenter (`default: 0.0`).
    pub gravity: f64,
    /// Squared distance threshold below which vertices are treated as coincident (`default: 1e-24`).
    pub coincident_dist_sq: f64,
    /// Perturbation divisor distance applied to coincident vertex pairs (`default: 1e-6`).
    pub coincident_perturb_dist: f64,
    /// Softening squared distance epsilon passed to Barnes-Hut Coulomb repulsion (`default: 1e-12`).
    pub bh_eps_sq: f64,
    /// Maximum number of uniformly sampled anchor vertices for barycentric gravity (`default: 16`).
    pub gravity_anchor_limit: usize,
    /// Deterministic explicit RNG seed for symmetry breaking (`default: 42`).
    pub seed: u64,
}

impl Default for FruchtermanReingoldConfig {
    fn default() -> Self {
        Self {
            iterations: 200,
            k: None,
            area: None,
            initial_temperature: None,
            gravity: 0.0,
            coincident_dist_sq: 1e-24,
            coincident_perturb_dist: 1e-6,
            bh_eps_sq: 1e-12,
            gravity_anchor_limit: 16,
            seed: 42,
        }
    }
}

impl FruchtermanReingoldConfig {
    /// Creates a new [`FruchtermanReingoldConfig`] initialized with [`Self::default`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the total number of iterations.
    #[inline]
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// Returns the optional optimal pairwise distance `k`.
    #[inline]
    pub fn k(&self) -> Option<f64> {
        self.k
    }

    /// Returns the optional canvas area.
    #[inline]
    pub fn area(&self) -> Option<f64> {
        self.area
    }

    /// Returns the optional initial cooling temperature.
    #[inline]
    pub fn initial_temperature(&self) -> Option<f64> {
        self.initial_temperature
    }

    /// Returns the central gravity coefficient.
    #[inline]
    pub fn gravity(&self) -> f64 {
        self.gravity
    }

    /// Returns the squared coincidence distance threshold.
    #[inline]
    pub fn coincident_dist_sq(&self) -> f64 {
        self.coincident_dist_sq
    }

    /// Returns the perturbation divisor distance for coincident vertex pairs.
    #[inline]
    pub fn coincident_perturb_dist(&self) -> f64 {
        self.coincident_perturb_dist
    }

    /// Returns the Barnes-Hut Coulomb softening squared distance epsilon.
    #[inline]
    pub fn bh_eps_sq(&self) -> f64 {
        self.bh_eps_sq
    }

    /// Returns the maximum number of gravity anchor vertices (`>= 1`).
    #[inline]
    pub fn gravity_anchor_limit(&self) -> usize {
        self.gravity_anchor_limit
    }

    /// Returns the deterministic explicit RNG seed.
    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Sets the total number of iterations.
    pub fn with_iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    /// Sets the optional optimal pairwise distance `k`.
    pub fn with_k(mut self, k: Option<f64>) -> Self {
        self.k = k;
        self
    }

    /// Sets the optional canvas area.
    pub fn with_area(mut self, area: Option<f64>) -> Self {
        self.area = area;
        self
    }

    /// Sets the optional initial cooling temperature.
    pub fn with_initial_temperature(mut self, initial_temperature: Option<f64>) -> Self {
        self.initial_temperature = initial_temperature;
        self
    }

    /// Sets the central gravity coefficient.
    pub fn with_gravity(mut self, gravity: f64) -> Self {
        self.gravity = gravity;
        self
    }

    /// Sets the squared coincidence distance threshold.
    pub fn with_coincident_dist_sq(mut self, coincident_dist_sq: f64) -> Self {
        self.coincident_dist_sq = coincident_dist_sq;
        self
    }

    /// Sets the perturbation divisor distance for coincident vertex pairs.
    pub fn with_coincident_perturb_dist(mut self, coincident_perturb_dist: f64) -> Self {
        self.coincident_perturb_dist = coincident_perturb_dist;
        self
    }

    /// Sets the Barnes-Hut Coulomb softening squared distance epsilon.
    pub fn with_bh_eps_sq(mut self, bh_eps_sq: f64) -> Self {
        self.bh_eps_sq = bh_eps_sq;
        self
    }

    /// Sets the maximum number of gravity anchor vertices (`>= 1`).
    pub fn with_gravity_anchor_limit(mut self, gravity_anchor_limit: usize) -> Self {
        self.gravity_anchor_limit = gravity_anchor_limit;
        self
    }

    /// Sets the deterministic explicit RNG seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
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

    /// Validates and sets `k`, rolling back on error.
    pub fn set_k(&mut self, k: Option<f64>) -> CoreResult<&mut Self> {
        let prev = self.k;
        self.k = k;
        if let Err(err) = self.validate() {
            self.k = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `area`, rolling back on error.
    pub fn set_area(&mut self, area: Option<f64>) -> CoreResult<&mut Self> {
        let prev = self.area;
        self.area = area;
        if let Err(err) = self.validate() {
            self.area = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `initial_temperature`, rolling back on error.
    pub fn set_initial_temperature(
        &mut self,
        initial_temperature: Option<f64>,
    ) -> CoreResult<&mut Self> {
        let prev = self.initial_temperature;
        self.initial_temperature = initial_temperature;
        if let Err(err) = self.validate() {
            self.initial_temperature = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `gravity`, rolling back on error.
    pub fn set_gravity(&mut self, gravity: f64) -> CoreResult<&mut Self> {
        let prev = self.gravity;
        self.gravity = gravity;
        if let Err(err) = self.validate() {
            self.gravity = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `coincident_dist_sq`, rolling back on error.
    pub fn set_coincident_dist_sq(&mut self, coincident_dist_sq: f64) -> CoreResult<&mut Self> {
        let prev = self.coincident_dist_sq;
        self.coincident_dist_sq = coincident_dist_sq;
        if let Err(err) = self.validate() {
            self.coincident_dist_sq = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `coincident_perturb_dist`, rolling back on error.
    pub fn set_coincident_perturb_dist(
        &mut self,
        coincident_perturb_dist: f64,
    ) -> CoreResult<&mut Self> {
        let prev = self.coincident_perturb_dist;
        self.coincident_perturb_dist = coincident_perturb_dist;
        if let Err(err) = self.validate() {
            self.coincident_perturb_dist = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `bh_eps_sq`, rolling back on error.
    pub fn set_bh_eps_sq(&mut self, bh_eps_sq: f64) -> CoreResult<&mut Self> {
        let prev = self.bh_eps_sq;
        self.bh_eps_sq = bh_eps_sq;
        if let Err(err) = self.validate() {
            self.bh_eps_sq = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `gravity_anchor_limit`, rolling back on error.
    pub fn set_gravity_anchor_limit(
        &mut self,
        gravity_anchor_limit: usize,
    ) -> CoreResult<&mut Self> {
        let prev = self.gravity_anchor_limit;
        self.gravity_anchor_limit = gravity_anchor_limit;
        if let Err(err) = self.validate() {
            self.gravity_anchor_limit = prev;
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

    /// Validates all Fruchterman–Reingold hyperparameters.
    pub fn validate(&self) -> CoreResult<()> {
        if let Some(k) = self.k
            && (!k.is_finite() || k <= 0.0)
        {
            return Err(CoreError::invalid_input(format!(
                "k must be finite and > 0.0, got {k}"
            )));
        }
        if let Some(area) = self.area
            && (!area.is_finite() || area <= 0.0)
        {
            return Err(CoreError::invalid_input(format!(
                "area must be finite and > 0.0, got {area}"
            )));
        }
        if let Some(t0) = self.initial_temperature
            && (!t0.is_finite() || t0 < 0.0)
        {
            return Err(CoreError::invalid_input(format!(
                "initial_temperature must be finite and >= 0.0, got {t0}"
            )));
        }
        if !self.gravity.is_finite() || self.gravity < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "gravity must be finite and >= 0.0, got {}",
                self.gravity
            )));
        }
        if !self.coincident_dist_sq.is_finite() || self.coincident_dist_sq < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "coincident_dist_sq must be finite and >= 0.0, got {}",
                self.coincident_dist_sq
            )));
        }
        if !self.coincident_perturb_dist.is_finite() || self.coincident_perturb_dist <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "coincident_perturb_dist must be finite and > 0.0, got {}",
                self.coincident_perturb_dist
            )));
        }
        if !self.bh_eps_sq.is_finite() || self.bh_eps_sq <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "bh_eps_sq must be finite and > 0.0, got {}",
                self.bh_eps_sq
            )));
        }
        if self.gravity_anchor_limit == 0 {
            return Err(CoreError::invalid_input(
                "gravity_anchor_limit must be >= 1",
            ));
        }
        Ok(())
    }
}

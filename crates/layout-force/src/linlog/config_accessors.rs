//! Getters, builders, and checked setters for [`LinLogConfig`].

use egraph_core::CoreResult;

use super::config::{LinLogConfig, LinLogRepulsion};

impl LinLogConfig {
    /// Returns the total number of optimization iterations.
    #[inline]
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// Returns the repulsion mass weighting model.
    #[inline]
    pub fn repulsion_model(&self) -> LinLogRepulsion {
        self.repulsion_model
    }

    /// Returns the attraction force exponent `a`.
    #[inline]
    pub fn attraction_exponent(&self) -> f64 {
        self.attraction_exponent
    }

    /// Returns the repulsion force exponent `r`.
    #[inline]
    pub fn repulsion_exponent(&self) -> f64 {
        self.repulsion_exponent
    }

    /// Returns the gravitational pull coefficient toward the mass barycenter.
    #[inline]
    pub fn gravity(&self) -> f64 {
        self.gravity
    }

    /// Returns the exponent applied to edge weights.
    #[inline]
    pub fn edge_weight_influence(&self) -> f64 {
        self.edge_weight_influence
    }

    /// Returns the optional per-step vertex displacement cap.
    #[inline]
    pub fn max_displacement(&self) -> Option<f64> {
        self.max_displacement
    }

    /// Returns the minimum repulsion mass for isolated degree-0 vertices.
    #[inline]
    pub fn isolated_node_mass(&self) -> f64 {
        self.isolated_node_mass
    }

    /// Returns the base factor for adaptive `max_displacement`.
    #[inline]
    pub fn default_max_displacement_base(&self) -> f64 {
        self.default_max_displacement_base
    }

    /// Returns the Coulomb / power-law distance softening squared epsilon.
    #[inline]
    pub fn coulomb_eps_sq(&self) -> f64 {
        self.coulomb_eps_sq
    }

    /// Returns the minimum global adaptive speed clamp.
    #[inline]
    pub fn min_speed(&self) -> f64 {
        self.min_speed
    }

    /// Returns the maximum global adaptive speed clamp.
    #[inline]
    pub fn max_speed(&self) -> f64 {
        self.max_speed
    }

    /// Returns the maximum Barnes-Hut quadtree/octree subdivision depth.
    #[inline]
    pub fn quadtree_max_depth(&self) -> usize {
        self.quadtree_max_depth
    }

    /// Returns the squared coincidence threshold for quadtree/octree leaf chains.
    #[inline]
    pub fn quadtree_coincident_dist_sq(&self) -> f64 {
        self.quadtree_coincident_dist_sq
    }

    /// Returns the deterministic explicit RNG seed.
    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Sets the total number of optimization iterations.
    pub fn with_iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    /// Sets the repulsion mass weighting model.
    pub fn with_repulsion_model(mut self, repulsion_model: LinLogRepulsion) -> Self {
        self.repulsion_model = repulsion_model;
        self
    }

    /// Sets the attraction force exponent `a`.
    pub fn with_attraction_exponent(mut self, attraction_exponent: f64) -> Self {
        self.attraction_exponent = attraction_exponent;
        self
    }

    /// Sets the repulsion force exponent `r`.
    pub fn with_repulsion_exponent(mut self, repulsion_exponent: f64) -> Self {
        self.repulsion_exponent = repulsion_exponent;
        self
    }

    /// Sets the gravitational pull coefficient toward the mass barycenter.
    pub fn with_gravity(mut self, gravity: f64) -> Self {
        self.gravity = gravity;
        self
    }

    /// Sets the exponent applied to edge weights.
    pub fn with_edge_weight_influence(mut self, edge_weight_influence: f64) -> Self {
        self.edge_weight_influence = edge_weight_influence;
        self
    }

    /// Sets an optional per-step vertex displacement cap.
    pub fn with_max_displacement(mut self, max_displacement: Option<f64>) -> Self {
        self.max_displacement = max_displacement;
        self
    }

    /// Sets the minimum repulsion mass for isolated degree-0 vertices.
    pub fn with_isolated_node_mass(mut self, isolated_node_mass: f64) -> Self {
        self.isolated_node_mass = isolated_node_mass;
        self
    }

    /// Sets the base factor for adaptive `max_displacement`.
    pub fn with_default_max_displacement_base(
        mut self,
        default_max_displacement_base: f64,
    ) -> Self {
        self.default_max_displacement_base = default_max_displacement_base;
        self
    }

    /// Sets the Coulomb / power-law distance softening squared epsilon.
    pub fn with_coulomb_eps_sq(mut self, coulomb_eps_sq: f64) -> Self {
        self.coulomb_eps_sq = coulomb_eps_sq;
        self
    }

    /// Sets the minimum global adaptive speed clamp.
    pub fn with_min_speed(mut self, min_speed: f64) -> Self {
        self.min_speed = min_speed;
        self
    }

    /// Sets the maximum global adaptive speed clamp.
    pub fn with_max_speed(mut self, max_speed: f64) -> Self {
        self.max_speed = max_speed;
        self
    }

    /// Sets the maximum Barnes-Hut quadtree/octree subdivision depth.
    pub fn with_quadtree_max_depth(mut self, quadtree_max_depth: usize) -> Self {
        self.quadtree_max_depth = quadtree_max_depth;
        self
    }

    /// Sets the squared coincidence threshold for quadtree/octree leaf chains.
    pub fn with_quadtree_coincident_dist_sq(mut self, quadtree_coincident_dist_sq: f64) -> Self {
        self.quadtree_coincident_dist_sq = quadtree_coincident_dist_sq;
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

    /// Validates and sets `repulsion_model`, rolling back on error.
    pub fn set_repulsion_model(
        &mut self,
        repulsion_model: LinLogRepulsion,
    ) -> CoreResult<&mut Self> {
        let prev = self.repulsion_model;
        self.repulsion_model = repulsion_model;
        if let Err(err) = self.validate() {
            self.repulsion_model = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `attraction_exponent`, rolling back on error.
    pub fn set_attraction_exponent(&mut self, attraction_exponent: f64) -> CoreResult<&mut Self> {
        let prev = self.attraction_exponent;
        self.attraction_exponent = attraction_exponent;
        if let Err(err) = self.validate() {
            self.attraction_exponent = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `repulsion_exponent`, rolling back on error.
    pub fn set_repulsion_exponent(&mut self, repulsion_exponent: f64) -> CoreResult<&mut Self> {
        let prev = self.repulsion_exponent;
        self.repulsion_exponent = repulsion_exponent;
        if let Err(err) = self.validate() {
            self.repulsion_exponent = prev;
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

    /// Validates and sets `edge_weight_influence`, rolling back on error.
    pub fn set_edge_weight_influence(
        &mut self,
        edge_weight_influence: f64,
    ) -> CoreResult<&mut Self> {
        let prev = self.edge_weight_influence;
        self.edge_weight_influence = edge_weight_influence;
        if let Err(err) = self.validate() {
            self.edge_weight_influence = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `max_displacement`, rolling back on error.
    pub fn set_max_displacement(&mut self, max_displacement: Option<f64>) -> CoreResult<&mut Self> {
        let prev = self.max_displacement;
        self.max_displacement = max_displacement;
        if let Err(err) = self.validate() {
            self.max_displacement = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `isolated_node_mass`, rolling back on error.
    pub fn set_isolated_node_mass(&mut self, isolated_node_mass: f64) -> CoreResult<&mut Self> {
        let prev = self.isolated_node_mass;
        self.isolated_node_mass = isolated_node_mass;
        if let Err(err) = self.validate() {
            self.isolated_node_mass = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `default_max_displacement_base`, rolling back on error.
    pub fn set_default_max_displacement_base(
        &mut self,
        default_max_displacement_base: f64,
    ) -> CoreResult<&mut Self> {
        let prev = self.default_max_displacement_base;
        self.default_max_displacement_base = default_max_displacement_base;
        if let Err(err) = self.validate() {
            self.default_max_displacement_base = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `coulomb_eps_sq`, rolling back on error.
    pub fn set_coulomb_eps_sq(&mut self, coulomb_eps_sq: f64) -> CoreResult<&mut Self> {
        let prev = self.coulomb_eps_sq;
        self.coulomb_eps_sq = coulomb_eps_sq;
        if let Err(err) = self.validate() {
            self.coulomb_eps_sq = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `min_speed`, rolling back on error.
    pub fn set_min_speed(&mut self, min_speed: f64) -> CoreResult<&mut Self> {
        let prev = self.min_speed;
        self.min_speed = min_speed;
        if let Err(err) = self.validate() {
            self.min_speed = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `max_speed`, rolling back on error.
    pub fn set_max_speed(&mut self, max_speed: f64) -> CoreResult<&mut Self> {
        let prev = self.max_speed;
        self.max_speed = max_speed;
        if let Err(err) = self.validate() {
            self.max_speed = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `quadtree_max_depth`, rolling back on error.
    pub fn set_quadtree_max_depth(&mut self, quadtree_max_depth: usize) -> CoreResult<&mut Self> {
        let prev = self.quadtree_max_depth;
        self.quadtree_max_depth = quadtree_max_depth;
        if let Err(err) = self.validate() {
            self.quadtree_max_depth = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `quadtree_coincident_dist_sq`, rolling back on error.
    pub fn set_quadtree_coincident_dist_sq(
        &mut self,
        quadtree_coincident_dist_sq: f64,
    ) -> CoreResult<&mut Self> {
        let prev = self.quadtree_coincident_dist_sq;
        self.quadtree_coincident_dist_sq = quadtree_coincident_dist_sq;
        if let Err(err) = self.validate() {
            self.quadtree_coincident_dist_sq = prev;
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
}

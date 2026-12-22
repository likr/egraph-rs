//! Getters and checked setters for [`GripConfig`].

use egraph_core::CoreResult;

use super::config::GripConfig;

impl GripConfig {
    /// Returns the minimum refinement rounds at the finest level.
    #[inline]
    pub fn rounds_min(&self) -> usize {
        self.rounds_min
    }

    /// Returns the maximum refinement rounds at the coarsest level.
    #[inline]
    pub fn rounds_max(&self) -> usize {
        self.rounds_max
    }

    /// Returns the local neighborhood size `local_neighborhood_size`.
    #[inline]
    pub fn local_neighborhood_size(&self) -> usize {
        self.local_neighborhood_size
    }

    /// Returns the finest-level repulsion scaling factor `repulsion_scale`.
    #[inline]
    pub fn repulsion_scale(&self) -> f64 {
        self.repulsion_scale
    }

    /// Returns the target unit edge length `edge_length`.
    #[inline]
    pub fn edge_length(&self) -> f64 {
        self.edge_length
    }

    /// Returns the local temperature adjustment step `temp_r`.
    #[inline]
    pub fn temp_r(&self) -> f64 {
        self.temp_r
    }

    /// Returns `temp_s` (retained for SemVer compatibility; unused under multiplicative cooling `T59.1`).
    #[inline]
    pub fn temp_s(&self) -> f64 {
        self.temp_s
    }

    /// Returns the explicit deterministic PRNG seed `seed`.
    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Returns the minimum squared separation factor `min_separation_sq_factor`.
    #[inline]
    pub fn min_separation_sq_factor(&self) -> f64 {
        self.min_separation_sq_factor
    }

    /// Returns the coincident squared distance threshold factor `coincident_sq_factor`.
    #[inline]
    pub fn coincident_sq_factor(&self) -> f64 {
        self.coincident_sq_factor
    }

    /// Returns the treemap component box padding `treemap_padding`.
    #[inline]
    pub fn treemap_padding(&self) -> f64 {
        self.treemap_padding
    }

    /// Validates and sets `rounds_min`, rolling back on error.
    pub fn set_rounds_min(&mut self, rounds_min: usize) -> CoreResult<&mut Self> {
        let prev = self.rounds_min;
        self.rounds_min = rounds_min;
        if let Err(err) = self.validate() {
            self.rounds_min = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `rounds_max`, rolling back on error.
    pub fn set_rounds_max(&mut self, rounds_max: usize) -> CoreResult<&mut Self> {
        let prev = self.rounds_max;
        self.rounds_max = rounds_max;
        if let Err(err) = self.validate() {
            self.rounds_max = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `local_neighborhood_size`, rolling back on error.
    pub fn set_local_neighborhood_size(
        &mut self,
        local_neighborhood_size: usize,
    ) -> CoreResult<&mut Self> {
        let prev = self.local_neighborhood_size;
        self.local_neighborhood_size = local_neighborhood_size;
        if let Err(err) = self.validate() {
            self.local_neighborhood_size = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `repulsion_scale`, rolling back on error.
    pub fn set_repulsion_scale(&mut self, repulsion_scale: f64) -> CoreResult<&mut Self> {
        let prev = self.repulsion_scale;
        self.repulsion_scale = repulsion_scale;
        if let Err(err) = self.validate() {
            self.repulsion_scale = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `edge_length`, rolling back on error.
    pub fn set_edge_length(&mut self, edge_length: f64) -> CoreResult<&mut Self> {
        let prev = self.edge_length;
        self.edge_length = edge_length;
        if let Err(err) = self.validate() {
            self.edge_length = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `temp_r`, rolling back on error.
    pub fn set_temp_r(&mut self, temp_r: f64) -> CoreResult<&mut Self> {
        let prev = self.temp_r;
        self.temp_r = temp_r;
        if let Err(err) = self.validate() {
            self.temp_r = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `temp_s`, rolling back on error (retained for SemVer compatibility;
    /// unused under multiplicative cooling `T59.1`).
    pub fn set_temp_s(&mut self, temp_s: f64) -> CoreResult<&mut Self> {
        let prev = self.temp_s;
        self.temp_s = temp_s;
        if let Err(err) = self.validate() {
            self.temp_s = prev;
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

    /// Validates and sets `min_separation_sq_factor`, rolling back on error.
    pub fn set_min_separation_sq_factor(
        &mut self,
        min_separation_sq_factor: f64,
    ) -> CoreResult<&mut Self> {
        let prev = self.min_separation_sq_factor;
        self.min_separation_sq_factor = min_separation_sq_factor;
        if let Err(err) = self.validate() {
            self.min_separation_sq_factor = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `coincident_sq_factor`, rolling back on error.
    pub fn set_coincident_sq_factor(&mut self, coincident_sq_factor: f64) -> CoreResult<&mut Self> {
        let prev = self.coincident_sq_factor;
        self.coincident_sq_factor = coincident_sq_factor;
        if let Err(err) = self.validate() {
            self.coincident_sq_factor = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `treemap_padding`, rolling back on error.
    pub fn set_treemap_padding(&mut self, treemap_padding: f64) -> CoreResult<&mut Self> {
        let prev = self.treemap_padding;
        self.treemap_padding = treemap_padding;
        if let Err(err) = self.validate() {
            self.treemap_padding = prev;
            return Err(err);
        }
        Ok(self)
    }
}

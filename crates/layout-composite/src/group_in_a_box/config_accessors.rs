//! Getters and checked setters for [`GroupInABoxConfig`].

use egraph_core::CoreResult;
use egraph_layout_force::{ForceBackend, FrBackend};

use super::config::{GibBoxLayoutMode, GibIntraLayoutMode, GroupInABoxConfig};

impl GroupInABoxConfig {
    /// Returns the cluster box placement strategy `box_mode`.
    #[inline]
    pub fn box_mode(&self) -> GibBoxLayoutMode {
        self.box_mode
    }

    /// Returns the intra-cluster subgraph layout mode `intra_mode`.
    #[inline]
    pub fn intra_mode(&self) -> GibIntraLayoutMode {
        self.intra_mode
    }

    /// Returns the canvas width `total_width`.
    #[inline]
    pub fn total_width(&self) -> f64 {
        self.total_width
    }

    /// Returns the canvas height `total_height`.
    #[inline]
    pub fn total_height(&self) -> f64 {
        self.total_height
    }

    /// Returns the relative inner padding fraction `box_padding`.
    #[inline]
    pub fn box_padding(&self) -> f64 {
        self.box_padding
    }

    /// Returns the maximum cooperative intra-box layout iterations `intra_iterations`.
    #[inline]
    pub fn intra_iterations(&self) -> usize {
        self.intra_iterations
    }

    /// Returns the number of inter-cluster force-directed iterations `fd_iterations`.
    #[inline]
    pub fn fd_iterations(&self) -> usize {
        self.fd_iterations
    }

    /// Returns whether `ForceDirected` boxes are rescaled into canvas bounds.
    #[inline]
    pub fn fit_bounds(&self) -> bool {
        self.fit_bounds
    }

    /// Returns the deterministic explicit RNG seed.
    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Returns the repulsion backend used by `FruchtermanReingoldSolver`.
    #[inline]
    pub fn fr_backend(&self) -> &FrBackend {
        &self.fr_backend
    }

    /// Returns the repulsion backend used by `YifanHuSolver`.
    #[inline]
    pub fn yifan_hu_backend(&self) -> &ForceBackend {
        &self.yifan_hu_backend
    }

    /// Returns the geometric span degeneracy epsilon `geom_eps`.
    #[inline]
    pub fn geom_eps(&self) -> f64 {
        self.geom_eps
    }

    /// Validates and sets `box_mode`, rolling back on error.
    pub fn set_box_mode(&mut self, box_mode: GibBoxLayoutMode) -> CoreResult<&mut Self> {
        let prev = self.box_mode;
        self.box_mode = box_mode;
        if let Err(err) = self.validate() {
            self.box_mode = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `intra_mode`, rolling back on error.
    pub fn set_intra_mode(&mut self, intra_mode: GibIntraLayoutMode) -> CoreResult<&mut Self> {
        let prev = self.intra_mode;
        self.intra_mode = intra_mode;
        if let Err(err) = self.validate() {
            self.intra_mode = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `total_width`, rolling back on error.
    pub fn set_total_width(&mut self, total_width: f64) -> CoreResult<&mut Self> {
        let prev = self.total_width;
        self.total_width = total_width;
        if let Err(err) = self.validate() {
            self.total_width = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `total_height`, rolling back on error.
    pub fn set_total_height(&mut self, total_height: f64) -> CoreResult<&mut Self> {
        let prev = self.total_height;
        self.total_height = total_height;
        if let Err(err) = self.validate() {
            self.total_height = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `box_padding`, rolling back on error.
    pub fn set_box_padding(&mut self, box_padding: f64) -> CoreResult<&mut Self> {
        let prev = self.box_padding;
        self.box_padding = box_padding;
        if let Err(err) = self.validate() {
            self.box_padding = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `intra_iterations`, rolling back on error.
    pub fn set_intra_iterations(&mut self, intra_iterations: usize) -> CoreResult<&mut Self> {
        let prev = self.intra_iterations;
        self.intra_iterations = intra_iterations;
        if let Err(err) = self.validate() {
            self.intra_iterations = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `fd_iterations`, rolling back on error.
    pub fn set_fd_iterations(&mut self, fd_iterations: usize) -> CoreResult<&mut Self> {
        let prev = self.fd_iterations;
        self.fd_iterations = fd_iterations;
        if let Err(err) = self.validate() {
            self.fd_iterations = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `fit_bounds`, rolling back on error.
    pub fn set_fit_bounds(&mut self, fit_bounds: bool) -> CoreResult<&mut Self> {
        let prev = self.fit_bounds;
        self.fit_bounds = fit_bounds;
        if let Err(err) = self.validate() {
            self.fit_bounds = prev;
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

    /// Validates and sets `fr_backend`, rolling back on error.
    pub fn set_fr_backend(&mut self, fr_backend: FrBackend) -> CoreResult<&mut Self> {
        let prev = std::mem::replace(&mut self.fr_backend, fr_backend);
        if let Err(err) = self.validate() {
            self.fr_backend = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `yifan_hu_backend`, rolling back on error.
    pub fn set_yifan_hu_backend(
        &mut self,
        yifan_hu_backend: ForceBackend,
    ) -> CoreResult<&mut Self> {
        let prev = std::mem::replace(&mut self.yifan_hu_backend, yifan_hu_backend);
        if let Err(err) = self.validate() {
            self.yifan_hu_backend = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `geom_eps`, rolling back on error.
    pub fn set_geom_eps(&mut self, geom_eps: f64) -> CoreResult<&mut Self> {
        let prev = self.geom_eps;
        self.geom_eps = geom_eps;
        if let Err(err) = self.validate() {
            self.geom_eps = prev;
            return Err(err);
        }
        Ok(self)
    }
}

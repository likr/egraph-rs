//! Getters and checked setters for [`SelConfig`].

use egraph_core::CoreResult;
use egraph_layout_force::{FrBackend, FruchtermanReingoldConfig};
use egraph_layout_neighbor::{TFdpBackend2d, TFdpConfig};

use super::config::{SelConfig, SelLayoutBackend, SelWeightMapping};

impl SelConfig {
    /// Returns the target height of the $k$-dimensional coding tree.
    #[inline]
    pub fn tree_depth(&self) -> usize {
        self.tree_depth
    }

    /// Returns the maximum priority-queue pops in Algorithm 1.
    #[inline]
    pub fn pq_max_pops(&self) -> usize {
        self.pq_max_pops
    }

    /// Returns the edge-weight mapping function.
    #[inline]
    pub fn mapping(&self) -> SelWeightMapping {
        self.mapping
    }

    /// Returns the force-directed layout backend.
    #[inline]
    pub fn layout_backend(&self) -> SelLayoutBackend {
        self.layout_backend
    }

    /// Returns the fallback iteration budget when nested solver configs are `None`.
    #[inline]
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// Returns the fallback deterministic RNG seed when nested solver configs are `None`.
    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Returns the optional nested configuration for `FruchtermanReingoldSolver`.
    #[inline]
    pub fn fr_config(&self) -> &Option<FruchtermanReingoldConfig> {
        &self.fr_config
    }

    /// Returns the optional nested configuration for `TFdpSolver`.
    #[inline]
    pub fn t_fdp_config(&self) -> &Option<TFdpConfig> {
        &self.t_fdp_config
    }

    /// Returns the repulsion backend used by `FruchtermanReingoldSolver`.
    #[inline]
    pub fn fr_backend(&self) -> &FrBackend {
        &self.fr_backend
    }

    /// Returns the repulsion backend used by `TFdpSolver`.
    #[inline]
    pub fn t_fdp_backend(&self) -> &TFdpBackend2d {
        &self.t_fdp_backend
    }

    /// Returns the unassigned-edge entropy sentinel value.
    #[inline]
    pub fn unassigned_entropy_sentinel(&self) -> f64 {
        self.unassigned_entropy_sentinel
    }

    /// Validates and sets `tree_depth`, rolling back on error.
    pub fn set_tree_depth(&mut self, tree_depth: usize) -> CoreResult<&mut Self> {
        let prev = self.tree_depth;
        self.tree_depth = tree_depth;
        if let Err(err) = self.validate() {
            self.tree_depth = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `pq_max_pops`, rolling back on error.
    pub fn set_pq_max_pops(&mut self, pq_max_pops: usize) -> CoreResult<&mut Self> {
        let prev = self.pq_max_pops;
        self.pq_max_pops = pq_max_pops;
        if let Err(err) = self.validate() {
            self.pq_max_pops = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `mapping`, rolling back on error.
    pub fn set_mapping(&mut self, mapping: SelWeightMapping) -> CoreResult<&mut Self> {
        let prev = self.mapping;
        self.mapping = mapping;
        if let Err(err) = self.validate() {
            self.mapping = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `layout_backend`, rolling back on error.
    pub fn set_layout_backend(
        &mut self,
        layout_backend: SelLayoutBackend,
    ) -> CoreResult<&mut Self> {
        let prev = self.layout_backend;
        self.layout_backend = layout_backend;
        if let Err(err) = self.validate() {
            self.layout_backend = prev;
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

    /// Validates and sets `fr_config`, rolling back on error.
    pub fn set_fr_config(
        &mut self,
        fr_config: Option<FruchtermanReingoldConfig>,
    ) -> CoreResult<&mut Self> {
        let prev = std::mem::replace(&mut self.fr_config, fr_config);
        if let Err(err) = self.validate() {
            self.fr_config = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `t_fdp_config`, rolling back on error.
    pub fn set_t_fdp_config(&mut self, t_fdp_config: Option<TFdpConfig>) -> CoreResult<&mut Self> {
        let prev = std::mem::replace(&mut self.t_fdp_config, t_fdp_config);
        if let Err(err) = self.validate() {
            self.t_fdp_config = prev;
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

    /// Validates and sets `t_fdp_backend`, rolling back on error.
    pub fn set_t_fdp_backend(&mut self, t_fdp_backend: TFdpBackend2d) -> CoreResult<&mut Self> {
        let prev = std::mem::replace(&mut self.t_fdp_backend, t_fdp_backend);
        if let Err(err) = self.validate() {
            self.t_fdp_backend = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `unassigned_entropy_sentinel`, rolling back on error.
    pub fn set_unassigned_entropy_sentinel(
        &mut self,
        unassigned_entropy_sentinel: f64,
    ) -> CoreResult<&mut Self> {
        let prev = self.unassigned_entropy_sentinel;
        self.unassigned_entropy_sentinel = unassigned_entropy_sentinel;
        if let Err(err) = self.validate() {
            self.unassigned_entropy_sentinel = prev;
            return Err(err);
        }
        Ok(self)
    }
}

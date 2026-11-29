use egraph_core::{CoreError, CoreResult};
use egraph_layout_force::{FrBackend, FruchtermanReingoldConfig};
use egraph_layout_neighbor::{TFdpBackend2d, TFdpConfig};

/// Edge-weight modulation function applied to structural-entropy edge scores $W[i, j]$.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SelWeightMapping {
    /// $\sigma(1 - \mathrm{SE}_{\mathrm{target}} / W)$ when $W > \mathrm{SE}_{\mathrm{target}}$, else `0.0` (`default`).
    #[default]
    Sigmoid,
    /// Linear $1 - \mathrm{SE}_{\mathrm{target}} / W$ when $W > \mathrm{SE}_{\mathrm{target}}$, else `0.0`.
    Linear,
    /// $(\tanh(1 - \mathrm{SE}_{\mathrm{target}} / W) + 1) / 2$ when $W > \mathrm{SE}_{\mathrm{target}}$, else `0.0`.
    Tanh,
    /// Decaying logistic $(1 + \exp(10(z - 0.8)))^{-1}$ matching `IDEAS-Laboratory/SEL` `custom_logistic`.
    CustomLogistic,
    /// Binary `1.0` if $W > \mathrm{SE}_{\mathrm{target}}$, else `0.0`.
    Binary,
}

/// Underlying force-directed layout backend driven by SEL-modulated edge weights.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SelLayoutBackend {
    /// Classic Fruchterman–Reingold solver ([`FruchtermanReingoldSolver`](egraph_layout_force::FruchtermanReingoldSolver), `default`).
    #[default]
    Fr,
    /// Bounded Student-$t$ force-directed placement ([`TFdpSolver`](egraph_layout_neighbor::TFdpSolver)).
    TFdp,
}

/// Hyperparameters for [`SelLayoutSolver`](super::SelLayoutSolver).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct SelConfig {
    /// Target height of the $k$-dimensional coding tree (`default: 5`).
    pub tree_depth: usize,
    /// Maximum priority-queue pops in Algorithm 1 (`default: 10`).
    pub pq_max_pops: usize,
    /// Edge-weight mapping function (`default: SelWeightMapping::Sigmoid`).
    pub mapping: SelWeightMapping,
    /// Force-directed layout backend (`default: SelLayoutBackend::Fr`).
    pub layout_backend: SelLayoutBackend,
    /// Number of iterations forwarded to the backend solver when the nested backend config is `None` (`default: 200`).
    pub iterations: usize,
    /// Explicit deterministic RNG seed forwarded to the backend solver when the nested backend config is `None` (`default: 42`).
    pub seed: u64,
    /// Optional nested configuration for [`SelLayoutBackend::Fr`] (`default: None`).
    pub fr_config: Option<FruchtermanReingoldConfig>,
    /// Optional nested configuration for [`SelLayoutBackend::TFdp`] (`default: None`).
    pub t_fdp_config: Option<TFdpConfig>,
    /// Repulsion backend used by [`FruchtermanReingoldSolver`](egraph_layout_force::FruchtermanReingoldSolver) when `layout_backend == Fr` (`default: FrBackend::Exact`).
    pub fr_backend: FrBackend,
    /// Repulsion backend used by [`TFdpSolver`](egraph_layout_neighbor::TFdpSolver) when `layout_backend == TFdp` (`default: TFdpBackend2d::IbFft`).
    pub t_fdp_backend: TFdpBackend2d,
    /// Sentinel value marking unassigned edges in the Algorithm 1 minimum-entropy priority queue (`> 0.0`, `default: 100.0`).
    pub unassigned_entropy_sentinel: f64,
}

impl Default for SelConfig {
    fn default() -> Self {
        Self {
            tree_depth: 5,
            pq_max_pops: 10,
            mapping: SelWeightMapping::Sigmoid,
            layout_backend: SelLayoutBackend::Fr,
            iterations: 200,
            seed: 42,
            fr_config: None,
            t_fdp_config: None,
            fr_backend: FrBackend::default(),
            t_fdp_backend: TFdpBackend2d::default(),
            unassigned_entropy_sentinel: 100.0,
        }
    }
}

impl SelConfig {
    /// Creates a new [`SelConfig`] initialized with [`Self::default`].
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the target coding-tree height `tree_depth`.
    #[inline]
    pub fn with_tree_depth(mut self, tree_depth: usize) -> Self {
        self.tree_depth = tree_depth;
        self
    }

    /// Sets the maximum priority-queue pops `pq_max_pops` in Algorithm 1.
    #[inline]
    pub fn with_pq_max_pops(mut self, pq_max_pops: usize) -> Self {
        self.pq_max_pops = pq_max_pops;
        self
    }

    /// Sets the structural-entropy edge-weight mapping function.
    #[inline]
    pub fn with_mapping(mut self, mapping: SelWeightMapping) -> Self {
        self.mapping = mapping;
        self
    }

    /// Sets the force-directed layout backend.
    #[inline]
    pub fn with_layout_backend(mut self, layout_backend: SelLayoutBackend) -> Self {
        self.layout_backend = layout_backend;
        self
    }

    /// Sets the fallback iteration budget when nested solver configs are `None`.
    #[inline]
    pub fn with_iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    /// Sets the fallback deterministic RNG seed when nested solver configs are `None`.
    #[inline]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Sets the optional nested configuration for `FruchtermanReingoldSolver`.
    #[inline]
    pub fn with_fr_config(mut self, fr_config: Option<FruchtermanReingoldConfig>) -> Self {
        self.fr_config = fr_config;
        self
    }

    /// Sets the optional nested configuration for `TFdpSolver`.
    #[inline]
    pub fn with_t_fdp_config(mut self, t_fdp_config: Option<TFdpConfig>) -> Self {
        self.t_fdp_config = t_fdp_config;
        self
    }

    /// Sets the repulsion backend used by `FruchtermanReingoldSolver`.
    #[inline]
    pub fn with_fr_backend(mut self, fr_backend: FrBackend) -> Self {
        self.fr_backend = fr_backend;
        self
    }

    /// Sets the repulsion backend used by `TFdpSolver`.
    #[inline]
    pub fn with_t_fdp_backend(mut self, t_fdp_backend: TFdpBackend2d) -> Self {
        self.t_fdp_backend = t_fdp_backend;
        self
    }

    /// Sets the unassigned-edge entropy sentinel `unassigned_entropy_sentinel > 0.0`.
    #[inline]
    pub fn with_unassigned_entropy_sentinel(mut self, unassigned_entropy_sentinel: f64) -> Self {
        self.unassigned_entropy_sentinel = unassigned_entropy_sentinel;
        self
    }

    /// Validates all SEL hyperparameters.
    pub fn validate(&self) -> CoreResult<()> {
        if self.tree_depth == 0 {
            return Err(CoreError::invalid_input("tree_depth must be >= 1"));
        }
        if self.pq_max_pops == 0 {
            return Err(CoreError::invalid_input("pq_max_pops must be >= 1"));
        }
        if !self.unassigned_entropy_sentinel.is_finite() {
            return Err(CoreError::non_finite(
                "SelConfig::unassigned_entropy_sentinel",
            ));
        }
        if self.unassigned_entropy_sentinel <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "unassigned_entropy_sentinel must be > 0.0, got {}",
                self.unassigned_entropy_sentinel
            )));
        }
        if let Some(ref fr) = self.fr_config {
            fr.validate()?;
        }
        if let Some(ref t_fdp) = self.t_fdp_config {
            t_fdp.validate()?;
        }
        self.fr_backend.validate()?;
        self.t_fdp_backend.validate()?;
        Ok(())
    }
}

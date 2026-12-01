//! Configuration, repulsion backend, and execution phase types for `CoSE`.

use egraph_core::{CoreError, CoreResult, Scalar};

/// Intra-graph repulsion acceleration backend for [`CoseSolver`](super::CoseSolver).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CoseRepulsionBackend {
    /// Spatial cell grid for $O(|V|)$ average-case range-limited sibling repulsion.
    #[default]
    Grid,
    /// Exact $O(|V_{\text{owner}}|^2)$ pairwise sibling repulsion within `repulsion_range`.
    Exact,
}

/// Execution phase of [`CoseSolver`](super::CoseSolver) (Doğrusöz et al., 2009).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CosePhase {
    /// Phase 1: layout of the degree-1 peeled skeleton (gravity disabled).
    #[default]
    Skeleton,
    /// Phase 2: BFS layer-by-layer regrowth of peeled degree-1 root trees (gravity enabled).
    TreeRegrowth,
    /// Phase 3: full-graph polishing and cooling toward convergence.
    Polish,
}

#[inline]
fn check_positive<S: Scalar>(val: S, name: &'static str, ctx: &'static str) -> CoreResult<()> {
    if !val.is_finite() {
        return Err(CoreError::non_finite(ctx));
    }
    if val <= S::ZERO {
        return Err(CoreError::invalid_input(format!(
            "{name} must be > 0, got {}",
            val.to_f64()
        )));
    }
    Ok(())
}

#[inline]
fn check_non_negative<S: Scalar>(val: S, name: &'static str, ctx: &'static str) -> CoreResult<()> {
    if !val.is_finite() {
        return Err(CoreError::non_finite(ctx));
    }
    if val < S::ZERO {
        return Err(CoreError::invalid_input(format!(
            "{name} must be >= 0, got {}",
            val.to_f64()
        )));
    }
    Ok(())
}

/// Hyperparameters for [`CoseSolver`](super::CoseSolver) (Doğrusöz et al., 2009).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct CoseConfig<S: Scalar = f64> {
    /// Deterministic PRNG seed (`default: 42`).
    pub seed: u64,
    /// Maximum total iterations across all phases (`>= 1`, `default: 2500`).
    pub max_iterations: usize,
    /// Base ideal border-to-border edge length $\lambda$ (`> 0`, `default: 50.0`).
    pub ideal_edge_length: S,
    /// Additive depth-scaling factor for inter-graph edges (`>= 0`, `default: 10.0`).
    pub nesting_factor: S,
    /// Edge spring elasticity $\eta$ (`> 0`, `default: 100.0`).
    pub edge_elasticity: S,
    /// Intra-graph repulsion constant $\alpha$ (`>= 0`, `default: 4500.0`).
    pub repulsion_strength: S,
    /// Border-to-border repulsion cutoff distance $R_{\text{rep}}$ (`> 0`, `default: 350.0`).
    pub repulsion_range: S,
    /// Fixed-magnitude gravity pull in the root graph (`>= 0`, `default: 0.4`).
    pub gravity_strength: S,
    /// Fixed-magnitude gravity pull inside non-root compound nodes (`>= 0`, `default: 1.5`).
    pub compound_gravity_strength: S,
    /// Initial cooling temperature (`> 0`, `default: 100.0`).
    pub initial_temperature: S,
    /// Multiplicative cooling rate per iteration in `(0, 1]` (`default: 0.985`).
    pub cooling_factor: S,
    /// Maximum per-step displacement threshold for early convergence (`>= 0`, `default: 0.05`).
    pub convergence_threshold: S,
    /// Maximum per-node displacement per iteration (`> 0`, `default: 100.0`).
    pub max_displacement: S,
    /// When `true`, preserve caller coordinates, skip peeling, and start in Phase 3 (`default: false`).
    pub incremental: bool,
    /// Intra-graph sibling repulsion backend (`default: CoseRepulsionBackend::Grid`).
    pub repulsion_backend: CoseRepulsionBackend,
}

impl<S: Scalar> Default for CoseConfig<S> {
    fn default() -> Self {
        Self {
            seed: 42,
            max_iterations: 2500,
            ideal_edge_length: S::from_f64(50.0),
            nesting_factor: S::from_f64(10.0),
            edge_elasticity: S::from_f64(100.0),
            repulsion_strength: S::from_f64(4500.0),
            repulsion_range: S::from_f64(350.0),
            gravity_strength: S::from_f64(0.4),
            compound_gravity_strength: S::from_f64(1.5),
            initial_temperature: S::from_f64(100.0),
            cooling_factor: S::from_f64(0.985),
            convergence_threshold: S::from_f64(0.05),
            max_displacement: S::from_f64(100.0),
            incremental: false,
            repulsion_backend: CoseRepulsionBackend::Grid,
        }
    }
}

impl<S: Scalar> CoseConfig<S> {
    /// Creates a new [`CoseConfig`] initialized with [`Self::default`].
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the deterministic PRNG `seed`.
    #[must_use]
    #[inline]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Sets the maximum iteration budget `max_iterations` (`>= 1`).
    #[must_use]
    #[inline]
    pub fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Sets the base ideal edge length `ideal_edge_length` (`> 0`).
    #[must_use]
    #[inline]
    pub fn with_ideal_edge_length(mut self, ideal_edge_length: S) -> Self {
        self.ideal_edge_length = ideal_edge_length;
        self
    }

    /// Sets the inter-graph nesting factor `nesting_factor` (`>= 0`).
    #[must_use]
    #[inline]
    pub fn with_nesting_factor(mut self, nesting_factor: S) -> Self {
        self.nesting_factor = nesting_factor;
        self
    }

    /// Sets the edge spring elasticity `edge_elasticity` (`> 0`).
    #[must_use]
    #[inline]
    pub fn with_edge_elasticity(mut self, edge_elasticity: S) -> Self {
        self.edge_elasticity = edge_elasticity;
        self
    }

    /// Sets the intra-graph repulsion strength `repulsion_strength` (`>= 0`).
    #[must_use]
    #[inline]
    pub fn with_repulsion_strength(mut self, repulsion_strength: S) -> Self {
        self.repulsion_strength = repulsion_strength;
        self
    }

    /// Sets the repulsion range cutoff `repulsion_range` (`> 0`).
    #[must_use]
    #[inline]
    pub fn with_repulsion_range(mut self, repulsion_range: S) -> Self {
        self.repulsion_range = repulsion_range;
        self
    }

    /// Sets the root-graph gravity magnitude `gravity_strength` (`>= 0`).
    #[must_use]
    #[inline]
    pub fn with_gravity_strength(mut self, gravity_strength: S) -> Self {
        self.gravity_strength = gravity_strength;
        self
    }

    /// Sets the compound-subgraph gravity magnitude `compound_gravity_strength` (`>= 0`).
    #[must_use]
    #[inline]
    pub fn with_compound_gravity_strength(mut self, compound_gravity_strength: S) -> Self {
        self.compound_gravity_strength = compound_gravity_strength;
        self
    }

    /// Sets the initial cooling temperature `initial_temperature` (`> 0`).
    #[must_use]
    #[inline]
    pub fn with_initial_temperature(mut self, initial_temperature: S) -> Self {
        self.initial_temperature = initial_temperature;
        self
    }

    /// Sets the multiplicative cooling rate `cooling_factor` in `(0, 1]`.
    #[must_use]
    #[inline]
    pub fn with_cooling_factor(mut self, cooling_factor: S) -> Self {
        self.cooling_factor = cooling_factor;
        self
    }

    /// Sets the convergence displacement threshold `convergence_threshold` (`>= 0`).
    #[must_use]
    #[inline]
    pub fn with_convergence_threshold(mut self, convergence_threshold: S) -> Self {
        self.convergence_threshold = convergence_threshold;
        self
    }

    /// Sets the per-step maximum displacement clamp `max_displacement` (`> 0`).
    #[must_use]
    #[inline]
    pub fn with_max_displacement(mut self, max_displacement: S) -> Self {
        self.max_displacement = max_displacement;
        self
    }

    /// Sets whether the solver runs in incremental mode (`incremental`).
    #[must_use]
    #[inline]
    pub fn with_incremental(mut self, incremental: bool) -> Self {
        self.incremental = incremental;
        self
    }

    /// Sets the intra-graph sibling repulsion backend `repulsion_backend`.
    #[must_use]
    #[inline]
    pub fn with_repulsion_backend(mut self, repulsion_backend: CoseRepulsionBackend) -> Self {
        self.repulsion_backend = repulsion_backend;
        self
    }

    /// Validates all `CoSE` hyperparameters.
    pub fn validate(&self) -> CoreResult<()> {
        if self.max_iterations == 0 {
            return Err(CoreError::invalid_input(
                "max_iterations must be >= 1 in CoseConfig",
            ));
        }
        check_positive(
            self.ideal_edge_length,
            "ideal_edge_length",
            "CoseConfig::ideal_edge_length",
        )?;
        check_non_negative(
            self.nesting_factor,
            "nesting_factor",
            "CoseConfig::nesting_factor",
        )?;
        check_positive(
            self.edge_elasticity,
            "edge_elasticity",
            "CoseConfig::edge_elasticity",
        )?;
        check_non_negative(
            self.repulsion_strength,
            "repulsion_strength",
            "CoseConfig::repulsion_strength",
        )?;
        check_positive(
            self.repulsion_range,
            "repulsion_range",
            "CoseConfig::repulsion_range",
        )?;
        check_non_negative(
            self.gravity_strength,
            "gravity_strength",
            "CoseConfig::gravity_strength",
        )?;
        check_non_negative(
            self.compound_gravity_strength,
            "compound_gravity_strength",
            "CoseConfig::compound_gravity_strength",
        )?;
        check_positive(
            self.initial_temperature,
            "initial_temperature",
            "CoseConfig::initial_temperature",
        )?;
        if !self.cooling_factor.is_finite() {
            return Err(CoreError::non_finite("CoseConfig::cooling_factor"));
        }
        if self.cooling_factor <= S::ZERO || self.cooling_factor > S::ONE {
            return Err(CoreError::invalid_input(format!(
                "cooling_factor must be in (0, 1], got {}",
                self.cooling_factor.to_f64()
            )));
        }
        check_non_negative(
            self.convergence_threshold,
            "convergence_threshold",
            "CoseConfig::convergence_threshold",
        )?;
        check_positive(
            self.max_displacement,
            "max_displacement",
            "CoseConfig::max_displacement",
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::CoseConfig;

    #[test]
    fn default_seed_is_42() {
        assert_eq!(CoseConfig::<f64>::default().seed, 42);
        assert_eq!(CoseConfig::<f32>::new().seed, 42);
    }
}

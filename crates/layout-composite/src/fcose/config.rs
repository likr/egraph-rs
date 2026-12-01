//! Quality presets and configuration for `fCoSE` (Balcı & Doğrusöz, 2022).

use egraph_core::{CoreError, CoreResult, Scalar};

use crate::cose::CoseRepulsionBackend;

/// Quality preset for [`FcoseConfig`] (matching `cytoscape.js-fcose` quality modes).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FcoseQuality {
    /// Balanced speed/quality preset (`max_iterations = 2500`, `sampling_size = 50`).
    #[default]
    Default,
    /// Higher-accuracy preset (`max_iterations = 4000`, `sampling_size = 100`).
    Proof,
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

/// Hyperparameters for [`FcoseDraftGenerator`](super::FcoseDraftGenerator) and
/// [`FcoseSolver`](super::FcoseSolver) (Balcı & Doğrusöz, 2022).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct FcoseConfig<S: Scalar = f64> {
    /// Quality preset controlling default iteration budget, sampling size, and cooling.
    pub quality: FcoseQuality,
    /// Deterministic PRNG seed (`default: 42`).
    pub seed: u64,
    /// Maximum Phase III iterations (`>= 1`, `default: 2500` or `4000` for `Proof`).
    pub max_iterations: usize,
    /// Number of PivotMDS pivots sampled in Phase I (`>= 1`, `default: 50` or `100` for `Proof`).
    pub sampling_size: usize,
    /// When `true`, initialize via Phase I spectral draft + Phase II Procrustes; when `false`,
    /// project constraints onto caller-supplied coordinates (`default: true`).
    pub use_spectral_init: bool,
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
    /// Base initial temperature before Phase III scaling (`> 0`, `default: 100.0`).
    pub initial_temperature: S,
    /// Fraction of `initial_temperature` used to start Phase III (`(0, 1]`, `default: 0.2`).
    pub phase3_temperature_factor: S,
    /// Multiplicative cooling rate per Phase III iteration in `(0, 1]` (`default: 0.985` or `0.99`).
    pub cooling_factor: S,
    /// Maximum per-step displacement threshold for early convergence (`>= 0`, `default: 0.05` or `0.01`).
    pub convergence_threshold: S,
    /// Maximum per-node displacement per iteration (`> 0`, `default: 100.0`).
    pub max_displacement: S,
    /// Intra-graph sibling repulsion backend in Phase III (`default: CoseRepulsionBackend::Grid`).
    pub repulsion_backend: CoseRepulsionBackend,
}

impl<S: Scalar> Default for FcoseConfig<S> {
    fn default() -> Self {
        Self::from_quality(FcoseQuality::Default)
    }
}

impl<S: Scalar> FcoseConfig<S> {
    /// Creates a new [`FcoseConfig`] with [`FcoseQuality::Default`].
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a new [`FcoseConfig`] initialized from `quality` preset defaults.
    pub fn from_quality(quality: FcoseQuality) -> Self {
        let (max_iterations, sampling_size, cooling_factor, convergence_threshold) = match quality {
            FcoseQuality::Default => (2500, 50, 0.985, 0.05),
            FcoseQuality::Proof => (4000, 100, 0.99, 0.01),
        };
        Self {
            quality,
            seed: 42,
            max_iterations,
            sampling_size,
            use_spectral_init: true,
            ideal_edge_length: S::from_f64(50.0),
            nesting_factor: S::from_f64(10.0),
            edge_elasticity: S::from_f64(100.0),
            repulsion_strength: S::from_f64(4500.0),
            repulsion_range: S::from_f64(350.0),
            gravity_strength: S::from_f64(0.4),
            compound_gravity_strength: S::from_f64(1.5),
            initial_temperature: S::from_f64(100.0),
            phase3_temperature_factor: S::from_f64(0.2),
            cooling_factor: S::from_f64(cooling_factor),
            convergence_threshold: S::from_f64(convergence_threshold),
            max_displacement: S::from_f64(100.0),
            repulsion_backend: CoseRepulsionBackend::Grid,
        }
    }

    /// Updates `quality` and adjusts preset-controlled defaults (`max_iterations`, `sampling_size`,
    /// `cooling_factor`, `convergence_threshold`) if they still match the previous preset.
    #[must_use]
    pub fn with_quality(mut self, quality: FcoseQuality) -> Self {
        let prev = Self::from_quality(self.quality);
        let next = Self::from_quality(quality);
        if self.max_iterations == prev.max_iterations {
            self.max_iterations = next.max_iterations;
        }
        if self.sampling_size == prev.sampling_size {
            self.sampling_size = next.sampling_size;
        }
        if self.cooling_factor == prev.cooling_factor {
            self.cooling_factor = next.cooling_factor;
        }
        if self.convergence_threshold == prev.convergence_threshold {
            self.convergence_threshold = next.convergence_threshold;
        }
        self.quality = quality;
        self
    }

    /// Sets the deterministic PRNG `seed`.
    #[must_use]
    #[inline]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Sets the maximum Phase III iteration budget `max_iterations` (`>= 1`).
    #[must_use]
    #[inline]
    pub fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Sets the Phase I PivotMDS sample size `sampling_size` (`>= 1`).
    #[must_use]
    #[inline]
    pub fn with_sampling_size(mut self, sampling_size: usize) -> Self {
        self.sampling_size = sampling_size;
        self
    }

    /// Sets whether Phase I spectral draft initialization is used (`use_spectral_init`).
    #[must_use]
    #[inline]
    pub fn with_use_spectral_init(mut self, use_spectral_init: bool) -> Self {
        self.use_spectral_init = use_spectral_init;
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

    /// Sets the base initial temperature `initial_temperature` (`> 0`).
    #[must_use]
    #[inline]
    pub fn with_initial_temperature(mut self, initial_temperature: S) -> Self {
        self.initial_temperature = initial_temperature;
        self
    }

    /// Sets the Phase III initial temperature factor `phase3_temperature_factor` in `(0, 1]`.
    #[must_use]
    #[inline]
    pub fn with_phase3_temperature_factor(mut self, phase3_temperature_factor: S) -> Self {
        self.phase3_temperature_factor = phase3_temperature_factor;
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

    /// Sets the intra-graph sibling repulsion backend `repulsion_backend`.
    #[must_use]
    #[inline]
    pub fn with_repulsion_backend(mut self, repulsion_backend: CoseRepulsionBackend) -> Self {
        self.repulsion_backend = repulsion_backend;
        self
    }

    /// Validates all `fCoSE` hyperparameters.
    pub fn validate(&self) -> CoreResult<()> {
        if self.max_iterations == 0 {
            return Err(CoreError::invalid_input(
                "max_iterations must be >= 1 in FcoseConfig",
            ));
        }
        if self.sampling_size == 0 {
            return Err(CoreError::invalid_input(
                "sampling_size must be >= 1 in FcoseConfig",
            ));
        }
        check_positive(
            self.ideal_edge_length,
            "ideal_edge_length",
            "FcoseConfig::ideal_edge_length",
        )?;
        check_non_negative(
            self.nesting_factor,
            "nesting_factor",
            "FcoseConfig::nesting_factor",
        )?;
        check_positive(
            self.edge_elasticity,
            "edge_elasticity",
            "FcoseConfig::edge_elasticity",
        )?;
        check_non_negative(
            self.repulsion_strength,
            "repulsion_strength",
            "FcoseConfig::repulsion_strength",
        )?;
        check_positive(
            self.repulsion_range,
            "repulsion_range",
            "FcoseConfig::repulsion_range",
        )?;
        check_non_negative(
            self.gravity_strength,
            "gravity_strength",
            "FcoseConfig::gravity_strength",
        )?;
        check_non_negative(
            self.compound_gravity_strength,
            "compound_gravity_strength",
            "FcoseConfig::compound_gravity_strength",
        )?;
        check_positive(
            self.initial_temperature,
            "initial_temperature",
            "FcoseConfig::initial_temperature",
        )?;
        if !self.phase3_temperature_factor.is_finite() {
            return Err(CoreError::non_finite(
                "FcoseConfig::phase3_temperature_factor",
            ));
        }
        if self.phase3_temperature_factor <= S::ZERO || self.phase3_temperature_factor > S::ONE {
            return Err(CoreError::invalid_input(format!(
                "phase3_temperature_factor must be in (0, 1], got {}",
                self.phase3_temperature_factor.to_f64()
            )));
        }
        if !self.cooling_factor.is_finite() {
            return Err(CoreError::non_finite("FcoseConfig::cooling_factor"));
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
            "FcoseConfig::convergence_threshold",
        )?;
        check_positive(
            self.max_displacement,
            "max_displacement",
            "FcoseConfig::max_displacement",
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{FcoseConfig, FcoseQuality};

    #[test]
    fn default_seed_is_42() {
        assert_eq!(FcoseConfig::<f64>::default().seed, 42);
        assert_eq!(FcoseConfig::<f32>::new().seed, 42);
        assert_eq!(
            FcoseConfig::<f64>::from_quality(FcoseQuality::Proof).seed,
            42
        );
    }
}

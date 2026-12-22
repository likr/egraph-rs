use egraph_core::{CoreError, CoreResult};

/// Pairwise electrostatic attraction formulation for [`FdebSolver`](super::FdebSolver).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FdebElectrostaticPolicy {
    /// Original fixed-magnitude unit electrostatic attraction (`||f|| = C_e` at `P = 1`, scaled by
    /// `2 / (P + 1)` across subdivision cycles).
    #[default]
    UnitForce,
    /// Smoothly distance-softened electrostatic attraction
    /// `f = c_e_eff * (q - p) / hypot(dist, r_soft)` with `r_soft = 2.5 * alpha * c_e_eff`,
    /// eliminating period-2 centerline chattering at small inter-edge separations.
    DistanceSoftened,
}

/// Hyperparameters for [`super::FdebSolver`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct FdebConfig {
    /// Number of subdivision cycles (`default: 6`).
    pub cycles: usize,
    /// Initial force step size (`default: 0.1`).
    pub s0: f64,
    /// Initial number of iterations in cycle 0 (`default: 90`).
    pub steps_per_cycle: usize,
    /// Multiplicative step-size decay factor per cycle (`default: 0.5`).
    pub s_step: f64,
    /// Multiplicative iteration-count decay factor per cycle (`default: 2.0 / 3.0`).
    pub i_step: f64,
    /// Edge spring constant (`default: 0.1`).
    pub spring_k: f64,
    /// Minimum edge compatibility threshold in `[0.0, 1.0]` (`default: 0.6`).
    pub minimum_edge_compatibility: f64,
    /// Minimum straight-line edge length threshold below which compatibility/spring steps are skipped (`default: 1e-12`).
    pub min_edge_len: f64,
    /// Minimum inter-segment distance threshold below which electrostatic forces are skipped (`default: 1e-12`).
    pub min_seg_dist: f64,
    /// Upper clamp on per-step spring displacement factor `alpha * kp` (`default: 0.45`).
    pub max_spring_alpha_kp: f64,
    /// Pairwise electrostatic attraction policy (`default: FdebElectrostaticPolicy::UnitForce`).
    pub electrostatic_policy: FdebElectrostaticPolicy,
}

impl Default for FdebConfig {
    fn default() -> Self {
        Self {
            cycles: 6,
            s0: 0.1,
            steps_per_cycle: 90,
            s_step: 0.5,
            i_step: 2.0 / 3.0,
            spring_k: 0.1,
            minimum_edge_compatibility: 0.6,
            min_edge_len: 1e-12,
            min_seg_dist: 1e-12,
            max_spring_alpha_kp: 0.45,
            electrostatic_policy: FdebElectrostaticPolicy::UnitForce,
        }
    }
}

impl FdebConfig {
    /// Creates a new [`FdebConfig`] initialized to [`Self::default`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of subdivision cycles.
    #[inline]
    pub fn cycles(&self) -> usize {
        self.cycles
    }

    /// Returns the initial force step size `s0`.
    #[inline]
    pub fn s0(&self) -> f64 {
        self.s0
    }

    /// Returns the initial number of iterations in cycle 0.
    #[inline]
    pub fn steps_per_cycle(&self) -> usize {
        self.steps_per_cycle
    }

    /// Returns the multiplicative step-size decay factor per cycle (`s_step`).
    #[inline]
    pub fn s_step(&self) -> f64 {
        self.s_step
    }

    /// Returns the multiplicative iteration-count decay factor per cycle (`i_step`).
    #[inline]
    pub fn i_step(&self) -> f64 {
        self.i_step
    }

    /// Returns the edge spring constant (`spring_k`).
    #[inline]
    pub fn spring_k(&self) -> f64 {
        self.spring_k
    }

    /// Returns the minimum edge compatibility threshold in `[0.0, 1.0]`.
    #[inline]
    pub fn minimum_edge_compatibility(&self) -> f64 {
        self.minimum_edge_compatibility
    }

    /// Returns the minimum straight-line edge length threshold.
    #[inline]
    pub fn min_edge_len(&self) -> f64 {
        self.min_edge_len
    }

    /// Returns the minimum inter-segment distance threshold.
    #[inline]
    pub fn min_seg_dist(&self) -> f64 {
        self.min_seg_dist
    }

    /// Returns the upper clamp on per-step spring displacement factor `alpha * kp`.
    #[inline]
    pub fn max_spring_alpha_kp(&self) -> f64 {
        self.max_spring_alpha_kp
    }

    /// Returns the pairwise electrostatic attraction policy.
    #[inline]
    pub fn electrostatic_policy(&self) -> FdebElectrostaticPolicy {
        self.electrostatic_policy
    }

    /// Sets the number of subdivision cycles.
    pub fn with_cycles(mut self, cycles: usize) -> Self {
        self.cycles = cycles;
        self
    }

    /// Sets the initial force step size `s0`.
    pub fn with_s0(mut self, s0: f64) -> Self {
        self.s0 = s0;
        self
    }

    /// Sets the initial number of iterations in cycle 0.
    pub fn with_steps_per_cycle(mut self, steps_per_cycle: usize) -> Self {
        self.steps_per_cycle = steps_per_cycle;
        self
    }

    /// Sets the multiplicative step-size decay factor per cycle (`s_step`).
    pub fn with_s_step(mut self, s_step: f64) -> Self {
        self.s_step = s_step;
        self
    }

    /// Sets the multiplicative iteration-count decay factor per cycle (`i_step`).
    pub fn with_i_step(mut self, i_step: f64) -> Self {
        self.i_step = i_step;
        self
    }

    /// Sets the edge spring constant (`spring_k`).
    pub fn with_spring_k(mut self, spring_k: f64) -> Self {
        self.spring_k = spring_k;
        self
    }

    /// Sets the minimum edge compatibility threshold in `[0.0, 1.0]`.
    pub fn with_minimum_edge_compatibility(mut self, minimum_edge_compatibility: f64) -> Self {
        self.minimum_edge_compatibility = minimum_edge_compatibility;
        self
    }

    /// Sets the minimum straight-line edge length threshold.
    pub fn with_min_edge_len(mut self, min_edge_len: f64) -> Self {
        self.min_edge_len = min_edge_len;
        self
    }

    /// Sets the minimum inter-segment distance threshold.
    pub fn with_min_seg_dist(mut self, min_seg_dist: f64) -> Self {
        self.min_seg_dist = min_seg_dist;
        self
    }

    /// Sets the upper clamp on per-step spring displacement factor `alpha * kp`.
    pub fn with_max_spring_alpha_kp(mut self, max_spring_alpha_kp: f64) -> Self {
        self.max_spring_alpha_kp = max_spring_alpha_kp;
        self
    }

    /// Sets the pairwise electrostatic attraction policy.
    pub fn with_electrostatic_policy(
        mut self,
        electrostatic_policy: FdebElectrostaticPolicy,
    ) -> Self {
        self.electrostatic_policy = electrostatic_policy;
        self
    }

    /// Validates and sets the number of subdivision cycles, rolling back on error.
    pub fn set_cycles(&mut self, cycles: usize) -> CoreResult<&mut Self> {
        let prev = self.cycles;
        self.cycles = cycles;
        if let Err(err) = self.validate() {
            self.cycles = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `s0`, rolling back on error.
    pub fn set_s0(&mut self, s0: f64) -> CoreResult<&mut Self> {
        let prev = self.s0;
        self.s0 = s0;
        if let Err(err) = self.validate() {
            self.s0 = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `steps_per_cycle`, rolling back on error.
    pub fn set_steps_per_cycle(&mut self, steps_per_cycle: usize) -> CoreResult<&mut Self> {
        let prev = self.steps_per_cycle;
        self.steps_per_cycle = steps_per_cycle;
        if let Err(err) = self.validate() {
            self.steps_per_cycle = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `s_step`, rolling back on error.
    pub fn set_s_step(&mut self, s_step: f64) -> CoreResult<&mut Self> {
        let prev = self.s_step;
        self.s_step = s_step;
        if let Err(err) = self.validate() {
            self.s_step = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `i_step`, rolling back on error.
    pub fn set_i_step(&mut self, i_step: f64) -> CoreResult<&mut Self> {
        let prev = self.i_step;
        self.i_step = i_step;
        if let Err(err) = self.validate() {
            self.i_step = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `spring_k`, rolling back on error.
    pub fn set_spring_k(&mut self, spring_k: f64) -> CoreResult<&mut Self> {
        let prev = self.spring_k;
        self.spring_k = spring_k;
        if let Err(err) = self.validate() {
            self.spring_k = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `minimum_edge_compatibility`, rolling back on error.
    pub fn set_minimum_edge_compatibility(
        &mut self,
        minimum_edge_compatibility: f64,
    ) -> CoreResult<&mut Self> {
        let prev = self.minimum_edge_compatibility;
        self.minimum_edge_compatibility = minimum_edge_compatibility;
        if let Err(err) = self.validate() {
            self.minimum_edge_compatibility = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `min_edge_len`, rolling back on error.
    pub fn set_min_edge_len(&mut self, min_edge_len: f64) -> CoreResult<&mut Self> {
        let prev = self.min_edge_len;
        self.min_edge_len = min_edge_len;
        if let Err(err) = self.validate() {
            self.min_edge_len = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `min_seg_dist`, rolling back on error.
    pub fn set_min_seg_dist(&mut self, min_seg_dist: f64) -> CoreResult<&mut Self> {
        let prev = self.min_seg_dist;
        self.min_seg_dist = min_seg_dist;
        if let Err(err) = self.validate() {
            self.min_seg_dist = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `max_spring_alpha_kp`, rolling back on error.
    pub fn set_max_spring_alpha_kp(&mut self, max_spring_alpha_kp: f64) -> CoreResult<&mut Self> {
        let prev = self.max_spring_alpha_kp;
        self.max_spring_alpha_kp = max_spring_alpha_kp;
        if let Err(err) = self.validate() {
            self.max_spring_alpha_kp = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Sets `electrostatic_policy` and validates the configuration.
    pub fn set_electrostatic_policy(
        &mut self,
        electrostatic_policy: FdebElectrostaticPolicy,
    ) -> CoreResult<&mut Self> {
        let prev = self.electrostatic_policy;
        self.electrostatic_policy = electrostatic_policy;
        if let Err(err) = self.validate() {
            self.electrostatic_policy = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates all FDEB configuration parameters.
    pub fn validate(&self) -> CoreResult<()> {
        for (name, ctx, val) in [
            ("s0", "FdebConfig::s0", self.s0),
            ("s_step", "FdebConfig::s_step", self.s_step),
            ("i_step", "FdebConfig::i_step", self.i_step),
            ("spring_k", "FdebConfig::spring_k", self.spring_k),
            (
                "minimum_edge_compatibility",
                "FdebConfig::minimum_edge_compatibility",
                self.minimum_edge_compatibility,
            ),
        ] {
            if !val.is_finite() {
                return Err(CoreError::non_finite(ctx));
            }
            if val < 0.0 {
                return Err(CoreError::invalid_input(format!(
                    "{name} must be >= 0.0, got {val}"
                )));
            }
        }
        for (name, ctx, val) in [
            (
                "min_edge_len",
                "FdebConfig::min_edge_len",
                self.min_edge_len,
            ),
            (
                "min_seg_dist",
                "FdebConfig::min_seg_dist",
                self.min_seg_dist,
            ),
            (
                "max_spring_alpha_kp",
                "FdebConfig::max_spring_alpha_kp",
                self.max_spring_alpha_kp,
            ),
        ] {
            if !val.is_finite() {
                return Err(CoreError::non_finite(ctx));
            }
            if val <= 0.0 {
                return Err(CoreError::invalid_input(format!(
                    "{name} must be > 0.0, got {val}"
                )));
            }
        }
        if self.minimum_edge_compatibility > 1.0 {
            return Err(CoreError::invalid_input(format!(
                "minimum_edge_compatibility must be <= 1.0, got {}",
                self.minimum_edge_compatibility
            )));
        }
        if self.cycles >= 30 {
            return Err(CoreError::invalid_input(format!(
                "cycles must be < 30 to avoid subdivision overflow, got {}",
                self.cycles
            )));
        }
        Ok(())
    }
}

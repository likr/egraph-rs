use egraph_core::{CoreError, CoreResult};

/// Repulsion vertex-mass weighting model for [`LinLogSolver`](super::LinLogSolver).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum LinLogRepulsion {
    /// Edge-repulsion LinLog ($m_u = \deg_w(u)$, Noack 2007/2009 modularity connection).
    #[default]
    EdgeRepulsion,
    /// Node-repulsion LinLog ($m_u = 1.0$ for all vertices).
    NodeRepulsion,
}

/// Hyperparameters for [`LinLogSolver`](super::LinLogSolver).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct LinLogConfig {
    /// Total number of optimization iterations (`default: 200`).
    pub iterations: usize,
    /// Repulsion mass weighting model (`default: LinLogRepulsion::EdgeRepulsion`).
    pub repulsion_model: LinLogRepulsion,
    /// Attraction force exponent $a$ in $\|d\|^a$ (`default: 0.0`).
    pub attraction_exponent: f64,
    /// Repulsion force exponent $r$ in $\|d\|^r$ (`default: -1.0`).
    pub repulsion_exponent: f64,
    /// Gravitational pull coefficient toward mass barycenter $b(p)$ (`default: 0.01`).
    pub gravity: f64,
    /// Exponent applied to edge weights (`default: 1.0`).
    pub edge_weight_influence: f64,
    /// Optional per-step vertex displacement cap (`None` adapts to `default_max_displacement_base * max(1.0, sqrt(N / 1000.0))`, `default: None`).
    pub max_displacement: Option<f64>,
    /// Minimum repulsion mass assigned to isolated (degree-0) vertices under [`LinLogRepulsion::EdgeRepulsion`] (`default: 1e-3`).
    pub isolated_node_mass: f64,
    /// Base factor for adaptive `max_displacement` when `max_displacement` is `None` (`default: 50.0`).
    pub default_max_displacement_base: f64,
    /// Coulomb / power-law distance softening squared epsilon (`default: 1e-6`).
    pub coulomb_eps_sq: f64,
    /// Minimum global adaptive speed clamp (`default: 1e-4`).
    pub min_speed: f64,
    /// Maximum global adaptive speed clamp (`default: 10.0`).
    pub max_speed: f64,
    /// Maximum Barnes-Hut quadtree/octree subdivision depth (`default: 32`).
    pub quadtree_max_depth: usize,
    /// Squared distance threshold below which points share a quadtree/octree leaf chain (`default: 1e-12`).
    pub quadtree_coincident_dist_sq: f64,
    /// Deterministic explicit RNG seed for collapsed-layout symmetry breaking (`default: 42`).
    pub seed: u64,
}

impl Default for LinLogConfig {
    fn default() -> Self {
        Self {
            iterations: 200,
            repulsion_model: LinLogRepulsion::EdgeRepulsion,
            attraction_exponent: 0.0,
            repulsion_exponent: -1.0,
            gravity: 0.01,
            edge_weight_influence: 1.0,
            max_displacement: None,
            isolated_node_mass: 1e-3,
            default_max_displacement_base: 50.0,
            coulomb_eps_sq: 1e-6,
            min_speed: 1e-4,
            max_speed: 10.0,
            quadtree_max_depth: 32,
            quadtree_coincident_dist_sq: 1e-12,
            seed: 42,
        }
    }
}

impl LinLogConfig {
    /// Creates a new [`LinLogConfig`] initialized with [`Self::default`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Validates all LinLog hyperparameters.
    pub fn validate(&self) -> CoreResult<()> {
        if !self.attraction_exponent.is_finite() {
            return Err(CoreError::invalid_input(format!(
                "attraction_exponent must be finite, got {}",
                self.attraction_exponent
            )));
        }
        if !self.repulsion_exponent.is_finite() {
            return Err(CoreError::invalid_input(format!(
                "repulsion_exponent must be finite, got {}",
                self.repulsion_exponent
            )));
        }
        if self.attraction_exponent <= self.repulsion_exponent {
            return Err(CoreError::invalid_input(format!(
                "attraction_exponent ({}) must be strictly greater than repulsion_exponent ({})",
                self.attraction_exponent, self.repulsion_exponent
            )));
        }
        if !self.gravity.is_finite() || self.gravity < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "gravity must be finite and >= 0.0, got {}",
                self.gravity
            )));
        }
        if !self.edge_weight_influence.is_finite() || self.edge_weight_influence < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "edge_weight_influence must be finite and >= 0.0, got {}",
                self.edge_weight_influence
            )));
        }
        if let Some(max_disp) = self.max_displacement
            && (!max_disp.is_finite() || max_disp <= 0.0)
        {
            return Err(CoreError::invalid_input(format!(
                "max_displacement must be finite and > 0.0, got {max_disp}"
            )));
        }
        if !self.isolated_node_mass.is_finite() || self.isolated_node_mass <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "isolated_node_mass must be finite and > 0.0, got {}",
                self.isolated_node_mass
            )));
        }
        if !self.default_max_displacement_base.is_finite()
            || self.default_max_displacement_base <= 0.0
        {
            return Err(CoreError::invalid_input(format!(
                "default_max_displacement_base must be finite and > 0.0, got {}",
                self.default_max_displacement_base
            )));
        }
        if !self.coulomb_eps_sq.is_finite() || self.coulomb_eps_sq <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "coulomb_eps_sq must be finite and > 0.0, got {}",
                self.coulomb_eps_sq
            )));
        }
        if !self.min_speed.is_finite() || self.min_speed <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "min_speed must be finite and > 0.0, got {}",
                self.min_speed
            )));
        }
        if !self.max_speed.is_finite() || self.max_speed <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "max_speed must be finite and > 0.0, got {}",
                self.max_speed
            )));
        }
        if self.min_speed > self.max_speed {
            return Err(CoreError::invalid_input(format!(
                "min_speed ({}) must be <= max_speed ({})",
                self.min_speed, self.max_speed
            )));
        }
        let stack_fits = self.quadtree_max_depth >= 1
            && self
                .quadtree_max_depth
                .checked_mul(3)
                .and_then(|v| v.checked_add(1))
                .and_then(|v| v.checked_mul(std::mem::size_of::<u32>()))
                .is_some_and(|bytes| bytes <= isize::MAX as usize);
        if !stack_fits {
            return Err(CoreError::invalid_input(
                "quadtree_max_depth must be >= 1 and 3 * quadtree_max_depth + 1 must fit in Vec<u32> capacity",
            ));
        }
        if !self.quadtree_coincident_dist_sq.is_finite() || self.quadtree_coincident_dist_sq < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "quadtree_coincident_dist_sq must be finite and >= 0.0, got {}",
                self.quadtree_coincident_dist_sq
            )));
        }
        Ok(())
    }
}

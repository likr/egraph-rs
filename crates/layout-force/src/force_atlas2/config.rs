use egraph_core::{CoreError, CoreResult};

/// Hyperparameters for [`ForceAtlas2Solver`](super::ForceAtlas2Solver).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct ForceAtlas2Config {
    /// Total number of ForceAtlas2 iterations (`default: 200`).
    pub iterations: usize,
    /// Whether to use Jacomy et al. (2014) ForceAtlas2 logarithmic attraction
    /// $F_{\mathrm{att}}(d) = w \frac{\ln(1 + d)}{d} (p_v - p_u)$ (`default: false`).
    ///
    /// Note: This ForceAtlas2 logarithmic mode decays linearly to zero as $d \to 0$ and is
    /// distinct from Noack (2007) true LinLog (`LinLogSolver`), whose constant unit attraction
    /// $w_{uv} \frac{p_v - p_u}{\|p_v - p_u\|}$ does not vanish as $d \to 0$.
    pub linlog_mode: bool,
    /// Whether to use strong gravity proportional to distance from origin (`default: false`).
    pub strong_gravity: bool,
    /// Gravitational pull coefficient toward the origin (`default: 1.0`).
    pub gravity: f64,
    /// Repulsion scaling ratio $k_r$ (`default: 2.0`).
    pub scaling_ratio: f64,
    /// Exponent applied to edge weights (`default: 1.0`).
    pub edge_weight_influence: f64,
    /// Dissuade hubs by distributing attraction by node mass (`default: false`).
    pub outbound_attraction_distribution: bool,
    /// Adaptive speed tolerance controlling swing dampening (`default: 1.0`).
    pub jitter_tolerance: f64,
    /// Optional per-step vertex displacement cap (`None` adapts to `default_max_displacement_base * max(1.0, sqrt(N / 1000.0))`, `default: None`).
    pub max_displacement: Option<f64>,
    /// Enable Jacomy (2014) border-to-border node overlap prevention (`default: false`).
    pub prevent_overlap: bool,
    /// Default node radius used when constructed without explicit `node_radii` (`default: 1.0`).
    pub default_node_radius: f64,
    /// Base factor for adaptive `max_displacement` when `max_displacement` is `None` (`default: 50.0`).
    pub default_max_displacement_base: f64,
    /// Coulomb repulsion distance softening squared epsilon (`default: 1e-6`).
    pub coulomb_eps_sq: f64,
    /// Minimum global adaptive speed clamp (`default: 1e-4`).
    pub min_speed: f64,
    /// Minimum border-to-border distance floor $d'$ in overlap prevention (`default: 1e-6`).
    pub overlap_dprime_min: f64,
    /// Repulsion constant $K$ applied when two disks overlap ($d' < 0$) (`default: 100.0`).
    pub overlap_repulsion_k: f64,
    /// Maximum subdivision depth of the overlap Barnes-Hut quadtree (`default: 32`).
    pub overlap_quadtree_max_depth: usize,
    /// Squared distance threshold below which points share a leaf chain in the overlap quadtree (`default: 1e-12`).
    pub overlap_quadtree_coincident_sq: f64,
    /// Deterministic explicit RNG seed for collapsed-layout symmetry breaking (`default: 42`).
    pub seed: u64,
}

impl Default for ForceAtlas2Config {
    fn default() -> Self {
        Self {
            iterations: 200,
            linlog_mode: false,
            strong_gravity: false,
            gravity: 1.0,
            scaling_ratio: 2.0,
            edge_weight_influence: 1.0,
            outbound_attraction_distribution: false,
            jitter_tolerance: 1.0,
            max_displacement: None,
            prevent_overlap: false,
            default_node_radius: 1.0,
            default_max_displacement_base: 50.0,
            coulomb_eps_sq: 1e-6,
            min_speed: 1e-4,
            overlap_dprime_min: 1e-6,
            overlap_repulsion_k: 100.0,
            overlap_quadtree_max_depth: 32,
            overlap_quadtree_coincident_sq: 1e-12,
            seed: 42,
        }
    }
}

impl ForceAtlas2Config {
    /// Creates a new [`ForceAtlas2Config`] initialized with [`Self::default`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Validates all ForceAtlas2 hyperparameters.
    pub fn validate(&self) -> CoreResult<()> {
        if !self.gravity.is_finite() || self.gravity < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "gravity must be finite and >= 0.0, got {}",
                self.gravity
            )));
        }
        if !self.scaling_ratio.is_finite() || self.scaling_ratio < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "scaling_ratio must be finite and >= 0.0, got {}",
                self.scaling_ratio
            )));
        }
        if !self.edge_weight_influence.is_finite() || self.edge_weight_influence < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "edge_weight_influence must be finite and >= 0.0, got {}",
                self.edge_weight_influence
            )));
        }
        if !self.jitter_tolerance.is_finite() || self.jitter_tolerance <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "jitter_tolerance must be finite and > 0.0, got {}",
                self.jitter_tolerance
            )));
        }
        if let Some(max_disp) = self.max_displacement
            && (!max_disp.is_finite() || max_disp <= 0.0)
        {
            return Err(CoreError::invalid_input(format!(
                "max_displacement must be finite and > 0.0, got {max_disp}"
            )));
        }
        if !self.default_node_radius.is_finite() || self.default_node_radius < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "default_node_radius must be finite and >= 0.0, got {}",
                self.default_node_radius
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
        let max_speed = 10.0 * self.jitter_tolerance.max(1.0);
        if self.min_speed > max_speed {
            return Err(CoreError::invalid_input(format!(
                "min_speed ({}) must be <= 10.0 * jitter_tolerance.max(1.0) ({max_speed})",
                self.min_speed
            )));
        }
        if !self.overlap_dprime_min.is_finite() || self.overlap_dprime_min <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "overlap_dprime_min must be finite and > 0.0, got {}",
                self.overlap_dprime_min
            )));
        }
        if !self.overlap_repulsion_k.is_finite() || self.overlap_repulsion_k < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "overlap_repulsion_k must be finite and >= 0.0, got {}",
                self.overlap_repulsion_k
            )));
        }
        let stack_fits = self.overlap_quadtree_max_depth >= 1
            && self
                .overlap_quadtree_max_depth
                .checked_mul(3)
                .and_then(|v| v.checked_add(1))
                .and_then(|v| v.checked_mul(std::mem::size_of::<u32>()))
                .is_some_and(|bytes| bytes <= isize::MAX as usize);
        if !stack_fits {
            return Err(CoreError::invalid_input(
                "overlap_quadtree_max_depth must be >= 1 and 3 * overlap_quadtree_max_depth + 1 must fit in Vec<u32> capacity",
            ));
        }
        if !self.overlap_quadtree_coincident_sq.is_finite()
            || self.overlap_quadtree_coincident_sq < 0.0
        {
            return Err(CoreError::invalid_input(format!(
                "overlap_quadtree_coincident_sq must be finite and >= 0.0, got {}",
                self.overlap_quadtree_coincident_sq
            )));
        }
        Ok(())
    }
}

pub(super) fn validate_node_radii(n_graph: usize, node_radii: &[f64]) -> CoreResult<()> {
    if node_radii.len() != n_graph {
        return Err(CoreError::dimension_mismatch(
            n_graph,
            node_radii.len(),
            "ForceAtlas2Solver::with_node_radii::node_radii",
        ));
    }
    for &r in node_radii {
        if !r.is_finite() {
            return Err(CoreError::non_finite(
                "ForceAtlas2Solver::with_node_radii::node_radii",
            ));
        }
        if r < 0.0 {
            return Err(CoreError::invalid_input(
                "node_radii must be finite and >= 0.0",
            ));
        }
    }
    Ok(())
}

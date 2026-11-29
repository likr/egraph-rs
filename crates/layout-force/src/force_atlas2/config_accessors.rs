//! Getters, builders, and checked setters for [`ForceAtlas2Config`].

use egraph_core::CoreResult;

use super::config::ForceAtlas2Config;

macro_rules! impl_fa2_setter {
    ($fn_name:ident, $field:ident, $ty:ty) => {
        /// Validates configuration and updates this field, rolling back on error.
        pub fn $fn_name(&mut self, value: $ty) -> CoreResult<&mut Self> {
            let prev = self.$field;
            self.$field = value;
            if let Err(err) = self.validate() {
                self.$field = prev;
                return Err(err);
            }
            Ok(self)
        }
    };
}

impl ForceAtlas2Config {
    /// Returns the total number of ForceAtlas2 iterations.
    #[inline]
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// Returns whether ForceAtlas2 logarithmic attraction mode is enabled.
    #[inline]
    pub fn linlog_mode(&self) -> bool {
        self.linlog_mode
    }

    /// Returns whether strong gravity mode is enabled.
    #[inline]
    pub fn strong_gravity(&self) -> bool {
        self.strong_gravity
    }

    /// Returns the gravitational pull coefficient toward the origin.
    #[inline]
    pub fn gravity(&self) -> f64 {
        self.gravity
    }

    /// Returns the repulsion scaling ratio `scaling_ratio`.
    #[inline]
    pub fn scaling_ratio(&self) -> f64 {
        self.scaling_ratio
    }

    /// Returns the exponent applied to edge weights.
    #[inline]
    pub fn edge_weight_influence(&self) -> f64 {
        self.edge_weight_influence
    }

    /// Returns whether outbound attraction distribution (hub dissuasion) is enabled.
    #[inline]
    pub fn outbound_attraction_distribution(&self) -> bool {
        self.outbound_attraction_distribution
    }

    /// Returns the adaptive swing jitter tolerance.
    #[inline]
    pub fn jitter_tolerance(&self) -> f64 {
        self.jitter_tolerance
    }

    /// Returns the optional per-step vertex displacement cap.
    #[inline]
    pub fn max_displacement(&self) -> Option<f64> {
        self.max_displacement
    }

    /// Returns whether border-to-border node overlap prevention is enabled.
    #[inline]
    pub fn prevent_overlap(&self) -> bool {
        self.prevent_overlap
    }

    /// Returns the default node radius used when constructed without explicit `node_radii`.
    #[inline]
    pub fn default_node_radius(&self) -> f64 {
        self.default_node_radius
    }

    /// Returns the base factor for adaptive `max_displacement`.
    #[inline]
    pub fn default_max_displacement_base(&self) -> f64 {
        self.default_max_displacement_base
    }

    /// Returns the Coulomb repulsion distance softening squared epsilon.
    #[inline]
    pub fn coulomb_eps_sq(&self) -> f64 {
        self.coulomb_eps_sq
    }

    /// Returns the minimum global adaptive speed clamp.
    #[inline]
    pub fn min_speed(&self) -> f64 {
        self.min_speed
    }

    /// Returns the minimum border-to-border distance floor in overlap prevention.
    #[inline]
    pub fn overlap_dprime_min(&self) -> f64 {
        self.overlap_dprime_min
    }

    /// Returns the repulsion constant applied when two disks overlap.
    #[inline]
    pub fn overlap_repulsion_k(&self) -> f64 {
        self.overlap_repulsion_k
    }

    /// Returns the maximum subdivision depth of the overlap Barnes-Hut quadtree.
    #[inline]
    pub fn overlap_quadtree_max_depth(&self) -> usize {
        self.overlap_quadtree_max_depth
    }

    /// Returns the squared coincidence threshold for the overlap quadtree.
    #[inline]
    pub fn overlap_quadtree_coincident_sq(&self) -> f64 {
        self.overlap_quadtree_coincident_sq
    }

    /// Returns the deterministic explicit RNG seed.
    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Sets the total number of iterations.
    pub fn with_iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    /// Enables or disables ForceAtlas2 logarithmic attraction mode.
    pub fn with_linlog_mode(mut self, linlog_mode: bool) -> Self {
        self.linlog_mode = linlog_mode;
        self
    }

    /// Enables or disables strong gravity mode.
    pub fn with_strong_gravity(mut self, strong_gravity: bool) -> Self {
        self.strong_gravity = strong_gravity;
        self
    }

    /// Sets the gravitational pull coefficient toward the origin.
    pub fn with_gravity(mut self, gravity: f64) -> Self {
        self.gravity = gravity;
        self
    }

    /// Sets the repulsion scaling ratio `scaling_ratio`.
    pub fn with_scaling_ratio(mut self, scaling_ratio: f64) -> Self {
        self.scaling_ratio = scaling_ratio;
        self
    }

    /// Sets the exponent applied to edge weights.
    pub fn with_edge_weight_influence(mut self, edge_weight_influence: f64) -> Self {
        self.edge_weight_influence = edge_weight_influence;
        self
    }

    /// Enables or disables outbound attraction distribution (hub dissuasion).
    pub fn with_outbound_attraction_distribution(
        mut self,
        outbound_attraction_distribution: bool,
    ) -> Self {
        self.outbound_attraction_distribution = outbound_attraction_distribution;
        self
    }

    /// Sets the adaptive swing jitter tolerance.
    pub fn with_jitter_tolerance(mut self, jitter_tolerance: f64) -> Self {
        self.jitter_tolerance = jitter_tolerance;
        self
    }

    /// Sets an optional per-step vertex displacement cap.
    pub fn with_max_displacement(mut self, max_displacement: Option<f64>) -> Self {
        self.max_displacement = max_displacement;
        self
    }

    /// Enables or disables border-to-border node overlap prevention.
    pub fn with_prevent_overlap(mut self, prevent_overlap: bool) -> Self {
        self.prevent_overlap = prevent_overlap;
        self
    }

    /// Sets the default node radius used when constructed without explicit `node_radii`.
    pub fn with_default_node_radius(mut self, default_node_radius: f64) -> Self {
        self.default_node_radius = default_node_radius;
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

    /// Sets the Coulomb repulsion distance softening squared epsilon.
    pub fn with_coulomb_eps_sq(mut self, coulomb_eps_sq: f64) -> Self {
        self.coulomb_eps_sq = coulomb_eps_sq;
        self
    }

    /// Sets the minimum global adaptive speed clamp.
    pub fn with_min_speed(mut self, min_speed: f64) -> Self {
        self.min_speed = min_speed;
        self
    }

    /// Sets the minimum border-to-border distance floor in overlap prevention.
    pub fn with_overlap_dprime_min(mut self, overlap_dprime_min: f64) -> Self {
        self.overlap_dprime_min = overlap_dprime_min;
        self
    }

    /// Sets the repulsion constant applied when two disks overlap.
    pub fn with_overlap_repulsion_k(mut self, overlap_repulsion_k: f64) -> Self {
        self.overlap_repulsion_k = overlap_repulsion_k;
        self
    }

    /// Sets the maximum subdivision depth of the overlap Barnes-Hut quadtree.
    pub fn with_overlap_quadtree_max_depth(mut self, overlap_quadtree_max_depth: usize) -> Self {
        self.overlap_quadtree_max_depth = overlap_quadtree_max_depth;
        self
    }

    /// Sets the squared coincidence threshold for the overlap quadtree.
    pub fn with_overlap_quadtree_coincident_sq(
        mut self,
        overlap_quadtree_coincident_sq: f64,
    ) -> Self {
        self.overlap_quadtree_coincident_sq = overlap_quadtree_coincident_sq;
        self
    }

    /// Sets the deterministic explicit RNG seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    impl_fa2_setter!(set_iterations, iterations, usize);
    impl_fa2_setter!(set_linlog_mode, linlog_mode, bool);
    impl_fa2_setter!(set_strong_gravity, strong_gravity, bool);
    impl_fa2_setter!(set_gravity, gravity, f64);
    impl_fa2_setter!(set_scaling_ratio, scaling_ratio, f64);
    impl_fa2_setter!(set_edge_weight_influence, edge_weight_influence, f64);
    impl_fa2_setter!(
        set_outbound_attraction_distribution,
        outbound_attraction_distribution,
        bool
    );
    impl_fa2_setter!(set_jitter_tolerance, jitter_tolerance, f64);
    impl_fa2_setter!(set_max_displacement, max_displacement, Option<f64>);
    impl_fa2_setter!(set_prevent_overlap, prevent_overlap, bool);
    impl_fa2_setter!(set_default_node_radius, default_node_radius, f64);
    impl_fa2_setter!(
        set_default_max_displacement_base,
        default_max_displacement_base,
        f64
    );
    impl_fa2_setter!(set_coulomb_eps_sq, coulomb_eps_sq, f64);
    impl_fa2_setter!(set_min_speed, min_speed, f64);
    impl_fa2_setter!(set_overlap_dprime_min, overlap_dprime_min, f64);
    impl_fa2_setter!(set_overlap_repulsion_k, overlap_repulsion_k, f64);
    impl_fa2_setter!(
        set_overlap_quadtree_max_depth,
        overlap_quadtree_max_depth,
        usize
    );
    impl_fa2_setter!(
        set_overlap_quadtree_coincident_sq,
        overlap_quadtree_coincident_sq,
        f64
    );
    impl_fa2_setter!(set_seed, seed, u64);
}

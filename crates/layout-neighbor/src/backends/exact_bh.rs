use egraph_core::{CoreError, CoreResult};

/// Exact $O(N^2)$ all-pairs repulsion backend.
///
/// Always exact, deterministic, and supports any layout space (`Layout2d`,
/// `Layout3d`, `LayoutNd`, and external [`RiemannianLayout`](egraph_core::RiemannianLayout) types).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Exact {
    /// Minimum clamping denominator for partition function `Z` in tsNET exact repulsion
    /// (default: `1e-12`, must be finite and `> 0.0`).
    pub min_total_z: f64,
    /// Minimum pairwise distance threshold below which entropy repulsion gradients are skipped
    /// in tsNET exact repulsion (default: `1e-12`, must be finite and `>= 0.0`).
    pub entropy_min_dist: f64,
}

impl Default for Exact {
    fn default() -> Self {
        Self {
            min_total_z: 1e-12,
            entropy_min_dist: 1e-12,
        }
    }
}

impl Exact {
    /// Creates an [`Exact`] backend with default numerical thresholds (`1e-12`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the minimum partition-function denominator `min_total_z`.
    pub fn min_total_z(&self) -> f64 {
        self.min_total_z
    }

    /// Returns the entropy minimum-distance cutoff `entropy_min_dist`.
    pub fn entropy_min_dist(&self) -> f64 {
        self.entropy_min_dist
    }

    /// Sets `min_total_z` via fluent builder.
    pub fn with_min_total_z(mut self, min_total_z: f64) -> Self {
        self.min_total_z = min_total_z;
        self
    }

    /// Sets `entropy_min_dist` via fluent builder.
    pub fn with_entropy_min_dist(mut self, entropy_min_dist: f64) -> Self {
        self.entropy_min_dist = entropy_min_dist;
        self
    }

    /// Validates and updates `min_total_z`, rolling back on error.
    pub fn set_min_total_z(&mut self, min_total_z: f64) -> CoreResult<&mut Self> {
        let prev = self.min_total_z;
        self.min_total_z = min_total_z;
        if let Err(err) = self.validate() {
            self.min_total_z = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `entropy_min_dist`, rolling back on error.
    pub fn set_entropy_min_dist(&mut self, entropy_min_dist: f64) -> CoreResult<&mut Self> {
        let prev = self.entropy_min_dist;
        self.entropy_min_dist = entropy_min_dist;
        if let Err(err) = self.validate() {
            self.entropy_min_dist = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates backend parameters.
    pub fn validate(&self) -> CoreResult<()> {
        if !self.min_total_z.is_finite() {
            return Err(CoreError::non_finite("Exact::min_total_z"));
        }
        if self.min_total_z <= 0.0 {
            return Err(CoreError::invalid_input(
                "Exact::min_total_z must be positive",
            ));
        }
        if !self.entropy_min_dist.is_finite() {
            return Err(CoreError::non_finite("Exact::entropy_min_dist"));
        }
        if self.entropy_min_dist < 0.0 {
            return Err(CoreError::invalid_input(
                "Exact::entropy_min_dist must be non-negative",
            ));
        }
        Ok(())
    }
}

/// Barnes-Hut spatial-tree repulsion backend (`O(N log N)`).
///
/// Supported in 2D (`Layout2d`) via quadtree and 3D (`Layout3d`) via octree.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct BarnesHut {
    /// Opening angle threshold `theta >= 0.0` (`0.0` degenerates toward exact summation).
    pub theta: f64,
    /// Maximum spatial tree subdivision depth (default: `32`, must be `>= 1`).
    pub quadtree_max_depth: usize,
    /// Minimum squared distance below which tree bodies/points are treated as coincident
    /// (default: `1e-12`, must be finite and `>= 0.0`).
    pub coincident_dist_sq: f64,
}

impl Default for BarnesHut {
    fn default() -> Self {
        Self {
            theta: 0.5,
            quadtree_max_depth: 32,
            coincident_dist_sq: 1e-12,
        }
    }
}

impl BarnesHut {
    /// Creates a Barnes-Hut backend with the specified opening threshold `theta`
    /// and default spatial-tree numerical parameters (`quadtree_max_depth = 32`,
    /// `coincident_dist_sq = 1e-12`).
    pub fn new(theta: f64) -> Self {
        Self {
            theta,
            ..Self::default()
        }
    }

    /// Returns the opening angle threshold `theta`.
    pub fn theta(&self) -> f64 {
        self.theta
    }

    /// Returns the maximum spatial-tree subdivision depth `quadtree_max_depth`.
    pub fn quadtree_max_depth(&self) -> usize {
        self.quadtree_max_depth
    }

    /// Returns the coincident squared-distance threshold `coincident_dist_sq`.
    pub fn coincident_dist_sq(&self) -> f64 {
        self.coincident_dist_sq
    }

    /// Sets the opening angle threshold `theta` via fluent builder.
    pub fn with_theta(mut self, theta: f64) -> Self {
        self.theta = theta;
        self
    }

    /// Sets the maximum spatial-tree depth via fluent builder.
    pub fn with_quadtree_max_depth(mut self, quadtree_max_depth: usize) -> Self {
        self.quadtree_max_depth = quadtree_max_depth;
        self
    }

    /// Sets the coincident squared-distance threshold via fluent builder.
    pub fn with_coincident_dist_sq(mut self, coincident_dist_sq: f64) -> Self {
        self.coincident_dist_sq = coincident_dist_sq;
        self
    }

    /// Validates and updates `theta`, rolling back on error.
    pub fn set_theta(&mut self, theta: f64) -> CoreResult<&mut Self> {
        let prev = self.theta;
        self.theta = theta;
        if let Err(err) = self.validate() {
            self.theta = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `quadtree_max_depth`, rolling back on error.
    pub fn set_quadtree_max_depth(&mut self, quadtree_max_depth: usize) -> CoreResult<&mut Self> {
        let prev = self.quadtree_max_depth;
        self.quadtree_max_depth = quadtree_max_depth;
        if let Err(err) = self.validate() {
            self.quadtree_max_depth = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and updates `coincident_dist_sq`, rolling back on error.
    pub fn set_coincident_dist_sq(&mut self, coincident_dist_sq: f64) -> CoreResult<&mut Self> {
        let prev = self.coincident_dist_sq;
        self.coincident_dist_sq = coincident_dist_sq;
        if let Err(err) = self.validate() {
            self.coincident_dist_sq = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates backend parameters.
    pub fn validate(&self) -> CoreResult<()> {
        if !self.theta.is_finite() || self.theta < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "theta must be finite and >= 0.0, got {}",
                self.theta
            )));
        }
        if self.quadtree_max_depth == 0 {
            return Err(CoreError::invalid_input(
                "BarnesHut::quadtree_max_depth must be >= 1",
            ));
        }
        let fits_octree_stack = self
            .quadtree_max_depth
            .checked_mul(7)
            .and_then(|v| v.checked_add(1))
            .and_then(|len| len.checked_mul(std::mem::size_of::<u32>()))
            .is_some_and(|bytes| bytes <= isize::MAX as usize);
        if !fits_octree_stack {
            return Err(CoreError::invalid_input(
                "BarnesHut::quadtree_max_depth exceeds Vec<u32> traversal stack capacity",
            ));
        }
        if !self.coincident_dist_sq.is_finite() {
            return Err(CoreError::non_finite("BarnesHut::coincident_dist_sq"));
        }
        if self.coincident_dist_sq < 0.0 {
            return Err(CoreError::invalid_input(
                "BarnesHut::coincident_dist_sq must be non-negative",
            ));
        }
        Ok(())
    }
}

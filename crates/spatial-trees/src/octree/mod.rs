//! Flat `Vec`-backed arena Barnes-Hut 3D octree for Coulomb, MaxEnt, power-law, KL, and entropy forces.
//!
//! Eliminates pointer-chasing boxed-node allocations by storing tree nodes and
//! coincident-point chains inside contiguous reusable `Vec` arenas. All geometry, bounding
//! boxes, center-of-mass moments, and forces are accumulated in `f64` for numerical stability
//! when `S = f32`.

use std::marker::PhantomData;

use egraph_core::{CoreError, CoreResult, Scalar};

mod build;
mod coulomb_maxent;
mod kl_entropy;
mod kl_entropy_inverse_sq;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_config;
#[cfg(test)]
mod tests_entropy_inverse_sq;
#[cfg(test)]
mod tests_layout;

#[derive(Debug, Clone, Copy)]
struct ArenaNode3d {
    children: [u32; 8],
    center: [f64; 3],
    half_span: f64,
    com: [f64; 3],
    total_mass: f64,
    /// Head of intrusive `next_in_leaf` point list when leaf (`u32::MAX` if empty or internal).
    leaf_head: u32,
    point_count: u32,
    is_leaf: bool,
}

impl ArenaNode3d {
    #[inline]
    fn new(center: [f64; 3], half_span: f64) -> Self {
        Self {
            children: [u32::MAX; 8],
            center,
            half_span,
            com: [0.0; 3],
            total_mass: 0.0,
            leaf_head: u32::MAX,
            point_count: 0,
            is_leaf: true,
        }
    }

    #[inline]
    fn octant(&self, x: f64, y: f64, z: f64) -> usize {
        let bx = usize::from(x >= self.center[0]);
        let by = usize::from(y >= self.center[1]) << 1;
        let bz = usize::from(z >= self.center[2]) << 2;
        bx | by | bz
    }

    #[inline]
    fn is_unsplitable_at_depth(&self, depth: usize, max_depth: usize) -> bool {
        if depth >= max_depth {
            return true;
        }
        // Child half-span equals the center offset `quarter = 0.5 * half_span`.
        let quarter = self.half_span * 0.5;
        quarter <= 0.0
            || !quarter.is_finite()
            || (self.center[0] - quarter) == self.center[0]
            || (self.center[0] + quarter) == self.center[0]
            || (self.center[1] - quarter) == self.center[1]
            || (self.center[1] + quarter) == self.center[1]
            || (self.center[2] - quarter) == self.center[2]
            || (self.center[2] + quarter) == self.center[2]
    }
}

/// Flat arena-allocated Barnes-Hut octree in 3D Euclidean space.
///
/// Repeated calls to [`ArenaOctree3d::clear`] and [`ArenaOctree3d::build`] retain backing
/// `Vec` capacities so iterative 3D layouts perform zero per-step heap allocations.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct ArenaOctree3d<S: Scalar = f64> {
    max_depth: usize,
    coincident_dist_sq: f64,
    entropy_min_dist: f64,
    traversal_stack_cap: usize,
    nodes: Vec<ArenaNode3d>,
    coords_x: Vec<f64>,
    coords_y: Vec<f64>,
    coords_z: Vec<f64>,
    masses: Vec<f64>,
    leaf_of_point: Vec<u32>,
    next_in_leaf: Vec<u32>,
    reinsert_stack: Vec<(usize, usize, usize)>,
    traversal_stack: Vec<u32>,
    _marker: PhantomData<S>,
}

impl<S: Scalar> Default for ArenaOctree3d<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: Scalar> ArenaOctree3d<S> {
    /// Creates an empty reusable 3D octree arena with default configuration.
    pub fn new() -> Self {
        let max_depth = 32;
        let traversal_stack_cap = 256;
        let stack_cap = (7 * max_depth + 1).max(traversal_stack_cap);
        Self {
            max_depth,
            coincident_dist_sq: 1e-12,
            entropy_min_dist: 1e-6,
            traversal_stack_cap,
            nodes: Vec::new(),
            coords_x: Vec::new(),
            coords_y: Vec::new(),
            coords_z: Vec::new(),
            masses: Vec::new(),
            leaf_of_point: Vec::new(),
            next_in_leaf: Vec::new(),
            reinsert_stack: Vec::new(),
            traversal_stack: Vec::with_capacity(stack_cap),
            _marker: PhantomData,
        }
    }

    /// Returns the maximum subdivision depth (`>= 1`).
    #[inline]
    pub fn max_depth(&self) -> usize {
        self.max_depth
    }

    /// Returns the squared distance threshold below which points are chained as coincident.
    #[inline]
    pub fn coincident_dist_sq(&self) -> f64 {
        self.coincident_dist_sq
    }

    /// Returns the minimum distance threshold below which entropy repulsion is skipped.
    #[inline]
    pub fn entropy_min_dist(&self) -> f64 {
        self.entropy_min_dist
    }

    /// Returns the minimum pre-reserved DFS traversal stack capacity (`>= 1`).
    #[inline]
    pub fn traversal_stack_cap(&self) -> usize {
        self.traversal_stack_cap
    }

    #[inline]
    fn fits_u32_vec_bytes(len: usize) -> bool {
        len.checked_mul(std::mem::size_of::<u32>())
            .is_some_and(|bytes| bytes <= isize::MAX as usize)
    }

    #[inline]
    fn checked_depth_stack_len(max_depth: usize) -> CoreResult<usize> {
        if max_depth < 1 {
            return Err(CoreError::invalid_input(
                "max_depth must be >= 1 and 7 * max_depth + 1 must fit in Vec<u32> capacity",
            ));
        }
        max_depth
            .checked_mul(7)
            .and_then(|v| v.checked_add(1))
            .filter(|&v| Self::fits_u32_vec_bytes(v))
            .ok_or_else(|| {
                CoreError::invalid_input(
                    "max_depth must be >= 1 and 7 * max_depth + 1 must fit in Vec<u32> capacity",
                )
            })
    }

    #[inline]
    fn checked_stack_cap(traversal_stack_cap: usize) -> CoreResult<usize> {
        if traversal_stack_cap < 1 || !Self::fits_u32_vec_bytes(traversal_stack_cap) {
            return Err(CoreError::invalid_input(
                "traversal_stack_cap must be >= 1 and fit in Vec<u32> capacity",
            ));
        }
        Ok(traversal_stack_cap)
    }

    /// Sets the maximum subdivision depth and pre-reserves the internal traversal stack when valid.
    pub fn with_max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth;
        if let Ok(depth_needed) = Self::checked_depth_stack_len(max_depth) {
            let _ = self.try_reserve_traversal_stack(depth_needed);
        }
        self
    }

    /// Sets the squared coincidence threshold below which points share a leaf chain.
    pub fn with_coincident_dist_sq(mut self, coincident_dist_sq: f64) -> Self {
        self.coincident_dist_sq = coincident_dist_sq;
        self
    }

    /// Sets the minimum distance threshold below which entropy repulsion is skipped.
    pub fn with_entropy_min_dist(mut self, entropy_min_dist: f64) -> Self {
        self.entropy_min_dist = entropy_min_dist;
        self
    }

    /// Sets the minimum pre-reserved DFS traversal stack capacity (`>= 1`) when valid.
    pub fn with_traversal_stack_cap(mut self, traversal_stack_cap: usize) -> Self {
        self.traversal_stack_cap = traversal_stack_cap;
        if Self::checked_stack_cap(traversal_stack_cap).is_ok() {
            let _ = self.try_reserve_traversal_stack(traversal_stack_cap);
        }
        self
    }

    /// Validates and updates `max_depth` (`>= 1`), pre-reserving the traversal stack before
    /// committing the field update.
    pub fn set_max_depth(&mut self, max_depth: usize) -> CoreResult<()> {
        let depth_needed = Self::checked_depth_stack_len(max_depth)?;
        let needed = match Self::checked_stack_cap(self.traversal_stack_cap) {
            Ok(cap) => depth_needed.max(cap),
            Err(_) => depth_needed,
        };
        self.try_reserve_traversal_stack(needed)?;
        self.max_depth = max_depth;
        Ok(())
    }

    /// Validates and updates `coincident_dist_sq` (finite and `>= 0.0`).
    pub fn set_coincident_dist_sq(&mut self, coincident_dist_sq: f64) -> CoreResult<()> {
        if !coincident_dist_sq.is_finite() {
            return Err(CoreError::non_finite(
                "ArenaOctree3d::set_coincident_dist_sq",
            ));
        }
        if coincident_dist_sq < 0.0 {
            return Err(CoreError::invalid_input(
                "coincident_dist_sq must be finite and >= 0.0",
            ));
        }
        self.coincident_dist_sq = coincident_dist_sq;
        Ok(())
    }

    /// Validates and updates `entropy_min_dist` (finite and `>= 0.0`).
    pub fn set_entropy_min_dist(&mut self, entropy_min_dist: f64) -> CoreResult<()> {
        if !entropy_min_dist.is_finite() {
            return Err(CoreError::non_finite("ArenaOctree3d::set_entropy_min_dist"));
        }
        if entropy_min_dist < 0.0 {
            return Err(CoreError::invalid_input(
                "entropy_min_dist must be finite and >= 0.0",
            ));
        }
        self.entropy_min_dist = entropy_min_dist;
        Ok(())
    }

    /// Validates and updates `traversal_stack_cap` (`>= 1`), pre-reserving the traversal stack
    /// before committing the field update.
    pub fn set_traversal_stack_cap(&mut self, traversal_stack_cap: usize) -> CoreResult<()> {
        let cap = Self::checked_stack_cap(traversal_stack_cap)?;
        let needed = match Self::checked_depth_stack_len(self.max_depth) {
            Ok(depth_needed) => depth_needed.max(cap),
            Err(_) => cap,
        };
        self.try_reserve_traversal_stack(needed)?;
        self.traversal_stack_cap = traversal_stack_cap;
        Ok(())
    }

    /// Validates all octree configuration parameters.
    pub fn validate(&self) -> CoreResult<()> {
        Self::checked_depth_stack_len(self.max_depth)?;
        if !self.coincident_dist_sq.is_finite() {
            return Err(CoreError::non_finite("ArenaOctree3d::coincident_dist_sq"));
        }
        if self.coincident_dist_sq < 0.0 {
            return Err(CoreError::invalid_input(
                "coincident_dist_sq must be finite and >= 0.0",
            ));
        }
        if !self.entropy_min_dist.is_finite() {
            return Err(CoreError::non_finite("ArenaOctree3d::entropy_min_dist"));
        }
        if self.entropy_min_dist < 0.0 {
            return Err(CoreError::invalid_input(
                "entropy_min_dist must be finite and >= 0.0",
            ));
        }
        Self::checked_stack_cap(self.traversal_stack_cap)?;
        Ok(())
    }

    #[inline]
    fn try_reserve_traversal_stack(&mut self, needed: usize) -> CoreResult<()> {
        if !Self::fits_u32_vec_bytes(needed) {
            return Err(CoreError::invalid_input(
                "traversal_stack capacity exceeds maximum Vec<u32> allocation size",
            ));
        }
        if self.traversal_stack.capacity() < needed {
            let additional = needed.saturating_sub(self.traversal_stack.len());
            self.traversal_stack
                .try_reserve(additional)
                .map_err(|err| {
                    CoreError::invalid_input(format!(
                        "failed to reserve traversal_stack capacity ({needed} entries): {err}"
                    ))
                })?;
        }
        Ok(())
    }

    #[inline]
    pub(super) fn ensure_traversal_stack_capacity(&mut self) -> CoreResult<()> {
        // Explicit DFS over an 8-ary tree of depth `max_depth` pushes at most 7 siblings per level.
        let depth_needed = Self::checked_depth_stack_len(self.max_depth)?;
        let cap = Self::checked_stack_cap(self.traversal_stack_cap)?;
        self.try_reserve_traversal_stack(depth_needed.max(cap))
    }

    /// Clears all nodes and points while retaining allocated buffer capacities.
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.coords_x.clear();
        self.coords_y.clear();
        self.coords_z.clear();
        self.masses.clear();
        self.leaf_of_point.clear();
        self.next_in_leaf.clear();
        self.reinsert_stack.clear();
        self.traversal_stack.clear();
    }

    /// Returns the number of points indexed in the tree.
    #[inline]
    pub fn point_count(&self) -> usize {
        self.coords_x.len()
    }

    /// Returns the number of allocated arena nodes (including internal and empty leaf slots).
    #[inline]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }
}

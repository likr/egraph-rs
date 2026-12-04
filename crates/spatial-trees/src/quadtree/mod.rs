//! Flat `Vec`-backed arena Barnes-Hut 2D quadtree for KL and entropy repulsion forces.
//!
//! Eliminates pointer-chasing boxed-node allocations by storing tree nodes and
//! coincident-point chains inside contiguous reusable `Vec` arenas. All geometry and moments
//! are accumulated in `f64` for numerical stability when `S = f32`.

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
struct ArenaNode {
    center_x: f64,
    center_y: f64,
    width: f64,
    height: f64,
    count: usize,
    total_mass: f64,
    com_x: f64,
    com_y: f64,
    /// Head of intrusive `next_in_leaf` point list when leaf (`u32::MAX` if empty or internal).
    leaf_head: u32,
    /// Base index of the 4 child quadrants (`NW, NE, SW, SE`) or `u32::MAX` if leaf.
    first_child: u32,
}

impl ArenaNode {
    #[inline]
    fn new(center_x: f64, center_y: f64, width: f64, height: f64) -> Self {
        Self {
            center_x,
            center_y,
            width,
            height,
            count: 0,
            total_mass: 0.0,
            com_x: 0.0,
            com_y: 0.0,
            leaf_head: u32::MAX,
            first_child: u32::MAX,
        }
    }

    #[inline]
    fn quadrant(&self, x: f64, y: f64) -> usize {
        let right = usize::from(x >= self.center_x);
        let bottom = usize::from(y >= self.center_y) * 2;
        right + bottom
    }

    #[inline]
    fn is_unsplitable_at_depth(&self, depth: usize, max_depth: usize) -> bool {
        if depth >= max_depth {
            return true;
        }
        let quarter_w = self.width * 0.25;
        let quarter_h = self.height * 0.25;
        quarter_w <= 0.0
            || quarter_h <= 0.0
            || (self.center_x - quarter_w) == self.center_x
            || (self.center_x + quarter_w) == self.center_x
            || (self.center_y - quarter_h) == self.center_y
            || (self.center_y + quarter_h) == self.center_y
    }
}

/// Flat arena-allocated Barnes-Hut quadtree in 2D Euclidean space.
///
/// Repeated calls to [`ArenaQuadtree2d::clear`] and [`ArenaQuadtree2d::build`] retain backing
/// `Vec` capacities so iterative layouts perform zero per-step heap allocations.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct ArenaQuadtree2d<S: Scalar = f64> {
    max_depth: usize,
    coincident_dist_sq: f64,
    entropy_min_dist: f64,
    nodes: Vec<ArenaNode>,
    coords_x: Vec<f64>,
    coords_y: Vec<f64>,
    masses: Vec<f64>,
    leaf_of_point: Vec<u32>,
    next_in_leaf: Vec<u32>,
    traversal_stack: Vec<u32>,
    _marker: PhantomData<S>,
}

impl<S: Scalar> Default for ArenaQuadtree2d<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: Scalar> ArenaQuadtree2d<S> {
    /// Creates an empty reusable quadtree arena with default configuration.
    pub fn new() -> Self {
        let max_depth = 32;
        Self {
            max_depth,
            coincident_dist_sq: 1e-12,
            entropy_min_dist: 1e-6,
            nodes: Vec::new(),
            coords_x: Vec::new(),
            coords_y: Vec::new(),
            masses: Vec::new(),
            leaf_of_point: Vec::new(),
            next_in_leaf: Vec::new(),
            traversal_stack: Vec::with_capacity(3 * max_depth + 1),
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

    #[inline]
    fn fits_u32_vec_bytes(len: usize) -> bool {
        len.checked_mul(std::mem::size_of::<u32>())
            .is_some_and(|bytes| bytes <= isize::MAX as usize)
    }

    #[inline]
    fn checked_depth_stack_len(max_depth: usize) -> CoreResult<usize> {
        if max_depth < 1 {
            return Err(CoreError::invalid_input(
                "max_depth must be >= 1 and 3 * max_depth + 1 must fit in Vec<u32> capacity",
            ));
        }
        max_depth
            .checked_mul(3)
            .and_then(|v| v.checked_add(1))
            .filter(|&v| Self::fits_u32_vec_bytes(v))
            .ok_or_else(|| {
                CoreError::invalid_input(
                    "max_depth must be >= 1 and 3 * max_depth + 1 must fit in Vec<u32> capacity",
                )
            })
    }

    /// Sets the maximum subdivision depth and pre-reserves the internal traversal stack when valid.
    pub fn with_max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth;
        if let Ok(needed) = Self::checked_depth_stack_len(max_depth) {
            let _ = self.try_reserve_traversal_stack(needed);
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

    /// Validates and updates `max_depth` (`>= 1`), pre-reserving the traversal stack before
    /// committing the field update.
    pub fn set_max_depth(&mut self, max_depth: usize) -> CoreResult<()> {
        let needed = Self::checked_depth_stack_len(max_depth)?;
        self.try_reserve_traversal_stack(needed)?;
        self.max_depth = max_depth;
        Ok(())
    }

    /// Validates and updates `coincident_dist_sq` (finite and `>= 0.0`).
    pub fn set_coincident_dist_sq(&mut self, coincident_dist_sq: f64) -> CoreResult<()> {
        if !coincident_dist_sq.is_finite() {
            return Err(CoreError::non_finite(
                "ArenaQuadtree2d::set_coincident_dist_sq",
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
            return Err(CoreError::non_finite(
                "ArenaQuadtree2d::set_entropy_min_dist",
            ));
        }
        if entropy_min_dist < 0.0 {
            return Err(CoreError::invalid_input(
                "entropy_min_dist must be finite and >= 0.0",
            ));
        }
        self.entropy_min_dist = entropy_min_dist;
        Ok(())
    }

    /// Validates all quadtree configuration parameters.
    pub fn validate(&self) -> CoreResult<()> {
        Self::checked_depth_stack_len(self.max_depth)?;
        if !self.coincident_dist_sq.is_finite() {
            return Err(CoreError::non_finite("ArenaQuadtree2d::coincident_dist_sq"));
        }
        if self.coincident_dist_sq < 0.0 {
            return Err(CoreError::invalid_input(
                "coincident_dist_sq must be finite and >= 0.0",
            ));
        }
        if !self.entropy_min_dist.is_finite() {
            return Err(CoreError::non_finite("ArenaQuadtree2d::entropy_min_dist"));
        }
        if self.entropy_min_dist < 0.0 {
            return Err(CoreError::invalid_input(
                "entropy_min_dist must be finite and >= 0.0",
            ));
        }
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
        // Explicit DFS over a 4-ary tree of depth `max_depth` pushes at most 3 siblings per level.
        let needed = Self::checked_depth_stack_len(self.max_depth)?;
        self.try_reserve_traversal_stack(needed)
    }

    /// Clears all nodes and points while retaining allocated buffer capacities.
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.coords_x.clear();
        self.coords_y.clear();
        self.masses.clear();
        self.leaf_of_point.clear();
        self.next_in_leaf.clear();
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

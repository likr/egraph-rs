use std::fmt;

use egraph_core::{
    CoreError, CoreResult, EuclideanLayout, EuclideanStorageRef, ForceBufferMut, LayoutStorage,
};
use egraph_spatial_trees::{ArenaOctree3d, ArenaQuadtree2d};

use crate::backend::Exact;

use super::exact::{exact_2d_interleaved, exact_2d_soa, exact_3d, exact_3d_soa, exact_nd};
use super::overlap_quadtree::OverlapQuadtree;

/// Parameters passed to [`ForceRepulsion::accumulate_repulsion`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct ForceRepulsionParams<'a> {
    /// Per-node repulsion masses (`deg(u) + 1`).
    pub masses: &'a [f64],
    /// Per-node collision radii used when `prevent_overlap` is `true`.
    pub node_radii: &'a [f64],
    /// Repulsion scaling ratio $k_r$.
    pub scaling_ratio: f64,
    /// Softening squared-distance parameter $\varepsilon^2 > 0$.
    pub eps_sq: f64,
    /// Whether Jacomy (2014) border-to-border overlap prevention is active.
    pub prevent_overlap: bool,
    /// Minimum border-to-border distance floor $d'$ in overlap prevention (`default: 1e-6`).
    pub overlap_dprime_min: f64,
    /// Repulsion constant $K$ applied when two disks overlap (`default: 100.0`).
    pub overlap_repulsion_k: f64,
    /// Maximum subdivision depth of the overlap Barnes-Hut quadtree (`default: 32`).
    pub overlap_quadtree_max_depth: usize,
    /// Squared coincidence threshold for the overlap quadtree (`default: 1e-12`).
    pub overlap_quadtree_coincident_sq: f64,
    /// Deterministic RNG seed for coincident overlap tie-breaking.
    pub seed: u64,
    /// Current iteration index.
    pub iter: usize,
}

impl<'a> ForceRepulsionParams<'a> {
    /// Creates a new [`ForceRepulsionParams`].
    #[inline]
    pub fn new(
        masses: &'a [f64],
        node_radii: &'a [f64],
        scaling_ratio: f64,
        eps_sq: f64,
        prevent_overlap: bool,
        seed: u64,
        iter: usize,
    ) -> Self {
        Self {
            masses,
            node_radii,
            scaling_ratio,
            eps_sq,
            prevent_overlap,
            overlap_dprime_min: 1e-6,
            overlap_repulsion_k: 100.0,
            overlap_quadtree_max_depth: 32,
            overlap_quadtree_coincident_sq: 1e-12,
            seed,
            iter,
        }
    }

    /// Sets the minimum border-to-border distance floor in overlap prevention.
    #[inline]
    pub fn with_overlap_dprime_min(mut self, overlap_dprime_min: f64) -> Self {
        self.overlap_dprime_min = overlap_dprime_min;
        self
    }

    /// Sets the overlap repulsion constant $K$.
    #[inline]
    pub fn with_overlap_repulsion_k(mut self, overlap_repulsion_k: f64) -> Self {
        self.overlap_repulsion_k = overlap_repulsion_k;
        self
    }

    /// Sets the overlap Barnes-Hut quadtree maximum subdivision depth.
    #[inline]
    pub fn with_overlap_quadtree_max_depth(mut self, overlap_quadtree_max_depth: usize) -> Self {
        self.overlap_quadtree_max_depth = overlap_quadtree_max_depth;
        self
    }

    /// Sets the squared coincidence threshold for the overlap quadtree.
    #[inline]
    pub fn with_overlap_quadtree_coincident_sq(
        mut self,
        overlap_quadtree_coincident_sq: f64,
    ) -> Self {
        self.overlap_quadtree_coincident_sq = overlap_quadtree_coincident_sq;
        self
    }
}

/// Open repulsion backend trait for [`ForceAtlas2Solver`](super::ForceAtlas2Solver).
///
/// Implementations are provided for:
/// - [`Exact`] across all [`EuclideanLayout`] targets ([`Layout2d`](egraph_core::Layout2d), [`Layout3d`](egraph_core::Layout3d), [`LayoutNd`](egraph_core::LayoutNd)).
/// - [`BarnesHut`](crate::BarnesHut) and [`ForceBackend`](crate::ForceBackend) strictly on [`Layout2d`](egraph_core::Layout2d) and [`Layout3d`](egraph_core::Layout3d)
///   (passing [`BarnesHut`](crate::BarnesHut) or [`ForceBackend`](crate::ForceBackend) with [`LayoutNd`](egraph_core::LayoutNd) is
///   rejected at compile time).
///
/// External crates (such as `egraph-surface`) may implement this trait for custom spaces and
/// geodesic repulsion backends without modifying `egraph-layout-force`.
pub trait ForceRepulsion<L: LayoutStorage + ?Sized> {
    /// Backend-owned scratch state (e.g. spatial trees; `()` for [`Exact`]).
    type State: fmt::Debug;

    /// Validates backend configuration before constructing a solver.
    fn validate(&self) -> CoreResult<()>;

    /// Initializes backend-specific scratch state for `num_nodes` vertices.
    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State>;

    /// Accumulates repulsive forces into `forces` (native SoA or row-major interleaved view).
    fn accumulate_repulsion(
        &self,
        state: &mut Self::State,
        layout: &L,
        params: &ForceRepulsionParams<'_>,
        forces: ForceBufferMut<'_>,
    ) -> CoreResult<()>;
}

/// Scratch state for 2D [`BarnesHut`](crate::BarnesHut) repulsion in [`ForceAtlas2Solver`](super::ForceAtlas2Solver).
#[derive(Debug, Clone)]
pub struct Fa2BarnesHut2dState {
    pub(super) quadtree: ArenaQuadtree2d<f64>,
    pub(super) overlap_tree: OverlapQuadtree,
    pub(super) x_buf: Vec<f64>,
    pub(super) y_buf: Vec<f64>,
}

/// Scratch state for 3D [`BarnesHut`](crate::BarnesHut) repulsion in [`ForceAtlas2Solver`](super::ForceAtlas2Solver).
#[derive(Debug, Clone)]
pub struct Fa2BarnesHut3dState {
    pub(super) octree: ArenaOctree3d<f64>,
    pub(super) x_buf: Vec<f64>,
    pub(super) y_buf: Vec<f64>,
    pub(super) z_buf: Vec<f64>,
}

/// Scratch state for [`ForceBackend`](crate::ForceBackend) in 2D [`ForceAtlas2Solver`](super::ForceAtlas2Solver).
#[non_exhaustive]
#[derive(Debug, Clone)]
pub enum Fa2Dynamic2dState {
    Exact,
    BarnesHut(Box<Fa2BarnesHut2dState>),
}

/// Scratch state for [`ForceBackend`](crate::ForceBackend) in 3D [`ForceAtlas2Solver`](super::ForceAtlas2Solver).
#[non_exhaustive]
#[derive(Debug, Clone)]
pub enum Fa2Dynamic3dState {
    Exact,
    BarnesHut(Box<Fa2BarnesHut3dState>),
}

impl<L: EuclideanLayout> ForceRepulsion<L> for Exact {
    type State = ();

    #[inline]
    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }

    #[inline]
    fn init_state(&self, _num_nodes: usize) -> CoreResult<Self::State> {
        Ok(())
    }

    fn accumulate_repulsion(
        &self,
        _state: &mut Self::State,
        layout: &L,
        params: &ForceRepulsionParams<'_>,
        forces: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        let dims = layout.dims();
        forces.validate_shape(n, dims, "ForceRepulsion<Exact>::accumulate_repulsion")?;
        if n < 2 {
            return Ok(());
        }

        match (layout.as_euclidean_storage(), forces) {
            (EuclideanStorageRef::Soa2d { x, y }, ForceBufferMut::Soa2d { x: fx, y: fy }) => {
                exact_2d_soa(x, y, params, fx, fy);
            }
            (EuclideanStorageRef::Soa2d { x, y }, ForceBufferMut::Interleaved { values, .. }) => {
                exact_2d_interleaved(x, y, params, values);
            }
            (
                EuclideanStorageRef::Soa3d { x, y, z },
                ForceBufferMut::Soa3d {
                    x: fx,
                    y: fy,
                    z: fz,
                },
            ) => {
                exact_3d_soa(x, y, z, params, fx, fy, fz);
            }
            (
                EuclideanStorageRef::Soa3d { x, y, z },
                ForceBufferMut::Interleaved { values, .. },
            ) => {
                exact_3d(x, y, z, params, values);
            }
            (
                EuclideanStorageRef::FlatNd { coords, dims, .. },
                ForceBufferMut::Interleaved { values, .. },
            ) => {
                exact_nd(coords, n, dims, params, values);
            }
            _ => {
                return Err(CoreError::invalid_input(
                    "ForceRepulsion<Exact> buffer layout mismatch",
                ));
            }
        }
        Ok(())
    }
}

use std::fmt;

use egraph_core::{CoreResult, ForceBufferMut, ForceBufferRef, LayoutStorage};

/// Parameters passed to [`ForceAtlas2StepKernels::compute_attraction_and_gravity`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy)]
pub struct ForceAtlas2AttractionParams<'a> {
    /// Canonical undirected edge source indices.
    pub edges_u: &'a [u32],
    /// Canonical undirected edge target indices.
    pub edges_v: &'a [u32],
    /// Effective per-edge weights (already incorporating `edge_weight_influence` and
    /// `outbound_attraction_distribution`).
    pub edges_w: &'a [f64],
    /// Per-node repulsion masses (`deg(u) + 1`).
    pub masses: &'a [f64],
    /// Per-node collision radii used when `prevent_overlap` is `true`.
    pub node_radii: &'a [f64],
    /// Whether Jacomy (2014) border-to-border overlap prevention is active.
    pub prevent_overlap: bool,
    /// Whether ForceAtlas2 logarithmic attraction mode is active.
    pub linlog_mode: bool,
    /// Gravitational pull toward the origin.
    pub gravity: f64,
    /// Whether gravity scales linearly with distance instead of unit-normalized pull.
    pub strong_gravity: bool,
}

impl<'a> ForceAtlas2AttractionParams<'a> {
    /// Creates a new [`ForceAtlas2AttractionParams`].
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn new(
        edges_u: &'a [u32],
        edges_v: &'a [u32],
        edges_w: &'a [f64],
        masses: &'a [f64],
        node_radii: &'a [f64],
        prevent_overlap: bool,
        linlog_mode: bool,
        gravity: f64,
        strong_gravity: bool,
    ) -> Self {
        Self {
            edges_u,
            edges_v,
            edges_w,
            masses,
            node_radii,
            prevent_overlap,
            linlog_mode,
            gravity,
            strong_gravity,
        }
    }
}

/// Parameters passed to [`ForceAtlas2StepKernels::apply_update`].
#[non_exhaustive]
#[derive(Debug)]
pub struct ForceAtlas2UpdateParams<'a> {
    /// Per-node repulsion masses (`deg(u) + 1`).
    pub masses: &'a [f64],
    /// Total net force buffer for the current step.
    pub forces: ForceBufferRef<'a>,
    /// Previous iteration net force buffer (updated in place with sanitized current forces).
    pub prev_forces: ForceBufferMut<'a>,
    /// Whether Jacomy (2014) border-to-border overlap prevention is active.
    pub prevent_overlap: bool,
    /// Adaptive global speed jitter tolerance.
    pub jitter_tolerance: f64,
    /// Minimum global adaptive speed floor.
    pub min_speed: f64,
    /// Per-step Euclidean displacement norm cap.
    pub max_displacement: f64,
    /// Current iteration index.
    pub iter: usize,
}

impl<'a> ForceAtlas2UpdateParams<'a> {
    /// Creates a new [`ForceAtlas2UpdateParams`].
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn new(
        masses: &'a [f64],
        forces: ForceBufferRef<'a>,
        prev_forces: ForceBufferMut<'a>,
        prevent_overlap: bool,
        jitter_tolerance: f64,
        min_speed: f64,
        max_displacement: f64,
        iter: usize,
    ) -> Self {
        Self {
            masses,
            forces,
            prev_forces,
            prevent_overlap,
            jitter_tolerance,
            min_speed,
            max_displacement,
            iter,
        }
    }
}

/// Open attraction, gravity, and adaptive-speed update kernel trait for
/// [`ForceAtlas2Solver`](super::ForceAtlas2Solver).
pub trait ForceAtlas2StepKernels<L: LayoutStorage + ?Sized> {
    /// Kernel-owned scratch state (`()` for [`BasicForceAtlas2Kernels`]).
    type State: fmt::Debug;

    /// Validates kernel configuration before constructing a solver.
    fn validate(&self) -> CoreResult<()>;

    /// Initializes kernel-specific scratch state for `num_nodes` vertices.
    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State>;

    /// Accumulates attractive edge forces and gravity into `attr_out`.
    fn compute_attraction_and_gravity(
        &self,
        state: &mut Self::State,
        layout: &L,
        params: &ForceAtlas2AttractionParams<'_>,
        attr_out: ForceBufferMut<'_>,
    ) -> CoreResult<()>;

    /// Updates `swing_buf`, `global_speed`, `params.prev_forces`, and `layout` coordinates.
    fn apply_update(
        &self,
        state: &mut Self::State,
        layout: &mut L,
        swing_buf: &mut [f64],
        global_speed: &mut f64,
        params: &mut ForceAtlas2UpdateParams<'_>,
    ) -> CoreResult<()>;
}

/// Default pure-Rust ForceAtlas2 attraction, gravity, and adaptive-speed update kernels.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct BasicForceAtlas2Kernels;

impl BasicForceAtlas2Kernels {
    /// Creates a new [`BasicForceAtlas2Kernels`].
    #[inline]
    pub fn new() -> Self {
        Self
    }
}

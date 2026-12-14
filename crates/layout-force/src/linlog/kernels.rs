use std::fmt;

use egraph_core::{CoreResult, ForceBufferMut, ForceBufferRef, LayoutStorage};

/// Parameters passed to [`LinLogStepKernels::compute_attraction_and_gravity`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy)]
pub struct LinLogAttractionParams<'a> {
    /// Canonical undirected edge source indices.
    pub edges_u: &'a [u32],
    /// Canonical undirected edge target indices.
    pub edges_v: &'a [u32],
    /// Effective per-edge weights (already incorporating `edge_weight_influence`).
    pub edges_w: &'a [f64],
    /// Per-node repulsion masses (`1.0` for node repulsion, `deg_w(u)` for edge repulsion).
    pub masses: &'a [f64],
    /// Sum of all node repulsion masses.
    pub total_mass: f64,
    /// PolyLog attraction exponent $a$.
    pub attraction_exponent: f64,
    /// Gravitational pull toward the mass barycenter.
    pub gravity: f64,
}

impl<'a> LinLogAttractionParams<'a> {
    /// Creates a new [`LinLogAttractionParams`].
    #[inline]
    pub fn new(
        edges_u: &'a [u32],
        edges_v: &'a [u32],
        edges_w: &'a [f64],
        masses: &'a [f64],
        total_mass: f64,
        attraction_exponent: f64,
        gravity: f64,
    ) -> Self {
        Self {
            edges_u,
            edges_v,
            edges_w,
            masses,
            total_mass,
            attraction_exponent,
            gravity,
        }
    }
}

/// Parameters passed to [`LinLogStepKernels::apply_update`].
#[non_exhaustive]
#[derive(Debug)]
pub struct LinLogUpdateParams<'a> {
    /// Per-node repulsion masses.
    pub masses: &'a [f64],
    /// Total net force buffer for the current step.
    pub forces: ForceBufferRef<'a>,
    /// Previous iteration net force buffer (updated in place with sanitized current forces).
    pub prev_forces: ForceBufferMut<'a>,
    /// Per-node attractive Hessian bound accumulated during attraction/gravity.
    pub att_hess: &'a [f64],
    /// Minimum adaptive global speed floor.
    pub min_speed: f64,
    /// Maximum adaptive global speed cap.
    pub max_speed: f64,
    /// Per-step Euclidean displacement norm cap.
    pub max_displacement: f64,
    /// Current iteration index.
    pub iter: usize,
}

impl<'a> LinLogUpdateParams<'a> {
    /// Creates a new [`LinLogUpdateParams`].
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn new(
        masses: &'a [f64],
        forces: ForceBufferRef<'a>,
        prev_forces: ForceBufferMut<'a>,
        att_hess: &'a [f64],
        min_speed: f64,
        max_speed: f64,
        max_displacement: f64,
        iter: usize,
    ) -> Self {
        Self {
            masses,
            forces,
            prev_forces,
            att_hess,
            min_speed,
            max_speed,
            max_displacement,
            iter,
        }
    }
}

/// Open attraction, barycentric gravity, and adaptive-speed update kernel trait for
/// [`LinLogSolver`](super::LinLogSolver).
pub trait LinLogStepKernels<L: LayoutStorage + ?Sized> {
    /// Kernel-owned scratch state.
    type State: fmt::Debug;

    /// Validates kernel configuration before constructing a solver.
    fn validate(&self) -> CoreResult<()>;

    /// Initializes kernel-specific scratch state for `num_nodes` vertices.
    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State>;

    /// Accumulates attractive edge forces and mass-barycenter gravity into `forces`, and
    /// accumulates per-node attractive Hessian bounds into `att_hess`.
    fn compute_attraction_and_gravity(
        &self,
        state: &mut Self::State,
        layout: &L,
        params: &LinLogAttractionParams<'_>,
        forces: ForceBufferMut<'_>,
        att_hess: &mut [f64],
    ) -> CoreResult<()>;

    /// Updates `swing_buf`, `global_speed`, `params.prev_forces`, and `layout` coordinates.
    fn apply_update(
        &self,
        state: &mut Self::State,
        layout: &mut L,
        swing_buf: &mut [f64],
        global_speed: &mut f64,
        params: &mut LinLogUpdateParams<'_>,
    ) -> CoreResult<()>;
}

/// Scratch state for [`BasicLinLogKernels`].
#[derive(Debug, Clone, Default)]
pub struct BasicLinLogKernelsState {
    pub(super) barycenter: Vec<f64>,
}

/// Default pure-Rust LinLog attraction, barycentric gravity, and adaptive-speed update kernels.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct BasicLinLogKernels;

impl BasicLinLogKernels {
    /// Creates a new [`BasicLinLogKernels`].
    #[inline]
    pub fn new() -> Self {
        Self
    }
}

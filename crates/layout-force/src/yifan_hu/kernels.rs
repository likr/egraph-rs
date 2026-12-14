use std::fmt;

use egraph_core::{CoreResult, ForceBufferMut, ForceBufferRef, Graph, LayoutStorage};

use super::repulsion::YifanHuLevelCoords;

/// Parameters passed to [`YifanHuStepKernels::compute_level_attraction`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy)]
pub struct YifanHuAttractionParams<'a> {
    /// Active coarse-or-finest level coordinates of length `ln`.
    pub coords: YifanHuLevelCoords<'a>,
    /// Graph at the currently active hierarchy level.
    pub level_graph: &'a Graph<f64>,
    /// Whether explicit edge weights should be applied (`current_level == 0 && has_explicit_weights`).
    pub use_weights: bool,
    /// Optimal pairwise distance $K_\ell$ at the active level.
    pub optimal_distance: f64,
}

impl<'a> YifanHuAttractionParams<'a> {
    /// Creates a new [`YifanHuAttractionParams`].
    #[inline]
    pub fn new(
        coords: YifanHuLevelCoords<'a>,
        level_graph: &'a Graph<f64>,
        use_weights: bool,
        optimal_distance: f64,
    ) -> Self {
        Self {
            coords,
            level_graph,
            use_weights,
            optimal_distance,
        }
    }
}

/// Parameters passed to [`YifanHuStepKernels::apply_level_step`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy)]
pub struct YifanHuLevelStepParams<'a> {
    /// Net force buffer for the active level (`ln` active nodes).
    pub forces: ForceBufferRef<'a>,
    /// Optimal pairwise distance $K_\ell$ at the active level.
    pub optimal_distance: f64,
    /// Adaptive cooling/expansion step ratio.
    pub step_ratio: f64,
    /// Current iteration index within the active level.
    pub level_iter: usize,
}

impl<'a> YifanHuLevelStepParams<'a> {
    /// Creates a new [`YifanHuLevelStepParams`].
    #[inline]
    pub fn new(
        forces: ForceBufferRef<'a>,
        optimal_distance: f64,
        step_ratio: f64,
        level_iter: usize,
    ) -> Self {
        Self {
            forces,
            optimal_distance,
            step_ratio,
            level_iter,
        }
    }
}

/// Outcome returned by [`YifanHuStepKernels::apply_level_step`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy)]
pub struct YifanHuLevelStepOutcome {
    /// Maximum Euclidean displacement applied at the active level.
    pub max_displacement: f64,
    /// Maximum force magnitude observed at the active level.
    pub max_force: f64,
}

impl YifanHuLevelStepOutcome {
    /// Creates a new [`YifanHuLevelStepOutcome`].
    #[inline]
    pub fn new(max_displacement: f64, max_force: f64) -> Self {
        Self {
            max_displacement,
            max_force,
        }
    }
}

/// Open attraction and adaptive-step update kernel trait for multilevel
/// [`YifanHuSolver`](super::YifanHuSolver).
pub trait YifanHuStepKernels<L: LayoutStorage + ?Sized> {
    /// Kernel-owned scratch state.
    type State: fmt::Debug;

    /// Validates kernel configuration before constructing a solver.
    fn validate(&self) -> CoreResult<()>;

    /// Initializes kernel-specific scratch state for `num_nodes` finest-level vertices.
    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State>;

    /// Accumulates active-level spring attraction forces into `forces`.
    fn compute_level_attraction(
        &self,
        state: &mut Self::State,
        params: &YifanHuAttractionParams<'_>,
        forces: ForceBufferMut<'_>,
    ) -> CoreResult<()>;

    /// Updates adaptive step length, energy state, and active-level coordinates.
    #[allow(clippy::too_many_arguments)]
    fn apply_level_step(
        &self,
        state: &mut Self::State,
        active_coords: ForceBufferMut<'_>,
        prev_energy: &mut f64,
        level_progress: &mut usize,
        level_step_len: &mut f64,
        params: &YifanHuLevelStepParams<'_>,
    ) -> CoreResult<YifanHuLevelStepOutcome>;
}

/// Scratch state for [`BasicYifanHuKernels`].
#[derive(Debug, Clone, Default)]
pub struct BasicYifanHuKernelsState {
    pub(super) dir_buf: Vec<f64>,
}

/// Default pure-Rust Yifan Hu level attraction and adaptive-step update kernels.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct BasicYifanHuKernels;

impl BasicYifanHuKernels {
    /// Creates a new [`BasicYifanHuKernels`].
    #[inline]
    pub fn new() -> Self {
        Self
    }
}

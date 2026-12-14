use egraph_core::{CoreResult, Graph, Layout2d, Scalar};
use egraph_spatial_trees::StaticKdTree;

use super::config::SpatialRefinerConfig;
use super::stats::SpatialRefinerRoundStats;

/// Borrowed per-round topology, spatial index, and scaling inputs passed to
/// [`SpatialIntruderBackend::run_round`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct SpatialRefinerRoundParams<'a> {
    /// Zero-based outer refinement round index (`0, 1, ...`).
    pub round: usize,
    /// Active refiner configuration.
    pub config: &'a SpatialRefinerConfig,
    /// Static 2D KD-tree built over `coords_f64` at the start of the round.
    pub tree: &'a StaticKdTree<2, f64>,
    /// Current `f64` 2D vertex coordinates (`len == num_nodes`).
    pub coords_f64: &'a [[f64; 2]],
    /// Canonical undirected 1-hop source vertex indices (`u < v`).
    pub u1: &'a [u32],
    /// Canonical undirected 1-hop target vertex indices (`u < v`).
    pub v1: &'a [u32],
    /// Canonical undirected 1-hop adjacency graph.
    pub adj1: &'a Graph<()>,
    /// Per-vertex degree in `adj1` (`len == num_nodes`).
    pub deg: &'a [usize],
    /// Intermediate bridge vertex degree threshold (`usize::MAX` when unbounded).
    pub non_hub_thresh: usize,
    /// Optional precomputed non-hub 2-hop adjacency graph (present for `ExactNonHubCsr`).
    pub adj2: Option<&'a Graph<()>>,
    /// Sampled 2-hop hub fallback source vertex indices (`u < v`).
    pub u2_hub: &'a [u32],
    /// Sampled 2-hop hub fallback target vertex indices (`u < v`).
    pub v2_hub: &'a [u32],
    /// Per-vertex baseline $k_u$ neighborhood cap (`len == num_nodes`).
    pub k_arr: &'a [usize],
    /// Effective spatial $k$-NN cap for this round (`k_cap.min(num_nodes - 1)`).
    pub k_eff_round: usize,
    /// Initial layout scale (median 1-hop edge length, or coordinate std fallback).
    pub initial_scale: f64,
    /// Minimum positive target distance floor derived from `initial_scale`.
    pub d_floor: f64,
}

impl<'a> SpatialRefinerRoundParams<'a> {
    /// Returns the effective spatial $k$-NN neighborhood size $k_u$ for vertex `u`.
    #[inline]
    pub fn row_k(&self, u: usize) -> usize {
        self.k_arr[u].min(self.k_eff_round)
    }
}

/// Open backend trait for [`SpatialIntruderRefiner`](super::SpatialIntruderRefiner) round execution.
///
/// Implementations execute one outer active-set spatial $k$-NN detection and bounded-scale
/// `SgdSolver` refinement round over `StaticKdTree`, `SpatialRefinerConfig`, and `Layout2d<S>`,
/// returning [`SpatialRefinerRoundStats`].
pub trait SpatialIntruderBackend<S: Scalar> {
    /// Backend-owned per-refiner mutable scratch state.
    type State;

    /// Validates backend configuration fail-fast before constructing a refiner.
    fn validate(&self) -> CoreResult<()>;

    /// Initializes backend-specific scratch state for `num_nodes` vertices.
    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State>;

    /// Executes one outer active-set spatial intruder refinement round in place on `layout`.
    fn run_round(
        &self,
        state: &mut Self::State,
        params: &SpatialRefinerRoundParams<'_>,
        layout: &mut Layout2d<S>,
    ) -> CoreResult<SpatialRefinerRoundStats>;
}

/// Default single-threaded pure-Rust backend for
/// [`SpatialIntruderRefiner`](super::SpatialIntruderRefiner).
///
/// Uses `StaticKdTree` active-set $k$-NN probing, 3-tier pair extraction into [`SgdPairBuffer`],
/// and bounded-scale [`SgdSolver`] execution.
///
/// [`SgdPairBuffer`]: egraph_layout_sgd::SgdPairBuffer
/// [`SgdSolver`]: egraph_layout_sgd::SgdSolver
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BasicSpatialIntruderBackend;

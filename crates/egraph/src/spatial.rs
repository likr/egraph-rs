//! Single-threaded spatial acceleration structures, density-field FFTs, and crossing detectors.

pub use egraph_spatial_crossings::{
    CrossingPair, CrossingSummary, SweepLineCrossings, TorusCrossing, TorusLayoutView, TorusView,
    crossing_edges_hyperbolic, crossing_edges_spherical, hyperbolic_crossing_number,
    sampled_crossing_number, sampled_crossing_number_edges, spherical_crossing_number,
    torus_crossing_edges, torus_crossing_edges_from_edges, torus_crossing_number,
    torus_edge_segments, torus_layout_edge_segments,
};
pub use egraph_spatial_fft::{
    Complex32, Complex64, DensityFieldKernel, EntropyKernel, Fft2dEngine, Fft2dWorkspace,
    Fft2dWorkspaceF32, FieldRepulsionKernel, FitField2d, FitFieldConfig, FitFieldEvaluator,
    FitFieldOutput, FitFieldStats, GridOriginPhasePolicy, IbFft2d, IbFftConfig, IbFftGridPolicy,
    IbFftGridSpec, InterpolationOrder, KernelCompensationPolicy, KernelSofteningPolicy,
    R2cFft2dEngine, R2cFft2dWorkspaceF32, ScreenedPoissonConfig, ScreenedPoissonEvaluator,
    ScreenedPoissonField2d, ScreenedPoissonOutput, ScreenedPoissonStats, SmoothFft2dWorkspace,
    SmoothFft2dWorkspaceF32, SmoothR2cFft2dWorkspaceF32, is_smooth_235,
    min_softening_sq_for_curvature_compensation, next_smooth_235,
    validate_curvature_compensation_for_virial,
};
pub use egraph_spatial_trees::{
    ArenaOctree3d, ArenaQuadtree2d, Delaunay2d, DynamicKdTree, KdQueryScratch,
    NearestNeighborIndex, Rect2d, RectangleOverlapSweep, SpatialIndex, StaticKdTree,
    squarified_treemap,
};

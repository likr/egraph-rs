from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import numpy.typing as npt

from ._core_core import Graph, Layout2d, Layout3d, LayoutNd
from ._core_manifold import ManifoldLayout2d
from ._core_metrics_report import (
    CrossingSummary,
    LayoutDegeneracy,
    MetricReport,
    MinimumAngleSummary,
    StressEvaluation,
)
from ._core_types import (
    CrossingPairDict,
    MetricTarget as MetricTarget,
    RtaWeighting,
    TorusCrossingDict,
    _EdgeArrayLike,
    _IndexArrayLike,
    _MatrixArrayLike,
    _WeightArrayLike,
)

_AnyLayout = Layout2d | Layout3d | LayoutNd | ManifoldLayout2d

__all__ = [
    "MetricTarget",
    "all_pairs_bfs",
    "angular_resolution",
    "aspect_ratio",
    "bfs_single_source",
    "crossing_angle",
    "crossing_angle_from_pairs",
    "crossing_edges",
    "crossing_edges_torus",
    "crossing_number",
    "crossing_number_from_pairs",
    "crossing_summary",
    "crosslessness",
    "crosslessness_from_count",
    "degree_constrained_gabriel_graph_edges",
    "degree_constrained_gabriel_graph_preservation",
    "degree_constrained_relative_neighborhood_edges",
    "degree_constrained_relative_neighborhood_preservation",
    "degree_gabriel_graph_edges",
    "degree_gabriel_graph_preservation",
    "degree_relative_neighborhood_edges",
    "degree_relative_neighborhood_preservation",
    "edge_angle",
    "evaluate_metrics",
    "gabriel_graph_edges",
    "gabriel_graph_preservation",
    "gabriel_graph_property",
    "geodesic_distortion",
    "ideal_edge_lengths",
    "ideal_edge_lengths_from_distances",
    "ideal_edge_lengths_scaled",
    "ideal_edge_lengths_with_unit",
    "layout_degeneracy",
    "max_crossing_pairs",
    "minimum_angle",
    "minimum_angle_summary",
    "neighborhood_preservation_1hop",
    "neighborhood_preservation_1hop_macro",
    "neighborhood_preservation_2hop",
    "node_resolution",
    "prism_distortion",
    "prism_distortion_with_edges",
    "relative_neighborhood_edges",
    "relative_neighborhood_preservation",
    "sampled_crossing_number",
    "sampled_crosslessness",
    "sampled_degree_relative_neighborhood_preservation",
    "sampled_np1",
    "sampled_np1_macro",
    "sampled_np2",
    "sampled_scale_normalized_stress",
    "sampled_scale_normalized_stress_detail",
    "scale_normalized_stress",
    "scale_normalized_stress_detail",
    "scale_normalized_stress_from_distances",
    "scale_normalized_stress_from_distances_detail",
    "scale_normalized_stress_from_pairs",
    "sweep_crossing_angle",
    "sweep_crossing_number",
    "torus_crossing_number",
]

def all_pairs_bfs(
    graph: Graph, unit_edge_length: float = 1.0
) -> npt.NDArray[np.float64]: ...

def angular_resolution(graph: Graph, layout: Layout2d) -> float: ...

def aspect_ratio(layout: Layout2d) -> float: ...

def bfs_single_source(
    graph: Graph, source: int, unit_edge_length: float = 1.0
) -> npt.NDArray[np.float64]: ...

def crossing_angle(graph: Graph, layout: Layout2d) -> float: ...

def crossing_angle_from_pairs(pairs: Iterable[Mapping[str, Any]]) -> float: ...

def crossing_edges(graph: Graph, layout: Layout2d) -> list[CrossingPairDict]: ...

def crossing_edges_torus(
    graph: Graph, layout: Layout2d | ManifoldLayout2d
) -> list[TorusCrossingDict]: ...

def crossing_number(graph: Graph, layout: Layout2d) -> float: ...

def crossing_number_from_pairs(pairs: Iterable[Mapping[str, Any]]) -> float: ...

def crossing_summary(graph: Graph, layout: Layout2d) -> CrossingSummary: ...

def crosslessness(graph: Graph, layout: Layout2d) -> float: ...

def crosslessness_from_count(graph: Graph, crossings: float) -> float: ...

def max_crossing_pairs(graph: Graph) -> int: ...

def degree_gabriel_graph_edges(
    graph: Graph, layout: _AnyLayout, *, proximity_num_sectors: int = 16
) -> npt.NDArray[np.uint32]: ...

def degree_gabriel_graph_preservation(
    graph: Graph, layout: _AnyLayout, *, proximity_num_sectors: int = 16
) -> float: ...

def degree_relative_neighborhood_edges(
    graph: Graph, layout: _AnyLayout, *, proximity_num_sectors: int = 16
) -> npt.NDArray[np.uint32]: ...

def degree_relative_neighborhood_preservation(
    graph: Graph, layout: _AnyLayout, *, proximity_num_sectors: int = 16
) -> float: ...

def degree_constrained_gabriel_graph_edges(
    graph: Graph, layout: _AnyLayout, *, proximity_num_sectors: int = 16
) -> npt.NDArray[np.uint32]: ...

def degree_constrained_gabriel_graph_preservation(
    graph: Graph, layout: _AnyLayout, *, proximity_num_sectors: int = 16
) -> float: ...

def degree_constrained_relative_neighborhood_edges(
    graph: Graph, layout: _AnyLayout, *, proximity_num_sectors: int = 16
) -> npt.NDArray[np.uint32]: ...

def degree_constrained_relative_neighborhood_preservation(
    graph: Graph, layout: _AnyLayout, *, proximity_num_sectors: int = 16
) -> float: ...

def edge_angle(x1: float, y1: float, x2: float, y2: float) -> float | None: ...

def evaluate_metrics(
    graph: Graph,
    layout: _AnyLayout,
    targets: Iterable[MetricTarget],
    *,
    num_pivots: int = 64,
    num_samples: int = 4096,
    np_num_samples: int | None = None,
    seed: int = 42,
    ideal_edge_length: float = 1.0,
    labels: _IndexArrayLike | None = None,
    num_landmarks: int = 64,
    num_triplets: int = 1000000,
    min_degree: int = 2,
    rta_weighting: RtaWeighting | None = None,
    patch_radius: int = 8,
    canvas_size: int = 2048,
    pad_frac: float = 0.04,
    g_max: int = 128,
    sigma_cells: float = 0.85,
    kappa: float = 10.0,
    tau_frac: float = 0.18,
    boundary_r95: float = 2.0,
    stevens_gamma: float = 1.0,
    max_grid_bins: int = 1024,
    coh_dominance_min: float = 0.3,
    node_weights: _WeightArrayLike | None = None,
    cluster_weights: _WeightArrayLike | None = None,
    original_layout: Layout2d | None = None,
    sprawlter_half_widths: _WeightArrayLike | None = None,
    sprawlter_half_heights: _WeightArrayLike | None = None,
    sepme_knng_k: int = 2,
    neighborhood_hit_k: int = 7,
    dc_grid_size: int = 20,
    cdm_grid_size: int = 64,
    cdm_bandwidth: float | None = None,
    num_bins: int = 100,
    gong_gamma: float = 0.35,
    kmeans_n_init: int = 5,
    kmeans_max_iterations: int = 100,
    sprawlter_node_radius: float = 1.0,
    proximity_num_sectors: int = 16,
    distance_symmetry_tol: float = 1e-9,
) -> MetricReport: ...

def gabriel_graph_edges(layout: _AnyLayout) -> npt.NDArray[np.uint32]: ...

def gabriel_graph_preservation(
    graph: Graph, layout: _AnyLayout, *, proximity_num_sectors: int = 16
) -> float: ...

def gabriel_graph_property(graph: Graph, layout: _AnyLayout) -> float: ...

def geodesic_distortion(graph: Graph, layout: ManifoldLayout2d) -> float: ...

def ideal_edge_lengths(graph: Graph, layout: _AnyLayout) -> float: ...

def ideal_edge_lengths_with_unit(
    graph: Graph, layout: _AnyLayout, unit_edge_length: float = 1.0
) -> float: ...

def ideal_edge_lengths_scaled(
    graph: Graph, layout: _AnyLayout, unit_edge_length: float = 1.0
) -> float: ...

def ideal_edge_lengths_from_distances(
    graph: Graph, layout: _AnyLayout, distances: _MatrixArrayLike
) -> float: ...

def layout_degeneracy(graph: Graph, layout: _AnyLayout) -> LayoutDegeneracy: ...

def minimum_angle(graph: Graph, layout: Layout2d) -> float: ...

def minimum_angle_summary(graph: Graph, layout: Layout2d) -> MinimumAngleSummary: ...

def neighborhood_preservation_1hop(
    graph: Graph, layout: _AnyLayout
) -> float: ...

def neighborhood_preservation_1hop_macro(
    graph: Graph, layout: _AnyLayout
) -> float: ...

def neighborhood_preservation_2hop(
    graph: Graph, layout: _AnyLayout
) -> float: ...

def node_resolution(layout: _AnyLayout) -> float: ...

def prism_distortion(
    original_layout: Layout2d, adjusted_layout: Layout2d
) -> tuple[float, float]: ...

def prism_distortion_with_edges(
    original_layout: Layout2d,
    adjusted_layout: Layout2d,
    edges: _EdgeArrayLike,
) -> tuple[float, float]: ...

def relative_neighborhood_edges(layout: _AnyLayout) -> npt.NDArray[np.uint32]: ...

def relative_neighborhood_preservation(
    graph: Graph, layout: _AnyLayout, *, proximity_num_sectors: int = 16
) -> float: ...

def sampled_crossing_number(
    graph: Graph,
    layout: Layout2d,
    *,
    num_samples: int = 4096,
    seed: int = 42,
) -> float: ...

def sampled_crosslessness(
    graph: Graph,
    layout: Layout2d,
    *,
    num_samples: int = 4096,
    seed: int = 42,
) -> float: ...

def sampled_degree_relative_neighborhood_preservation(
    graph: Graph,
    layout: _AnyLayout,
    *,
    num_samples: int = 4096,
    seed: int = 42,
    proximity_num_sectors: int = 16,
) -> float: ...

def sampled_np1(
    graph: Graph,
    layout: _AnyLayout,
    *,
    num_samples: int = 4096,
    seed: int = 42,
) -> float: ...

def sampled_np1_macro(
    graph: Graph,
    layout: _AnyLayout,
    *,
    num_samples: int = 4096,
    seed: int = 42,
) -> float: ...

def sampled_np2(
    graph: Graph,
    layout: _AnyLayout,
    *,
    num_samples: int = 4096,
    seed: int = 42,
) -> float: ...

def sampled_scale_normalized_stress(
    graph: Graph,
    layout: _AnyLayout,
    *,
    num_pivots: int = 64,
    seed: int = 42,
) -> float: ...

def sampled_scale_normalized_stress_detail(
    graph: Graph,
    layout: _AnyLayout,
    *,
    num_pivots: int = 64,
    seed: int = 42,
) -> StressEvaluation: ...

def scale_normalized_stress(graph: Graph, layout: _AnyLayout) -> float: ...

def scale_normalized_stress_detail(
    graph: Graph, layout: _AnyLayout
) -> StressEvaluation: ...

def scale_normalized_stress_from_distances(
    layout: _AnyLayout,
    distances: _MatrixArrayLike,
    weights: _MatrixArrayLike | None = None,
    *,
    distance_symmetry_tol: float = 1e-9,
) -> float: ...

def scale_normalized_stress_from_distances_detail(
    layout: _AnyLayout,
    distances: _MatrixArrayLike,
    weights: _MatrixArrayLike | None = None,
    *,
    distance_symmetry_tol: float = 1e-9,
) -> StressEvaluation: ...

def scale_normalized_stress_from_pairs(
    layout: _AnyLayout,
    pairs: _MatrixArrayLike | Sequence[tuple[int, int, float, float]],
) -> StressEvaluation: ...

def sweep_crossing_angle(graph: Graph, layout: Layout2d) -> float: ...

def sweep_crossing_number(graph: Graph, layout: Layout2d) -> float: ...

def torus_crossing_number(
    graph: Graph, layout: Layout2d | ManifoldLayout2d
) -> float: ...

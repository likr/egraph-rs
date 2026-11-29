from __future__ import annotations

from typing import Any, Mapping, final

import numpy as np
import numpy.typing as npt

from ._core_core import Graph, EdgePolylines, Layout2d, Layout3d, LayoutNd
from ._core_manifold import ManifoldLayout2d
from ._core_types import (
    Dtype as Dtype,
    ForceBackend as ForceBackend,
    FrBackend as FrBackend,
    InterpolationOrder as InterpolationOrder,
    LinLogRepulsion as LinLogRepulsion,
    SelLayoutBackend as SelLayoutBackend,
    SelWeightMapping as SelWeightMapping,
    SolverStatus as SolverStatus,
    TargetKind as TargetKind,
    _DtypeLike,
    _WeightArrayLike,
)

_EuclidLayout = Layout2d | Layout3d | LayoutNd
_AnyLayout = Layout2d | Layout3d | LayoutNd | ManifoldLayout2d

__all__ = [
    "Dtype",
    "FdebSolver",
    "ForceAtlas2Solver",
    "ForceBackend",
    "FrBackend",
    "FruchtermanReingoldSolver",
    "GemSolver",
    "InterpolationOrder",
    "LinLogRepulsion",
    "LinLogSolver",
    "SelLayoutBackend",
    "SelLayoutSolver",
    "SelWeightMapping",
    "SolverStatus",
    "TargetKind",
    "YifanHuSolver",
]

@final
class FdebSolver:
    def __new__(
        cls,
        polylines: EdgePolylines,
        *,
        cycles: int = 6,
        s0: float = 0.1,
        steps_per_cycle: int = 90,
        s_step: float = 0.5,
        i_step: float = 0.6666666666666666,
        spring_k: float = 0.1,
        minimum_edge_compatibility: float = 0.6,
        min_edge_len: float = 1e-12,
        min_seg_dist: float = 1e-12,
        max_spring_alpha_kp: float = 0.45,
    ) -> FdebSolver: ...
    def validate_target(self, polylines: EdgePolylines) -> None: ...
    def step(self, polylines: EdgePolylines) -> SolverStatus: ...
    def run_steps(self, polylines: EdgePolylines, steps: int) -> SolverStatus: ...
    def run(self, polylines: EdgePolylines) -> SolverStatus: ...
    @property
    def target(self) -> TargetKind: ...
    @property
    def status(self) -> SolverStatus: ...
    @property
    def iteration(self) -> int: ...
    @property
    def total_iterations(self) -> int | None: ...
    @property
    def is_finished(self) -> bool: ...
    @property
    def num_edges(self) -> int: ...
    @property
    def point_dims(self) -> int: ...
    @property
    def current_cycle(self) -> int: ...
    @property
    def pts_per_edge(self) -> int: ...
    @property
    def dtype(self) -> Dtype: ...
    def __repr__(self) -> str: ...

@final
class ForceAtlas2Solver:
    def __new__(
        cls,
        graph: Graph,
        *,
        target: TargetKind | None = None,
        backend: ForceBackend | None = None,
        iterations: int = 200,
        theta: float = 1.2,
        use_barnes_hut: bool | None = None,
        linlog_mode: bool = False,
        strong_gravity: bool = False,
        gravity: float = 1.0,
        scaling_ratio: float = 2.0,
        edge_weight_influence: float = 1.0,
        outbound_attraction_distribution: bool = False,
        jitter_tolerance: float = 1.0,
        max_displacement: float | None = None,
        prevent_overlap: bool = False,
        default_node_radius: float = 1.0,
        node_radii: _WeightArrayLike | None = None,
        default_max_displacement_base: float = 50.0,
        coulomb_eps_sq: float = 1e-6,
        min_speed: float = 1e-4,
        overlap_dprime_min: float = 1e-6,
        overlap_repulsion_k: float = 100.0,
        overlap_quadtree_max_depth: int = 32,
        overlap_quadtree_coincident_sq: float = 1e-12,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> ForceAtlas2Solver: ...
    def step(self, layout: _EuclidLayout) -> SolverStatus: ...
    def run_steps(self, layout: _EuclidLayout, steps: int) -> SolverStatus: ...
    def run(self, layout: _EuclidLayout) -> SolverStatus: ...
    @property
    def target(self) -> TargetKind: ...
    @property
    def status(self) -> SolverStatus: ...
    @property
    def iteration(self) -> int: ...
    @property
    def total_iterations(self) -> int | None: ...
    @property
    def is_finished(self) -> bool: ...
    @property
    def num_nodes(self) -> int: ...
    @property
    def theta(self) -> float: ...
    @property
    def use_barnes_hut(self) -> bool: ...
    @property
    def linlog_mode(self) -> bool: ...
    @property
    def strong_gravity(self) -> bool: ...
    @property
    def gravity(self) -> float: ...
    @property
    def scaling_ratio(self) -> float: ...
    @property
    def edge_weight_influence(self) -> float: ...
    @property
    def outbound_attraction_distribution(self) -> bool: ...
    @property
    def jitter_tolerance(self) -> float: ...
    @property
    def max_displacement(self) -> float | None: ...
    @property
    def prevent_overlap(self) -> bool: ...
    @property
    def default_node_radius(self) -> float: ...
    @property
    def node_radii(self) -> npt.NDArray[np.float64]: ...
    @property
    def seed(self) -> int: ...
    @property
    def dtype(self) -> Dtype: ...
    def __repr__(self) -> str: ...

@final
class FruchtermanReingoldSolver:
    def __new__(
        cls,
        graph: Graph,
        *,
        target: TargetKind | None = None,
        backend: FrBackend | None = None,
        iterations: int = 200,
        k: float | None = None,
        area: float | None = None,
        initial_temperature: float | None = None,
        gravity: float = 0.0,
        theta: float = 1.2,
        coincident_dist_sq: float = 1e-24,
        coincident_perturb_dist: float = 1e-6,
        bh_eps_sq: float = 1e-12,
        gravity_anchor_limit: int = 16,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> FruchtermanReingoldSolver: ...
    def step(self, layout: _AnyLayout) -> SolverStatus: ...
    def run_steps(self, layout: _AnyLayout, steps: int) -> SolverStatus: ...
    def run(self, layout: _AnyLayout) -> SolverStatus: ...
    @property
    def target(self) -> TargetKind: ...
    @property
    def status(self) -> SolverStatus: ...
    @property
    def iteration(self) -> int: ...
    @property
    def total_iterations(self) -> int | None: ...
    @property
    def is_finished(self) -> bool: ...
    @property
    def num_nodes(self) -> int: ...
    @property
    def optimal_distance(self) -> float: ...
    @property
    def current_temperature(self) -> float: ...
    @property
    def dtype(self) -> Dtype: ...
    def __repr__(self) -> str: ...

@final
class GemSolver:
    def __new__(
        cls,
        graph: Graph,
        *,
        edge_length: float = 128.0,
        gravity: float = 0.0625,
        t_init: float = 128.0,
        t_max: float = 256.0,
        t_min: float = 3.0,
        max_iterations: int | None = None,
        oscillation_angle: float = 3.141592653589793,
        rotation_angle: float = 1.0471975511965976,
        oscillation_sensitivity: float = 0.3333333333333333,
        rotation_sensitivity: float | None = None,
        perturbation: float = 32.0,
        min_dist_sq: float = 1e-12,
        min_norm: float = 1e-18,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> GemSolver: ...
    def step(self, layout: Layout2d) -> SolverStatus: ...
    def run_steps(self, layout: Layout2d, steps: int) -> SolverStatus: ...
    def run(self, layout: Layout2d) -> SolverStatus: ...
    @property
    def status(self) -> SolverStatus: ...
    @property
    def iteration(self) -> int: ...
    @property
    def total_iterations(self) -> int | None: ...
    @property
    def is_finished(self) -> bool: ...
    @property
    def num_nodes(self) -> int: ...
    @property
    def dtype(self) -> Dtype: ...
    def __repr__(self) -> str: ...

@final
class LinLogSolver:
    def __new__(
        cls,
        graph: Graph,
        *,
        target: TargetKind | None = None,
        backend: ForceBackend | None = None,
        iterations: int = 200,
        repulsion_model: LinLogRepulsion | None = None,
        attraction_exponent: float = 0.0,
        repulsion_exponent: float = -1.0,
        theta: float = 1.2,
        use_barnes_hut: bool | None = None,
        gravity: float = 0.01,
        edge_weight_influence: float = 1.0,
        max_displacement: float | None = None,
        isolated_node_mass: float = 1e-3,
        default_max_displacement_base: float = 50.0,
        coulomb_eps_sq: float = 1e-6,
        min_speed: float = 1e-4,
        max_speed: float = 10.0,
        quadtree_max_depth: int = 32,
        quadtree_coincident_dist_sq: float = 1e-12,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> LinLogSolver: ...
    def step(self, layout: _EuclidLayout) -> SolverStatus: ...
    def run_steps(self, layout: _EuclidLayout, steps: int) -> SolverStatus: ...
    def run(self, layout: _EuclidLayout) -> SolverStatus: ...
    def energy(self, layout: _EuclidLayout) -> float: ...
    @property
    def target(self) -> TargetKind: ...
    @property
    def status(self) -> SolverStatus: ...
    @property
    def iteration(self) -> int: ...
    @property
    def total_iterations(self) -> int | None: ...
    @property
    def is_finished(self) -> bool: ...
    @property
    def num_nodes(self) -> int: ...
    @property
    def max_displacement(self) -> float | None: ...
    @property
    def dtype(self) -> Dtype: ...
    def __repr__(self) -> str: ...

@final
class SelLayoutSolver:
    def __new__(
        cls,
        graph: Graph,
        *,
        tree_depth: int = 5,
        pq_max_pops: int = 10,
        mapping: SelWeightMapping | None = None,
        layout_backend: SelLayoutBackend | None = None,
        iterations: int = 200,
        unassigned_entropy_sentinel: float = 100.0,
        seed: int = 42,
        fr_config: Mapping[str, Any] | None = None,
        t_fdp_config: Mapping[str, Any] | None = None,
        dtype: _DtypeLike | None = None,
    ) -> SelLayoutSolver: ...
    def step(self, layout: Layout2d) -> SolverStatus: ...
    def run_steps(self, layout: Layout2d, steps: int) -> SolverStatus: ...
    def run(self, layout: Layout2d) -> SolverStatus: ...
    def modulated_weights(self) -> npt.NDArray[np.float64]: ...
    @property
    def se_target(self) -> float: ...
    @property
    def status(self) -> SolverStatus: ...
    @property
    def iteration(self) -> int: ...
    @property
    def total_iterations(self) -> int | None: ...
    @property
    def is_finished(self) -> bool: ...
    @property
    def num_nodes(self) -> int: ...
    @property
    def dtype(self) -> Dtype: ...
    def __repr__(self) -> str: ...

@final
class YifanHuSolver:
    def __new__(
        cls,
        graph: Graph,
        *,
        target: TargetKind | None = None,
        backend: ForceBackend | None = None,
        max_iterations_per_level: int = 200,
        step_size: float = 1.0,
        step_ratio: float = 0.9,
        relative_strength: float = 0.2,
        optimal_distance: float | None = None,
        theta: float = 1.2,
        min_coarsen_size: int = 30,
        min_coarsen_ratio: float = 0.75,
        convergence_tolerance: float = 1e-4,
        max_coarsen_levels: int = 64,
        prolongation_jitter_factor: float = 0.05,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> YifanHuSolver: ...
    def step(self, layout: _EuclidLayout) -> SolverStatus: ...
    def run_steps(self, layout: _EuclidLayout, steps: int) -> SolverStatus: ...
    def run(self, layout: _EuclidLayout) -> SolverStatus: ...
    @property
    def target(self) -> TargetKind: ...
    @property
    def status(self) -> SolverStatus: ...
    @property
    def iteration(self) -> int: ...
    @property
    def total_iterations(self) -> int | None: ...
    @property
    def is_finished(self) -> bool: ...
    @property
    def num_nodes(self) -> int: ...
    @property
    def num_levels(self) -> int: ...
    @property
    def current_level(self) -> int: ...
    @property
    def optimal_distance(self) -> float: ...
    @property
    def max_iterations_per_level(self) -> int: ...
    @property
    def step_size(self) -> float: ...
    @property
    def step_ratio(self) -> float: ...
    @property
    def relative_strength(self) -> float: ...
    @property
    def theta(self) -> float: ...
    @property
    def min_coarsen_size(self) -> int: ...
    @property
    def min_coarsen_ratio(self) -> float: ...
    @property
    def convergence_tolerance(self) -> float: ...
    @property
    def seed(self) -> int: ...
    @property
    def dtype(self) -> Dtype: ...
    def __repr__(self) -> str: ...

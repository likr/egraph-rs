from __future__ import annotations

from typing import Sequence, final

from ._core_core import Graph, Layout2d, Layout3d, LayoutNd
from ._core_manifold import ManifoldLayout2d
from ._core_neighborhood import DogVaradhanLandmarks
from ._core_solvers_sgd_variants import (
    DogVaradhanStats as DogVaradhanStats,
    DrGraphSolver as DrGraphSolver,
    GraphCneSolver as GraphCneSolver,
    LargeVisSolver as LargeVisSolver,
    PacmapGraphSolver as PacmapGraphSolver,
    Sgd2Solver as Sgd2Solver,
    SnapTFdpSolver as SnapTFdpSolver,
    SparseBarrierStats as SparseBarrierStats,
)
from ._core_types import (
    BarrierSymmetry as BarrierSymmetry,
    Dtype as Dtype,
    GraphCneObjective as GraphCneObjective,
    OrtmannPivotStrategy as OrtmannPivotStrategy,
    SgdScheduleKind as SgdScheduleKind,
    SolverStatus as SolverStatus,
    TargetKind as TargetKind,
    _DtypeLike,
    _IndexArrayLike,
    _MatrixArrayLike,
    _WeightArrayLike,
)

_AnyLayout = Layout2d | Layout3d | LayoutNd | ManifoldLayout2d

__all__ = [
    "BarrierSymmetry",
    "DogVaradhanStats",
    "DrGraphSolver",
    "Dtype",
    "GraphCneObjective",
    "GraphCneSolver",
    "LargeVisSolver",
    "OrtmannPivotStrategy",
    "PacmapGraphSolver",
    "Sgd2Solver",
    "SgdScheduleKind",
    "SgdSolver",
    "SnapTFdpSolver",
    "SolverStatus",
    "SparseBarrierStats",
    "TargetKind",
]

@final
class SgdSolver:
    def __new__(
        cls,
        graph: Graph,
        *,
        target: TargetKind | None = None,
        iterations: int = 60,
        eps: float = 0.01,
        schedule: SgdScheduleKind | None = None,
        step_scale: float = 1.0,
        max_mu: float | None = None,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> SgdSolver: ...
    @staticmethod
    def from_pairs(
        num_nodes: int,
        src: _IndexArrayLike,
        tgt: _IndexArrayLike,
        dij: _WeightArrayLike,
        *,
        dji: _WeightArrayLike | None = None,
        wij: _WeightArrayLike | None = None,
        wji: _WeightArrayLike | None = None,
        target: TargetKind | None = None,
        iterations: int = 60,
        eps: float = 0.01,
        schedule: SgdScheduleKind | None = None,
        step_scale: float = 1.0,
        max_mu: float | None = None,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> SgdSolver: ...
    @staticmethod
    def from_pairs_with_hinges(
        num_nodes: int,
        spring_src: _IndexArrayLike,
        spring_tgt: _IndexArrayLike,
        spring_dij: _WeightArrayLike,
        hinge_src: _IndexArrayLike,
        hinge_tgt: _IndexArrayLike,
        hinge_dij: _WeightArrayLike,
        *,
        spring_dji: _WeightArrayLike | None = None,
        spring_wij: _WeightArrayLike | None = None,
        spring_wji: _WeightArrayLike | None = None,
        hinge_dji: _WeightArrayLike | None = None,
        hinge_wij: _WeightArrayLike | None = None,
        hinge_wji: _WeightArrayLike | None = None,
        target: TargetKind | None = None,
        iterations: int = 60,
        eps: float = 0.01,
        schedule: SgdScheduleKind | None = None,
        step_scale: float = 1.0,
        max_mu: float | None = None,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> SgdSolver: ...
    @staticmethod
    def from_packed_symmetric(
        num_nodes: int,
        src: _IndexArrayLike,
        tgt: _IndexArrayLike,
        dists: _WeightArrayLike,
        weights: _WeightArrayLike,
        is_hinge: Sequence[bool],
        *,
        target: TargetKind | None = None,
        iterations: int = 60,
        eps: float = 0.01,
        schedule: SgdScheduleKind | None = None,
        step_scale: float = 1.0,
        max_mu: float | None = None,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> SgdSolver: ...
    @staticmethod
    def full(
        graph: Graph,
        *,
        target: TargetKind | None = None,
        iterations: int = 60,
        eps: float = 0.01,
        schedule: SgdScheduleKind | None = None,
        step_scale: float = 1.0,
        max_mu: float | None = None,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> SgdSolver: ...
    @staticmethod
    def sparse_barrier_from_landmarks(
        graph: Graph,
        landmarks: DogVaradhanLandmarks,
        pivots: _IndexArrayLike | None = None,
        *,
        target: TargetKind | None = None,
        max_2hop_per_node: int = 32,
        hinge_repulsion: bool = True,
        delta_rel: float = 0.25,
        barrier_sym: BarrierSymmetry | None = None,
        omega_1: float = 1.0,
        omega_2: float = 1.0,
        gamma_non2: float = 1.0,
        ht_repulsion: bool = True,
        min_ratio: float = 0.5,
        eps_dist: float = 1e-6,
        neg_per_node: int | None = None,
        num_pivots: int = 50,
        core_pivots: bool = True,
        degree_weight_beta: float = 0.0,
        iterations: int = 60,
        eps: float = 0.01,
        schedule: SgdScheduleKind | None = None,
        step_scale: float = 1.0,
        max_mu: float | None = None,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> SgdSolver: ...
    @staticmethod
    def sparse_barrier_dog(
        graph: Graph,
        *,
        target: TargetKind | None = None,
        degree: int | None = None,
        num_landmarks: int = 64,
        degree_normalize: bool = True,
        p_exp: float = 0.5,
        eps_psd: float = 1e-4,
        t_coarse: float = 48.0,
        t1: float | None = None,
        t2: float | None = None,
        alpha: float | None = None,
        beta_floor: float | None = None,
        min_degree: int = 2,
        jl_dim: int = 64,
        max_2hop_per_node: int = 32,
        hinge_repulsion: bool = True,
        delta_rel: float = 0.25,
        barrier_sym: BarrierSymmetry | None = None,
        omega_1: float = 1.0,
        omega_2: float = 1.0,
        gamma_non2: float = 1.0,
        ht_repulsion: bool = True,
        min_ratio: float = 0.5,
        eps_dist: float = 1e-6,
        neg_per_node: int | None = None,
        num_pivots: int = 50,
        core_pivots: bool = True,
        degree_weight_beta: float = 0.0,
        iterations: int = 60,
        eps: float = 0.01,
        schedule: SgdScheduleKind | None = None,
        step_scale: float = 1.0,
        max_mu: float | None = None,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> SgdSolver: ...
    @staticmethod
    def streaming_negatives(
        graph: Graph,
        *,
        target: TargetKind | None = None,
        negatives_per_node: int = 5,
        target_distance: float = 2.0,
        weight: float = 0.25,
        hinge_only: bool = True,
        iterations: int = 60,
        eps: float = 0.01,
        schedule: SgdScheduleKind | None = None,
        step_scale: float = 1.0,
        max_mu: float | None = None,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> SgdSolver: ...
    @staticmethod
    def random_pair(
        graph: Graph,
        pairs_per_node: int = 30,
        *,
        target: TargetKind | None = None,
        iterations: int = 60,
        eps: float = 0.01,
        schedule: SgdScheduleKind | None = None,
        step_scale: float = 1.0,
        max_mu: float | None = None,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> SgdSolver: ...
    @staticmethod
    def omega(
        graph: Graph,
        embedding: _MatrixArrayLike | Layout2d | Layout3d | LayoutNd,
        *,
        k: int = 30,
        min_dist: float = 1e-3,
        target: TargetKind | None = None,
        iterations: int = 60,
        eps: float = 0.01,
        schedule: SgdScheduleKind | None = None,
        step_scale: float = 1.0,
        max_mu: float | None = None,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> SgdSolver: ...
    @staticmethod
    def ortmann_sparse_stress(
        graph: Graph,
        *,
        target: TargetKind | None = None,
        num_pivots: int = 100,
        pivot_strategy: OrtmannPivotStrategy | None = None,
        iterations: int = 200,
        eta_max: float | None = None,
        eta_min: float | None = None,
        eps: float = 0.1,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> SgdSolver: ...
    @staticmethod
    def ortmann_sparse_stress_from_pivots(
        graph: Graph,
        pivots: _IndexArrayLike,
        pivot_distances: _MatrixArrayLike | _WeightArrayLike,
        *,
        target: TargetKind | None = None,
        iterations: int = 200,
        eta_max: float | None = None,
        eta_min: float | None = None,
        eps: float = 0.1,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> SgdSolver: ...
    def validate_target(self, layout: _AnyLayout) -> None: ...
    def step(self, layout: _AnyLayout) -> SolverStatus: ...
    def run_steps(self, layout: _AnyLayout, steps: int) -> SolverStatus: ...
    def run(self, layout: _AnyLayout) -> SolverStatus: ...
    def reset_schedule(
        self,
        *,
        iterations: int = 60,
        eps: float = 0.01,
        schedule: SgdScheduleKind | None = None,
        step_scale: float = 1.0,
        max_mu: float | None = None,
        seed: int = 42,
    ) -> None: ...
    def run_schedule_window(
        self,
        layout: _AnyLayout,
        start_iter: int,
        count: int,
    ) -> SolverStatus: ...
    def stats(self) -> SparseBarrierStats | None: ...
    def dog_stats(self) -> DogVaradhanStats | None: ...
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
    def supports_manifold(self) -> bool: ...
    @property
    def num_nodes(self) -> int: ...
    @property
    def num_springs(self) -> int: ...
    @property
    def num_hinges(self) -> int: ...
    @property
    def current_eta(self) -> float: ...
    @property
    def dtype(self) -> Dtype: ...
    def __repr__(self) -> str: ...

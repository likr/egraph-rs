from __future__ import annotations

from typing import Sequence, final

import numpy as np
import numpy.typing as npt

from ._core_core import Graph, Layout2d, Layout3d, LayoutNd
from ._core_manifold import ManifoldLayout2d
from ._core_types import (
    Dtype as Dtype,
    ForceBackend as ForceBackend,
    SfcCurveKind as SfcCurveKind,
    SolverStatus as SolverStatus,
    StressMajorizationBackend as StressMajorizationBackend,
    TargetKind as TargetKind,
    _DtypeLike,
    _MatrixArrayLike,
)

_EuclidLayout = Layout2d | Layout3d | LayoutNd
_AnyLayout = Layout2d | Layout3d | LayoutNd | ManifoldLayout2d

__all__ = [
    "Dtype",
    "ForceBackend",
    "GripSolver",
    "KamadaKawaiSolver",
    "MaxentStressSolver",
    "SfcCurveKind",
    "SfcLayout",
    "SolverStatus",
    "StressMajorizationBackend",
    "StressMajorizationSolver",
    "StressSparsificationPolicy",
    "TargetKind",
]

@final
class GripSolver:
    def __new__(
        cls,
        graph: Graph,
        *,
        rounds_min: int = 5,
        rounds_max: int = 30,
        local_neighborhood_size: int = 20,
        repulsion_scale: float = 0.05,
        edge_length: float = 1.0,
        temp_r: float = 0.15,
        temp_s: float = 3.0,
        min_separation_sq_factor: float = 1e-12,
        coincident_sq_factor: float = 1e-18,
        treemap_padding: float = 0.08,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> GripSolver: ...
    def validate_target(self, layout: Layout2d) -> None: ...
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
    def num_levels(self) -> int: ...
    @property
    def dtype(self) -> Dtype: ...
    def __repr__(self) -> str: ...

@final
class KamadaKawaiSolver:
    def __new__(
        cls,
        graph: Graph,
        *,
        target: TargetKind | None = None,
        eps: float = 0.01,
        max_inner_iters: int = 50,
        max_iterations: int | None = None,
        hessian_det_tol: float = 1e-12,
        min_separation: float = 1e-12,
        max_newton_step: float = 1e6,
        dtype: _DtypeLike | None = None,
    ) -> KamadaKawaiSolver: ...
    @staticmethod
    def from_graph(
        graph: Graph,
        *,
        target: TargetKind | None = None,
        eps: float = 0.01,
        max_inner_iters: int = 50,
        max_iterations: int | None = None,
        hessian_det_tol: float = 1e-12,
        min_separation: float = 1e-12,
        max_newton_step: float = 1e6,
        dtype: _DtypeLike | None = None,
    ) -> KamadaKawaiSolver: ...
    @staticmethod
    def from_distance_matrix(
        distances: _MatrixArrayLike,
        *,
        target: TargetKind | None = None,
        eps: float = 0.01,
        max_inner_iters: int = 50,
        max_iterations: int | None = None,
        hessian_det_tol: float = 1e-12,
        min_separation: float = 1e-12,
        max_newton_step: float = 1e6,
        dtype: _DtypeLike | None = None,
    ) -> KamadaKawaiSolver: ...
    def validate_target(self, layout: _AnyLayout) -> None: ...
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
    def dtype(self) -> Dtype: ...
    def __repr__(self) -> str: ...

@final
class MaxentStressSolver:
    def __new__(
        cls,
        graph: Graph,
        *,
        target: TargetKind | None = None,
        backend: ForceBackend | None = None,
        q: float | None = None,
        alpha_init: float = 1.0,
        alpha_decay: float = 0.3,
        alpha_min: float = 0.008,
        stages: int = 5,
        steps_per_stage: int = 50,
        tol: float = 1e-3,
        cg_tol: float = 0.1,
        cg_max_iters: int = 10,
        theta: float = 1.2,
        use_barnes_hut: bool | None = None,
        eps_sq: float = 1e-6,
        collapsed_span_eps: float = 1e-12,
        min_norm_sq_sum: float = 1e-12,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> MaxentStressSolver: ...
    def validate_target(self, layout: _EuclidLayout) -> None: ...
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
    def current_alpha(self) -> float: ...
    @property
    def effective_q(self) -> float: ...
    @property
    def dtype(self) -> Dtype: ...
    def __repr__(self) -> str: ...

@final
class SfcLayout:
    def __new__(
        cls,
        graph: Graph,
        *,
        curve: SfcCurveKind | None = None,
        scale: float = 100.0,
        resolution_order: int | None = None,
        max_order: int = 15,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> SfcLayout: ...
    def generate(self) -> Layout2d: ...
    def vertex_order(self) -> npt.NDArray[np.uint32]: ...
    @property
    def num_nodes(self) -> int: ...
    @property
    def dtype(self) -> Dtype: ...
    def __repr__(self) -> str: ...

@final
class StressSparsificationPolicy:
    @staticmethod
    def none() -> StressSparsificationPolicy: ...
    @staticmethod
    def pure_resistance(
        epsilon: float = 0.2, *, seed: int = 42
    ) -> StressSparsificationPolicy: ...
    @staticmethod
    def dual_leverage(
        epsilon: float = 0.2, *, seed: int = 42
    ) -> StressSparsificationPolicy: ...
    @property
    def kind(self) -> str: ...
    @property
    def epsilon(self) -> float | None: ...
    @property
    def seed(self) -> int | None: ...
    def __eq__(self, value: object, /) -> bool: ...
    def __ne__(self, value: object, /) -> bool: ...
    def __repr__(self) -> str: ...

@final
class StressMajorizationSolver:
    def __new__(
        cls,
        graph: Graph,
        *,
        target: TargetKind | None = None,
        strategy: StressMajorizationBackend | None = None,
        backend: StressMajorizationBackend | None = None,
        epsilon: float = 1e-4,
        max_iterations: int = 100,
        pcg_tolerance: float = 1e-6,
        pcg_max_iterations: int | None = None,
        min_norm: float = 1e-4,
        backtrack_alphas: Sequence[float] | None = None,
        sparsification: StressSparsificationPolicy | None = None,
        dtype: _DtypeLike | None = None,
    ) -> StressMajorizationSolver: ...
    @staticmethod
    def from_graph(
        graph: Graph,
        *,
        target: TargetKind | None = None,
        strategy: StressMajorizationBackend | None = None,
        backend: StressMajorizationBackend | None = None,
        epsilon: float = 1e-4,
        max_iterations: int = 100,
        pcg_tolerance: float = 1e-6,
        pcg_max_iterations: int | None = None,
        min_norm: float = 1e-4,
        backtrack_alphas: Sequence[float] | None = None,
        sparsification: StressSparsificationPolicy | None = None,
        dtype: _DtypeLike | None = None,
    ) -> StressMajorizationSolver: ...
    @staticmethod
    def from_distance_matrix(
        distances: _MatrixArrayLike,
        *,
        target: TargetKind | None = None,
        strategy: StressMajorizationBackend | None = None,
        backend: StressMajorizationBackend | None = None,
        epsilon: float = 1e-4,
        max_iterations: int = 100,
        pcg_tolerance: float = 1e-6,
        pcg_max_iterations: int | None = None,
        min_norm: float = 1e-4,
        backtrack_alphas: Sequence[float] | None = None,
        sparsification: StressSparsificationPolicy | None = None,
        dtype: _DtypeLike | None = None,
    ) -> StressMajorizationSolver: ...
    def validate_target(self, layout: _AnyLayout) -> None: ...
    def step(self, layout: _AnyLayout) -> SolverStatus: ...
    def run_steps(self, layout: _AnyLayout, steps: int) -> SolverStatus: ...
    def run(self, layout: _AnyLayout) -> SolverStatus: ...
    def compute_stress(self, layout: _AnyLayout) -> float: ...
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
    def last_stress(self) -> float | None: ...
    @property
    def dtype(self) -> Dtype: ...
    def __repr__(self) -> str: ...

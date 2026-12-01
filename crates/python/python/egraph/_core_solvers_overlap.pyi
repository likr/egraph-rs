from __future__ import annotations

from typing import final

from ._core_core import Layout2d
from ._core_types import (
    Dtype as Dtype,
    ForbidVariant as ForbidVariant,
    SolverStatus as SolverStatus,
    _DtypeLike,
    _WeightArrayLike,
)

__all__ = [
    "Dtype",
    "ForbidOverlapRemoval",
    "ForbidVariant",
    "GTreeOverlapRemoval",
    "PfsPrimeOverlapRemoval",
    "PrismOverlapRemoval",
    "SolverStatus",
]

@final
class ForbidOverlapRemoval:
    def __new__(
        cls,
        half_widths: _WeightArrayLike,
        half_heights: _WeightArrayLike,
        *,
        variant: ForbidVariant | None = None,
        max_scale_iters: int = 20,
        sgd_iterations: int = 30,
        sparse_k: int = 30,
        overlap_weight_k: float = 1.0,
        scale_step: float = 0.1,
        padding: float = 0.0,
        min_edge_dist: float = 1e-9,
        min_target_dist: float = 1e-6,
        sgd2_eps: float = 0.01,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> ForbidOverlapRemoval: ...
    @staticmethod
    def from_radii(
        radii: _WeightArrayLike,
        *,
        variant: ForbidVariant | None = None,
        max_scale_iters: int = 20,
        sgd_iterations: int = 30,
        sparse_k: int = 30,
        overlap_weight_k: float = 1.0,
        scale_step: float = 0.1,
        padding: float = 0.0,
        min_edge_dist: float = 1e-9,
        min_target_dist: float = 1e-6,
        sgd2_eps: float = 0.01,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> ForbidOverlapRemoval: ...
    def validate_target(self, layout: Layout2d) -> None: ...
    def step(self, layout: Layout2d) -> SolverStatus: ...
    def run_steps(self, layout: Layout2d, steps: int) -> SolverStatus: ...
    def run(self, layout: Layout2d) -> SolverStatus: ...
    @property
    def last_overlap_count(self) -> int: ...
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
class GTreeOverlapRemoval:
    """GTree proximity-MST node overlap removal solver (``compact_t_max > 1.0`` when set)."""

    def __new__(
        cls,
        half_widths: _WeightArrayLike,
        half_heights: _WeightArrayLike,
        *,
        max_iterations: int = 20,
        padding: float = 0.0,
        compact_t_max: float | None = None,
        min_edge_dist: float = 1e-9,
        max_stage2_final_iters: int = 32,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> GTreeOverlapRemoval: ...
    @staticmethod
    def from_radii(
        radii: _WeightArrayLike,
        *,
        max_iterations: int = 20,
        padding: float = 0.0,
        compact_t_max: float | None = None,
        min_edge_dist: float = 1e-9,
        max_stage2_final_iters: int = 32,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> GTreeOverlapRemoval: ...
    def validate_target(self, layout: Layout2d) -> None: ...
    def step(self, layout: Layout2d) -> SolverStatus: ...
    def run_steps(self, layout: Layout2d, steps: int) -> SolverStatus: ...
    def run(self, layout: Layout2d) -> SolverStatus: ...
    @property
    def last_overlap_count(self) -> int: ...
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
class PfsPrimeOverlapRemoval:
    def __new__(
        cls,
        half_widths: _WeightArrayLike,
        half_heights: _WeightArrayLike,
        *,
        padding: float = 0.0,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> PfsPrimeOverlapRemoval: ...
    @staticmethod
    def from_radii(
        radii: _WeightArrayLike,
        *,
        padding: float = 0.0,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> PfsPrimeOverlapRemoval: ...
    def apply(self, layout: Layout2d) -> None: ...
    @property
    def last_overlap_count(self) -> int: ...
    @property
    def num_nodes(self) -> int: ...
    @property
    def dtype(self) -> Dtype: ...
    def __repr__(self) -> str: ...

@final
class PrismOverlapRemoval:
    def __new__(
        cls,
        half_widths: _WeightArrayLike,
        half_heights: _WeightArrayLike,
        *,
        max_iterations: int = 50,
        max_scale_factor: float = 1.5,
        cg_max_iters: int = 80,
        cg_tolerance: float = 1e-3,
        padding: float = 0.0,
        min_edge_dist: float = 1e-9,
        min_weight_dist: float = 1e-6,
        inner_majorization_iters: int = 1,
        overlap_weight_boost: float = 16.0,
        ssor_omega: float = 1.2,
        overlap_micro_dist_ratio: float = 1e-4,
        stall_no_improve_streak: int = 8,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> PrismOverlapRemoval: ...
    @staticmethod
    def from_radii(
        radii: _WeightArrayLike,
        *,
        max_iterations: int = 50,
        max_scale_factor: float = 1.5,
        cg_max_iters: int = 80,
        cg_tolerance: float = 1e-3,
        padding: float = 0.0,
        min_edge_dist: float = 1e-9,
        min_weight_dist: float = 1e-6,
        inner_majorization_iters: int = 1,
        overlap_weight_boost: float = 16.0,
        ssor_omega: float = 1.2,
        overlap_micro_dist_ratio: float = 1e-4,
        stall_no_improve_streak: int = 8,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> PrismOverlapRemoval: ...
    def validate_target(self, layout: Layout2d) -> None: ...
    def step(self, layout: Layout2d) -> SolverStatus: ...
    def run_steps(self, layout: Layout2d, steps: int) -> SolverStatus: ...
    def run(self, layout: Layout2d) -> SolverStatus: ...
    @property
    def last_overlap_count(self) -> int: ...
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

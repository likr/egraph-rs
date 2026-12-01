from __future__ import annotations

from typing import final

from ._core_core import Graph, Layout2d, Layout3d, LayoutNd
from ._core_manifold import ManifoldLayout2d
from ._core_neighborhood import DogVaradhanLandmarks, KnnGraph, SparseProbabilities
from ._core_types import (
    Dtype as Dtype,
    SolverStatus as SolverStatus,
    TargetKind as TargetKind,
    _DtypeLike,
)

_AnyLayout = Layout2d | Layout3d | LayoutNd | ManifoldLayout2d

__all__ = [
    "Dtype",
    "FieldFftStats",
    "GuMapSolver",
    "SolverStatus",
    "TargetKind",
]

@final
class FieldFftStats:
    @property
    def particle_forward_ffts(self) -> int: ...
    @property
    def kernel_forward_ffts(self) -> int: ...
    @property
    def inverse_ffts(self) -> int: ...
    @property
    def total_fft_2d_calls(self) -> int: ...
    @property
    def nx(self) -> int: ...
    @property
    def ny(self) -> int: ...
    def to_dict(self) -> dict[str, int]: ...
    def keys(self) -> list[str]: ...
    def __getitem__(self, key: str, /) -> int: ...
    def __contains__(self, key: object, /) -> bool: ...
    def __repr__(self) -> str: ...

@final
class GuMapSolver:
    def __new__(
        cls,
        graph: Graph,
        max_2hop_per_node: int = 32,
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
        iterations: int = 200,
        negative_sample_rate: int = 5,
        learning_rate: float = 1.0,
        min_dist: float = 0.1,
        spread: float = 1.0,
        a: float | None = None,
        b: float | None = None,
        sigma_iters: int = 64,
        sigma_tolerance: float = 1e-5,
        symmetric_negative: bool = True,
        tier2_margin: float = 1.1,
        min_dist_sq_clamp: float = 1e-8,
        repulsive_dist_sq_eps: float = 1e-4,
        grad_clamp: float = 4.0,
        eps_dist: float = 1e-6,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> GuMapSolver: ...
    @staticmethod
    def from_knn(
        knn: KnnGraph,
        *,
        target: TargetKind | None = None,
        iterations: int = 200,
        negative_sample_rate: int = 5,
        learning_rate: float = 1.0,
        min_dist: float = 0.1,
        spread: float = 1.0,
        a: float | None = None,
        b: float | None = None,
        sigma_iters: int = 64,
        sigma_tolerance: float = 1e-5,
        symmetric_negative: bool = True,
        tier2_margin: float = 1.1,
        min_dist_sq_clamp: float = 1e-8,
        repulsive_dist_sq_eps: float = 1e-4,
        grad_clamp: float = 4.0,
        eps_dist: float = 1e-6,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> GuMapSolver: ...
    @staticmethod
    def from_fuzzy_set(
        probs: SparseProbabilities,
        *,
        target: TargetKind | None = None,
        iterations: int = 200,
        negative_sample_rate: int = 5,
        learning_rate: float = 1.0,
        min_dist: float = 0.1,
        spread: float = 1.0,
        a: float | None = None,
        b: float | None = None,
        sigma_iters: int = 64,
        sigma_tolerance: float = 1e-5,
        symmetric_negative: bool = True,
        tier2_margin: float = 1.1,
        min_dist_sq_clamp: float = 1e-8,
        repulsive_dist_sq_eps: float = 1e-4,
        grad_clamp: float = 4.0,
        eps_dist: float = 1e-6,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> GuMapSolver: ...
    @staticmethod
    def from_landmarks(
        graph: Graph,
        landmarks: DogVaradhanLandmarks,
        max_2hop_per_node: int = 32,
        *,
        target: TargetKind | None = None,
        iterations: int = 200,
        negative_sample_rate: int = 5,
        learning_rate: float = 1.0,
        min_dist: float = 0.1,
        spread: float = 1.0,
        a: float | None = None,
        b: float | None = None,
        sigma_iters: int = 64,
        sigma_tolerance: float = 1e-5,
        symmetric_negative: bool = True,
        tier2_margin: float = 1.1,
        min_dist_sq_clamp: float = 1e-8,
        repulsive_dist_sq_eps: float = 1e-4,
        grad_clamp: float = 4.0,
        eps_dist: float = 1e-6,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> GuMapSolver: ...
    @staticmethod
    def from_graph_dog(
        graph: Graph,
        max_2hop_per_node: int = 32,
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
        iterations: int = 200,
        negative_sample_rate: int = 5,
        learning_rate: float = 1.0,
        min_dist: float = 0.1,
        spread: float = 1.0,
        a: float | None = None,
        b: float | None = None,
        sigma_iters: int = 64,
        sigma_tolerance: float = 1e-5,
        symmetric_negative: bool = True,
        tier2_margin: float = 1.1,
        min_dist_sq_clamp: float = 1e-8,
        repulsive_dist_sq_eps: float = 1e-4,
        grad_clamp: float = 4.0,
        eps_dist: float = 1e-6,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> GuMapSolver: ...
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
    def num_edges(self) -> int: ...
    @property
    def a(self) -> float: ...
    @property
    def b(self) -> float: ...
    @property
    def ab(self) -> tuple[float, float]: ...
    @property
    def dtype(self) -> Dtype: ...
    def __repr__(self) -> str: ...

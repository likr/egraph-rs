from __future__ import annotations

from typing import final

import numpy as np
import numpy.typing as npt

from ._core_core import Graph, Layout2d, Layout3d, LayoutNd
from ._core_neighborhood import DogVaradhanLandmarks, KnnGraph, SparseProbabilities
from ._core_solvers_neighbor import FieldFftStats
from ._core_types import (
    Dtype as Dtype,
    FieldRepulsionBackend as FieldRepulsionBackend,
    InterpolationOrder as InterpolationOrder,
    SolverStatus as SolverStatus,
    TargetKind as TargetKind,
    _DtypeLike,
    _IndexArrayLike,
    _WeightArrayLike,
)

_EuclidLayout = Layout2d | Layout3d | LayoutNd

__all__ = [
    "Dtype",
    "FieldRepulsionBackend",
    "IbUmapHubDamping",
    "IbUmapSolver",
    "InterpolationOrder",
    "SolverStatus",
    "TFdpSolver",
    "TargetKind",
]

@final
class IbUmapHubDamping:
    @staticmethod
    def none() -> IbUmapHubDamping: ...
    @staticmethod
    def inverse_degree() -> IbUmapHubDamping: ...
    @staticmethod
    def median_row_sum() -> IbUmapHubDamping: ...
    @staticmethod
    def inverse_degree_power(exponent: float) -> IbUmapHubDamping: ...
    @staticmethod
    def explicit(hub_eta: _WeightArrayLike) -> IbUmapHubDamping: ...
    @property
    def kind(self) -> str: ...
    @property
    def exponent(self) -> float | None: ...
    @property
    def hub_eta(self) -> npt.NDArray[np.float64] | None: ...
    def __eq__(self, value: object, /) -> bool: ...
    def __repr__(self) -> str: ...

@final
class IbUmapSolver:
    def __new__(
        cls,
        graph: Graph,
        *,
        target: TargetKind | None = None,
        max_2hop_per_node: int = 32,
        degree: int | None = None,
        num_landmarks: int = 64,
        min_degree: int = 2,
        jl_dim: int = 64,
        degree_normalize: bool = True,
        p_exp: float = 0.5,
        eps_psd: float = 1e-4,
        t_coarse: float = 48.0,
        t1: float | None = None,
        t2: float | None = None,
        alpha: float | None = None,
        beta_floor: float | None = None,
        backend: FieldRepulsionBackend | None = None,
        iterations: int = 200,
        learning_rate: float = 1.0,
        min_dist: float = 0.1,
        spread: float = 1.0,
        a: float | None = None,
        b: float | None = None,
        c_k: float = 4.0,
        repulsive_eps: float = 0.05,
        tau_scale: float = 4.0,
        sigma_iters: int = 64,
        sigma_tolerance: float = 1e-5,
        tier2_margin: float = 1.1,
        min_dist_sq_clamp: float = 1e-8,
        eps_dist: float = 1e-6,
        hub_damping: bool = True,
        hub_damping_mode: IbUmapHubDamping | None = None,
        hub_eta: _WeightArrayLike | None = None,
        normalize_attraction_by_median_row_sum: bool = False,
        theta: float = 0.5,
        quadtree_max_depth: int = 32,
        coincident_dist_sq: float = 1e-12,
        interpolation_order: InterpolationOrder | int | None = None,
        intervals: int = 25,
        min_grid_dim: int = 64,
        max_grid_dim: int = 512,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> IbUmapSolver: ...
    @staticmethod
    def from_knn(
        knn: KnnGraph,
        *,
        target: TargetKind | None = None,
        sigma_iters: int = 64,
        sigma_tolerance: float = 1e-5,
        backend: FieldRepulsionBackend | None = None,
        iterations: int = 200,
        learning_rate: float = 1.0,
        min_dist: float = 0.1,
        spread: float = 1.0,
        a: float | None = None,
        b: float | None = None,
        c_k: float = 4.0,
        repulsive_eps: float = 0.05,
        tau_scale: float = 4.0,
        tier2_margin: float = 1.1,
        min_dist_sq_clamp: float = 1e-8,
        eps_dist: float = 1e-6,
        hub_damping: bool = True,
        hub_damping_mode: IbUmapHubDamping | None = None,
        hub_eta: _WeightArrayLike | None = None,
        normalize_attraction_by_median_row_sum: bool = False,
        theta: float = 0.5,
        quadtree_max_depth: int = 32,
        coincident_dist_sq: float = 1e-12,
        interpolation_order: InterpolationOrder | int | None = None,
        intervals: int = 25,
        min_grid_dim: int = 64,
        max_grid_dim: int = 512,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> IbUmapSolver: ...
    @staticmethod
    def from_fuzzy_set(
        probs: SparseProbabilities,
        *,
        target: TargetKind | None = None,
        degrees: _WeightArrayLike | None = None,
        backend: FieldRepulsionBackend | None = None,
        iterations: int = 200,
        learning_rate: float = 1.0,
        min_dist: float = 0.1,
        spread: float = 1.0,
        a: float | None = None,
        b: float | None = None,
        c_k: float = 4.0,
        repulsive_eps: float = 0.05,
        tau_scale: float = 4.0,
        sigma_iters: int = 64,
        sigma_tolerance: float = 1e-5,
        tier2_margin: float = 1.1,
        min_dist_sq_clamp: float = 1e-8,
        eps_dist: float = 1e-6,
        hub_damping: bool = True,
        hub_damping_mode: IbUmapHubDamping | None = None,
        hub_eta: _WeightArrayLike | None = None,
        normalize_attraction_by_median_row_sum: bool = False,
        theta: float = 0.5,
        quadtree_max_depth: int = 32,
        coincident_dist_sq: float = 1e-12,
        interpolation_order: InterpolationOrder | int | None = None,
        intervals: int = 25,
        min_grid_dim: int = 64,
        max_grid_dim: int = 512,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> IbUmapSolver: ...
    @staticmethod
    def from_landmarks(
        graph: Graph,
        landmarks: DogVaradhanLandmarks,
        max_2hop_per_node: int = 32,
        *,
        target: TargetKind | None = None,
        backend: FieldRepulsionBackend | None = None,
        iterations: int = 200,
        learning_rate: float = 1.0,
        min_dist: float = 0.1,
        spread: float = 1.0,
        a: float | None = None,
        b: float | None = None,
        c_k: float = 4.0,
        repulsive_eps: float = 0.05,
        tau_scale: float = 4.0,
        sigma_iters: int = 64,
        sigma_tolerance: float = 1e-5,
        tier2_margin: float = 1.1,
        min_dist_sq_clamp: float = 1e-8,
        eps_dist: float = 1e-6,
        hub_damping: bool = True,
        hub_damping_mode: IbUmapHubDamping | None = None,
        hub_eta: _WeightArrayLike | None = None,
        normalize_attraction_by_median_row_sum: bool = False,
        theta: float = 0.5,
        quadtree_max_depth: int = 32,
        coincident_dist_sq: float = 1e-12,
        interpolation_order: InterpolationOrder | int | None = None,
        intervals: int = 25,
        min_grid_dim: int = 64,
        max_grid_dim: int = 512,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> IbUmapSolver: ...
    def validate_target(self, layout: Layout2d) -> None: ...
    def step(self, layout: Layout2d) -> SolverStatus: ...
    def run_steps(self, layout: Layout2d, steps: int) -> SolverStatus: ...
    def run(self, layout: Layout2d) -> SolverStatus: ...
    @property
    def hub_eta(self) -> npt.NDArray[np.float64]: ...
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
    def current_rho(self) -> float: ...
    @property
    def a(self) -> float: ...
    @property
    def b(self) -> float: ...
    @property
    def ab(self) -> tuple[float, float]: ...
    @property
    def total_fft_2d_calls(self) -> int: ...
    def last_fft_stats(self) -> FieldFftStats | None: ...
    @property
    def dtype(self) -> Dtype: ...
    def __repr__(self) -> str: ...

@final
class TFdpSolver:
    def __new__(
        cls,
        graph: Graph,
        *,
        target: TargetKind | None = None,
        backend: FieldRepulsionBackend | None = None,
        iterations: int = 200,
        learning_rate: float = 1.0,
        momentum: float = 0.8,
        theta: float = 0.5,
        quadtree_max_depth: int = 32,
        coincident_dist_sq: float = 1e-12,
        alpha: float = 1.0,
        gamma: float = 1.0,
        rho_start: float = 1.0,
        rho_end: float = 0.1,
        rho_power: float = 1.0,
        interpolation_order: InterpolationOrder | int | None = None,
        intervals: int = 25,
        min_grid_dim: int = 64,
        max_grid_dim: int = 512,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> TFdpSolver: ...
    @staticmethod
    def from_knn(
        knn_or_indptr: KnnGraph | _IndexArrayLike,
        indices: _IndexArrayLike | None = None,
        weights: _WeightArrayLike | None = None,
        *,
        target: TargetKind | None = None,
        backend: FieldRepulsionBackend | None = None,
        iterations: int = 200,
        learning_rate: float = 1.0,
        momentum: float = 0.8,
        theta: float = 0.5,
        quadtree_max_depth: int = 32,
        coincident_dist_sq: float = 1e-12,
        alpha: float = 1.0,
        gamma: float = 1.0,
        rho_start: float = 1.0,
        rho_end: float = 0.1,
        rho_power: float = 1.0,
        interpolation_order: InterpolationOrder | int | None = None,
        intervals: int = 25,
        min_grid_dim: int = 64,
        max_grid_dim: int = 512,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> TFdpSolver: ...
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
    def num_edges(self) -> int: ...
    @property
    def current_rho(self) -> float: ...
    @property
    def total_fft_2d_calls(self) -> int: ...
    def last_fft_stats(self) -> FieldFftStats | None: ...
    @property
    def dtype(self) -> Dtype: ...
    def __repr__(self) -> str: ...

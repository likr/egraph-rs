from __future__ import annotations

from typing import Any, final

import numpy as np
import numpy.typing as npt

from ._core_core import Graph, Layout2d, Layout3d, LayoutNd
from ._core_types import (
    Dtype as Dtype,
    LayoutNormalization as LayoutNormalization,
    TargetKind as TargetKind,
    _DtypeLike,
    _IndexArrayLike,
    _MatrixArrayLike,
    _WeightArrayLike,
)

__all__ = [
    "ClassicalMds",
    "Dtype",
    "Hde",
    "KorenSpectral",
    "LayoutNormalization",
    "PivotMds",
    "PivotMdsReport",
    "RdMds",
    "TargetKind",
    "classical_mds",
    "classical_mds_2d",
    "classical_mds_from_distances",
    "hde",
    "hde_nd",
    "koren_spectral_init",
    "normalize_layout_2d",
    "normalize_layout_2d_with_policy",
    "per_axis_robust_normalize_layout_2d",
    "pivot_mds",
    "pivot_mds_from_distances",
    "pivot_mds_init",
    "rd_mds",
    "representative_mds",
    "reweight_edges_degree_penalty",
    "robust_normalize_layout_2d",
    "select_maxmin_sp_pivots",
]

@final
class ClassicalMds:
    def __new__(
        cls,
        graph: Graph,
        *,
        target: TargetKind | None = None,
        dims: int | None = None,
        eig_eps: float = 1e-12,
        tol: float = 1e-10,
        max_sweeps: int = 64,
        dtype: _DtypeLike | None = None,
    ) -> ClassicalMds: ...
    @staticmethod
    def from_distances(
        distances: _MatrixArrayLike,
        *,
        target: TargetKind | None = None,
        dims: int | None = None,
        eig_eps: float = 1e-12,
        tol: float = 1e-10,
        max_sweeps: int = 64,
        dtype: _DtypeLike | None = None,
    ) -> ClassicalMds: ...
    @property
    def target(self) -> TargetKind: ...
    @property
    def dtype(self) -> Dtype: ...
    def generate(self) -> Layout2d | Layout3d | LayoutNd: ...
    def __repr__(self) -> str: ...

@final
class PivotMdsReport:
    @property
    def eigenvalues(self) -> npt.NDArray[np.float64]: ...
    @property
    def embeddability_2d(self) -> float: ...
    def explained_variance_ratio(self, dims: int) -> float: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __repr__(self) -> str: ...

@final
class PivotMds:
    def __new__(
        cls,
        graph: Graph,
        *,
        target: TargetKind | None = None,
        dims: int | None = None,
        num_pivots: int = 50,
        seed: int = 42,
        min_degree: int = 2,
        target_std: float | None = 1.0,
        pivots: _IndexArrayLike | None = None,
        dtype: _DtypeLike | None = None,
        tile_nodes: int = 256,
    ) -> PivotMds: ...
    @staticmethod
    def from_distances(
        distances_nk: _MatrixArrayLike,
        *,
        target: TargetKind | None = None,
        dims: int | None = None,
        target_std: float | None = 1.0,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
        tile_nodes: int = 256,
    ) -> PivotMds: ...
    @staticmethod
    def from_pivot_distances(
        pivot_distances_kn: _MatrixArrayLike,
        *,
        target: TargetKind | None = None,
        dims: int | None = None,
        target_std: float | None = 1.0,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
        tile_nodes: int = 256,
    ) -> PivotMds: ...
    @property
    def target(self) -> TargetKind: ...
    @property
    def dtype(self) -> Dtype: ...
    def generate(self) -> Layout2d | Layout3d | LayoutNd: ...
    def generate_with_report(
        self,
    ) -> tuple[Layout2d | Layout3d | LayoutNd, PivotMdsReport]: ...
    def __repr__(self) -> str: ...

@final
class Hde:
    def __new__(
        cls,
        graph: Graph,
        *,
        target: TargetKind | None = None,
        dimensions: int = 50,
        output_dims: int | None = None,
        seed: int = 42,
        tol: float = 1e-3,
        max_sweeps: int = 100,
        normalize: bool = True,
        pivots: _IndexArrayLike | None = None,
        dtype: _DtypeLike | None = None,
    ) -> Hde: ...
    @property
    def target(self) -> TargetKind: ...
    @property
    def dtype(self) -> Dtype: ...
    def generate(self) -> Layout2d | Layout3d | LayoutNd: ...
    def __repr__(self) -> str: ...

@final
class RdMds:
    def __new__(
        cls,
        graph: Graph,
        *,
        target: TargetKind | None = None,
        dims: int | None = None,
        eig_eps: float = 1e-10,
        tol: float = 1e-6,
        max_iters: int = 1000,
        seed: int = 42,
        degree_normalize: bool = True,
        target_std: float | None = None,
        dtype: _DtypeLike | None = None,
    ) -> RdMds: ...
    @staticmethod
    def from_eigenpairs(
        lambdas: _WeightArrayLike,
        vectors: _MatrixArrayLike,
        inv_sqrt_deg: _WeightArrayLike | None = None,
        *,
        target: TargetKind | None = None,
        dims: int | None = None,
        eig_eps: float = 1e-10,
        degree_normalize: bool = True,
        target_std: float | None = None,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> RdMds: ...
    @property
    def target(self) -> TargetKind: ...
    @property
    def dtype(self) -> Dtype: ...
    def generate(self) -> Layout2d | Layout3d | LayoutNd: ...
    def __repr__(self) -> str: ...

@final
class KorenSpectral:
    def __new__(
        cls,
        graph: Graph,
        *,
        target: TargetKind | None = None,
        dims: int | None = None,
        target_std: float | None = 1.0,
        tol: float = 1e-6,
        max_iters: int = 300,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> KorenSpectral: ...
    @property
    def target(self) -> TargetKind: ...
    @property
    def dtype(self) -> Dtype: ...
    def generate(self) -> Layout2d | Layout3d | LayoutNd: ...
    def __repr__(self) -> str: ...

def classical_mds(
    graph: Graph,
    dims: int = 2,
    *,
    dtype: _DtypeLike | None = None,
) -> LayoutNd: ...

def classical_mds_2d(
    graph: Graph, *, dtype: _DtypeLike | None = None
) -> Layout2d: ...

def classical_mds_from_distances(
    distances: _MatrixArrayLike,
    dims: int = 2,
    *,
    dtype: _DtypeLike | None = None,
) -> LayoutNd: ...

def hde(
    graph: Graph,
    *,
    dimensions: int = 50,
    seed: int = 42,
    tol: float = 1e-3,
    max_sweeps: int = 100,
    normalize: bool = True,
    pivots: _IndexArrayLike | None = None,
    dtype: _DtypeLike | None = None,
) -> Layout2d: ...

def hde_nd(
    graph: Graph,
    *,
    dimensions: int = 50,
    output_dims: int = 2,
    seed: int = 42,
    tol: float = 1e-3,
    max_sweeps: int = 100,
    normalize: bool = True,
    pivots: _IndexArrayLike | None = None,
    dtype: _DtypeLike | None = None,
) -> LayoutNd: ...

def koren_spectral_init(
    graph: Graph,
    *,
    target_std: float | None = 1.0,
    tol: float = 1e-6,
    max_iterations: int = 300,
    seed: int = 42,
    dtype: _DtypeLike | None = None,
) -> Layout2d: ...

def normalize_layout_2d(
    layout: Layout2d, *, target_std: float = 1.0, seed: int = 42
) -> None: ...

def normalize_layout_2d_with_policy(
    layout: Layout2d, normalization: LayoutNormalization, *, seed: int = 42
) -> None: ...

def reweight_edges_degree_penalty(
    graph: Graph, *, exponent: float = 0.5
) -> Graph: ...

def per_axis_robust_normalize_layout_2d(
    layout: Layout2d,
    *,
    target_std: float = 1.0,
    quantile: float = 0.95,
    seed: int = 42,
) -> None: ...

def pivot_mds(
    graph: Graph,
    *,
    num_pivots: int = 50,
    seed: int = 42,
    min_degree: int = 2,
    target_std: float | None = 1.0,
    pivots: _IndexArrayLike | None = None,
    dtype: _DtypeLike | None = None,
    tile_nodes: int = 256,
) -> Layout2d: ...

def pivot_mds_init(
    graph: Graph,
    *,
    num_pivots: int = 50,
    seed: int = 42,
    min_degree: int = 2,
    target_std: float | None = 1.0,
    dtype: _DtypeLike | None = None,
    tile_nodes: int = 256,
) -> Layout2d: ...

def pivot_mds_from_distances(
    distances_nk: _MatrixArrayLike,
    *,
    target_std: float | None = 1.0,
    seed: int = 42,
    dtype: _DtypeLike | None = None,
    tile_nodes: int = 256,
) -> Layout2d: ...

def rd_mds(
    graph: Graph,
    dims: int = 2,
    *,
    eig_eps: float = 1e-10,
    tol: float = 1e-6,
    max_iterations: int = 1000,
    seed: int = 42,
    degree_normalize: bool = True,
    dtype: _DtypeLike | None = None,
) -> LayoutNd: ...

def representative_mds(
    distances_to_reps: _MatrixArrayLike,
    dims: int = 2,
    *,
    dtype: _DtypeLike | None = None,
    tile_nodes: int = 256,
) -> LayoutNd: ...

def robust_normalize_layout_2d(
    layout: Layout2d,
    *,
    target_std: float = 1.0,
    quantile: float = 0.95,
    seed: int = 42,
) -> None: ...

def select_maxmin_sp_pivots(
    graph: Graph,
    num_pivots: int = 50,
    *,
    seed: int = 42,
    min_degree: int = 2,
) -> npt.NDArray[np.uint32]: ...

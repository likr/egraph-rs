from __future__ import annotations

from typing import Any, Mapping, final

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
    "SpectralCoords",
    "SpectralCoordsConfig",
    "SpectralCoordsReport",
    "SpectralFilter",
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

_EigenpairsInput = (
    tuple[_WeightArrayLike, _MatrixArrayLike]
    | tuple[_WeightArrayLike, _MatrixArrayLike, _WeightArrayLike]
    | tuple[_WeightArrayLike, _MatrixArrayLike, _WeightArrayLike, bool]
    | Mapping[str, Any]
    | Any
)

@final
class SpectralFilter:
    @staticmethod
    def koren() -> SpectralFilter: ...
    @staticmethod
    def resistance() -> SpectralFilter: ...
    @staticmethod
    def biharmonic_fractional(alpha: float, c_tau: float) -> SpectralFilter: ...
    @staticmethod
    def diffusion_map(time: float) -> SpectralFilter: ...
    @property
    def kind(self) -> str: ...
    @property
    def alpha(self) -> float | None: ...
    @property
    def c_tau(self) -> float | None: ...
    @property
    def time(self) -> float | None: ...
    def __eq__(self, value: object, /) -> bool: ...
    def __ne__(self, value: object, /) -> bool: ...
    def __repr__(self) -> str: ...

@final
class SpectralCoordsConfig:
    def __new__(
        cls,
        num_modes: int = 8,
        filter: SpectralFilter | None = None,
        zero_tol: float = 1e-8,
        eps: float = 1e-9,
        apply_deg_inv_sqrt: bool = True,
        include_trivial_mode: bool = False,
        scale_one_hop_median: bool = False,
    ) -> SpectralCoordsConfig: ...
    @property
    def num_modes(self) -> int: ...
    @num_modes.setter
    def num_modes(self, value: int, /) -> None: ...
    def with_num_modes(self, num_modes: int) -> SpectralCoordsConfig: ...
    @property
    def filter(self) -> SpectralFilter: ...
    @filter.setter
    def filter(self, value: SpectralFilter, /) -> None: ...
    def with_filter(self, filter: SpectralFilter) -> SpectralCoordsConfig: ...
    @property
    def zero_tol(self) -> float: ...
    @zero_tol.setter
    def zero_tol(self, value: float, /) -> None: ...
    def with_zero_tol(self, zero_tol: float) -> SpectralCoordsConfig: ...
    @property
    def eps(self) -> float: ...
    @eps.setter
    def eps(self, value: float, /) -> None: ...
    def with_eps(self, eps: float) -> SpectralCoordsConfig: ...
    @property
    def apply_deg_inv_sqrt(self) -> bool: ...
    @apply_deg_inv_sqrt.setter
    def apply_deg_inv_sqrt(self, value: bool, /) -> None: ...
    def with_apply_deg_inv_sqrt(
        self, apply_deg_inv_sqrt: bool
    ) -> SpectralCoordsConfig: ...
    @property
    def include_trivial_mode(self) -> bool: ...
    @include_trivial_mode.setter
    def include_trivial_mode(self, value: bool, /) -> None: ...
    def with_include_trivial_mode(
        self, include_trivial_mode: bool
    ) -> SpectralCoordsConfig: ...
    @property
    def scale_one_hop_median(self) -> bool: ...
    @scale_one_hop_median.setter
    def scale_one_hop_median(self, value: bool, /) -> None: ...
    def with_scale_one_hop_median(
        self, scale_one_hop_median: bool
    ) -> SpectralCoordsConfig: ...
    def __eq__(self, value: object, /) -> bool: ...
    def __ne__(self, value: object, /) -> bool: ...
    def __repr__(self) -> str: ...

@final
class SpectralCoordsReport:
    @property
    def num_nodes(self) -> int: ...
    @property
    def requested_modes(self) -> int: ...
    @property
    def used_modes(self) -> int: ...
    @property
    def lambdas_used(self) -> npt.NDArray[np.float64]: ...
    @property
    def filter_weights(self) -> npt.NDArray[np.float64]: ...
    @property
    def raw_one_hop_median(self) -> float | None: ...
    @property
    def applied_scale(self) -> float: ...
    def to_dict(self) -> dict[str, Any]: ...
    def keys(self) -> list[str]: ...
    def __getitem__(self, key: str, /) -> Any: ...
    def __contains__(self, key: object, /) -> bool: ...
    def __repr__(self) -> str: ...

@final
class SpectralCoords:
    @staticmethod
    def from_eigenpairs(
        eigen: _EigenpairsInput,
        graph: Graph | None = None,
        config: SpectralCoordsConfig | None = None,
    ) -> SpectralCoords: ...
    @property
    def coords(self) -> npt.NDArray[np.float64]: ...
    @property
    def num_nodes(self) -> int: ...
    @property
    def dim(self) -> int: ...
    @property
    def report(self) -> SpectralCoordsReport: ...
    def row(self, i: int) -> npt.NDArray[np.float64]: ...
    def squared_distance(self, u: int, v: int) -> float: ...
    def distance(self, u: int, v: int) -> float: ...
    def to_layout_2d(self, dtype: _DtypeLike | None = None) -> Layout2d: ...
    def to_layout_nd(self, dtype: _DtypeLike | None = None) -> LayoutNd: ...
    def __len__(self) -> int: ...
    def __repr__(self) -> str: ...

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

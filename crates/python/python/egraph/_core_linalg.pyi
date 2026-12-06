from __future__ import annotations

from typing import final

import numpy as np
import numpy.typing as npt

from ._core_core import Graph
from ._core_types import (
    LaplacianKind as LaplacianKind,
    _IndexArrayLike,
    _MatrixArrayLike,
    _WeightArrayLike,
)

__all__ = [
    "CsrMatrix",
    "LaplacianKind",
    "SpectralMomentStats",
    "anisotropic_laplacian",
    "combinatorial_laplacian",
    "compute_diffusion_embedding",
    "compute_resistance_embedding",
    "estimate_diffusion_time",
    "laplacian",
    "random_walk_laplacian",
    "shifted_normalized_laplacian",
    "smallest_laplacian_eigenpairs",
    "spectral_moment_stats",
    "symmetric_eigen_jacobi",
    "symmetric_normalized_laplacian",
]

@final
class SpectralMomentStats:
    @property
    def sigma_lambda_sq(self) -> float: ...
    @property
    def sigma_lambda(self) -> float: ...
    @property
    def deg_cv(self) -> float: ...
    @property
    def mean_degree(self) -> float: ...
    @property
    def leaf_fraction(self) -> float: ...
    def to_dict(self) -> dict[str, float]: ...
    def keys(self) -> list[str]: ...
    def __getitem__(self, key: str, /) -> float: ...
    def __contains__(self, key: object, /) -> bool: ...
    def __repr__(self) -> str: ...

@final
class CsrMatrix:
    def __new__(
        cls,
        num_nodes: int,
        indptr: _IndexArrayLike,
        indices: _IndexArrayLike,
        values: _WeightArrayLike,
    ) -> CsrMatrix: ...
    @staticmethod
    def from_csr(
        num_nodes: int,
        indptr: _IndexArrayLike,
        indices: _IndexArrayLike,
        values: _WeightArrayLike,
    ) -> CsrMatrix: ...
    @property
    def num_nodes(self) -> int: ...
    @property
    def nnz(self) -> int: ...
    def indptr(self) -> npt.NDArray[np.uint32]: ...
    def indices(self) -> npt.NDArray[np.uint32]: ...
    def values(self) -> npt.NDArray[np.float64]: ...
    def diagonal(self) -> npt.NDArray[np.float64]: ...
    def trace(self) -> float: ...
    def gershgorin_spectral_bound(self) -> float: ...
    def estimate_lambda_max(
        self,
        *,
        num_iters: int = 10,
        safety_factor: float = 1.02,
        seed: int = 42,
    ) -> float: ...
    def estimate_lambda_max_lanczos(
        self,
        *,
        num_steps: int = 16,
        safety_factor: float = 1.05,
        seed: int = 42,
    ) -> float: ...
    def spmv(self, x: _WeightArrayLike) -> npt.NDArray[np.float64]: ...
    def scale_and_shift(self, scale: float, shift: float) -> CsrMatrix: ...
    def is_symmetric(self, tol: float = 1e-10) -> bool: ...
    def to_dense(self) -> npt.NDArray[np.float64]: ...
    def __len__(self) -> int: ...
    def __repr__(self) -> str: ...

def anisotropic_laplacian(
    graph: Graph,
    *,
    alpha: float = 0.5,
    beta: float = 0.0,
    degree_reg: float = 0.0,
    degree_cap: float | None = None,
    reweighted_degree_norm: bool = True,
) -> tuple[CsrMatrix, npt.NDArray[np.float64]]: ...

def laplacian(
    graph: Graph, kind: LaplacianKind | None = None
) -> CsrMatrix: ...

def combinatorial_laplacian(graph: Graph) -> CsrMatrix: ...

def symmetric_normalized_laplacian(
    graph: Graph,
) -> tuple[CsrMatrix, npt.NDArray[np.float64]]: ...

def random_walk_laplacian(graph: Graph) -> CsrMatrix: ...

def shifted_normalized_laplacian(
    l_sym_or_graph: CsrMatrix | Graph,
    lambda_max: float = 2.0,
) -> CsrMatrix: ...

def estimate_diffusion_time(p: float, lambda_k: float) -> float: ...

def compute_diffusion_embedding(
    graph: Graph,
    dim: int = 16,
    *,
    t: float = 1.0,
    tol: float = 1e-4,
    max_iterations: int = 300,
    seed: int = 42,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...

def compute_resistance_embedding(
    graph: Graph,
    dim: int = 16,
    *,
    tol: float = 1e-4,
    max_iterations: int = 300,
    seed: int = 42,
    eig_eps: float = 1e-10,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...

def smallest_laplacian_eigenpairs(
    graph: Graph,
    n_modes: int = 16,
    *,
    tol: float = 1e-6,
    max_iterations: int = 500,
    subspace_dim: int | None = None,
    seed: int = 42,
    laplacian_shift: float = 2.5,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    bool,
]: ...

def spectral_moment_stats(graph: Graph) -> SpectralMomentStats: ...

def symmetric_eigen_jacobi(
    matrix: _MatrixArrayLike,
    *,
    max_sweeps: int = 120,
    tol: float = 1e-12,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...

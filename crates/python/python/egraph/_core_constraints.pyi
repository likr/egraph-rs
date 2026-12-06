from __future__ import annotations

from typing import Any, Sequence, final

import numpy as np
import numpy.typing as npt

from ._core_core import Graph, Layout2d, LayoutNd
from ._core_types import (
    ClearanceIndexKind as ClearanceIndexKind,
    Dtype as Dtype,
    LayeringMethod as LayeringMethod,
    LayoutAxis as LayoutAxis,
    _DtypeLike,
    _IndexArrayLike,
    _WeightArrayLike,
)

__all__ = [
    "ClearanceIndexKind",
    "Dtype",
    "LayeringMethod",
    "LayoutAxis",
    "SeparationConstraint",
    "TwinDeclutterer",
    "assign_layers",
    "cycle_edges",
    "declutter_twins_2d",
    "generate_layered_constraints",
    "project_1d",
    "project_clustered_rectangle_no_overlap_2d",
    "project_layout_axis",
    "project_rectangle_no_overlap_2d",
    "remove_cycles",
    "transitive_reduction",
]

@final
class SeparationConstraint:
    def __new__(cls, left: int, right: int, gap: float) -> SeparationConstraint: ...
    @property
    def left(self) -> int: ...
    @property
    def right(self) -> int: ...
    @property
    def gap(self) -> float: ...
    def __repr__(self) -> str: ...

@final
class TwinDeclutterer:
    def __new__(
        cls,
        *,
        eps_rel: float = 1e-6,
        r_frac: float = 0.35,
        r_cap_rel: float = 0.003,
        min_pair_rel: float = 5e-7,
        iterations: int = 4,
        degenerate_diag_eps: float = 1e-12,
        clearance_index: ClearanceIndexKind | None = None,
        dtype: _DtypeLike | None = None,
    ) -> TwinDeclutterer: ...
    def apply(self, layout: Layout2d) -> None: ...
    @property
    def last_pass_count(self) -> int: ...
    @property
    def last_cluster_count(self) -> int: ...
    @property
    def last_moved_count(self) -> int: ...
    @property
    def eps_rel(self) -> float: ...
    @property
    def r_frac(self) -> float: ...
    @property
    def r_cap_rel(self) -> float: ...
    @property
    def min_pair_rel(self) -> float: ...
    @property
    def degenerate_diag_eps(self) -> float: ...
    @property
    def clearance_index(self) -> ClearanceIndexKind: ...
    @property
    def dtype(self) -> Dtype: ...
    def __repr__(self) -> str: ...

def assign_layers(
    graph: Graph, *, method: LayeringMethod | None = None
) -> npt.NDArray[np.uint32]: ...

def cycle_edges(graph: Graph) -> npt.NDArray[np.uint32]: ...

def declutter_twins_2d(
    layout: Layout2d,
    *,
    eps_rel: float = 1e-6,
    r_frac: float = 0.35,
    r_cap_rel: float = 0.003,
    min_pair_rel: float = 5e-7,
    iterations: int = 4,
    degenerate_diag_eps: float = 1e-12,
    clearance_index: ClearanceIndexKind | None = None,
) -> int: ...

def generate_layered_constraints(
    graph: Graph,
    layers: _IndexArrayLike,
    min_layer_distance: float = 1.0,
) -> list[SeparationConstraint]: ...

def project_1d(
    coords: npt.NDArray[Any],
    constraints: Sequence[SeparationConstraint],
    *,
    violation_tol: float = 1e-9,
    split_lm_tol: float = 1e-9,
) -> None: ...

def project_clustered_rectangle_no_overlap_2d(
    layout: Layout2d,
    labels: _IndexArrayLike,
    half_widths: _WeightArrayLike,
    half_heights: _WeightArrayLike,
) -> None: ...

def project_layout_axis(
    layout: Layout2d | LayoutNd,
    axis: LayoutAxis | int,
    constraints: Sequence[SeparationConstraint],
    *,
    violation_tol: float = 1e-9,
    split_lm_tol: float = 1e-9,
) -> None: ...

def project_rectangle_no_overlap_2d(
    layout: Layout2d,
    half_widths: _WeightArrayLike,
    half_heights: _WeightArrayLike,
) -> None: ...

def remove_cycles(graph: Graph) -> Graph: ...

def transitive_reduction(graph: Graph) -> Graph: ...

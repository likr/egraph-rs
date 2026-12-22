from __future__ import annotations

from typing import Any, Protocol, Sequence, TypedDict, TypeVar, final, runtime_checkable

import numpy as np
import numpy.typing as npt

from ._core_enum_types import (
    AmgCyclePolicy as AmgCyclePolicy,
    AmgLaplacianKind as AmgLaplacianKind,
    BackboneLayoutMode as BackboneLayoutMode,
    BarrierSymmetry as BarrierSymmetry,
    ClearanceIndexKind as ClearanceIndexKind,
    ClusterRefineMethod as ClusterRefineMethod,
    CoarseDistanceBackend as CoarseDistanceBackend,
    CoarseEdgeLengthMode as CoarseEdgeLengthMode,
    CoseRepulsionBackend as CoseRepulsionBackend,
    DensityFieldKernel as DensityFieldKernel,
    EntropyKernel as EntropyKernel,
    FcoseQuality as FcoseQuality,
    FdebElectrostaticPolicy as FdebElectrostaticPolicy,
    FieldRepulsionBackend as FieldRepulsionBackend,
    ForbidVariant as ForbidVariant,
    ForceBackend as ForceBackend,
    FrBackend as FrBackend,
    GibBoxLayoutMode as GibBoxLayoutMode,
    GibIntraLayoutMode as GibIntraLayoutMode,
    GraphCneObjective as GraphCneObjective,
    Hop2Budget as Hop2Budget,
    IbFftGridPolicy as IbFftGridPolicy,
    InterpolationOrder as InterpolationOrder,
    KernelCompensationPolicy as KernelCompensationPolicy,
    KernelSofteningPolicy as KernelSofteningPolicy,
    LaplacianKind as LaplacianKind,
    LayeringMethod as LayeringMethod,
    LayoutAxis as LayoutAxis,
    LayoutNormalization as LayoutNormalization,
    LeidenObjective as LeidenObjective,
    LinLogRepulsion as LinLogRepulsion,
    MetricTarget as MetricTarget,
    OneHopWeightingMode as OneHopWeightingMode,
    OrtmannPivotStrategy as OrtmannPivotStrategy,
    RerankSearchMode as RerankSearchMode,
    RtaWeighting as RtaWeighting,
    SelLayoutBackend as SelLayoutBackend,
    SelWeightMapping as SelWeightMapping,
    SfcCurveKind as SfcCurveKind,
    SgdScheduleKind as SgdScheduleKind,
    SimmelianBackbonePolicy as SimmelianBackbonePolicy,
    StressMajorizationBackend as StressMajorizationBackend,
    SuggestedGeometry as SuggestedGeometry,
    TsNetBackend as TsNetBackend,
    TwoHopRefinerStrategy as TwoHopRefinerStrategy,
    TwoHopSamplingMode as TwoHopSamplingMode,
    TwoHopScoringMode as TwoHopScoringMode,
    TwoHopWeightingMode as TwoHopWeightingMode,
)

_IndexArrayLike = npt.NDArray[np.integer[Any]] | Sequence[int]
_EdgeArrayLike = npt.NDArray[np.integer[Any]] | Sequence[tuple[int, int]] | Sequence[Sequence[int]]
_WeightArrayLike = npt.NDArray[np.floating[Any]] | npt.NDArray[np.integer[Any]] | Sequence[float]
_CoordArrayLike = npt.NDArray[np.floating[Any]] | Sequence[Sequence[float]]
_MatrixArrayLike = npt.NDArray[np.floating[Any]] | npt.NDArray[np.integer[Any]] | Sequence[Sequence[float]]
_VectorArrayLike = (
    npt.NDArray[np.floating[Any]]
    | npt.NDArray[np.integer[Any]]
    | Sequence[float]
    | Sequence[Sequence[float]]
)

@final
class TargetKind:
    Layout2d: TargetKind
    Layout3d: TargetKind
    LayoutNd: TargetKind
    Manifold2d: TargetKind
    def __int__(self) -> int: ...
    def __eq__(self, value: object, /) -> bool: ...
    def __ne__(self, value: object, /) -> bool: ...
    def __hash__(self) -> int: ...
    def __repr__(self) -> str: ...

@final
class Dtype:
    Float64: Dtype
    Float32: Dtype
    def __int__(self) -> int: ...
    def __eq__(self, value: object, /) -> bool: ...
    def __ne__(self, value: object, /) -> bool: ...
    def __hash__(self) -> int: ...
    def __repr__(self) -> str: ...

_DtypeLike = Dtype | np.dtype[Any] | type[np.floating[Any]]

@final
class ManifoldKind:
    HyperbolicPoincare: ManifoldKind
    HyperbolicLorentz: ManifoldKind
    Spherical: ManifoldKind
    Torus2d: ManifoldKind
    def __int__(self) -> int: ...
    def __eq__(self, value: object, /) -> bool: ...
    def __ne__(self, value: object, /) -> bool: ...
    def __hash__(self) -> int: ...
    def __repr__(self) -> str: ...

@final
class SolverStatus:
    Initialized: SolverStatus
    Running: SolverStatus
    Converged: SolverStatus
    Completed: SolverStatus
    Failed: SolverStatus
    def __int__(self) -> int: ...
    def __eq__(self, value: object, /) -> bool: ...
    def __ne__(self, value: object, /) -> bool: ...
    def __hash__(self) -> int: ...
    def __repr__(self) -> str: ...

_L_contra = TypeVar("_L_contra", contravariant=True)
_L_co = TypeVar("_L_co", covariant=True)

class CrossingPairDict(TypedDict):
    edge_a: int
    edge_b: int
    u1: int
    v1: int
    u2: int
    v2: int
    angle_rad: float
    cos_sq: float

class TorusCrossingDict(TypedDict):
    edge_a: int
    edge_b: int
    u1: int
    v1: int
    u2: int
    v2: int
    seg_a: list[int]
    seg_b: list[int]
    angle_rad: float
    cos_sq: float

@runtime_checkable
class LayoutStorage(Protocol):
    def __len__(self) -> int: ...
    @property
    def num_nodes(self) -> int: ...
    @property
    def dtype(self) -> Dtype: ...
    def is_empty(self) -> bool: ...
    def is_all_finite(self) -> bool: ...
    def coords(self, copy: bool = False) -> npt.NDArray[Any]: ...

@runtime_checkable
class IterativeSolver(Protocol[_L_contra]):
    @property
    def status(self) -> SolverStatus: ...
    @property
    def iteration(self) -> int: ...
    @property
    def total_iterations(self) -> int | None: ...
    @property
    def is_finished(self) -> bool: ...
    def validate_target(self, layout: _L_contra) -> None: ...
    def step(self, layout: _L_contra) -> SolverStatus: ...
    def run_steps(self, layout: _L_contra, steps: int) -> SolverStatus: ...
    def run(self, layout: _L_contra) -> SolverStatus: ...

@runtime_checkable
class LayoutGenerator(Protocol[_L_co]):
    def generate(self) -> _L_co: ...

@runtime_checkable
class LayoutTransform(Protocol[_L_contra]):
    def apply(self, layout: _L_contra) -> None: ...

__all__: list[str] = [
    "AmgCyclePolicy",
    "AmgLaplacianKind",
    "BackboneLayoutMode",
    "BarrierSymmetry",
    "ClearanceIndexKind",
    "ClusterRefineMethod",
    "CoarseDistanceBackend",
    "CoarseEdgeLengthMode",
    "CoseRepulsionBackend",
    "CrossingPairDict",
    "DensityFieldKernel",
    "Dtype",
    "EntropyKernel",
    "FcoseQuality",
    "FdebElectrostaticPolicy",
    "FieldRepulsionBackend",
    "ForbidVariant",
    "ForceBackend",
    "FrBackend",
    "GibBoxLayoutMode",
    "GibIntraLayoutMode",
    "GraphCneObjective",
    "Hop2Budget",
    "IbFftGridPolicy",
    "InterpolationOrder",
    "IterativeSolver",
    "KernelCompensationPolicy",
    "KernelSofteningPolicy",
    "LaplacianKind",
    "LayeringMethod",
    "LayoutAxis",
    "LayoutGenerator",
    "LayoutNormalization",
    "LayoutStorage",
    "LayoutTransform",
    "LeidenObjective",
    "LinLogRepulsion",
    "ManifoldKind",
    "MetricTarget",
    "OneHopWeightingMode",
    "OrtmannPivotStrategy",
    "RerankSearchMode",
    "RtaWeighting",
    "SelLayoutBackend",
    "SelWeightMapping",
    "SfcCurveKind",
    "SgdScheduleKind",
    "SimmelianBackbonePolicy",
    "SolverStatus",
    "StressMajorizationBackend",
    "SuggestedGeometry",
    "TargetKind",
    "TorusCrossingDict",
    "TsNetBackend",
    "TwoHopRefinerStrategy",
    "TwoHopSamplingMode",
    "TwoHopScoringMode",
    "TwoHopWeightingMode",
]

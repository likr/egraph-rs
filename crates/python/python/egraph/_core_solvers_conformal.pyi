from __future__ import annotations

from typing import Any, Sequence, final

import numpy as np
import numpy.typing as npt

from ._core_core import Graph
from ._core_neighborhood import SparseProbabilities
from ._core_policies import Hop2Budget
from ._core_types import _IndexArrayLike, _MatrixArrayLike

_HopMatrixOrFlatLike = (
    npt.NDArray[np.integer[Any]] | Sequence[Sequence[int]] | Sequence[int]
)
_FloatPivotDistancesLike = (
    npt.NDArray[np.floating[Any]]
    | npt.NDArray[np.signedinteger[Any]]
    | Sequence[Sequence[float]]
    | Sequence[float]
)

__all__ = [
    "Evr2GatedBsmSchedule",
    "FieldAccelPolicy",
    "FieldRepulsionKernel",
    "MetricAnchorWeighting",
    "ScaleNormalizedPolishConfig",
    "TsNetStage",
    "UnifiedMetricAnchor",
    "evr2_gamma_target",
    "evr2_gated_bsm_schedule",
    "extract_1hop_tether_weights",
]

@final
class FieldRepulsionKernel:
    @staticmethod
    def cauchy() -> FieldRepulsionKernel: ...
    @staticmethod
    def generalized_cauchy(gamma: float) -> FieldRepulsionKernel: ...
    @staticmethod
    def screened_cauchy(
        screen_frac: float, min_screen: float = 2.0
    ) -> FieldRepulsionKernel: ...
    @property
    def kind(self) -> str: ...
    @property
    def gamma(self) -> float | None: ...
    @property
    def screen_frac(self) -> float | None: ...
    @property
    def min_screen(self) -> float | None: ...
    def __eq__(self, value: object, /) -> bool: ...
    def __repr__(self) -> str: ...

@final
class MetricAnchorWeighting:
    @staticmethod
    def balanced_inv_d2() -> MetricAnchorWeighting: ...
    @staticmethod
    def inverse_power(power: float) -> MetricAnchorWeighting: ...
    @staticmethod
    def long_range_gated(d_gate: float, power: float) -> MetricAnchorWeighting: ...
    @staticmethod
    def relative_long_range_gated(
        median_frac: float, power: float
    ) -> MetricAnchorWeighting: ...
    @property
    def kind(self) -> str: ...
    @property
    def power(self) -> float | None: ...
    @property
    def d_gate(self) -> float | None: ...
    @property
    def median_frac(self) -> float | None: ...
    def __eq__(self, value: object, /) -> bool: ...
    def __repr__(self) -> str: ...

@final
class UnifiedMetricAnchor:
    @staticmethod
    def from_hop_pivots(
        num_nodes: int,
        pivots: _IndexArrayLike,
        pivot_distances: _HopMatrixOrFlatLike,
        *,
        num_anchor_pivots: int | None = None,
        weighting: MetricAnchorWeighting | None = None,
        soft_eps: float = 1e-4,
    ) -> UnifiedMetricAnchor: ...
    @staticmethod
    def from_f64_pivots(
        num_nodes: int,
        pivots: _IndexArrayLike,
        pivot_distances: _FloatPivotDistancesLike,
        *,
        num_anchor_pivots: int | None = None,
        weighting: MetricAnchorWeighting | None = None,
        soft_eps: float = 1e-4,
    ) -> UnifiedMetricAnchor: ...
    @staticmethod
    def from_embedding_pivots(
        embedding: _MatrixArrayLike,
        pivots: _IndexArrayLike,
        *,
        num_anchor_pivots: int | None = None,
        min_dist: float = 1e-4,
        power: float = 2.0,
        soft_eps: float = 1e-4,
    ) -> UnifiedMetricAnchor: ...
    @property
    def num_nodes(self) -> int: ...
    @property
    def pivots(self) -> npt.NDArray[np.uint32]: ...
    @property
    def pivot_distances(self) -> npt.NDArray[np.float32]: ...
    @property
    def weights(self) -> npt.NDArray[np.float32]: ...
    @property
    def soft_eps(self) -> float: ...
    @property
    def scale_alpha(self) -> float: ...
    @property
    def sum_wd2(self) -> float: ...
    @property
    def active_fraction(self) -> float: ...
    def __repr__(self) -> str: ...

@final
class TsNetStage:
    def __new__(
        cls,
        iterations: int,
        *,
        exaggeration: float = 1.0,
        lambda_kl: float = 1.0,
        lambda_c: float = 0.0,
        lambda_r: float = 0.0,
        lambda_metric: float = 0.0,
        coercive_1hop: float = 0.0,
        spring_1hop: float = 0.0,
        spring_deadzone: float = 0.0,
        learning_rate: float | None = None,
        momentum: float | None = None,
        use_coarse_2hop: bool = False,
        w2: float | None = None,
        hop2_budget: Hop2Budget | None = None,
    ) -> TsNetStage: ...
    @property
    def iterations(self) -> int: ...
    @property
    def exaggeration(self) -> float: ...
    @property
    def lambda_kl(self) -> float: ...
    @property
    def lambda_c(self) -> float: ...
    @property
    def lambda_r(self) -> float: ...
    @property
    def lambda_metric(self) -> float: ...
    @property
    def coercive_1hop(self) -> float: ...
    @property
    def spring_1hop(self) -> float: ...
    @property
    def spring_deadzone(self) -> float: ...
    @property
    def learning_rate(self) -> float | None: ...
    @property
    def momentum(self) -> float | None: ...
    @property
    def use_coarse_2hop(self) -> bool: ...
    @property
    def w2(self) -> float | None: ...
    @property
    def hop2_budget(self) -> Hop2Budget | None: ...
    def __repr__(self) -> str: ...

def extract_1hop_tether_weights(
    graph: Graph,
    probs: SparseProbabilities,
    *,
    degree_exponent: float = 0.0,
) -> npt.NDArray[np.float32]: ...

@final
class FieldAccelPolicy:
    @staticmethod
    def legacy_jacobs() -> FieldAccelPolicy: ...
    @staticmethod
    def csafe_bcheb5_arn(
        *,
        k_cheb: int = 5,
        lambda0: float = 0.04,
        virial_init: bool = True,
    ) -> FieldAccelPolicy: ...
    @staticmethod
    def csafe_pcg_arn(
        *,
        k_cg: int = 5,
        virial_init: bool = True,
    ) -> FieldAccelPolicy: ...
    @property
    def kind(self) -> str: ...
    @property
    def k_cheb(self) -> int | None: ...
    @property
    def k_cg(self) -> int | None: ...
    @property
    def lambda0(self) -> float | None: ...
    @property
    def virial_init(self) -> bool: ...
    def __eq__(self, value: object, /) -> bool: ...
    def __repr__(self) -> str: ...

@final
class ScaleNormalizedPolishConfig:
    def __new__(
        cls,
        *,
        attr_b: float = 1.5,
        gamma_end: float = 1.5,
        polish_frac: float = 0.15,
    ) -> ScaleNormalizedPolishConfig: ...
    @property
    def attr_b(self) -> float: ...
    @property
    def gamma_end(self) -> float: ...
    @property
    def polish_frac(self) -> float: ...
    def __eq__(self, value: object, /) -> bool: ...
    def __repr__(self) -> str: ...

@final
class Evr2GatedBsmSchedule:
    @property
    def gate(self) -> float: ...
    @property
    def lambda_s1(self) -> float: ...
    @property
    def lambda_s2(self) -> float: ...
    @property
    def lambda_s3(self) -> float: ...
    @property
    def weighting(self) -> MetricAnchorWeighting: ...
    def __eq__(self, value: object, /) -> bool: ...
    def __repr__(self) -> str: ...

def evr2_gated_bsm_schedule(
    evr2_ghost_free: float,
    *,
    low_evr2: float = 0.30,
    span_evr2: float = 0.45,
    max_lambdas: tuple[float, float, float] = (0.25, 0.12, 0.06),
    median_frac: float = 0.4,
    power: float = 1.0,
) -> Evr2GatedBsmSchedule: ...

def evr2_gamma_target(evr2_ghost_free: float) -> float: ...

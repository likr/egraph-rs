from __future__ import annotations

from typing import final

__all__ = [
    "CoseRepulsionBackend",
    "FcoseQuality",
    "GibBoxLayoutMode",
    "GibIntraLayoutMode",
    "MetricTarget",
    "SelLayoutBackend",
    "SelWeightMapping",
    "SfcCurveKind",
]

@final
class GibBoxLayoutMode:
    SquarifiedTreemap: GibBoxLayoutMode
    ForceDirected: GibBoxLayoutMode
    def __int__(self) -> int: ...
    def __eq__(self, value: object, /) -> bool: ...
    def __ne__(self, value: object, /) -> bool: ...
    def __hash__(self) -> int: ...
    def __repr__(self) -> str: ...

@final
class GibIntraLayoutMode:
    Fr: GibIntraLayoutMode
    SgdFull: GibIntraLayoutMode
    YifanHu: GibIntraLayoutMode
    def __int__(self) -> int: ...
    def __eq__(self, value: object, /) -> bool: ...
    def __ne__(self, value: object, /) -> bool: ...
    def __hash__(self) -> int: ...
    def __repr__(self) -> str: ...

@final
class SfcCurveKind:
    Hilbert: SfcCurveKind
    Morton: SfcCurveKind
    def __int__(self) -> int: ...
    def __eq__(self, value: object, /) -> bool: ...
    def __ne__(self, value: object, /) -> bool: ...
    def __hash__(self) -> int: ...
    def __repr__(self) -> str: ...

@final
class SelWeightMapping:
    Sigmoid: SelWeightMapping
    Linear: SelWeightMapping
    Tanh: SelWeightMapping
    CustomLogistic: SelWeightMapping
    Binary: SelWeightMapping
    def __int__(self) -> int: ...
    def __eq__(self, value: object, /) -> bool: ...
    def __ne__(self, value: object, /) -> bool: ...
    def __hash__(self) -> int: ...
    def __repr__(self) -> str: ...

@final
class SelLayoutBackend:
    Fr: SelLayoutBackend
    TFdp: SelLayoutBackend
    def __int__(self) -> int: ...
    def __eq__(self, value: object, /) -> bool: ...
    def __ne__(self, value: object, /) -> bool: ...
    def __hash__(self) -> int: ...
    def __repr__(self) -> str: ...

@final
class CoseRepulsionBackend:
    Grid: CoseRepulsionBackend
    Exact: CoseRepulsionBackend
    def __int__(self) -> int: ...
    def __eq__(self, value: object, /) -> bool: ...
    def __ne__(self, value: object, /) -> bool: ...
    def __hash__(self) -> int: ...
    def __repr__(self) -> str: ...

@final
class FcoseQuality:
    Default: FcoseQuality
    Proof: FcoseQuality
    def __int__(self) -> int: ...
    def __eq__(self, value: object, /) -> bool: ...
    def __ne__(self, value: object, /) -> bool: ...
    def __hash__(self) -> int: ...
    def __repr__(self) -> str: ...

@final
class MetricTarget:
    ScaleNormalizedStress: MetricTarget
    SampledScaleNormalizedStress: MetricTarget
    GeodesicDistortion: MetricTarget
    CrossingNumber: MetricTarget
    CrossingEdges: MetricTarget
    CrossingAngle: MetricTarget
    SampledCrossingNumber: MetricTarget
    Crosslessness: MetricTarget
    SampledCrosslessness: MetricTarget
    TorusCrossingNumber: MetricTarget
    CrossingEdgesTorus: MetricTarget
    NeighborhoodPreservation1Hop: MetricTarget
    NeighborhoodPreservation1HopMacro: MetricTarget
    NeighborhoodPreservation2Hop: MetricTarget
    SampledNp1: MetricTarget
    SampledNp1Macro: MetricTarget
    SampledNp2: MetricTarget
    SampledDegreeRelativeNeighborhoodPreservation: MetricTarget
    GabrielGraphProperty: MetricTarget
    NodeResolution: MetricTarget
    RelativeNeighborhoodPreservation: MetricTarget
    GabrielGraphPreservation: MetricTarget
    DegreeRelativeNeighborhoodPreservation: MetricTarget
    DegreeGabrielGraphPreservation: MetricTarget
    DegreeConstrainedRelativeNeighborhoodPreservation: MetricTarget
    DegreeConstrainedGabrielGraphPreservation: MetricTarget
    AspectRatio: MetricTarget
    AngularResolution: MetricTarget
    MinimumAngle: MetricTarget
    MinimumAngleA1: MetricTarget
    LayoutDegeneracy: MetricTarget
    IdealEdgeLengths: MetricTarget
    PrismDistortion: MetricTarget
    AdjustedPatchNig: MetricTarget
    ClusterAreaFaithfulness: MetricTarget
    LandmarkStratifiedRta: MetricTarget
    DistanceConsistency: MetricTarget
    DistributionConsistency: MetricTarget
    ClassDensityMeasure: MetricTarget
    HistogramDensityMeasure: MetricTarget
    SepmeKnng: MetricTarget
    SepmeRng: MetricTarget
    SepmeGab: MetricTarget
    SepmeGong: MetricTarget
    NeighborhoodHit: MetricTarget
    SilhouetteScore: MetricTarget
    CalinskiHarabaszScore: MetricTarget
    DaviesBouldinScore: MetricTarget
    CqKmeansAri: MetricTarget
    CqKmeansAmi: MetricTarget
    CqHacHom: MetricTarget
    CqHacAmi: MetricTarget
    PairwiseDistanceOverlapError: MetricTarget
    SprawlterNn: MetricTarget
    NorMetrics: MetricTarget
    def __int__(self) -> int: ...
    def __eq__(self, value: object, /) -> bool: ...
    def __ne__(self, value: object, /) -> bool: ...
    def __hash__(self) -> int: ...
    def __repr__(self) -> str: ...

//! Canonical WebAssembly/TypeScript `#[wasm_bindgen]` C-like enums for layout baselines,
//! clustering, and quality evaluation metrics.

use wasm_bindgen::prelude::*;

use crate::enums::wasm_enum;

wasm_enum! {
    /// Quality objective for `leidenCommunities`.
    pub enum LeidenObjective => egraph::clustering::LeidenObjective {
        Modularity = 0 => Modularity,
        Cpm = 1 => Cpm,
    }
}

wasm_enum! {
    /// Graph Laplacian matrix variant for `laplacian`.
    pub enum LaplacianKind => egraph::linalg::LaplacianKind {
        Combinatorial = 0 => Combinatorial,
        SymmetricNormalized = 1 => SymmetricNormalized,
        RandomWalk = 2 => RandomWalk,
    }
}

wasm_enum! {
    /// Symmetric positive semi-definite Laplacian variant accepted by `AmgPcgSolver.fromGraphLaplacian`.
    pub enum AmgLaplacianKind => egraph::linalg::LaplacianKind {
        Combinatorial = 0 => Combinatorial,
        SymmetricNormalized = 1 => SymmetricNormalized,
    }
}

wasm_enum! {
    /// Hierarchical layering algorithm for directed acyclic graphs.
    pub enum LayeringMethod => egraph::layout::LayeringMethod {
        LongestPath = 0 => LongestPath,
        NetworkSimplex = 1 => NetworkSimplex,
    }
}

wasm_enum! {
    /// Repulsion weighting model for `LinLogSolver`.
    pub enum LinLogRepulsion => egraph::layout::LinLogRepulsion {
        EdgeRepulsion = 0 => EdgeRepulsion,
        NodeRepulsion = 1 => NodeRepulsion,
    }
}

wasm_enum! {
    /// Algorithm variant for `ForbidOverlapRemoval`.
    pub enum ForbidVariant => egraph::layout::ForbidVariant {
        Forbid = 0 => Forbid,
        ForbidPrime = 1 => ForbidPrime,
        SparseForbid = 2 => SparseForbid,
    }
}

wasm_enum! {
    /// Kernel family for `ScreenedPoissonField2d` and `ScreenedPoissonRefiner`.
    pub enum DensityFieldKernel => egraph::spatial::DensityFieldKernel {
        ScreenedPoisson = 0 => ScreenedPoisson,
        SingleGaussian = 1 => SingleGaussian,
    }
}

impl From<egraph::spatial::DensityFieldKernel> for DensityFieldKernel {
    fn from(value: egraph::spatial::DensityFieldKernel) -> Self {
        match value {
            egraph::spatial::DensityFieldKernel::ScreenedPoisson => Self::ScreenedPoisson,
            egraph::spatial::DensityFieldKernel::SingleGaussian => Self::SingleGaussian,
            _ => Self::ScreenedPoisson,
        }
    }
}

wasm_enum! {
    /// Coarse super-edge target length model for `CoarseBackbone`.
    pub enum CoarseEdgeLengthMode => egraph::layout::CoarseEdgeLengthMode {
        ConductanceInverse = 0 => ConductanceInverse,
        ResistanceCurvatureFlow = 1 => ResistanceCurvatureFlow,
    }
}

wasm_enum! {
    /// Coarse distance estimation backend for `CoarseBackbone`.
    pub enum CoarseDistanceBackend => egraph::layout::CoarseDistanceBackend {
        Rhgh = 0 => Rhgh,
        ChebyshevDog = 1 => ChebyshevDog,
        ShortestPath = 2 => ShortestPath,
    }
}

wasm_enum! {
    /// Cluster boundary refinement method for `ClusterRefineSolver` and `refineClusterLayout`.
    pub enum ClusterRefineMethod => egraph::layout::ClusterRefineMethod {
        Kmeans = 0 => Kmeans,
        Hac = 1 => Hac,
    }
}

wasm_enum! {
    /// Multigrid cycle schedule for `AmgPcgSolver`.
    pub enum AmgCyclePolicy => egraph::linalg::AmgCyclePolicy {
        VCycle = 0 => VCycle,
        AlternatingKCycle = 1 => AlternatingKCycle,
        FullKCycle = 2 => FullKCycle,
    }
}

wasm_enum! {
    /// Pairwise electrostatic attraction policy for `FdebSolver`.
    pub enum FdebElectrostaticPolicy => egraph::edge_routing::FdebElectrostaticPolicy {
        UnitForce = 0 => UnitForce,
        DistanceSoftened = 1 => DistanceSoftened,
    }
}

wasm_enum! {
    /// Simmelian edge scoring policy for `BackboneSolver` and `extractQuadrilateralBackbone`.
    pub enum SimmelianBackbonePolicy => egraph::layout::SimmelianBackbonePolicy {
        OneHopPrefixJaccard = 0 => OneHopPrefixJaccard,
        TwoHopC4InducedJaccard = 1 => TwoHopC4InducedJaccard,
        NormalizedQuadCount = 2 => NormalizedQuadCount,
    }
}

wasm_enum! {
    /// Layout optimization mode for `BackboneSolver`.
    pub enum BackboneLayoutMode => egraph::layout::BackboneLayoutMode {
        StressMajorization = 0 => StressMajorization,
        Sgd = 1 => Sgd,
    }
}

wasm_enum! {
    /// Outer cluster box arrangement mode for `GroupInABoxSolver`.
    pub enum GibBoxLayoutMode => egraph::layout::GibBoxLayoutMode {
        SquarifiedTreemap = 0 => SquarifiedTreemap,
        ForceDirected = 1 => ForceDirected,
    }
}

wasm_enum! {
    /// Intra-cluster layout solver for `GroupInABoxSolver`.
    pub enum GibIntraLayoutMode => egraph::layout::GibIntraLayoutMode {
        Fr = 0 => Fr,
        SgdFull = 1 => SgdFull,
        YifanHu = 2 => YifanHu,
    }
}

wasm_enum! {
    /// Space-filling curve ordering for `SfcLayout`.
    pub enum SfcCurveKind => egraph::layout::SfcCurveKind {
        Hilbert = 0 => Hilbert,
        Morton = 1 => Morton,
    }
}

wasm_enum! {
    /// Structural entropy edge-weight mapping for `SelLayoutSolver`.
    pub enum SelWeightMapping => egraph::layout::SelWeightMapping {
        Sigmoid = 0 => Sigmoid,
        Linear = 1 => Linear,
        Tanh = 2 => Tanh,
        CustomLogistic = 3 => CustomLogistic,
        Binary = 4 => Binary,
    }
}

wasm_enum! {
    /// Underlying layout solver backend for `SelLayoutSolver`.
    pub enum SelLayoutBackend => egraph::layout::SelLayoutBackend {
        Fr = 0 => Fr,
        TFdp = 1 => TFdp,
    }
}

wasm_enum! {
    /// Individual quality metric selectors passed to `evaluateMetrics`.
    pub enum MetricTarget => egraph::metrics::MetricTarget {
        ScaleNormalizedStress = 0 => ScaleNormalizedStress,
        SampledScaleNormalizedStress = 1 => SampledScaleNormalizedStress,
        GeodesicDistortion = 2 => GeodesicDistortion,
        CrossingNumber = 3 => CrossingNumber,
        CrossingEdges = 4 => CrossingEdges,
        CrossingAngle = 5 => CrossingAngle,
        SampledCrossingNumber = 6 => SampledCrossingNumber,
        Crosslessness = 7 => Crosslessness,
        SampledCrosslessness = 8 => SampledCrosslessness,
        TorusCrossingNumber = 9 => TorusCrossingNumber,
        CrossingEdgesTorus = 10 => CrossingEdgesTorus,
        NeighborhoodPreservation1Hop = 11 => NeighborhoodPreservation1Hop,
        NeighborhoodPreservation2Hop = 12 => NeighborhoodPreservation2Hop,
        SampledNp1 = 13 => SampledNp1,
        SampledNp2 = 14 => SampledNp2,
        GabrielGraphProperty = 15 => GabrielGraphProperty,
        NodeResolution = 16 => NodeResolution,
        RelativeNeighborhoodPreservation = 17 => RelativeNeighborhoodPreservation,
        GabrielGraphPreservation = 18 => GabrielGraphPreservation,
        AspectRatio = 19 => AspectRatio,
        AngularResolution = 20 => AngularResolution,
        MinimumAngle = 21 => MinimumAngle,
        MinimumAngleA1 = 22 => MinimumAngleA1,
        LayoutDegeneracy = 23 => LayoutDegeneracy,
        IdealEdgeLengths = 24 => IdealEdgeLengths,
        PrismDistortion = 25 => PrismDistortion,
        AdjustedPatchNig = 26 => AdjustedPatchNig,
        ClusterAreaFaithfulness = 27 => ClusterAreaFaithfulness,
        LandmarkStratifiedRta = 28 => LandmarkStratifiedRta,
        DistanceConsistency = 29 => DistanceConsistency,
        DistributionConsistency = 30 => DistributionConsistency,
        ClassDensityMeasure = 31 => ClassDensityMeasure,
        HistogramDensityMeasure = 32 => HistogramDensityMeasure,
        SepmeKnng = 33 => SepmeKnng,
        SepmeRng = 34 => SepmeRng,
        SepmeGab = 35 => SepmeGab,
        SepmeGong = 36 => SepmeGong,
        NeighborhoodHit = 37 => NeighborhoodHit,
        SilhouetteScore = 38 => SilhouetteScore,
        CalinskiHarabaszScore = 39 => CalinskiHarabaszScore,
        DaviesBouldinScore = 40 => DaviesBouldinScore,
        CqKmeansAri = 41 => CqKmeansAri,
        CqKmeansAmi = 42 => CqKmeansAmi,
        CqHacHom = 43 => CqHacHom,
        CqHacAmi = 44 => CqHacAmi,
        PairwiseDistanceOverlapError = 45 => PairwiseDistanceOverlapError,
        SprawlterNn = 46 => SprawlterNn,
        NorMetrics = 47 => NorMetrics,
        DegreeRelativeNeighborhoodPreservation = 48 => DegreeRelativeNeighborhoodPreservation,
        DegreeGabrielGraphPreservation = 49 => DegreeGabrielGraphPreservation,
        DegreeConstrainedRelativeNeighborhoodPreservation = 50 => DegreeConstrainedRelativeNeighborhoodPreservation,
        DegreeConstrainedGabrielGraphPreservation = 51 => DegreeConstrainedGabrielGraphPreservation,
        NeighborhoodPreservation1HopMacro = 52 => NeighborhoodPreservation1HopMacro,
        SampledNp1Macro = 53 => SampledNp1Macro,
        SampledDegreeRelativeNeighborhoodPreservation = 54 => SampledDegreeRelativeNeighborhoodPreservation,
    }
}

wasm_enum! {
    /// Spatial clearance index selector for `TwinDeclutterer`.
    pub enum ClearanceIndexKind => egraph::layout::ClearanceIndexKind {
        KdTree = 0 => KdTree,
        SortedX = 1 => SortedX,
    }
}

impl From<egraph::layout::ClearanceIndexKind> for ClearanceIndexKind {
    fn from(value: egraph::layout::ClearanceIndexKind) -> Self {
        match value {
            egraph::layout::ClearanceIndexKind::KdTree => Self::KdTree,
            egraph::layout::ClearanceIndexKind::SortedX => Self::SortedX,
            _ => Self::KdTree,
        }
    }
}

wasm_enum! {
    /// Intra-graph sibling repulsion acceleration backend for `CoseSolver` and `FcoseSolver`.
    pub enum CoseRepulsionBackend => egraph::layout::CoseRepulsionBackend {
        Grid = 0 => Grid,
        Exact = 1 => Exact,
    }
}

wasm_enum! {
    /// Quality preset for `FcoseDraftGenerator` and `FcoseSolver`.
    pub enum FcoseQuality => egraph::layout::FcoseQuality {
        Default = 0 => Default,
        Proof = 1 => Proof,
    }
}

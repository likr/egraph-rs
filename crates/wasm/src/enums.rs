//! Canonical WebAssembly/TypeScript `#[wasm_bindgen]` C-like enums.

use wasm_bindgen::prelude::*;

macro_rules! wasm_enum {
    (
        $(#[$meta:meta])*
        pub enum $Name:ident {
            $($Variant:ident = $val:expr),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        #[wasm_bindgen]
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub enum $Name {
            $($Variant = $val),+
        }

        impl TryFrom<usize> for $Name {
            type Error = ();

            fn try_from(value: usize) -> Result<Self, Self::Error> {
                match value {
                    $($val => Ok(Self::$Variant),)+
                    _ => Err(()),
                }
            }
        }
    };
    (
        $(#[$meta:meta])*
        pub enum $Name:ident => $Core:path {
            $($Variant:ident = $val:expr => $CoreVar:ident),+ $(,)?
        }
    ) => {
        wasm_enum! {
            $(#[$meta])*
            pub enum $Name {
                $($Variant = $val),+
            }
        }

        impl From<$Name> for $Core {
            fn from(value: $Name) -> Self {
                match value {
                    $($Name::$Variant => Self::$CoreVar,)+
                }
            }
        }
    };
}

wasm_enum! {
    /// Coordinate buffer target geometry for solvers and layout generators.
    pub enum TargetKind {
        Layout2d = 0,
        Layout3d = 1,
        LayoutNd = 2,
        Manifold2d = 3,
    }
}

wasm_enum! {
    /// Scalar edge-weight storage precision supported by WebAssembly `Graph`.
    pub enum WeightDtype {
        Float32 = 0,
    }
}

wasm_enum! {
    /// Non-Euclidean 2D manifold geometry for `ManifoldLayout2d`.
    pub enum ManifoldKind => egraph::core::ManifoldKind {
        HyperbolicPoincare = 0 => HyperbolicPoincare,
        HyperbolicLorentz = 1 => HyperbolicLorentz,
        Spherical = 2 => Spherical,
        Torus2d = 3 => Torus2d,
    }
}

impl From<egraph::core::ManifoldKind> for ManifoldKind {
    fn from(value: egraph::core::ManifoldKind) -> Self {
        match value {
            egraph::core::ManifoldKind::HyperbolicPoincare => Self::HyperbolicPoincare,
            egraph::core::ManifoldKind::HyperbolicLorentz => Self::HyperbolicLorentz,
            egraph::core::ManifoldKind::Spherical => Self::Spherical,
            egraph::core::ManifoldKind::Torus2d => Self::Torus2d,
            _ => Self::HyperbolicPoincare,
        }
    }
}

wasm_enum! {
    /// Coordinate axis selector for 1D separation projection on 2D layouts.
    pub enum LayoutAxis {
        X = 0,
        Y = 1,
    }
}

wasm_enum! {
    /// B-spline interpolation order for FFT density/kernel evaluation.
    pub enum InterpolationOrder => egraph::spatial::InterpolationOrder {
        Bilinear = 1 => Bilinear,
        Cubic = 3 => Cubic,
    }
}

wasm_enum! {
    /// Cooperative iterative solver lifecycle status.
    pub enum SolverStatus {
        Initialized = 0,
        Running = 1,
        Converged = 2,
        Completed = 3,
        Failed = 4,
    }
}

impl From<egraph::core::SolverStatus> for SolverStatus {
    fn from(value: egraph::core::SolverStatus) -> Self {
        match value {
            egraph::core::SolverStatus::Initialized => Self::Initialized,
            egraph::core::SolverStatus::Running => Self::Running,
            egraph::core::SolverStatus::Converged => Self::Converged,
            egraph::core::SolverStatus::Completed => Self::Completed,
            egraph::core::SolverStatus::Failed => Self::Failed,
            _ => Self::Failed,
        }
    }
}

wasm_enum! {
    /// Target 2D geometry suggested by link resistance curvature flow.
    pub enum SuggestedGeometry {
        Hyperbolic = 0,
        Spherical = 1,
        Torus = 2,
        Euclidean = 3,
    }
}

impl From<egraph::linalg::SuggestedGeometry> for SuggestedGeometry {
    fn from(value: egraph::linalg::SuggestedGeometry) -> Self {
        match value {
            egraph::linalg::SuggestedGeometry::HyperbolicPoincare => Self::Hyperbolic,
            egraph::linalg::SuggestedGeometry::Spherical => Self::Spherical,
            egraph::linalg::SuggestedGeometry::Torus2d => Self::Torus,
            egraph::linalg::SuggestedGeometry::Euclidean => Self::Euclidean,
            _ => Self::Euclidean,
        }
    }
}

wasm_enum! {
    /// Repulsion backend selector for `TsNetSolver`.
    pub enum TsNetBackend {
        Exact = 0,
        BarnesHut = 1,
        FitFft = 2,
        LinearFft = 3,
    }
}

wasm_enum! {
    /// Entropy repulsion kernel family for `TsNetSolver`.
    pub enum EntropyKernel => egraph::layout::EntropyKernel {
        InverseDistanceLinear = 0 => InverseDistanceLinear,
        InverseSquaredSoftened = 1 => InverseSquaredSoftened,
    }
}

wasm_enum! {
    /// Repulsion backend selector for `TFdpSolver`, `IbUmapSolver`, and `SelLayoutSolver`.
    pub enum FieldRepulsionBackend {
        Auto = 0,
        IbFft = 1,
        BarnesHut = 2,
        Exact = 3,
    }
}

wasm_enum! {
    /// Repulsion backend selector for `ForceAtlas2Solver`, `YifanHuSolver`, `LinLogSolver`, and `MaxentStressSolver`.
    pub enum ForceBackend {
        Auto = 0,
        Exact = 1,
        BarnesHut = 2,
    }
}

wasm_enum! {
    /// Repulsion backend selector for `FruchtermanReingoldSolver`.
    pub enum FrBackend {
        Auto = 0,
        Exact = 1,
        BarnesHut = 2,
        Grid = 3,
    }
}

wasm_enum! {
    /// Solver backend selector for `StressMajorizationSolver`.
    pub enum StressMajorizationBackend {
        Auto = 0,
        EuclideanPcg = 1,
        GeodesicGradient = 2,
    }
}

wasm_enum! {
    /// 2-hop pair sampling strategy for sparse 1+2-hop neighborhood extraction.
    pub enum TwoHopSamplingMode => egraph::neighborhood::TwoHopSamplingMode {
        DegreeOrderedHubSuppressed = 0 => DegreeOrderedHubSuppressed,
        TwoStepRandomWalk = 1 => TwoStepRandomWalk,
    }
}

impl From<egraph::neighborhood::TwoHopSamplingMode> for TwoHopSamplingMode {
    fn from(value: egraph::neighborhood::TwoHopSamplingMode) -> Self {
        match value {
            egraph::neighborhood::TwoHopSamplingMode::DegreeOrderedHubSuppressed => {
                Self::DegreeOrderedHubSuppressed
            }
            egraph::neighborhood::TwoHopSamplingMode::TwoStepRandomWalk => Self::TwoStepRandomWalk,
            _ => Self::TwoStepRandomWalk,
        }
    }
}

wasm_enum! {
    /// Step-size annealing schedule kind for `SgdSolver`.
    pub enum SgdScheduleKind => egraph::layout::SgdScheduleKind {
        Exponential = 0 => Exponential,
        Linear = 1 => Linear,
        Quadratic = 2 => Quadratic,
        Reciprocal = 3 => Reciprocal,
        Constant = 4 => Constant,
        Squared = 5 => Squared,
    }
}

wasm_enum! {
    /// Symmetrization mode for 3-tier sparse barrier repulsion weights.
    pub enum BarrierSymmetry => egraph::layout::BarrierSymmetry {
        SymMax = 0 => SymMax,
        SymAvg = 1 => SymAvg,
    }
}

wasm_enum! {
    /// Pivot selection strategy for Ortmann et al. (2016) sparse stress SGD.
    pub enum OrtmannPivotStrategy => egraph::layout::OrtmannPivotStrategy {
        KmeansSp = 0 => KMeansSp,
        MaxminRandomSp = 1 => MaxMinRandomSp,
        MaxminSp = 2 => MaxMinSp,
    }
}

wasm_enum! {
    /// Contrastive objective for `GraphCneSolver`.
    pub enum GraphCneObjective => egraph::layout::GraphCneObjective {
        InfoNce = 0 => InfoNce,
        NegTSne = 1 => NegTSne,
    }
}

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
    /// Two-hop affinity scoring strategy for row-normalized 1+2-hop affinities.
    pub enum TwoHopScoringMode => egraph::neighborhood::TwoHopScoringMode {
        LegacyUnnorm = 0 => UnnormalizedLogDegree,
        AdamicAdar = 1 => AdamicAdar,
        Jaccard = 2 => Jaccard,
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

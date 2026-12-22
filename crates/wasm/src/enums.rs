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

pub use crate::enums_baselines::*;
pub(crate) use wasm_enum;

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
    /// Two-hop affinity scoring strategy for row-normalized 1+2-hop affinities.
    pub enum TwoHopScoringMode => egraph::neighborhood::TwoHopScoringMode {
        UnnormalizedLogDegree = 0 => UnnormalizedLogDegree,
        AdamicAdar = 1 => AdamicAdar,
        Jaccard = 2 => Jaccard,
    }
}

wasm_enum! {
    /// Two-hop pair weighting rule applied before row-normalized 1+2-hop affinity normalization.
    pub enum TwoHopWeightingMode => egraph::neighborhood::TwoHopWeightingMode {
        Uniform = 0 => Uniform,
        EmpiricalRandomWalk = 1 => EmpiricalRandomWalk,
    }
}

wasm_enum! {
    /// Octave-stratum aggregation weighting for `landmarkStratifiedRta*` and `evaluateMetrics`.
    pub enum RtaWeighting => egraph::metrics::RtaWeighting {
        MicroPopulation = 0 => MicroPopulation,
        MacroOctave = 1 => MacroOctave,
    }
}

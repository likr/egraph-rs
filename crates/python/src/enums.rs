//! Native PyO3 enum classes registered on `egraph._core`.
//!
//! Replaces legacy string-based mode, target, dtype, backend, and metric specifications
//! with typed C-like Python enum classes supporting equality, integer comparison, hashing,
//! and canonical `"EnumName.VariantName"` representations.

use egraph::clustering::LeidenObjective;
use egraph::core::{ManifoldKind, SolverStatus};
use egraph::layout::{
    BackboneLayoutMode, BarrierSymmetry, ClusterRefineMethod, CoarseDistanceBackend,
    CoarseEdgeLengthMode, CoseRepulsionBackend, FcoseQuality, ForbidVariant, GibBoxLayoutMode,
    GibIntraLayoutMode, GraphCneObjective, LayeringMethod, LinLogRepulsion, OrtmannPivotStrategy,
    SelLayoutBackend, SelWeightMapping, SfcCurveKind, SgdScheduleKind,
};
use egraph::linalg::{LaplacianKind, SuggestedGeometry};
use egraph::metrics::MetricTarget;
use egraph::neighborhood::TwoHopSamplingMode;
use egraph::spatial::{DensityFieldKernel, InterpolationOrder};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyBool;

macro_rules! py_enum {
    (
        $(#[$meta:meta])*
        pub enum $rust_ty:ident (name = $py_name:literal) {
            $(
                $(#[$vmeta:meta])*
                $variant:ident = $disc:expr
            ),* $(,)?
        }
    ) => {
        $(#[$meta])*
        #[pyclass(
            name = $py_name,
            module = "egraph._core",
            eq,
            eq_int,
            frozen,
            hash,
            from_py_object
        )]
        #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
        pub enum $rust_ty {
            $(
                $(#[$vmeta])*
                $variant = $disc,
            )*
        }

        impl $rust_ty {
            /// Canonical `"EnumName.VariantName"` representation string.
            #[allow(dead_code)]
            pub(crate) const fn repr_str(self) -> &'static str {
                match self {
                    $(
                        Self::$variant => concat!($py_name, ".", stringify!($variant)),
                    )*
                }
            }
        }
    };
}

macro_rules! py_enum_mapped {
    (
        $(#[$meta:meta])*
        pub enum $rust_ty:ident (name = $py_name:literal) <-> $core_ty:path {
            $(
                $(#[$vmeta:meta])*
                $variant:ident = $disc:expr => $core_variant:ident
            ),* $(,)?
        }
    ) => {
        py_enum! {
            $(#[$meta])*
            pub enum $rust_ty (name = $py_name) {
                $(
                    $(#[$vmeta])*
                    $variant = $disc,
                )*
            }
        }

        impl $rust_ty {
            /// Convert this Python enum variant into its Rust core counterpart.
            #[allow(dead_code)]
            pub(crate) const fn to_core(self) -> $core_ty {
                match self {
                    $(Self::$variant => <$core_ty>::$core_variant,)*
                }
            }

            /// Convert a Rust core enum variant into this Python enum.
            #[allow(dead_code, unreachable_patterns)]
            pub(crate) fn from_core(core: $core_ty) -> Self {
                match core {
                    $(<$core_ty>::$core_variant => Self::$variant,)*
                    _ => unreachable!(concat!("unsupported variant for ", $py_name)),
                }
            }
        }
    };
}

py_enum! {
    /// Target layout buffer kind for solvers and generators.
    pub enum PyTargetKind (name = "TargetKind") {
        /// 2D Euclidean `Layout2d` target.
        Layout2d = 0,
        /// 3D Euclidean `Layout3d` target.
        Layout3d = 1,
        /// Arbitrary-dimensional Euclidean `LayoutNd` target.
        LayoutNd = 2,
        /// 2D non-Euclidean `ManifoldLayout2d` target.
        Manifold2d = 3,
    }
}

py_enum! {
    /// Floating-point scalar precision for graphs, layouts, and solvers.
    pub enum PyDtype (name = "Dtype") {
        /// 64-bit IEEE-754 double precision (`f64`).
        Float64 = 0,
        /// 32-bit IEEE-754 single precision (`f32`).
        Float32 = 1,
    }
}

impl PyDtype {
    /// Convert `PyDtype` into internal `ScalarDtype`.
    #[allow(dead_code)]
    pub(crate) const fn to_scalar(self) -> crate::ffi_convert::ScalarDtype {
        match self {
            Self::Float64 => crate::ffi_convert::ScalarDtype::F64,
            Self::Float32 => crate::ffi_convert::ScalarDtype::F32,
        }
    }

    /// Convert internal `ScalarDtype` into `PyDtype`.
    #[allow(dead_code)]
    pub(crate) const fn from_scalar(dtype: crate::ffi_convert::ScalarDtype) -> Self {
        match dtype {
            crate::ffi_convert::ScalarDtype::F64 => Self::Float64,
            crate::ffi_convert::ScalarDtype::F32 => Self::Float32,
        }
    }
}

py_enum_mapped! {
    /// Non-Euclidean 2D manifold geometry for `ManifoldLayout2d`.
    pub enum PyManifoldKind (name = "ManifoldKind") <-> ManifoldKind {
        /// 2D Poincaré unit disk model of hyperbolic space.
        HyperbolicPoincare = 0 => HyperbolicPoincare,
        /// 2D hyperboloid (Lorentz) model of hyperbolic space.
        HyperbolicLorentz = 1 => HyperbolicLorentz,
        /// 2D unit sphere parameterized by `(longitude, colatitude)`.
        Spherical = 2 => Spherical,
        /// 2D flat periodic torus `[0, 1)^2`.
        Torus2d = 3 => Torus2d,
    }
}

py_enum! {
    /// Coordinate axis for 2D constraint projection (`project_layout_axis`).
    pub enum PyLayoutAxis (name = "LayoutAxis") {
        /// Horizontal X axis (`0`).
        X = 0,
        /// Vertical Y axis (`1`).
        Y = 1,
    }
}

impl PyLayoutAxis {
    /// Return the zero-based axis index (`0` or `1`).
    pub(crate) const fn index(self) -> usize {
        self as usize
    }
}

/// Extractor accepting either `LayoutAxis` or an integer (`0` / `1`), rejecting strings and bools.
#[derive(Clone, Copy)]
pub(crate) struct LayoutAxisArg(pub(crate) usize);

impl<'a, 'py> FromPyObject<'a, 'py> for LayoutAxisArg {
    type Error = PyErr;

    fn extract(ob: pyo3::Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(axis) = ob.extract::<PyLayoutAxis>() {
            return Ok(Self(axis.index()));
        }
        if ob.is_instance_of::<PyBool>() {
            return Err(PyTypeError::new_err(
                "axis must be a LayoutAxis or integer, not bool",
            ));
        }
        let val = ob.extract::<usize>().map_err(|_| {
            PyTypeError::new_err("axis must be a LayoutAxis or non-negative integer")
        })?;
        Ok(Self(val))
    }
}

py_enum_mapped! {
    /// Polynomial interpolation order for interpolation-based FFT (`ibFFT`) repulsion.
    pub enum PyInterpolationOrder (name = "InterpolationOrder") <-> InterpolationOrder {
        /// Piecewise bilinear `2x2` stencil (`p = 1`).
        Bilinear = 1 => Bilinear,
        /// Cubic `4x4` stencil (`p = 3`).
        Cubic = 3 => Cubic,
    }
}

/// Extractor accepting either `InterpolationOrder` or an integer (`1` / `3`), rejecting strings and bools.
#[derive(Clone, Copy)]
pub(crate) struct InterpolationOrderArg(pub(crate) usize);

impl<'a, 'py> FromPyObject<'a, 'py> for InterpolationOrderArg {
    type Error = PyErr;

    fn extract(ob: pyo3::Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(order) = ob.extract::<PyInterpolationOrder>() {
            return Ok(Self(order as usize));
        }
        if ob.is_instance_of::<PyBool>() {
            return Err(PyTypeError::new_err(
                "interpolation_order must be InterpolationOrder or int, not bool",
            ));
        }
        let val = ob.extract::<usize>().map_err(|_| {
            PyTypeError::new_err("interpolation_order must be InterpolationOrder or int")
        })?;
        Ok(Self(val))
    }
}

py_enum! {
    /// Execution status of an iterative solver.
    pub enum PySolverStatus (name = "SolverStatus") {
        /// Solver is initialized and has not executed any step yet.
        Initialized = 0,
        /// Solver is running with remaining iterations.
        Running = 1,
        /// Solver terminated early upon satisfying its convergence criterion.
        Converged = 2,
        /// Solver completed all scheduled iterations.
        Completed = 3,
        /// Solver encountered a fatal breakdown.
        Failed = 4,
    }
}

impl PySolverStatus {
    /// Convert a Rust core `SolverStatus` to `PySolverStatus`.
    pub(crate) fn from_core(status: SolverStatus) -> Self {
        match status {
            SolverStatus::Initialized => Self::Initialized,
            SolverStatus::Running => Self::Running,
            SolverStatus::Converged => Self::Converged,
            SolverStatus::Completed => Self::Completed,
            SolverStatus::Failed => Self::Failed,
            _ => Self::Failed,
        }
    }
}

py_enum! {
    /// Suggested 2D geometry regime inferred by resistance curvature flow.
    pub enum PySuggestedGeometry (name = "SuggestedGeometry") {
        /// Negative-curvature hyperbolic geometry.
        Hyperbolic = 0,
        /// Positive-curvature spherical geometry.
        Spherical = 1,
        /// Flat periodic toroidal geometry.
        Torus = 2,
        /// Flat Euclidean plane geometry.
        Euclidean = 3,
    }
}

impl PySuggestedGeometry {
    /// Convert a Rust core `SuggestedGeometry` to `PySuggestedGeometry`.
    pub(crate) fn from_core(geom: SuggestedGeometry) -> Self {
        match geom {
            SuggestedGeometry::HyperbolicPoincare => Self::Hyperbolic,
            SuggestedGeometry::Spherical => Self::Spherical,
            SuggestedGeometry::Torus2d => Self::Torus,
            SuggestedGeometry::Euclidean => Self::Euclidean,
            _ => Self::Euclidean,
        }
    }
}

py_enum! {
    /// Repulsion backend for `TsNetSolver`.
    pub enum PyTsNetBackend (name = "TsNetBackend") {
        /// Automatic backend selection for the active target geometry.
        Auto = 0,
        /// Automatic 2D backend (`Exact` for small graphs, `LinearFft` above threshold).
        Auto2d = 1,
        /// Automatic 3D backend (`Exact` for small graphs, `BarnesHut` above threshold).
        Auto3d = 2,
        /// Exact pairwise repulsion.
        Exact = 3,
        /// Spatial tree Barnes-Hut approximation.
        BarnesHut = 4,
        /// FIt-SNE style FFT interpolation (2D only).
        FitFft = 5,
        /// Linear-grid FFT interpolation (2D only).
        LinearFft = 6,
    }
}

py_enum! {
    /// Repulsion backend for `TFdpSolver`, `IbUmapSolver`, and `SelLayoutSolver`.
    pub enum PyFieldRepulsionBackend (name = "FieldRepulsionBackend") {
        /// Automatic backend selection for the active target geometry.
        Auto = 0,
        /// Interpolation-based FFT field evaluation (`ibFFT`, 2D only).
        IbFft = 1,
        /// Spatial tree Barnes-Hut approximation.
        BarnesHut = 2,
        /// Exact pairwise repulsion.
        Exact = 3,
    }
}

py_enum! {
    /// Repulsion backend for `ForceAtlas2Solver`, `YifanHuSolver`, `LinLogSolver`, and `MaxentStressSolver`.
    pub enum PyForceBackend (name = "ForceBackend") {
        /// Automatic backend selection (`Exact` for small graphs, `BarnesHut` above threshold).
        Auto = 0,
        /// Exact pairwise repulsion.
        Exact = 1,
        /// Spatial tree Barnes-Hut approximation.
        BarnesHut = 2,
    }
}

py_enum! {
    /// Repulsion backend for `FruchtermanReingoldSolver` and `SelLayoutSolver` FR configs.
    pub enum PyFrBackend (name = "FrBackend") {
        /// Automatic backend selection.
        Auto = 0,
        /// Exact pairwise repulsion.
        Exact = 1,
        /// Spatial tree Barnes-Hut approximation.
        BarnesHut = 2,
        /// Spatial grid cell approximation (2D only).
        Grid = 3,
    }
}

py_enum! {
    /// Solver strategy backend for `StressMajorizationSolver`.
    pub enum PyStressMajorizationBackend (name = "StressMajorizationBackend") {
        /// Automatic selection (`EuclideanPcg` on Euclidean targets, `GeodesicGradient` on manifolds).
        Auto = 0,
        /// Preconditioned Conjugate Gradient majorization (Euclidean targets only).
        EuclideanPcg = 1,
        /// Geodesic gradient majorization (Euclidean and manifold targets).
        GeodesicGradient = 2,
    }
}

py_enum_mapped! {
    /// Sampling mode for 1+2-hop neighborhood extraction and row-normalized probabilities.
    pub enum PyTwoHopSamplingMode (name = "TwoHopSamplingMode") <-> TwoHopSamplingMode {
        /// Degree-ordered hub-suppressed 2-hop sampling.
        DegreeOrderedHubSuppressed = 0 => DegreeOrderedHubSuppressed,
        /// Two-step random-walk 2-hop sampling.
        TwoStepRandomWalk = 1 => TwoStepRandomWalk,
    }
}

py_enum_mapped! {
    /// Learning-rate decay schedule for `SgdSolver` and `Sgd2Solver`.
    pub enum PySgdScheduleKind (name = "SgdScheduleKind") <-> SgdScheduleKind {
        /// Exponential decay schedule (Zheng et al. 2019).
        Exponential = 0 => Exponential,
        /// Linear decay schedule.
        Linear = 1 => Linear,
        /// Quadratic decay schedule.
        Quadratic = 2 => Quadratic,
        /// Reciprocal decay schedule.
        Reciprocal = 3 => Reciprocal,
        /// Constant step-size schedule.
        Constant = 4 => Constant,
        /// Squared-step decay schedule.
        Squared = 5 => Squared,
    }
}

py_enum_mapped! {
    /// Symmetrization rule for sparse barrier attraction/hinge pairs.
    pub enum PyBarrierSymmetry (name = "BarrierSymmetry") <-> BarrierSymmetry {
        /// Symmetric maximum affinity (`max(p_{i|j}, p_{j|i})`).
        SymMax = 0 => SymMax,
        /// Symmetric average affinity (`0.5 * (p_{i|j} + p_{j|i})`).
        SymAvg = 1 => SymAvg,
    }
}

py_enum_mapped! {
    /// Pivot selection strategy for Ortmann et al. (2016) Sparse Stress SGD.
    #[allow(clippy::enum_variant_names)]
    pub enum PyOrtmannPivotStrategy (name = "OrtmannPivotStrategy") <-> OrtmannPivotStrategy {
        /// k-means shortest-path pivot selection.
        KmeansSp = 0 => KMeansSp,
        /// MaxMin shortest-path pivot selection with random seed start.
        MaxminRandomSp = 1 => MaxMinRandomSp,
        /// Deterministic MaxMin shortest-path pivot selection.
        MaxminSp = 2 => MaxMinSp,
    }
}

py_enum_mapped! {
    /// Contrastive objective function for `GraphCneSolver`.
    pub enum PyGraphCneObjective (name = "GraphCneObjective") <-> GraphCneObjective {
        /// InfoNCE contrastive objective.
        InfoNce = 0 => InfoNce,
        /// Negative-sampled Student-t SNE objective.
        NegTSne = 1 => NegTSne,
    }
}

py_enum_mapped! {
    /// Quality objective function for `leiden_communities`.
    pub enum PyLeidenObjective (name = "LeidenObjective") <-> LeidenObjective {
        /// Newman-Girvan modularity objective.
        Modularity = 0 => Modularity,
        /// Constant Potts Model (`CPM`) objective.
        Cpm = 1 => Cpm,
    }
}

py_enum_mapped! {
    /// Graph Laplacian variant for `laplacian`.
    pub enum PyLaplacianKind (name = "LaplacianKind") <-> LaplacianKind {
        /// Unnormalized combinatorial Laplacian `L = D - A`.
        Combinatorial = 0 => Combinatorial,
        /// Symmetric normalized Laplacian `L_sym = I - D^{-1/2} A D^{-1/2}`.
        SymmetricNormalized = 1 => SymmetricNormalized,
        /// Random-walk normalized Laplacian `L_rw = I - D^{-1} A`.
        RandomWalk = 2 => RandomWalk,
    }
}

py_enum! {
    /// Symmetric positive-semidefinite graph Laplacian variant for `AmgPcgSolver.from_graph_laplacian`.
    pub enum PyAmgLaplacianKind (name = "AmgLaplacianKind") {
        /// Unnormalized combinatorial Laplacian `L = D - A`.
        Combinatorial = 0,
        /// Symmetric normalized Laplacian `L_sym = I - D^{-1/2} A D^{-1/2}`.
        SymmetricNormalized = 1,
    }
}

impl PyAmgLaplacianKind {
    /// Convert to `egraph::linalg::LaplacianKind`.
    pub(crate) const fn to_core(self) -> LaplacianKind {
        match self {
            Self::Combinatorial => LaplacianKind::Combinatorial,
            Self::SymmetricNormalized => LaplacianKind::SymmetricNormalized,
        }
    }
}

py_enum_mapped! {
    /// Directed acyclic graph layer assignment algorithm for `assign_layers`.
    pub enum PyLayeringMethod (name = "LayeringMethod") <-> LayeringMethod {
        /// Longest-path topological layering.
        LongestPath = 0 => LongestPath,
        /// Gansner et al. (1993) network simplex layering.
        NetworkSimplex = 1 => NetworkSimplex,
    }
}

py_enum_mapped! {
    /// Repulsion weighting model for `LinLogSolver`.
    pub enum PyLinLogRepulsion (name = "LinLogRepulsion") <-> LinLogRepulsion {
        /// Edge-repulsion LinLog energy (`r_i = deg(i)`).
        EdgeRepulsion = 0 => EdgeRepulsion,
        /// Node-repulsion LinLog energy (`r_i = 1`).
        NodeRepulsion = 1 => NodeRepulsion,
    }
}

py_enum_mapped! {
    /// Algorithm variant for `ForbidOverlapRemoval`.
    pub enum PyForbidVariant (name = "ForbidVariant") <-> ForbidVariant {
        /// Original FORBID overlap removal.
        Forbid = 0 => Forbid,
        /// FORBID' variant with improved edge preservation.
        ForbidPrime = 1 => ForbidPrime,
        /// Sparse FORBID variant.
        SparseForbid = 2 => SparseForbid,
    }
}

py_enum_mapped! {
    /// Spatial convolution kernel for `ScreenedPoissonField2d` and `ScreenedPoissonRefiner`.
    pub enum PyDensityFieldKernel (name = "DensityFieldKernel") <-> DensityFieldKernel {
        /// Screened Poisson Green's function kernel `(I - l^2 Delta)^{-1}`.
        ScreenedPoisson = 0 => ScreenedPoisson,
        /// Single isotropic Gaussian kernel.
        SingleGaussian = 1 => SingleGaussian,
    }
}

py_enum_mapped! {
    /// Edge-length weighting mode for `CoarseBackbone`.
    pub enum PyCoarseEdgeLengthMode (name = "CoarseEdgeLengthMode") <-> CoarseEdgeLengthMode {
        /// Inverse inter-community conductance edge lengths.
        ConductanceInverse = 0 => ConductanceInverse,
        /// Resistance-curvature-flow reweighted edge lengths.
        ResistanceCurvatureFlow = 1 => ResistanceCurvatureFlow,
    }
}

py_enum_mapped! {
    /// All-pairs coarse distance backend for `CoarseBackbone`.
    pub enum PyCoarseDistanceBackend (name = "CoarseDistanceBackend") <-> CoarseDistanceBackend {
        /// Regularized Harmonic / Heat Geodesic distance.
        Rhgh = 0 => Rhgh,
        /// Regularized Difference-of-Gaussians Chebyshev distance.
        ChebyshevDog = 1 => ChebyshevDog,
        /// Exact all-pairs shortest path distance.
        ShortestPath = 2 => ShortestPath,
    }
}

py_enum_mapped! {
    /// Clustering refinement method for `ClusterRefineSolver` and `refine_cluster_layout`.
    pub enum PyClusterRefineMethod (name = "ClusterRefineMethod") <-> ClusterRefineMethod {
        /// k-means clustering refinement.
        Kmeans = 0 => Kmeans,
        /// Hierarchical agglomerative clustering (`HAC`) refinement.
        Hac = 1 => Hac,
    }
}

py_enum_mapped! {
    /// Layout optimization mode for `BackboneSolver`.
    pub enum PyBackboneLayoutMode (name = "BackboneLayoutMode") <-> BackboneLayoutMode {
        /// Full stress majorization on weighted backbone edges.
        StressMajorization = 0 => StressMajorization,
        /// Stochastic gradient descent on weighted backbone edges.
        Sgd = 1 => Sgd,
    }
}

py_enum_mapped! {
    /// Inter-group box arrangement mode for `GroupInABoxSolver`.
    pub enum PyGibBoxLayoutMode (name = "GibBoxLayoutMode") <-> GibBoxLayoutMode {
        /// Squarified treemap group box packing (`TR-GIB`).
        SquarifiedTreemap = 0 => SquarifiedTreemap,
        /// Force-directed group box packing (`FD-GIB`).
        ForceDirected = 1 => ForceDirected,
    }
}

py_enum_mapped! {
    /// Intra-group layout mode for `GroupInABoxSolver`.
    pub enum PyGibIntraLayoutMode (name = "GibIntraLayoutMode") <-> GibIntraLayoutMode {
        /// Fruchterman-Reingold intra-group layout.
        Fr = 0 => Fr,
        /// Full-stress SGD intra-group layout.
        SgdFull = 1 => SgdFull,
        /// Yifan Hu multilevel intra-group layout.
        YifanHu = 2 => YifanHu,
    }
}

py_enum_mapped! {
    /// Space-filling curve type for `SfcLayout`.
    pub enum PySfcCurveKind (name = "SfcCurveKind") <-> SfcCurveKind {
        /// 2D Hilbert space-filling curve.
        Hilbert = 0 => Hilbert,
        /// 2D Morton (Z-order) space-filling curve.
        Morton = 1 => Morton,
    }
}

py_enum_mapped! {
    /// Structural entropy weight modulation mapping for `SelLayoutSolver`.
    pub enum PySelWeightMapping (name = "SelWeightMapping") <-> SelWeightMapping {
        /// Standard sigmoid mapping.
        Sigmoid = 0 => Sigmoid,
        /// Linear weight mapping.
        Linear = 1 => Linear,
        /// Hyperbolic tangent mapping.
        Tanh = 2 => Tanh,
        /// Tunable logistic mapping.
        CustomLogistic = 3 => CustomLogistic,
        /// Binary threshold mapping.
        Binary = 4 => Binary,
    }
}

py_enum_mapped! {
    /// Underlying layout solver backend for `SelLayoutSolver`.
    pub enum PySelLayoutBackend (name = "SelLayoutBackend") <-> SelLayoutBackend {
        /// Fruchterman-Reingold layout backend.
        Fr = 0 => Fr,
        /// t-FDP layout backend.
        TFdp = 1 => TFdp,
    }
}

py_enum_mapped! {
    /// Intra-graph sibling repulsion backend for `CoseSolver` and `FcoseSolver`.
    pub enum PyCoseRepulsionBackend (name = "CoseRepulsionBackend") <-> CoseRepulsionBackend {
        /// Spatial cell grid for $O(|V|)$ average-case range-limited sibling repulsion.
        Grid = 0 => Grid,
        /// Exact $O(|V_{\text{owner}}|^2)$ pairwise sibling repulsion within `repulsion_range`.
        Exact = 1 => Exact,
    }
}

py_enum_mapped! {
    /// Quality preset for `FcoseConfig` (`Default` vs `Proof`).
    pub enum PyFcoseQuality (name = "FcoseQuality") <-> FcoseQuality {
        /// Balanced speed/quality preset (`max_iterations=2500`, `sampling_size=50`).
        Default = 0 => Default,
        /// Higher-accuracy preset (`max_iterations=4000`, `sampling_size=100`).
        Proof = 1 => Proof,
    }
}

py_enum_mapped! {
    /// Quality metric selector for `evaluate_metrics`.
    #[allow(missing_docs)]
    pub enum PyMetricTarget (name = "MetricTarget") <-> MetricTarget {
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
        DegreeRelativeNeighborhoodPreservation = 48 => DegreeRelativeNeighborhoodPreservation,
        DegreeGabrielGraphPreservation = 49 => DegreeGabrielGraphPreservation,
        DegreeConstrainedRelativeNeighborhoodPreservation = 50 => DegreeConstrainedRelativeNeighborhoodPreservation,
        DegreeConstrainedGabrielGraphPreservation = 51 => DegreeConstrainedGabrielGraphPreservation,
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
    }
}

/// Register all 36 native enum classes on `egraph._core`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTargetKind>()?;
    m.add_class::<PyDtype>()?;
    m.add_class::<PyManifoldKind>()?;
    m.add_class::<PyLayoutAxis>()?;
    m.add_class::<PyInterpolationOrder>()?;
    m.add_class::<PySolverStatus>()?;
    m.add_class::<PySuggestedGeometry>()?;
    m.add_class::<PyTsNetBackend>()?;
    m.add_class::<PyFieldRepulsionBackend>()?;
    m.add_class::<PyForceBackend>()?;
    m.add_class::<PyFrBackend>()?;
    m.add_class::<PyStressMajorizationBackend>()?;
    m.add_class::<PyTwoHopSamplingMode>()?;
    m.add_class::<PySgdScheduleKind>()?;
    m.add_class::<PyBarrierSymmetry>()?;
    m.add_class::<PyOrtmannPivotStrategy>()?;
    m.add_class::<PyGraphCneObjective>()?;
    m.add_class::<PyLeidenObjective>()?;
    m.add_class::<PyLaplacianKind>()?;
    m.add_class::<PyAmgLaplacianKind>()?;
    m.add_class::<PyLayeringMethod>()?;
    m.add_class::<PyLinLogRepulsion>()?;
    m.add_class::<PyForbidVariant>()?;
    m.add_class::<PyDensityFieldKernel>()?;
    m.add_class::<PyCoarseEdgeLengthMode>()?;
    m.add_class::<PyCoarseDistanceBackend>()?;
    m.add_class::<PyClusterRefineMethod>()?;
    m.add_class::<PyBackboneLayoutMode>()?;
    m.add_class::<PyGibBoxLayoutMode>()?;
    m.add_class::<PyGibIntraLayoutMode>()?;
    m.add_class::<PySfcCurveKind>()?;
    m.add_class::<PySelWeightMapping>()?;
    m.add_class::<PySelLayoutBackend>()?;
    m.add_class::<PyCoseRepulsionBackend>()?;
    m.add_class::<PyFcoseQuality>()?;
    m.add_class::<PyMetricTarget>()?;
    Ok(())
}

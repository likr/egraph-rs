//! Extended layout, spectral, community, and evaluation enum bindings for `egraph._core`.

use egraph::edge_routing::FdebElectrostaticPolicy;
use egraph::layout::{
    BackboneLayoutMode, ClusterRefineMethod, CoarseDistanceBackend, CoarseEdgeLengthMode,
    CoseRepulsionBackend, FcoseQuality, ForbidVariant, GibBoxLayoutMode, GibIntraLayoutMode,
    LayeringMethod, LinLogRepulsion, SelLayoutBackend, SelWeightMapping, SfcCurveKind,
    SimmelianBackbonePolicy,
};
use egraph::linalg::{AmgCyclePolicy, LaplacianKind};
use egraph::metrics::MetricTarget;
use egraph::spatial::DensityFieldKernel;
use pyo3::prelude::*;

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
    /// Multigrid cycle schedule for `AmgPcgSolver`.
    #[allow(clippy::enum_variant_names)]
    pub enum PyAmgCyclePolicy (name = "AmgCyclePolicy") <-> AmgCyclePolicy {
        /// Standard linear AMG V-cycle (`gamma = 1`).
        VCycle = 0 => VCycle,
        /// Notay alternating K-cycle (2-step inner Krylov on even levels, V-cycle on odd levels).
        AlternatingKCycle = 1 => AlternatingKCycle,
        /// Full Notay nonlinear K-cycle (2-step inner Krylov at every coarse level).
        FullKCycle = 2 => FullKCycle,
    }
}

py_enum_mapped! {
    /// Pairwise electrostatic attraction policy for `FdebSolver`.
    pub enum PyFdebElectrostaticPolicy (name = "FdebElectrostaticPolicy") <-> FdebElectrostaticPolicy {
        /// Original fixed-magnitude unit electrostatic attraction (`||f|| = C_e`).
        UnitForce = 0 => UnitForce,
        /// Distance-softened electrostatic attraction eliminating period-2 chattering.
        DistanceSoftened = 1 => DistanceSoftened,
    }
}

py_enum_mapped! {
    /// Simmelian edge scoring policy for `BackboneSolver` and `extract_quadrilateral_backbone`.
    pub enum PySimmelianBackbonePolicy (name = "SimmelianBackbonePolicy") <-> SimmelianBackbonePolicy {
        /// Nocaj et al. (2015) 1-hop prefix-Jaccard on quadrangle-ranked neighborhoods.
        OneHopPrefixJaccard = 0 => OneHopPrefixJaccard,
        /// Two-hop C4-induced prefix-Jaccard over quadrangle and triangle witnesses.
        TwoHopC4InducedJaccard = 1 => TwoHopC4InducedJaccard,
        /// Direct normalized quadrangle embeddedness `q(u, v) / sqrt(q(u) * q(v))`.
        NormalizedQuadCount = 2 => NormalizedQuadCount,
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
        NeighborhoodPreservation1HopMacro = 52 => NeighborhoodPreservation1HopMacro,
        NeighborhoodPreservation2Hop = 12 => NeighborhoodPreservation2Hop,
        SampledNp1 = 13 => SampledNp1,
        SampledNp1Macro = 53 => SampledNp1Macro,
        SampledNp2 = 14 => SampledNp2,
        SampledDegreeRelativeNeighborhoodPreservation = 54 => SampledDegreeRelativeNeighborhoodPreservation,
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

pub(crate) fn register_layout_enums(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyLaplacianKind>()?;
    m.add_class::<PyAmgLaplacianKind>()?;
    m.add_class::<PyAmgCyclePolicy>()?;
    m.add_class::<PyFdebElectrostaticPolicy>()?;
    m.add_class::<PyLayeringMethod>()?;
    m.add_class::<PyLinLogRepulsion>()?;
    m.add_class::<PyForbidVariant>()?;
    m.add_class::<PyDensityFieldKernel>()?;
    m.add_class::<PyCoarseEdgeLengthMode>()?;
    m.add_class::<PyCoarseDistanceBackend>()?;
    m.add_class::<PyClusterRefineMethod>()?;
    m.add_class::<PyBackboneLayoutMode>()?;
    m.add_class::<PySimmelianBackbonePolicy>()?;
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

//! Native PyO3 enum classes registered on `egraph._core`.
//!
//! Replaces legacy string-based mode, target, dtype, backend, and metric specifications
//! with typed C-like Python enum classes supporting equality, integer comparison, hashing,
//! and canonical `"EnumName.VariantName"` representations.

use egraph::clustering::LeidenObjective;
use egraph::core::{ManifoldKind, SolverStatus};
use egraph::layout::{
    BarrierSymmetry, ClearanceIndexKind, GraphCneObjective, OrtmannPivotStrategy, SgdScheduleKind,
};
use egraph::linalg::SuggestedGeometry;
use egraph::metrics::RtaWeighting;
use egraph::neighborhood::{TwoHopSamplingMode, TwoHopScoringMode, TwoHopWeightingMode};
use egraph::spatial::{EntropyKernel, InterpolationOrder};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyBool;

pub(crate) use crate::enums_layouts::*;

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

py_enum_mapped! {
    /// C2 entropy repulsion kernel family for `TsNetSolver`.
    pub enum PyEntropyKernel (name = "EntropyKernel") <-> EntropyKernel {
        /// Linear inverse distance kernel `1 / (r * (r + epsilon_r))` (Eq. 2).
        InverseDistanceLinear = 0 => InverseDistanceLinear,
        /// Softened inverse squared distance kernel `1 / (epsilon_r + s^2 + r^2)` (Eq. 8).
        InverseSquaredSoftened = 1 => InverseSquaredSoftened,
    }
}

py_enum! {
    /// Explicit repulsion backend for `TsNetSolver` (zero runtime size-threshold switching).
    pub enum PyTsNetBackend (name = "TsNetBackend") {
        /// Exact pairwise repulsion.
        Exact = 0,
        /// Spatial tree Barnes-Hut approximation.
        BarnesHut = 1,
        /// FIt-SNE style FFT interpolation (2D only).
        FitFft = 2,
        /// Linear-grid FFT interpolation (2D only).
        LinearFft = 3,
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
    /// Two-hop candidate pair scoring mode for row-normalized 1+2-hop affinities.
    pub enum PyTwoHopScoringMode (name = "TwoHopScoringMode") <-> TwoHopScoringMode {
        /// Unnormalized intermediate-degree 2-hop score `sum_m 1 / max(ln(1 + deg(m)), 1)`.
        UnnormalizedLogDegree = 0 => UnnormalizedLogDegree,
        /// Adamic-Adar bridge-penalized 2-hop score.
        AdamicAdar = 1 => AdamicAdar,
        /// Jaccard common-neighbor overlap 2-hop score.
        Jaccard = 2 => Jaccard,
    }
}

py_enum_mapped! {
    /// Two-hop pair weighting mode for row-normalized 1+2-hop affinities.
    pub enum PyTwoHopWeightingMode (name = "TwoHopWeightingMode") <-> TwoHopWeightingMode {
        /// Uniform unit weight `1.0` per 2-hop pair (zero extra memory overhead).
        Uniform = 0 => Uniform,
        /// Empirical 2-step random-walk / Resource-Allocation multiplicity weights.
        EmpiricalRandomWalk = 1 => EmpiricalRandomWalk,
    }
}

py_enum_mapped! {
    /// Nearest-external-cluster clearance index backend for `TwinDeclutterer`.
    pub enum PyClearanceIndexKind (name = "ClearanceIndexKind") <-> ClearanceIndexKind {
        /// Static 2D k-d tree exact nearest-neighbor queries (`default`).
        KdTree = 0 => KdTree,
        /// Sorted X-coordinate sweep nearest-neighbor queries.
        SortedX = 1 => SortedX,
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
    /// Octave-stratum aggregation weighting for `landmark_stratified_rta*` and `evaluate_metrics`.
    pub enum PyRtaWeighting (name = "RtaWeighting") <-> RtaWeighting {
        /// Population-weighted (micro) accuracy: every comparable triplet has equal weight.
        MicroPopulation = 0 => MicroPopulation,
        /// Uniform octave-weighted (macro) accuracy: every non-empty `(b1 <= b2)` octave stratum has equal weight.
        MacroOctave = 1 => MacroOctave,
    }
}

/// Register all native enum classes on `egraph._core`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTargetKind>()?;
    m.add_class::<PyDtype>()?;
    m.add_class::<PyManifoldKind>()?;
    m.add_class::<PyLayoutAxis>()?;
    m.add_class::<PyInterpolationOrder>()?;
    m.add_class::<PySolverStatus>()?;
    m.add_class::<PySuggestedGeometry>()?;
    m.add_class::<PyEntropyKernel>()?;
    m.add_class::<PyTsNetBackend>()?;
    m.add_class::<PyFieldRepulsionBackend>()?;
    m.add_class::<PyForceBackend>()?;
    m.add_class::<PyFrBackend>()?;
    m.add_class::<PyStressMajorizationBackend>()?;
    m.add_class::<PyTwoHopSamplingMode>()?;
    m.add_class::<PyTwoHopScoringMode>()?;
    m.add_class::<PyTwoHopWeightingMode>()?;
    m.add_class::<PyClearanceIndexKind>()?;
    m.add_class::<PySgdScheduleKind>()?;
    m.add_class::<PyBarrierSymmetry>()?;
    m.add_class::<PyOrtmannPivotStrategy>()?;
    m.add_class::<PyGraphCneObjective>()?;
    m.add_class::<PyLeidenObjective>()?;
    m.add_class::<PyRtaWeighting>()?;
    crate::enums_layouts::register_layout_enums(m)?;
    Ok(())
}

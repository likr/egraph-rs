# `egraph` v6.0.0 GA API Freeze & Trait Redesign Specification

**Date**: 2026-11-27 / **Baseline**: `v6.0.0-alpha.9` (finalized 28-crate workspace) / **Release Candidate Verification**: `v6.0.0-rc.1` (2026-11-30)  
**Objective**: Prior to the `v6.0.0` GA release and crates.io publication, resolve existing trait design limitations, SemVer lock-in, Cargo publishing boundaries, external dependency leaks, Python/WASM binding inconsistencies, and manifold geometry defects, establishing a stable API contract so future `v6.x` extensions (polygon surface graph drawing `SurfaceLayout`, new edge-bundling algorithms, dynamic constraints, 3D rendering, etc.) can be added with **zero breaking changes**.  
**Status**: The API freeze architecture described in this specification (Decisions D1–D24 and the compile-time type-parameter backend design) has been implemented and frozen across the 28-crate workspace, with all pre-GA SemVer encapsulation and 3-target parity refinements verified for `v6.0.0-rc.1`.

> [!IMPORTANT]
> **Non-Negotiable Engineering Invariants (All Waves)**:
> 1. **Strictly Single-Threaded Pure Rust**: Never introduce `rayon`, `std::thread`, Web Workers, `SharedArrayBuffer`, GPU/CUDA/WebGPU, or C/Fortran FFI (`ndarray` uses `default-features = false`).
> 2. **Deterministic Explicit-Seed RNG**: Forbid `thread_rng()` / `from_entropy()`, maintaining reproducible deterministic execution across Native / Python / WASM via explicit `u64` seeds.
> 3. **Timeless Domain Naming**: Name all crates, modules, types, functions, tests, and comments strictly by domain or algorithm—never embed workflow wave numbers or phase identifiers into code identifiers.
> 4. **Module Granularity Guideline**: Keep hand-written source files within roughly 500 lines via cohesive submodules.

---

## §1. Executive Summary & Design Decisions (D1–D24)

The 24 finalized architectural decisions are summarized below:

| No. | Area | Decision |
|---|---|---|
| **D1** | **Overall Scope** | Perform a comprehensive pre-GA API freeze covering Rust trait redesign, SemVer/Cargo hygiene, Python/WASM binding modernization, and geometric fixes for all 4 `ManifoldLayout2d` solvers. |
| **D2** | **Core Geometry & Solver Architecture** | **Full Plan C + `Layout3d<S>`**. Design the 4-layer geometry trait hierarchy (`LayoutStorage` → `MetricSpace` → `RiemannianLayout` → `EuclideanLayout`) and `RepulsionBackend<L>` prior to GA, unifying metrics, 6 pairwise solvers, and 5 force/maxent/FDEB solvers over generic implementations. |
| **D3** | **Geometry Trait Sealing** | **Semi-Open**. Keep `LayoutStorage`, `MetricSpace`, `RiemannianLayout`, and `RepulsionBackend<L>` open for external implementations, while sealing only `EuclideanLayout` (`Layout2d`, `Layout3d`, `LayoutNd`) because it couples tightly to internal SoA multi-axis `&mut` borrowing, SIMD padding, and bounds-check elision. |
| **D4** | **Edge Bundling Representation & Iterative Trait** | Introduce **`EdgePolylines<L>`** (`edge_offsets: Vec<u32>` + `points: L`) and unify around a single **`IterativeSolver { type Target: ?Sized }`**. Node placement uses `Target = Layout*`, while iterative edge bundling (`FdebSolver` and future `Kdeeb`/`Ffteb`/`Deb`) uses `Target = EdgePolylines<L>`. |
| **D5** | **Unified One-Shot Generators & Transforms** | Standardize on **structs + 3 core traits**. Alongside `IterativeSolver`, introduce `LayoutGenerator { type Output }` and in-place `LayoutTransform { type Target: ?Sized }`, converting `PivotMds`, `ClassicalMds`, `Hde`, `RdMds`, `KorenSpectral`, `CoarseBackbone`, `SfcLayout`, `PfsPrimeOverlapRemoval`, and `TwinDeclutterer` into structs and removing redundant free functions. |
| **D6** | **Solver Granularity** | Enforce **1 algorithm = 1 solver type**. Split `FieldLayoutSolver` into `TFdpSolver` + `IbUmapSolver`, remove `ContinuousFdp`, and separate the 6 non-stress/barrier variants out of `SgdSolver` into dedicated solver types (`Sgd2Solver`, `PacmapGraphSolver`, `LargeVisSolver`, `DrGraphSolver`, `GraphCneSolver`, `SnapTFdpSolver`). |
| **D7** | **`IterativeSolver` Lifecycle Contract** | Establish a minimal strict contract: `total_iterations() -> Option<usize>`, `#[non_exhaustive]` `SolverStatus` with `Failed`, transition to `Failed` on fatal numerical breakdown while leaving `target` and `status` untouched on pre-validation errors, validate target compatibility even on `run_steps(target, 0)`, and provide `&mut T` / `Box<T>` blanket impls. |
| **D8** | **Metrics Evaluation & Auxiliary Traits** | Unify metrics directly on `MetricSpace`/`EuclideanLayout`, removing `MetricLayout`, `evaluate_metrics_nd*`, and 90+ `*_nd`/`*_manifold` duplicates. Mark `MetricReport`/`MetricConfig` `#[non_exhaustive]` and expose `eval-baselines` via a sub-report method to guarantee Cargo feature additivity; separate `np_num_samples`/`np_seed` from `crossing_*`; generalize `MetricInputs<'a, L>`; remove `SgdScheduleWindowLayout`; seal `TorusLayoutView`, exclude it from `prelude`, and remove unconditional `Layout2d` impls. |
| **D9** | **`Graph` / `Scalar` / `indptr`** | Standardize on `&Graph<W>` without a `GraphView` trait. Remove unnecessary `W: Scalar` bounds from unweighted constructors and 116 unweighted functions so `Graph<()>` works seamlessly; retain `indptr: &[u32]`; remove `Scalar` from `egraph::prelude`. |
| **D10** | **Additional Auxiliary Traits & Abstractions (5 Items)** | Include (1) `SpatialIndex` / `NearestNeighborIndex` (replacing `NdSpatialIndex`), (2) node shape/constraint/pin-mask abstractions (`NodeExtents2d`, `NodeShape2d`, `PinMask`), (3) matrix-free `LinearOperator<S>`, (4) unified clustering traits (`CommunityDetector` / `Clusterer`), and (5) an opt-in `serde` feature. |
| **D11** | **crates.io Publishing Boundaries, Visibility & MSRV** | Lock down internal `pub mod` items to `pub(crate)` with flat crate-root re-exports, curate `egraph::prelude` to core types/traits, mark `egraph-python`/`egraph-wasm`/`egraph-ffi`/`egraph-cli` as `publish = false`, and declare workspace `rust-version = "1.88"`. |
| **D12** | **SemVer Hardening, Encapsulation & API Symmetry** | Apply `#[non_exhaustive]` + `with_*` builders across all 31 enums and 122 public-field structs; remove `Copy` from 74 evolvable Config/Report/Stats/Inputs/Result/Stage structs; make `TsNetConfig` variable-stage; encapsulate `SparseProbabilities`/`Sparse12HopPairs`/`PackedSymPair` and stateful config fields (`ArenaQuadtree2d`, `ArenaOctree3d`, `DynamicKdTree`, `StaticKdTree`, `ChebyshevWorkspace`, `ConstraintProjector`); symmetrize `Layout2d`/`Layout3d`/`LayoutNd`/`InterleavedLayout2d`; unify slice `&[T]` inputs and `u32` layer/cluster IDs. |
| **D13** | **External Dependency & Feature Cleanup (`rand`/`petgraph`/`delaunay`)** | (a) Remove `as_rng_core_mut()` and `impl RngCore` from `DeterministicRng` and exclude it from `prelude` to hide `ChaCha8Rng`; (b) remove all `petgraph` dependencies across the workspace (`crates/petgraph` deleted, `dataset` pure CSR, `GraphBuilder` added); (c) remove the `delaunay` feature and silent fallbacks, making `spade` unconditional. |
| **D14** | **Python Bindings** | Convert 27 long positional parameter lists to `*` keyword-only arguments; adopt `Protocol`/`TypedDict` in `.pyi`; replace extensible `tuple`/untyped `dict` returns with frozen Result classes/`TypedDict`; introduce the `EgraphError(ValueError)` exception hierarchy; align with `Layout3d`/`EdgePolylines` and separated solver/generator classes. |
| **D15** | **WASM / TypeScript Bindings** | Convert 34 multi-arg functions to `{ ...options }` objects; standardize option tokens to `camelCase`; support `seed: number | bigint`; attach `.code` (`EgraphErrorCode`) to structured errors; export TS `IterativeSolver`/`LayoutStorage`/`LayoutGenerator`/`LayoutTransform` interfaces, `Layout3d`, `EdgePolylines`, and separated classes. |
| **D16** | **WASM `Graph` `weightDtype` Contract** | Enforce `f32`-only `Graph` storage in WASM, rejecting unsupported dtypes explicitly instead of silently ignoring `"float64"` to prevent `.wasm` bloat. |
| **D17** | **Scope & Verification Gates** | Self-contained within `egraph-rs` (golden fixture updates, `docs/MIGRATION_V6.md` revision, `cargo semver-checks` in CI). Downstream consumers update independently against released Python wheels. |
| **D18** | **Execution Strategy** | Save and review this specification first, then execute in 5 Rust-core-first waves (`egraph-core` → foundations → solvers → metrics/dataset/facade → bindings/CLI/CI). |
| **D19** | **Top-Level Workspace Layout** | Keep all crates under `crates/`, preserving external integration paths (`crates/python/netlify.toml`, `crates/wasm/package.json` `"directory"`, `notebooks/`). |
| **D20** | **Flat `crates/` Layout & 1:1 Naming** | Maintain flat `crates/<name>` layout with 1:1 `<name>` ↔ `egraph-<name>` naming (renaming `crates/cluster` → `crates/clustering` to match `egraph-clustering` / `egraph::clustering`). |
| **D21** | **Fine-Grained Crates & Umbrella Removal** | Preserve fine-grained parallel compilation units while removing the 2 thin single-file umbrella crates (`crates/spatial` and `crates/layout`), integrating `egraph::spatial` and `egraph::layout` directly into the `egraph` facade. |
| **D22** | **Decomposing `layout-*` Dependency Bottlenecks** | Extract the 5 sampling-based embedding solvers from `layout-sgd` into `crates/layout-embedding`, move `coarse_backbone` to `crates/layout-multilevel`, and split `layout-multilevel` into leaf `crates/layout-multilevel`, post-processing `crates/layout-refine`, and multi-solver `crates/layout-composite` for full parallel Tier 3 builds. |
| **D23** | **Dedicated Edge-Routing Crate** | Separate `fdeb` from `layout-force` into a new `crates/edge-routing` (`egraph-edge-routing` / `egraph::edge_routing`) centered on `EdgePolylines<L>`. |
| **D24** | **Non-Crate Directories & Config Cleanup** | Modernize root `package.json` for ESM/Vite, relocate `js/` → `examples/web/` (depth-2 flat structure), archive legacy plans in `docs/archive/`, and synchronize `PROJECT_SUMMARY.md` with the 28-crate layout. |

---

## §2. Core Trait & Data Type Architecture

### 2.1 Architecture Overview

```mermaid
flowchart TD
    LS["LayoutStorage (Open)"] --> MS["MetricSpace (Open)"]
    MS --> RL["RiemannianLayout (Open)"]
    RL --> EL["EuclideanLayout (Sealed)"]

    L2["Layout2d"] --> EL
    L3["Layout3d"] --> EL
    LN["LayoutNd"] --> EL
    ML["ManifoldLayout2d"] --> RL
    SF["Future SurfaceLayout (v6.x)"] -.-> RL

    EP["EdgePolylines (L: LayoutStorage)"] --> LS

    IS["IterativeSolver (Target: ?Sized)"]
    LG["LayoutGenerator (Output)"]
    LT["LayoutTransform (Target: ?Sized)"]
    RB["RepulsionBackend (L: ?Sized)"]

    SI["SpatialIndex / NearestNeighborIndex"]
    LO["LinearOperator"]
    NC["NodeExtents2d / NodeShape2d / PinMask"]
    CL["ClusteringAlgorithm"]

    SI --> RB
    NC --> IS
    NC --> LT
    LO --> LG
    RB --> IS
```

### 2.2 Four-Layer Geometry Trait Hierarchy & Semi-Open Optimization

#### (1) Public Geometry Traits (`egraph-core`)

```rust
pub trait LayoutStorage {
    type Scalar: Scalar;

    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn validate_finite(&self) -> CoreResult<()>;
}

pub trait MetricSpace: LayoutStorage {
    /// Pairwise distance in the embedding metric (always accumulated in f64).
    fn distance(&self, i: usize, j: usize) -> f64;
}

pub trait RiemannianLayout: MetricSpace {
    fn tangent_dim(&self) -> usize;

    /// Writes tangent vector log_i(j) into `out` (length >= tangent_dim()).
    fn log_map_into(&self, i: usize, j: usize, out: &mut [f64]) -> CoreResult<()>;

    /// Updates vertex `i` via exponential map exp_i(delta).
    fn exp_map(&mut self, i: usize, delta: &[f64]) -> CoreResult<()>;

    /// Parallel-transports `vec` along the geodesic step `delta` starting at vertex `i`.
    fn parallel_transport_into(
        &self,
        i: usize,
        delta: &[f64],
        vec: &mut [f64],
    ) -> CoreResult<()>;

    /// Fast-path simultaneous pairwise SGD move along the geodesic connecting `i` and `j`.
    fn move_pair_toward(
        &mut self,
        i: usize,
        j: usize,
        target_dist: f64,
        step_weight_i: f64,
        step_weight_j: f64,
    ) -> CoreResult<()> {
        // Default fallback implementation via log_map_into + exp_map;
        // Layout2d / Layout3d / LayoutNd / ManifoldLayout2d override for zero-overhead hot loops.
        ...
    }
}
```

#### (2) `EuclideanLayout` (Sealed + Zero-Cost Internal Storage Views)

Sealing `EuclideanLayout` preserves full freedom for simultaneous multi-axis `&mut` SoA borrowing, SIMD alignment, and batch kernels without bloating public traits:

```rust
mod sealed {
    pub trait Sealed {}
    impl<S: super::Scalar> Sealed for super::Layout2d<S> {}
    impl<S: super::Scalar> Sealed for super::Layout3d<S> {}
    impl<S: super::Scalar> Sealed for super::LayoutNd<S> {}
}

pub trait EuclideanLayout: RiemannianLayout + sealed::Sealed {
    fn dims(&self) -> usize;
    fn coord(&self, node: usize, axis: usize) -> CoreResult<f64>;
    fn set_coord(&mut self, node: usize, axis: usize, value: f64) -> CoreResult<()>;

    #[doc(hidden)]
    fn as_euclidean_storage(&self) -> EuclideanStorageRef<'_, Self::Scalar>;
    #[doc(hidden)]
    fn as_euclidean_storage_mut(&mut self) -> EuclideanStorageMut<'_, Self::Scalar>;
}

// `#[doc(hidden)]` internal fast-path views for workspace spatial trees and solvers
pub enum EuclideanStorageRef<'a, S: Scalar> {
    Soa2d { x: &'a [S], y: &'a [S] },
    Soa3d { x: &'a [S], y: &'a [S], z: &'a [S] },
    FlatNd { coords: &'a [S], num_nodes: usize, dims: usize },
}

pub enum EuclideanStorageMut<'a, S: Scalar> {
    Soa2d { x: &'a mut [S], y: &'a mut [S] },
    Soa3d { x: &'a mut [S], y: &'a mut [S], z: &'a mut [S] },
    FlatNd { coords: &'a mut [S], num_nodes: usize, dims: usize },
}
```

- **Benefit**: `ArenaQuadtree2d` (2D), `ArenaOctree3d` (3D), `IbFft2d` (2D), and `AmgPcgSolver` obtain direct SoA slice and simultaneous `&mut` access via `EuclideanStorageRef/Mut` with zero runtime overhead in generic solvers.

#### (3) `RepulsionBackend<L>` (Force / t-SNE / Maxent Repulsion Abstraction)

```rust
pub trait RepulsionBackend<L: LayoutStorage + ?Sized> {
    /// Accumulates repulsive forces/gradients into `forces` (row-major `len * dim`)
    /// and returns optional scalar objective contribution (e.g., Z / log-sum-exp).
    fn accumulate_repulsion(
        &mut self,
        layout: &L,
        forces: &mut [f64],
    ) -> CoreResult<Option<f64>>;
}
```

- Provides 2D (`ArenaQuadtree2d`, `FitField2d`, `IbFft2d`, `Exact`), 3D (`ArenaOctree3d`, `Exact`), and $N$-D (`Exact`) backends while remaining open for external crates (e.g., future surface Barnes–Hut implementations).

### 2.3 New Data Types (`Layout3d<S>`, `EdgePolylines<L>`) & `Graph<W>` Cleanup

#### (1) `Layout3d<S: Scalar = f64>`

- **Storage**: SoA `{ x: Vec<S>, y: Vec<S>, z: Vec<S> }`, directly matching `ArenaOctree3d::build_xyz` and WebGL 3D zero-copy views.
- **Symmetric API (`Layout2d` / `Layout3d` / `LayoutNd`)**:
  - `zeros(num_nodes)` (`LayoutNd::zeros(num_nodes, dims) -> CoreResult<Self>`)
  - `init(num_nodes, seed, scale) -> CoreResult<Self>` (uniform `scale: f64`)
  - `from_xyz` / `from_flat` / `from_flat_slice`
  - `num_nodes(&self) -> usize`, `len(&self) -> usize`, `is_empty(&self) -> bool`
  - `get(&self, node)` / `set(&mut self, node, ...)` with consistent finiteness checks and standard `Clone`
  - `center_and_normalize_to_std(&mut self, target_std: f64)`

#### (2) `EdgePolylines<L: LayoutStorage>`

```rust
#[derive(Debug, Clone, PartialEq)]
pub struct EdgePolylines<L: LayoutStorage> {
    edge_offsets: Vec<u32>, // length = num_edges + 1
    points: L,              // contiguous control-point coordinates matching target space L
}
```

- Validates invariants at construction (`edge_offsets.first() == 0`, monotonically non-decreasing, `edge_offsets.last() == points.len()`) with private fields and slice getters.
- Exposes `EdgePolylines::straight_line_from_graph(graph, layout)` and `with_subdivisions(...)` for `FdebSolver` and future polyline routing/quality metrics.

#### (3) `Graph<W = f64>` & `Scalar` Separation (D9)

- Retains `Graph<W = f64>` and `indptr(&self) -> &[u32]`.
- Removes `W: Scalar` bounds from unweighted constructors (`from_unweighted_csr`, `from_unweighted_edges`) and 116 topology-only public functions so `Graph<()>` works directly.
- Adds `GraphBuilder<W>` (`add_node`, `add_edge`, `build(sanitize)`) in `egraph-core` for incremental construction after `petgraph` removal.
- Removes `Scalar` from `egraph::prelude` (import via `egraph::core::Scalar` when needed) to prevent method-name collisions (`abs`, `sqrt`, `clamp`) in user code.

### 2.4 Three Algorithm Traits & Strict Lifecycle Contracts

```rust
/// Execution lifecycle status for cooperative IterativeSolver execution.
#[non_exhaustive]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum SolverStatus {
    Initialized,
    Running,
    Converged,
    Completed,
    Failed,
}

impl SolverStatus {
    #[inline]
    pub fn is_finished(self) -> bool {
        matches!(self, Self::Converged | Self::Completed | Self::Failed)
    }
}

/// Cooperative iterative process mutating `Self::Target` one step at a time.
pub trait IterativeSolver {
    type Target: ?Sized;

    fn step(&mut self, target: &mut Self::Target) -> CoreResult<SolverStatus>;

    /// Executes up to `steps` iterations. Even when `steps == 0`, implementations must
    /// validate `target` compatibility (length/dims/finiteness) before returning.
    fn run_steps(&mut self, target: &mut Self::Target, steps: usize) -> CoreResult<SolverStatus> {
        self.validate_target(target)?;
        for _ in 0..steps {
            if self.status().is_finished() {
                break;
            }
            let status = self.step(target)?;
            if status.is_finished() {
                break;
            }
        }
        Ok(self.status())
    }

    fn run(&mut self, target: &mut Self::Target) -> CoreResult<SolverStatus> {
        self.validate_target(target)?;
        while !self.status().is_finished() {
            let status = self.step(target)?;
            if status.is_finished() {
                break;
            }
        }
        Ok(self.status())
    }

    fn validate_target(&self, target: &Self::Target) -> CoreResult<()>;
    fn status(&self) -> SolverStatus;
    fn iteration(&self) -> usize;
    fn total_iterations(&self) -> Option<usize>;
}

/// One-shot generator producing a new layout or edge polyline buffer.
pub trait LayoutGenerator {
    type Output;
    fn generate(&mut self) -> CoreResult<Self::Output>;
}

/// In-place one-shot transformation (e.g., overlap removal, decluttering, polyline smoothing).
pub trait LayoutTransform {
    type Target: ?Sized;
    fn apply(&mut self, target: &mut Self::Target) -> CoreResult<()>;
}
```

- **Blanket Implementations**: Implement `IterativeSolver`, `LayoutGenerator`, and `LayoutTransform` for `&mut T` and `Box<T>` to support `dyn` trait composition.
- **Error Transition Contract**:
  - **Pre-validation errors** (`DimensionMismatch`, `NonFiniteValue`, `InvalidInput`): Leave `status()` and `target` unmodified and return `Err` (including `run_steps(target, 0)`).
  - **Fatal runtime breakdown** (`NumericalBreakdown`, etc.): Transition `status()` to `SolverStatus::Failed` and return `Err` so subsequent `step()` calls cannot proceed on a corrupted state.

### 2.5 Metrics Unification & Auxiliary Trait Cleanup (D8)

- **Eliminate `MetricLayout` -> Unify on `MetricSpace` / `EuclideanLayout`**:
  - Remove `evaluate_metrics_nd*` and 90+ `*_nd` / `*_manifold` duplicate functions, unifying on generic implementations (`scale_normalized_stress<W, L: MetricSpace>`, `neighborhood_preservation_2hop<L: EuclideanLayout>`, etc.).
  - Generalize `MetricInputs<'a, L: ?Sized = Layout2d<f64>>` so `original_layout: Option<&'a L>` supports 2D, 3D, and $N$-D distortion evaluation.
- **Feature-Additive `MetricReport` / `MetricConfig` & Proximity `MetricTarget`s**:
  - Mark `MetricReport` and `MetricConfig` `#[non_exhaustive]` and expose `eval-baselines` results through `pub fn baseline_metrics(&self) -> Option<&ClusterBaselineReport>` instead of `#[cfg]`-gated `pub` struct fields.
  - Pair uniform scalar summary fields (`layout_degeneracy: Option<f64>`, `cluster_area_faithfulness: Option<f64>`) with optional structured sub-reports (`layout_degeneracy_detail: Option<LayoutDegeneracy>`, `cluster_area_report: Option<ClusterAreaReport>`) without flat sub-field duplication.
  - Distinguish Eades et al. (2017) `S_RNG`/`S_GG` (`MetricTarget::{RelativeNeighborhoodPreservation, GabrielGraphPreservation}`), Hong et al. (2022) `dRNG`/`dGG` (`MetricTarget::{DegreeRelativeNeighborhoodPreservation, DegreeGabrielGraphPreservation}`), and Fang et al. (2025) `dcRNG`/`dcGG` (`MetricTarget::{DegreeConstrainedRelativeNeighborhoodPreservation, DegreeConstrainedGabrielGraphPreservation}`).
  - Separate `np_num_samples` / `np_seed` from `crossing_num_samples` / `crossing_seed`.
- **Auxiliary Trait Cleanup**:
  - Remove `SgdScheduleWindowLayout<S>` in favor of `SgdSolver<L: RiemannianLayout>::run_schedule_window`.
  - Seal `TorusLayoutView<S>`, remove it from `egraph::prelude`, and replace unconditional `Layout2d<S>` impls with `ManifoldLayout2d` (`ManifoldKind::Torus2d`) and explicit `TorusView::new(&layout, lx, ly)`.

### 2.6 Five Additional Traits & Abstractions (D10)

1. **`SpatialIndex` / `NearestNeighborIndex` (`egraph-spatial-trees`)**:
   - Unify `StaticKdTree<const D, S>` and `DynamicKdTree<S>` and remove the 9-variant `NdSpatialIndex` enum in favor of [`NearestNeighborIndex`](../crates/spatial-trees/src/kdtree/index.rs#L10):
   ```rust
   pub trait NearestNeighborIndex {
       fn dims(&self) -> usize;
       fn len(&self) -> usize;
       fn query_knn(&self, point: &[f64], k: usize, out: &mut Vec<(usize, f64)>) -> CoreResult<()>;
       fn query_radius(&self, point: &[f64], radius: f64, out: &mut Vec<(usize, f64)>) -> CoreResult<()>;
   }
   ```
2. **Node Shape, General Constraints & Pinning (`PinMask`)**:
   - Unify `half_widths`/`half_heights`, `GibBox`, `Rect2d<S>`, and `sprawlter_half_*` on `NodeShape2d<S>` / `NodeExtents2d<'a, S>` with `PinMask` support.
3. **Matrix-Free `LinearOperator<S>` (`egraph-linalg`)**:
   - Allow `LanczosEigen`, `AmgPcgSolver`, `ChebyshevDogKernel`, and `SubspaceEigen` to operate on arbitrary `apply(&mut self, x: &[f64], y: &mut [f64]) -> CoreResult<()>` operators in addition to `CsrMatrix`.
4. **Unified Clustering Traits (`egraph-clustering`)**:
   - Unify `Louvain`, `Leiden`, `SpectralClustering`, `LabelPropagation`, and `KMeansPlusPlus` behind `CommunityDetector` / `Clusterer` and `ClusterResult`.
5. **Optional `serde` Feature**:
   - Provide an opt-in `serde` feature (disabled by default and excluded from WASM release bundles) on `egraph-core` / `egraph`.

---

## §3. Solver Reorganization, Bug Fixes & Manifold Geometry Fixes

### 3.1 Full Mapping of the 27 Solvers to New Types & Crates (D5 / D6 / D22 / D23)

| Legacy Type (`crates/layout-*`) | New Type & Trait | Crate | `Target` / `Output` | Key Changes |
|---|---|---|---|---|
| `SgdSolver` | `IterativeSolver` | `layout-sgd` | `L: RiemannianLayout` (Stress / Barrier) | Separate `Sgd2Solver`; move 5 sampling solvers to `layout-embedding` and `coarse_backbone` to `layout-multilevel`; remove `ActiveLayoutKind`; integrate `run_schedule_window` |
| *(split from `SgdSolver`)* | `Sgd2Solver` (`IterativeSolver`) | `layout-sgd` | `L: RiemannianLayout` | Standalone struct with `SO(2)`-invariant manifold trace preconditioning |
| *(split from `SgdSolver`)* | `PacmapGraphSolver`, `LargeVisSolver`, `DrGraphSolver`, `GraphCneSolver`, `SnapTFdpSolver` (`IterativeSolver`) | `layout-embedding` (new) | `L: RiemannianLayout` | Separate per-algorithm structs; fix `PacmapGraph` rotation-invariant Riemannian Adam |
| `FieldLayoutSolver` | `TFdpSolver`, `IbUmapSolver` (`IterativeSolver`) | `layout-neighbor` | `L: EuclideanLayout` / `Layout2d<S>` | Split into 2 dedicated types matching Python/WASM; remove `Option` `a()`/`b()` and dummy `current_rho()` across Rust, Python, and WASM; expose `last_fft_stats()` / `lastFftStats()` (`FieldFftStats`) across all 3 targets |
| `TsNetSolver` | `IterativeSolver` | `layout-neighbor` | `L: RiemannianLayout` (Exact) / `L: EuclideanLayout` (BarnesHut/FFT) | Compile-time backend parameter `B`, variable `Vec<TsNetStage>` (`momentum`, `use_coarse_2hop`), `FitField2d<f32>` + `SmoothFft2dWorkspace` + kernel FFT cache (`kernel_cache_tolerance = 0.005`, `FitFieldStats::kernel_cache_hits`), `EntropyKernel` across all backends/spaces, `adaptive_gains` (Jacobs 1988), `TsNetAttractionGraph` / `TsNetAffinityIr` (`probabilities_csr() -> Option`, `to_sparse_probabilities()`, `num_edges()`, `num_undirected_edges()`), canonical presets (`rn_tsnet`, `rn_tsnet_fast`, `rn_tsnet_with_options`, `graph_tsne`, `l_tsnet` V1), `lr_warmup_steps`, `max_step_norm`, `current_effective_lr()`, manifold velocity parallel transport, 2D SoA zero-copy hooks (`try_compute_repulsion_2d_soa`, `try_apply_update_with_gains`, `try_apply_update_2d_soa`), and `try_compute_metric_anchor` (`-> Option<CoreResult<()>>`) |
| `GuMapSolver` | `IterativeSolver` | `layout-neighbor` | `L: RiemannianLayout` | Generic `RiemannianLayout` implementation |
| `KamadaKawaiSolver` | `IterativeSolver` | `layout-stress` | `L: RiemannianLayout` | Generic `RiemannianLayout` + positive-definite Hessian check |
| `StressMajorizationSolver` | `IterativeSolver` | `layout-stress` | `L: EuclideanLayout` (`EuclideanPcg`) / `L: RiemannianLayout` (`GeodesicGradient`) | Type-safe backend strategy parameter `S` |
| `MaxentStressSolver` | `IterativeSolver` | `layout-stress` | `L: EuclideanLayout` | `EuclideanStorageRef/Mut` + `RepulsionBackend` (eliminates 2D/ND scratch aliasing) |
| `ContinuousFdp` | **Removed** | — | — | Use `ForceAtlas2Solver` / `YifanHuSolver` directly |
| `ForceAtlas2Solver` | `IterativeSolver` | `layout-force` | `L: EuclideanLayout` | `EuclideanStorageRef/Mut` + `RepulsionBackend` (fixes 2D/ND aliasing) |
| `YifanHuSolver` | `IterativeSolver` | `layout-force` | `L: EuclideanLayout` | Same |
| `LinLogSolver` | `IterativeSolver` | `layout-force` | `L: EuclideanLayout` | Same |
| `FruchtermanReingoldSolver` | `IterativeSolver` | `layout-force` | `L: RiemannianLayout` (Exact) / `L: EuclideanLayout` (Grid/Tree) | Same |
| `GemSolver` | `IterativeSolver` | `layout-force` | `Layout2d<S>` | `IterativeSolver<Target = Layout2d<S>>` |
| `FdebSolver` | `IterativeSolver` | `edge-routing` (new) | **`EdgePolylines<L>`** (`L: EuclideanLayout`) | Moved out of `layout-force`; mutates `&mut EdgePolylines<L>` directly |
| `PrismOverlapRemoval` | `IterativeSolver` | `layout-constraints` | `Layout2d<S>` | `IterativeSolver<Target = Layout2d<S>>` |
| `GTreeOverlapRemoval` | `IterativeSolver` | `layout-constraints` | `Layout2d<S>` | Same |
| `ForbidOverlapRemoval` | `IterativeSolver` | `layout-constraints` | `Layout2d<S>` | Same |
| `PfsPrimeOverlapRemoval` | **`LayoutTransform`** | `layout-constraints` | `Target = Layout2d<S>` | One-shot pass moved from `IterativeSolver` to `LayoutTransform` |
| `TwinDeclutterer` | **`LayoutTransform`** | `layout-constraints` | `Target = Layout2d<S>` | Stateless pass moved to `LayoutTransform` |
| `GripSolver` | `IterativeSolver` | `layout-multilevel` | `Layout2d<S>` | Document initial-coordinate overwrite in API contract |
| `SfcLayoutSolver` → `SfcLayout` | **`LayoutGenerator`** | `layout-multilevel` | `Output = Layout2d<S>` | Moved to `LayoutGenerator` (no dummy `step()`) |
| `SpatialIntruderRefiner` | `IterativeSolver` | `layout-refine` (new) | `Layout2d<S>` | Extracted from `layout-multilevel` into dedicated post-processing crate |
| `ScreenedPoissonRefiner` | `IterativeSolver` | `layout-refine` (new) | `Layout2d<S>` | Same |
| `ClusterRefineSolver` | `IterativeSolver` | `layout-refine` (new) | `Layout2d<S>` | Same |
| `BackboneSolver` | `IterativeSolver` | `layout-composite` (new) | `Layout2d<S>` | Extracted as multi-solver composite crate |
| `SelLayoutSolver` | `IterativeSolver` | `layout-composite` (new) | `Layout2d<S>` | Exposes internal solver configs |
| `GroupInABoxSolver` | `IterativeSolver` | `layout-composite` (new, `baselines`) | `Layout2d<S>` | Accepts `&[u32]` slices |
| *(new baseline)* | `CoseSolver` (`IterativeSolver`), `FcoseSolver` (`IterativeSolver`), `FcoseDraftGenerator` (`LayoutGenerator`) | `layout-composite` (`baselines`) | `Layout2d<S>` | Doğrusöz et al. (2009) `CoSE` (`CoseConfig`, `CoseRepulsionBackend`, `CosePhase`) & Balcı & Doğrusöz (2022) `fCoSE` (`FcoseConfig`, `FcoseQuality`, `FcoseConstraints`), shared `CompoundHierarchy` / `CompoundRect` / `CompoundNodeBounds` (`default_node_width`, `default_node_height`, `default_padding`, `default_extents`), and `seed = 42` defaults |

In addition, `coarse_backbone` moves from `layout-sgd` to `CoarseBackbone` (`LayoutGenerator`) in `layout-multilevel`, and `linalg-mds` initializers become `PivotMds`, `ClassicalMds`, `Hde`, `RdMds` (including 3-target `from_eigenpairs` / `fromEigenpairs` + `generate(graph?)` parity), and `KorenSpectral` (`LayoutGenerator<Output = L>`).

### 3.2 Eliminating Mixed 2D/ND State Corruption & Type-Parameter Backends

Previously, implementing `IterativeSolver` for both `Layout2d` and `LayoutNd` on a single solver struct caused 6 solvers (`MaxentStressSolver`, `LinLogSolver`, `ForceAtlas2Solver`, `YifanHuSolver`, `FdebSolver`, and `ContinuousFdp`) to corrupt internal scratch buffers when alternating `Layout2d` and 2D `LayoutNd`.

Binding the target type `L` at construction via `IterativeSolver { type Target }` (`ForceAtlas2Solver<Layout2d<f64>>` vs `Layout3d<f64>` vs `LayoutNd<f64>`):
- Completely eliminates `ActiveLayoutKind` across 4 crates
- Prevents mismatched layout mixing at compile time
- Eliminates unused dual 2D/ND scratch fields

Furthermore, adopting **type parameter `B` for repulsion/solve backends with space-specific open trait impls** eliminates `use_barnes_hut: bool`, runtime `TypeId::of::<L>()`, function pointers, and dead backend config fields:
- **Typed Backends & Default Associated Types**: `TsNetSolver<L, B>`, `TFdpSolver<L, B>`, `ForceAtlas2Solver<L, B>`, `LinLogSolver<L, B>`, `YifanHuSolver<L, B>`, `FruchtermanReingoldSolver<L, B>`, `MaxentStressSolver<L, B>`, and `StressMajorizationSolver<L, S>` resolve defaults via `DefaultTsNetBackend`, `DefaultTFdpBackend`, `DefaultForceBackend`, `DefaultFrBackend`, `DefaultMaxentBackend`, and `DefaultStressStrategy`.
- **Compile-Time Fail Fast**: Invalid pairs (`ForceAtlas2Solver::<LayoutNd<f64>, BarnesHut>`, `TsNetSolver::<Layout3d<f64>, FitFft>`, `TFdpSolver::<Layout3d<f64>, IbFft>`) fail to compile (`Auto2d` and `Auto3d` are separated by space).
- **Backend-Specific Config Separation**: `theta` lives on `BarnesHut::new(theta)` and FFT settings live on `FitFft::new()` / `LinearFft::new()` / `IbFft::new()`, keeping `Exact` free of unused fields while keeping repulsion traits open for external crates.
- **Two-Layer Architecture**: Python / WASM / CLI validate `(target, backend)` at construction time via space-restricted dynamic wrappers (`TsNetBackend2d`, `TsNetBackend3d`, `TFdpBackend2d`, `TFdpBackend3d`, `ForceBackend`, `FrBackend`).

### 3.3 Geometric Soundness Fixes Across 4 `ManifoldLayout2d` Solvers (D1)

1. **`KamadaKawaiSolver` (Positive-Definite Hessian Guard)**:
   - Fixed [`kamada_kawai/solver.rs`](../crates/layout-stress/src/kamada_kawai/solver.rs#L304) from `det.abs() <= HESSIAN_DET_TOL || (det > 0.0 && (hxx + hyy) <= 0.0)` (which allowed saddle points with `det < 0` into Newton steps) to `det <= HESSIAN_DET_TOL || hxx <= 0.0 || hyy <= 0.0`, falling back to steepest descent at saddle points.
2. **`TsNetSolver` (Levi-Civita Parallel Transport of Velocities)**:
   - Fixed [`ts_net/riemannian.rs`](../crates/layout-neighbor/src/ts_net/riemannian.rs#L92) and [`ts_net/manifold.rs`](../crates/layout-neighbor/src/ts_net/manifold.rs) to transport momentum velocities `(vel_x, vel_y)` via `exp_map_and_transport` (`parallel_transport_into` before `exp_map`).
3. **`PacmapGraphSolver` (Rotation-Invariant Riemannian Adam + Transport)**:
   - Fixed [`pacmap.rs`](../crates/layout-embedding/src/pacmap.rs#L262) to use scalar squared gradient norm for the second moment `v` and parallel-transport the first moment `m` via `parallel_transport_into`.
4. **`Sgd2Solver` ($SO(2)$-Invariant Diagonal Preconditioning)**:
   - Fixed [`sgd2_kernels.rs`](../crates/layout-sgd/src/sgd/sgd2_kernels.rs#L43) to use isotropic trace preconditioning invariant to tangent-frame rotations.

---

## §4. SemVer Hardening, Cargo Publishing Boundaries & Dependency Cleanup

### 4.1 `#[non_exhaustive]`, `Copy` Removal & Builders (D12)

- **Add `#[non_exhaustive]` to all public enums and public-field structs**: `CoreError`, `ErrorKind` (`#[repr(u32)]`), `SolverStatus`, repulsion backends, configs, `MetricReport`, `MetricConfig`, `MetricInputs`, `FfiError`, and all `*Result` / `*Stats` / `*Stage` structs, paired with `with_*` builders.
- **Remove `#[derive(Copy)]` from 74 evolvable Config/Report/Stats/Inputs/Result/Stage structs**: Keep `Clone` only so dynamic fields (`Vec`, `String`, `Option<Box<...>>`) can be added without breaking SemVer (e.g., replacing fixed `[usize; 3]` stage arrays on `TsNetConfig` with `stages: Vec<TsNetStage>`).

### 4.2 Encapsulation, Data Types & API Symmetry (D12)

- **Hide raw internal buffer and stateful config fields**: Encapsulate `SparseProbabilities` and `Sparse12HopPairs` behind validated `from_csr` constructors and slice getters; prevent `PackedSymPair` from leaking into public signatures (`SgdPairBuffer` / `from_pair_buffer`); privatize configuration fields on stateful spatial/workspace/constraint types (`ArenaQuadtree2d`, `ArenaOctree3d`, `DynamicKdTree`, `StaticKdTree`, `ChebyshevWorkspace`, `ConstraintProjector`) behind `with_*` builders, `set_* -> CoreResult<()>` setters, getters, and `#[non_exhaustive]` (while pure value types `Complex64`/`Complex32` retain `pub re`/`pub im`).
- **Accept `&[T]` slices instead of owned `Vec<T>`**: Standardize `GroupInABoxSolver::new`, `ClusterRefineSolver::new`, `SgdSolver::from_pairs*`, `LayoutNd::from_flat`, and 30+ constructors on `&[T]`.
- **Standardize integer IDs on `u32`**: Use `u32` uniformly for DAG layers (`assign_layers`, `generate_layered_constraints`) and cluster/community IDs.

### 4.3 Crate Publishing Boundaries, Module Visibility & MSRV (D11 / D21)

- **Publishable vs. Non-Publishable Crates (28 Total = 24 Publishable + 4 Non-Publishable)**:
  - Publishable library crates: `egraph-rs` facade + 23 domain crates (`publish = true`).
  - Non-publishable crates (`publish = false`): `egraph-ffi`, `egraph-python`, `egraph-wasm`, `egraph-cli`.
- **Close internal `pub mod` modules**: Keep internal submodules `mod ...;` (`pub(crate)`) with flat `pub use` re-exports at crate roots so internal refactoring and 500-line splits never break downstream imports.
- **Curate `egraph::prelude`**: Restrict `prelude` to core data types, traits, errors, and primary solvers/evaluators—excluding `VisitStamp`, `#[doc(hidden)]` helpers, `Scalar`, `TorusLayoutView`, `DeterministicRng`, and internal utilities.
- **Declare MSRV**: Set `rust-version = "1.88"` in root `[workspace.package]` (matching `edition = "2024"` and `let` chains / `is_multiple_of`).

### 4.4 External Dependency Cleanup (D13)

| Target Dependency / Feature | Issue | Remediation |
|---|---|---|
| **`rand_chacha` / `rand_core`** | `DeterministicRng::as_rng_core_mut()` and `impl RngCore` leaked `ChaCha8Rng` in public API | Removed both methods, hid `ChaCha8Rng` completely, excluded `DeterministicRng` from `prelude` |
| **`petgraph` (`0.8`)** | `crates/petgraph` and `dataset` `default = ["petgraph"]` coupled core to `petgraph::Graph` | Deleted `crates/petgraph` and all `petgraph` dependencies; unified `dataset` on `Graph` and added `GraphBuilder` |
| **`delaunay` (`spade`)** | Inconsistent defaults and silent `StaticKdTree` fallbacks when disabled | Removed `delaunay` feature and all silent fallbacks; made `spade` unconditional |

---

## §5. Python, WebAssembly, TypeScript & FFI Bindings

### 5.1 Python (`crates/python`, `python/egraph/*.pyi`) (D14)

1. **Keyword-Only `*` Hyperparameters**: Insert `*` after required positional inputs across 27 constructors/functions (`SpatialIntruderRefiner`, `spectral_clustering`, `build_gumap_12hop_priority_csr`, `SgdSolver.from_pairs_with_hinges`, `SgdSolver.from_packed_symmetric`, `kmeans_plus_plus`, `louvain_communities`, `LayoutNd.init`, `generate_weighted_graph`, `ScreenedPoissonField2d.evaluate_in_bounds`, etc.).
2. **Modern `.pyi` Type Stubs**: Define `Protocol` interfaces (`LayoutStorage`, `IterativeSolver`, `LayoutGenerator`, `LayoutTransform`) and `TypedDict` types in `_core_types.pyi`, enforced via `mypy --strict` and `stubtest`.
3. **Structured Return Types**: Replace extensible `tuple` / untyped `dict[str, Any]` returns with frozen Result classes (`KnnBuildResult`, `RhghLandmarksResult`, `AmgSolveResult`, `AmgBatchSolveResult`, `SpectralFilterProjection`, `MetricReport`, etc.) and `TypedDict`.
4. **Exception Hierarchy**: Define `EgraphError(ValueError)` with typed subclasses (`InvalidInputError`, `DimensionMismatchError`, `IndexOutOfBoundsError(EgraphError, IndexError)`, `InvalidCsrError`, `NonFiniteValueError`, `UnsupportedOperationError`, `NumericalBreakdownError`, `BackendUnavailableError`, `DeviceLimitExceededError`).
5. **Full Rust Parity**: Expose `Layout3d`, `EdgePolylines`, separated solver classes, `LayoutGenerator` structs (`RdMds.from_eigenpairs`), `FieldFftStats` (`TFdpSolver`/`IbUmapSolver.last_fft_stats()`, with dummy `IbUmapSolver.current_rho` removed), and `LayoutTransform` passes.

### 5.2 WebAssembly / TypeScript (`crates/wasm`, `scripts/assemble/*.mjs`) (D15 / D16)

1. **Options Objects**: Convert 34 functions with 5+ positional arguments to trailing `{ ...options }` objects.
2. **Consistent `camelCase` Naming & Typed Enums**: Eliminate mixed `snake_case` option tokens, validate `(target, backend)` at construction, and expose native `#[wasm_bindgen]` enums.
3. **64-Bit Seed Parity (`seed?: number | bigint`)**: Support both safe `number` and `bigint` seeds for bit-exact 64-bit parity with Rust and Python.
4. **Strict `f32` `Graph` Contract (D16)**: Reject non-`f32` weight dtypes explicitly rather than silently ignoring `"float64"`.
5. **Structured Errors & TS Interfaces**: Attach `.code: EgraphErrorCode` to thrown JS errors; define `LayoutStorage`, `IterativeSolver<TTarget>`, `LayoutGenerator<TOutput>`, `LayoutTransform<TTarget>`; add `memory.grow`-safe `coordsView()` / `edgeOffsetsView()` / `pointsView()` across `Layout2d`, `Layout3d`, `LayoutNd`, `ManifoldLayout2d`, and `EdgePolylines`; expose full 3-target parity for `RdMds.fromEigenpairs` (`RdMdsFromEigenpairsOptions`, `RdMds.generate(graph?)`) and `FieldFftStats` (`TFdpSolver`/`IbUmapSolver.lastFftStats()`).

### 5.3 `egraph-ffi` Cleanup

- Mark `ErrorKind` (`#[repr(u32)]`) and `FfiError` `#[non_exhaustive]`.
- Add zero-copy flat-buffer validation helpers for `Layout3d` and `EdgePolylines`; mark `publish = false`.

---

## §6. Crate Layout, Dependency DAG & Directory Structure (28 Crates)

### 6.1 Workspace Directory Structure (D19–D24)

```text
egraph-rs/
├── crates/                       # Flat 1:1 crate layout (crates/<name> == egraph-<name>)
│   ├── core/                     # egraph-core (Tier 0: Graph, 4-layer geometry, Layout2d/3d/Nd, Manifold, EdgePolylines, 3 core traits)
│   ├── dataset/                  # egraph-dataset (Tier 1: Pure-CSR benchmarks & synthetic generators)
│   ├── spatial-trees/            # egraph-spatial-trees (Tier 1: NearestNeighborIndex, Quadtree2d, Octree3d, KdTree, Delaunay2d)
│   ├── spatial-fft/              # egraph-spatial-fft (Tier 1: IbFft2d, FitField2d, ScreenedPoissonField2d)
│   ├── spatial-crossings/        # egraph-spatial-crossings (Tier 1: SweepLine, Torus/Spherical/Hyperbolic Crossings)
│   ├── linalg/                   # egraph-linalg (Tier 1: LinearOperator, CsrMatrix, Chebyshev, Lanczos, Dijkstra)
│   ├── edge-routing/             # egraph-edge-routing (Tier 1: FdebSolver & future edge-bundling/routing)
│   ├── linalg-amg/               # egraph-linalg-amg (Tier 2: AmgPcgSolver, EffectiveResistance, ResistanceCurvature)
│   ├── linalg-mds/               # egraph-linalg-mds (Tier 2: PivotMds, ClassicalMds, Hde, RdMds, KorenSpectral)
│   ├── clustering/               # egraph-clustering (Tier 2: Louvain, Leiden, Spectral, KMeans, Coarsen)
│   ├── neighborhood/             # egraph-neighborhood (Tier 2: 1+2-hop CSR, KnnGraph, Perplexity, Fuzzy, DoG/rHGH)
│   ├── layout-sgd/               # egraph-layout-sgd (Tier 3: Stress/Barrier SgdSolver, Sgd2Solver)
│   ├── layout-embedding/         # egraph-layout-embedding (Tier 3: PacmapGraph, LargeVis, DrGraph, GraphCne, SnapTFdp)
│   ├── layout-neighbor/          # egraph-layout-neighbor (Tier 3: TsNetSolver, GuMapSolver, TFdpSolver, IbUmapSolver)
│   ├── layout-stress/            # egraph-layout-stress (Tier 3: KamadaKawai, StressMajorization, MaxentStress)
│   ├── layout-force/             # egraph-layout-force (Tier 3: ForceAtlas2, YifanHu, LinLog, FruchtermanReingold, Gem)
│   ├── layout-constraints/       # egraph-layout-constraints (Tier 3: Layering, Constraints, Prism, GTree, Forbid, PfsPrime, TwinDeclutter)
│   ├── layout-multilevel/        # egraph-layout-multilevel (Tier 3: Grip, CoarseBackbone, Sfc)
│   ├── layout-refine/            # egraph-layout-refine (Tier 4: SpatialIntruderRefiner, ScreenedPoissonRefiner, ClusterRefine)
│   ├── layout-composite/         # egraph-layout-composite (Tier 4: Backbone, Sel, GroupInABox)
│   ├── metrics-geometry/         # egraph-metrics-geometry (Tier 2: SNS, GeodesicDistortion, Crossings, NP1/NP2, Proximity, RTA)
│   ├── metrics-cluster/          # egraph-metrics-cluster (Tier 4: G-CAF, AdjustedPatchNIG, eval-baselines)
│   ├── metrics/                  # egraph-metrics (Tier 5: evaluate_metrics, MetricReport, MetricConfig, MetricInputs)
│   ├── egraph/                   # egraph-rs (Tier 5: Unified facade egraph::{core,spatial,linalg,layout,edge_routing,metrics,...})
│   ├── ffi/                      # egraph-ffi (Tier 6, publish=false: Flat buffer ABI & ErrorKind)
│   ├── python/                   # egraph-python (Tier 6, publish=false: PyO3 abi3-py310, .pyi, docs/, netlify.toml)
│   ├── wasm/                     # egraph-wasm (Tier 6, publish=false: wasm-bindgen pure ESM, package.json, pkg/)
│   ├── cli/                      # egraph-cli (Tier 6, publish=false: clap CLI)
│   └── (future v6.x) surface/    # egraph-surface (non-breaking future extension: polygon mesh SurfaceLayout)
├── docs/                         # Active specs & migration docs (V6_API_FREEZE_SPEC.md, MIGRATION_V6.md, PAPER_MAPPING.md)
│   └── archive/                  # Archived planning docs (V6_RELEASE_PLAN.md, V6_ALPHA9_REMEDIATION_PLAN.md)
├── examples/web/                 # Browser/Vite demos (package.json + dataset/)
├── notebooks/                    # 9 Google Colab tutorial notebooks
├── scripts/                      # verify.sh, verify_helpers.py, check_invariants.sh, parity_harness.py, worktree.sh
├── package.json                  # Root JS workspace
└── PROJECT_SUMMARY.md            # Synchronized 28-crate workspace summary
```

### 6.2 Parallel Compilation Dependency DAG (Tier 0–Tier 6)

```mermaid
flowchart TD
    CORE["Tier 0: egraph-core"]

    CORE --> SPT["T1: spatial-trees"]
    CORE --> SPF["T1: spatial-fft"]
    CORE --> SPC["T1: spatial-crossings"]
    CORE --> LIN["T1: linalg"]
    CORE --> DAT["T1: dataset"]
    CORE --> EDR["T1: edge-routing (FDEB)"]

    CORE --> AMG["T2: linalg-amg"]
    LIN --> AMG
    CORE --> MDS["T2: linalg-mds"]
    LIN --> MDS
    CORE --> CLU["T2: clustering"]
    LIN --> CLU
    CORE --> NEI["T2: neighborhood"]
    SPT --> NEI
    LIN --> NEI
    AMG --> NEI
    CORE --> METG["T2: metrics-geometry"]
    LIN --> METG
    SPT --> METG
    SPC --> METG

    CLU --> LSGD["T3: layout-sgd"]
    MDS --> LSGD
    NEI --> LSGD
    CORE --> LEMB["T3: layout-embedding"]
    LIN --> LEMB
    MDS --> LEMB
    NEI --> LEMB
    CLU --> LEMB
    SPT --> LNEI["T3: layout-neighbor"]
    SPF --> LNEI
    NEI --> LNEI
    LIN --> LSTR["T3: layout-stress"]
    AMG --> LSTR
    MDS --> LSTR
    SPT --> LSTR
    SPT --> LFRC["T3: layout-force"]
    SPT --> LCON["T3: layout-constraints"]
    CLU --> LMUL["T3: layout-multilevel"]
    LIN --> LMUL
    AMG --> LMUL
    MDS --> LMUL
    NEI --> LMUL
    SPT --> LMUL

    LSGD --> LREF["T4: layout-refine"]
    NEI --> LREF
    SPT --> LREF
    SPF --> LREF
    CLU --> LREF
    LSGD --> LCMP["T4: layout-composite"]
    LSTR --> LCMP
    LFRC --> LCMP
    LNEI --> LCMP
    LCON --> LCMP
    SPT --> LCMP
    METG --> METC["T4: metrics-cluster"]
    SPT --> METC
    CLU --> METC

    METG --> MET["T5: metrics"]
    METC --> MET
    CORE --> FAC["T5: egraph (Facade)"]
    DAT --> FAC
    SPT --> FAC
    SPF --> FAC
    SPC --> FAC
    LIN --> FAC
    AMG --> FAC
    MDS --> FAC
    EDR --> FAC
    CLU --> FAC
    NEI --> FAC
    LSGD --> FAC
    LEMB --> FAC
    LNEI --> FAC
    LSTR --> FAC
    LFRC --> FAC
    LCON --> FAC
    LMUL --> FAC
    LREF --> FAC
    LCMP --> FAC
    MET --> FAC

    CORE --> FFI["T6: ffi"]
    FAC --> PY["T6: python"]
    FFI --> PY
    FAC --> WASM["T6: wasm"]
    DAT --> WASM
    FFI --> WASM
    FAC --> CLI["T6: cli"]
```

### 6.3 Per-Crate Action Matrix (27 − 3 + 4 = 28 Crates)

| Directory (`crates/`) | Crate Name | Action / `publish` | Summary of Changes |
|---|---|---|---|
| `core` | `egraph-core` | Updated (`true`) | 4-layer geometry traits, `RepulsionBackend<L>`, `Layout3d`, `EdgePolylines`, `IterativeSolver`/`LayoutGenerator`/`LayoutTransform`, `Graph` `W: Scalar` removal + `GraphBuilder`, `DeterministicRng` encapsulation, `#[non_exhaustive]`, opt-in `serde`, private submodules |
| `spatial-trees` | `egraph-spatial-trees` | Updated (`true`) | `NearestNeighborIndex`/`SpatialIndex`, unconditional `spade`, `EuclideanStorageRef/Mut`, `#[non_exhaustive]`, private submodules |
| `spatial-fft` | `egraph-spatial-fft` | Updated (`true`) | `Layout2d`/`EuclideanStorageRef`, `FitField2d<f32>` (`R2cFft2dWorkspaceF32`), `SmoothFft2dWorkspace` (mixed-radix `{2,3,4,5}`), compact bilinear `BinnedParticle`, `EntropyKernel`, kernel forward-FFT cache (`kernel_cache_tolerance = 0.005`, `FitFieldStats::kernel_cache_hits`), `#[non_exhaustive]` + `Copy` removal, private submodules |
| `spatial-crossings` | `egraph-spatial-crossings` | Updated (`true`) | Sealed `TorusLayoutView`, `#[non_exhaustive]` crossing types, private submodules |
| `spatial` | `egraph-spatial` | **Removed** | Thin umbrella removed; re-exported directly as `egraph::spatial` |
| `linalg` | `egraph-linalg` | Updated (`true`) | Matrix-free `LinearOperator<S>`, `W: Scalar` removal on unweighted functions, `#[non_exhaustive]` + `Copy` removal |
| `linalg-amg` | `egraph-linalg-amg` | Updated (`true`) | `LinearOperator<S>` integration, `#[non_exhaustive]` + `Copy` removal |
| `linalg-mds` | `egraph-linalg-mds` | Updated (`true`) | `PivotMds`, `ClassicalMds`, `Hde`, `RdMds`, `KorenSpectral` structs (`LayoutGenerator`), `per_axis_robust_normalize_layout_2d` / `..._euclidean_layout`, `#[non_exhaustive]` |
| `neighborhood` | `egraph-neighborhood` | Updated (`true`) | Direct `egraph-spatial-trees` dependency, `TwoHopSamplingMode::TwoStepRandomWalk` default, `graph_12hop_row_normalized_probabilities*` defaulting to `w2 = 0.5, max_2hop_per_node = Some(256)` (`32` on `IbUmapConfig` / `extract_sparse_1hop_2hop_pairs` / `build_capped_12hop_knn`), `RowNormalized12HopAffinities` factorized half-storage with coarse-to-fine 2-hop partitioning, `apply_relative_distance_floor` (`eps_dist = 1e-6, min_ratio = 0.5`), encapsulated `SparseProbabilities`/`Sparse12HopPairs`, `#[non_exhaustive]` + `Copy` removal |
| `cluster` → `clustering` | `egraph-clustering` | **Renamed** (`true`) | Renamed directory to `crates/clustering`, added `CommunityDetector`/`Clusterer` traits, `u32` IDs, `&[T]` inputs |
| `edge-routing` | `egraph-edge-routing` | **Created** (`true`) | Houses `EdgePolylines<L>`-based `FdebSolver` and future edge-routing solvers |
| `layout-sgd` | `egraph-layout-sgd` | Updated (`true`) | Focused on stress/barrier `SgdSolver` and `Sgd2Solver`; removed `ActiveLayoutKind`/`SgdScheduleWindowLayout`/`PackedSymPair` leaks; fixed manifold preconditioning |
| `layout-embedding` | `egraph-layout-embedding` | **Created** (`true`) | Houses `PacmapGraphSolver`, `LargeVisSolver`, `DrGraphSolver`, `GraphCneSolver`, `SnapTFdpSolver` |
| `layout-neighbor` | `egraph-layout-neighbor` | Updated (`true`) | Split `TFdpSolver` + `IbUmapSolver`, variable-stage `TsNetConfig` (`adaptive_gains`, `entropy_kernel`, `kernel_cache_tolerance`, `coarse_max_2hop_per_node`, `TsNetStage.momentum`, `TsNetStage.use_coarse_2hop`), `TsNetAttractionGraph` / `TsNetAffinityIr` (`probabilities_csr() -> Option`, `to_sparse_probabilities()`), `TsNetSolver` presets (`rn_tsnet`, `rn_tsnet_fast`, `rn_tsnet_with_options*`, `graph_tsne`, `l_tsnet` V1), `FitField2d<f32>`, typed repulsion backends with 2D SoA zero-copy boundaries, `TsNetSolver` parallel transport |
| `layout-stress` | `egraph-layout-stress` | Updated (`true`) | Unified geometry traits, removed `ActiveLayoutKind`, fixed `Maxent` 2D/ND aliasing and `KamadaKawai` Hessian check |
| `layout-force` | `egraph-layout-force` | Updated (`true`) | Removed `ContinuousFdp`, moved `fdeb` to `edge-routing`, unified `EuclideanLayout` + `RepulsionBackend` |
| `layout-constraints` | `egraph-layout-constraints` | Updated (`true`) | `LayoutTransform` for `PfsPrimeOverlapRemoval`/`TwinDeclutterer`, `NodeExtents2d`/`NodeShape2d`/`PinMask`, unconditional `spade`, `u32` layer IDs |
| `layout-multilevel` | `egraph-layout-multilevel` | Updated (`true`) | Leaf multilevel engines only (`GripSolver`, `SfcLayout`, `CoarseBackbone`), zero inter-`layout-*` dependencies |
| `layout-refine` | `egraph-layout-refine` | **Created** (`true`) | Houses `SpatialIntruderRefiner`, `ScreenedPoissonRefiner`, `ClusterRefineSolver` |
| `layout-composite` | `egraph-layout-composite` | **Created** (`true`) | Houses `BackboneSolver`, `SelLayoutSolver`, `GroupInABoxSolver`, and (`baselines`) `CoseSolver`, `FcoseSolver`, `FcoseDraftGenerator`, `CompoundHierarchy`, `CompoundNodeBounds` default helpers (`default_node_width`, `default_node_height`, `default_padding`, `default_extents`), `CompoundRect` (`seed = 42` default) |
| `layout` | `egraph-layout` | **Removed** | Thin umbrella removed; re-exported directly as `egraph::layout` |
| `metrics-geometry` | `egraph-metrics-geometry` | Updated (`true`) | Removed `NdSpatialIndex`, unified metrics over `MetricSpace`/`EuclideanLayout`, added Hong 2022 `dRNG`/`dGG` and Fang 2025 `dcRNG`/`dcGG` proximity metrics alongside Eades 2017 `S_RNG`/`S_GG` (`relative_neighborhood_*`, `gabriel_graph_*`) |
| `metrics-cluster` | `egraph-metrics-cluster` | Updated (`true`) | Integrated `MetricSpace`/`EuclideanLayout`, `eval-baselines` hardening, `#[non_exhaustive]` |
| `metrics` | `egraph-metrics` | Updated (`true`) | Removed `MetricLayout`/`evaluate_metrics_nd*`, feature-additive `MetricReport` (`layout_degeneracy_detail`, `cluster_area_report`)/`MetricConfig`, Hong 2022 / Fang 2025 `MetricTarget` variants, separated `np_num_samples`/`np_seed` |
| `dataset` | `egraph-dataset` | Updated (`true`) | Removed `petgraph` dependency/feature; pure `Graph` loaders |
| `petgraph` | `egraph-petgraph` | **Removed** | Removed crate and workspace member |
| `egraph` | `egraph-rs` | Updated (`true`) | Renamed Cargo package to `egraph-rs` (`[lib] name = "egraph"`), added `serde`, curated `prelude`, re-exported `spatial`/`layout`/`edge_routing` |
| `ffi` | `egraph-ffi` | Updated (`false`) | `#[non_exhaustive]` `ErrorKind`/`FfiError`, `Layout3d`/`EdgePolylines` ABI helpers |
| `python` | `egraph-python` | Updated (`false`) | `*` keyword-only kwargs, `Protocol`/`TypedDict` `.pyi`, `EgraphError` hierarchy, `Layout3d`/`EdgePolylines`, `37` typed enums (`EntropyKernel`), `rn_tsnet_fast`, `stage_two_hop_caps`, `per_axis_robust_normalize_layout_2d` |
| `wasm` | `egraph-wasm` | Updated (`false`) | `{ ...options }`, `camelCase` conventions, `BigInt` seeds, strict `f32` `Graph`, `.code` errors, `Layout3d`/`EdgePolylines`, `37` typed enums (`EntropyKernel`), `rnTsnetFast`, `stageTwoHopCaps`, `probabilitiesCsr()` / `toSparseProbabilities()`, `perAxisRobustNormalizeLayout2d` |
| `cli` | `egraph-cli` | Updated (`false`) | Reduced library exposure, updated for `Layout3d`/`EdgePolylines` and separated solvers/generators |

### 6.4 Non-Crate Directories & Root Configuration (D24)

| Target | Previous State | Updated State |
|---|---|---|
| `js/` | `js/examples/` + `js/dataset/` | Relocated to **`examples/web/`** (`examples/web/package.json` + `examples/web/dataset/`) and updated CI/Playwright/`Makefile`/`README.md` |
| Root `package.json` | Legacy v5 scripts + `prettier ^2.3.1` | Updated for pure ESM + Vite workspaces (`["crates/wasm", "examples/web"]`) |
| `docs/` | Mixed active and historical plans | Moved historical plans to **`docs/archive/`**, keeping active specs and mapping at `docs/` root |
| `PROJECT_SUMMARY.md` | Stale 27-crate summary | Synchronized with the 28-crate workspace layout |
| `notebooks/`, `crates/python/docs/`, `crates/python/netlify.toml`, `crates/wasm/package.json` | External Colab/Netlify/npm integration paths | Preserved external URLs and directory configurations |

---

## §7. Execution Waves, Verification Gates & Non-Breaking Future Work

### 7.1 Rust-Core-First Wave Flow

```mermaid
flowchart LR
    W1["Wave 1: egraph-core foundation"] --> W2["Wave 2: spatial-* / linalg-* / neighborhood / clustering"]
    W2 --> W3["Wave 3: layout-* & edge-routing reorganization & geometry fixes"]
    W3 --> W4["Wave 4: metrics / dataset / egraph facade & petgraph removal"]
    W4 --> W5P["Wave 5a: FFI & Python bindings"]
    W4 --> W5W["Wave 5b: FFI & WASM / TS bindings"]
    W4 --> W5C["Wave 5c: CLI & directory/doc cleanup"]
    W5P --> W5G["Wave 5d: Golden fixtures, MIGRATION_V6, semver-checks & full verification"]
    W5W --> W5G
    W5C --> W5G
```

| Wave | Scope | Exit Gate |
|---|---|---|
| **Wave 1** | `egraph-core`, root `Cargo.toml` | `rust-version = "1.88"`, 4-layer geometry traits, `RepulsionBackend<L>`, `Layout3d`, `EdgePolylines<L>`, 3 core traits, `Graph` `W: Scalar` removal + `GraphBuilder`, `DeterministicRng` encapsulation, opt-in `serde`. `./scripts/verify.sh --fast --crate egraph-core --invariants` green. |
| **Wave 2** | `spatial-*`, `linalg-*`, `neighborhood`, `clustering` | `crates/cluster` → `crates/clustering`, `crates/spatial` removed, `NearestNeighborIndex`, `LinearOperator`, clustering traits, generator structs, unconditional `spade`, encapsulated `SparseProbabilities`/`Sparse12HopPairs`, sealed `TorusLayoutView`, private submodules. Crate tests + `--invariants` green. |
| **Wave 3** | `layout-*`, `edge-routing` | `edge-routing`, `layout-embedding`, `layout-refine`, `layout-composite` created; `coarse_backbone` moved; `crates/layout` removed; 27 solvers reorganized; 6 2D/ND aliasing bugs fixed; 4 manifold solver geometry fixes; `NodeExtents2d`/`PinMask`; `#[non_exhaustive]` + `Copy` removal. `./scripts/verify.sh --rust --invariants` green. |
| **Wave 4** | `metrics-*`, `dataset`, `egraph` | Unified generic metrics, feature-additive `MetricReport`/`MetricConfig`, pure-CSR `egraph-dataset`, `crates/petgraph` deleted, `egraph` facade updated, curated `egraph::prelude`, 28-crate `publish` boundaries. Full Rust tests + `--mode strict` + WASM compile green. |
| **Wave 5** | `ffi`, `python`, `wasm`, `cli`, docs, `.github/` | Parallel Python, WASM/TS, and CLI/doc updates; 3-target parity (`parity_harness.py`), `mypy --strict`/`stubtest`, `tsc`, golden fixtures, `docs/MIGRATION_V6.md`, `cargo semver-checks` in CI, `./scripts/verify.sh --all --build-wasm --docs` and `./scripts/check_invariants.sh --mode strict` green. |

### 7.2 Post-Freeze Non-Breaking Optimizations (`v6.0.0-rc.6`) & `v6.1.0` Forward Roadmap

#### `v6.0.0-rc.6` Non-Breaking Internal Memory & Speed Optimizations
The `v6.0.0-rc.6` pass (`78d3d7dd`, `337f6072`, `c2b2af5d`, `8cfb5f93`) introduces strictly internal, non-breaking memory and runtime optimizations while preserving public Rust, Python, and WASM/TS APIs and strictly single-threaded pure Rust (`std::arch = 0`, `rayon = 0`):

1. **Two-Pass `UnifiedMetricAnchor` Normalization (`metric_anchor.rs`)**: Eliminates the temporary `raw_weights: Vec<f64>` allocation (`h * num_nodes * 8` bytes) in `from_hop_pivots_generic`, `from_f64_pivots`, and `from_embedding_pivots` via a 2-pass `max_w`-scaled normalization (`normalize_and_finalize`), saving ~167 MiB on 64-pivot `web-NotreDame`.
2. **Immutable `Arc<UnifiedMetricAnchor>` Sharing (`ts_net/*.rs`, `python`, `wasm`)**: Stores `Option<Arc<UnifiedMetricAnchor>>` and `active_scale_alpha: f64` on `TsNetCore`, evaluates non-mutating `compute_scale_alpha_*` / `accumulate_forces_*_with_alpha` across 2D, 3D, $N$-D, manifold, and Riemannian solvers, and shares `JsUnifiedMetricAnchor` / Python `UnifiedMetricAnchor` handles via `Arc::clone` with zero deep clones while keeping `UnifiedMetricAnchor::update_scale_alpha_*(&mut self)` and `TsNetSolver::metric_anchor(&self) -> Option<&UnifiedMetricAnchor>` unchanged.
3. **Capped 2-Hop Random Walk Optimization (`capped_2hop_rw.rs`)**: Adds an $O(1)$ pigeonhole lower-bound skip (`max_deg_w.saturating_sub(deg_u) > max_2hop_per_node`) before probing, avoids allocating `pos_in_row` / `row_weights` / `row_hits` on unweighted (`!WEIGHTED`) runs and `exact_buf` when `max_2hop_per_node == 0`, and removes per-step overhead on `WEIGHTED` exact-first rows without changing exact `|H_2(u)| <= max_2hop_per_node` outputs.
4. **4-Batch `VTile` CSR Permutation (`step2d_attraction_tiled_build.rs`)**: When `u_slice.len() > 1_000_000` and `num_tiles > 4`, `build_vtiles_batched(..., 4)` processes tile subsets in 4 passes rather than holding full-graph permuted edge buffers simultaneously, lowering `rn_tsnet` WASM peak memory on `Large-8` (`web-Stanford` measured `664.5 MiB <= 690 MiB`).
5. **WASM `Uint8Array` (`0xff`) & `<= 16`-Pivot Smoke Coverage**: Verified `UnifiedMetricAnchor.fromHopPivots` with `Uint8Array` (`0xff` unreachable marker), `numAnchorPivots <= 16`, and shared multi-solver `Arc` reuse in `crates/wasm/tests/esm_smoke/spectral_coords_and_conformal_rn.mjs`.
6. **Strict Coprime `deterministic_stride` (`scored_12hop_builder.rs`, `0c007902`)**: Enforced `gcd(step, len) == 1` for deterministic 1+2-hop subsampling, eliminating periodic collisions (`33.38% -> 0.00%` duplicates across 18 hub graphs) with no breaking API change.

#### `v6.1.0` Forward Roadmap (Deferred Non-Breaking Extensions)
The following features are explicitly deferred beyond `v6.0.0` GA so the `v6.0.0` API remains frozen and minimal; all are designed as additive extensions:

1. **`SurfaceLayout` (Polygon Surface Graph Drawing)**: Additive `crates/surface` (`egraph-surface`) crate implementing the open `RiemannianLayout` / `MetricSpace` / `RepulsionBackend<L>` traits with **zero breaking changes**.
2. **`Plan 2B` Planar / FEM Mesh Preset (`egraph-layout-refine` / `egraph-rs`)**: Expose an explicit planar/FEM preset (`SpatialRefinerConfig::planar_fem_mesh()` equivalent using `3x3` proportional-sampling Hinge-FP exclusion barriers, `w_2hop = 0.0`, `gamma = 1.5` / `2.0` Stage 1–2 weak SP/heat anchors, and fail-fast topology-skew guards rejecting hub/lawvis graphs).
3. **`TwinClusterScopePolicy` Calibration Exposure (`egraph-layout-constraints`)**: Surface `TwinClusterScopePolicy::SameDegreeAndBucket { max_cluster_size }` (vertex-scaled threshold `effective_rel_eps(n)`, spatial component cap, ring radius clamp, and external clearance guard) across Rust, Python, and WASM `TwinDeclutterer`.
4. **Conformal Metric Embedding (CME) Core Upstreaming**: Surface `CmeField2d`, `ConformalFieldSolver`, `RmsDomainFrame`, $C^3$ radial conformal lens (`ConformalLensConfig` / `conformal_lens_2d`), `unfold_cartogram_2d`, and Eikonal `Conformal SNS` (`cNP2`) into pure single-threaded core crates with opt-in downstream Rayon/Metal/WGPU traits (`egraph-next` incubator).
5. **`CME-DR` High-Dimensional Vector Dimensionality Reduction (`vector_dr.rs`)**: Generalize CME + `RandomFourierStudentT` (with off-diagonal self-term correction) and Signed CME ($K > 0$ packing / $K < 0$ peripheral unfolding) to $D$-dimensional point clouds.
6. **Interactive Browser Lab LOD (`tools/cme_lab.html`)**: Compile `egraph-next-core` to `wasm32` and couple `egraph-next-wgpu` tile/cluster Semantic LOD into the standalone browser lab.
7. **2026-12-19 Validated Non-Breaking Promotion Candidates (`egraph-next` / Wave 1–3)**: `TwoHopScoringMode::PowerDegreePenalty { alpha, seamless_ht }`, `IbUmap` anti-collapse presets (`b > 1`) + saddle-node diagnostics, `ConformalPreconditionerPolicy::PQNormalized`, `bridge_reattach`, `StressMajorizationConfig::min_norm` twin-jitter escape, PivotMDS `Schur-EU_D` + `EVR2` fix, and theoretical bound diagnostics (`sns_bounds`, `np_bounds`, `stress_duality`).

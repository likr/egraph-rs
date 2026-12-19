---
name: egraph-rs-system-patterns
description: Core architectural and implementation patterns of layouts, clustering, layering, and triangulation in egraph-rs.
---

# System and Architectural Patterns for `egraph-rs`

This skill summarizes the v6 architecture and core implementation patterns across `egraph-rs`. Read [v6 Solver & Binding Patterns](./references/v6_solver_patterns.md) when modifying specific layout solvers, spatial structures, normalization policies, manifolds, or Python/WASM bindings.

## v6 Architecture Overview

- **Target Parity**: Native Rust, Python (PyO3 `abi3-py310`), and WebAssembly (`wasm-bindgen` single-`.wasm` pure ESM) operate over shared, strictly single-threaded portable pure-Rust crates (zero `std::arch`, `target_arch`, or `target_feature` intrinsics; external SIMD/parallel acceleration plugs in via `Fft2dEngine`, `R2cFft2dEngine`, `FitFieldEvaluator`, `ScreenedPoissonEvaluator`, `*Repulsion`, `*StepKernels`, and `SpatialIntruderBackend`).
- **Zero-Copy & Cooperative Design**: Flat `u32`-indexed `Graph` and Structure-of-Arrays `Layout2d<S>` / `Layout3d<S>` / `LayoutNd<S>` / `ManifoldLayout2d<S>` buffers avoid `HashMap` allocations in inner loops, exclude host objects (`Py<PyAny>`, `JsValue`) from Rust cores, and expose bit-exact `IterativeSolver<Target = ...>` (`step()`, `run_steps(k)`, `run()`), `LayoutGenerator`, and `LayoutTransform` contracts alongside explicit `DeterministicRng::from_seed_u64(seed)`.
- **Zero-Fallback & Snapshot Naming**: No silent Cargo feature fallbacks (e.g., `spade` is unconditional for Delaunay), no `Auto2d`/`Auto3d` implicit backend selection, and no workflow phase/wave/milestone identifiers in source names. Keep hand-written source files within roughly `500` lines.

## 28-Crate Legacy-Free DAG (`24` publishable + `4` `publish = false`)

| Domain | Crates (`crates/<name>` -> `egraph-<name>`) | Key Responsibility |
|---|---|---|
| **Foundation** | `core`, `dataset`, `ffi` (`publish=false`) | `Graph`, `Layout2d/3d/Nd`, `ManifoldLayout2d`, `EdgePolylines<L>`, 3 core traits; pure-CSR benchmark graphs; ABI helpers |
| **Spatial** | `spatial-trees`, `spatial-fft`, `spatial-crossings` | `StaticKdTree`, `DynamicKdTree`, `ArenaQuadtree2d`, `ArenaOctree3d`, `Delaunay2d` (`spade`); `ibFFT` / `FitField2d` / `ScreenedPoissonField2d`; sweep-line & manifold crossings |
| **Routing** | `edge-routing` | `FdebSolver<L>` operating in place on `EdgePolylines<L>` |
| **Linalg** | `linalg`, `linalg-mds`, `linalg-amg` | `LinearOperator`, `CsrMatrix`, `ChebyshevWorkspace`, Laplacians; `ClassicalMds`, `PivotMds`, `Hde`, `RdMds`, `KorenSpectral`, `SpectralCoords`; AMG-PCG & resistance curvature |
| **Neighborhood** | `neighborhood` | Exact 1+2-hop CSR, `TwoStepRandomWalk` (strict coprime `deterministic_stride`), DoG & rHGH landmarks |
| **Clustering** | `clustering` (`crates/clustering/`) | `louvain_communities`, `leiden_communities`, `spectral_clustering`, `label_propagation`, `kmeans_plus_plus`, `coarsen_graph` (`InfoMap` removed) |
| **Metrics** | `metrics-geometry`, `metrics-cluster`, `metrics` | Generic `MetricSpace`/`EuclideanLayout` metrics (`SNS`, `NP1`/`NP2`, crossings, `S_RNG`/`S_GG`, `RTA`); `G-CAF`/`NOR`/`Sprawlter`; `evaluate_metrics*` dispatcher |
| **Layout (9 crates)** | `layout-constraints`, `layout-stress`, `layout-force`, `layout-neighbor`, `layout-sgd`, `layout-embedding`, `layout-multilevel`, `layout-refine`, `layout-composite` | Layering/VPSC/PRISM/FORBID/GTree/`TwinDeclutterer`; Stress/KK/Maxent; FA2/YifanHu/FR/LinLog/GEM; `TsNet`/`TFdp`/`IbUmap`/`GuMap`; `Sgd`/`Sgd2`; `Pacmap`/`LargeVis`/`DrGraph`/`GraphCne`/`SnapTFdp`; `Grip`/`CoarseBackbone`/`SfcLayout`; `SpatialIntruderRefiner`/`ScreenedPoissonRefiner`/`ClusterRefine`; `Backbone`/`SelLayout`/`GroupInABox`/`Cose`/`Fcose` |
| **Facade & Targets** | `egraph` (`egraph-rs`, `[lib] name = "egraph"`), `cli`, `python`, `wasm` | Merged `egraph::{core, spatial, edge_routing, linalg, neighborhood, clustering, layout, metrics, dataset, prelude}` (no standalone `egraph-spatial` or `egraph-layout` umbrella crates, no `petgraph` feature) |

## Core Cross-Cutting Patterns

- **Community Detection (`crates/clustering/`)**: Operates directly on flat `Graph<W>` (`W: EdgeWeight = f64`) with `VisitStamp` accumulators and zero `HashMap` in inner loops (`leiden`, `louvain`, `label_propagation`, `spectral_clustering`, `kmeans_plus_plus`, `coarsen_graph`).
- **Layering & Triangulation**: Iterative 3-color DFS (`cycle_edges`, `remove_cycles`, `assign_layers` in `crates/layout-constraints/src/layering/`); unconditional `spade::DelaunayTriangulation::bulk_load_stable` (`Delaunay2d::triangulate_edges_into` in `crates/spatial-trees/src/delaunay/`).
- **Spatial Repulsion & Crossings**: `ArenaQuadtree2d` accumulates `total_mass` and moments in `f64` even when `S = f32`. Use exact $O((|E|+K)\log |E|)$ `SweepLineCrossings` for moderate graphs and $O(|E|)$ `sampled_crossing_number` when $M > 15{,}000$ and $K \sim 10^8+$.
- **Spectral & Neighborhood Primitives**: `ChebyshevWorkspace` uses 16-column tiled recurrence and `effective_chebyshev_len(coeffs, 1e-12)`. `compute_regularized_dog_varadhan_landmarks` shares $\tilde{L}$ across fine DoG and coarse scaffold passes. `extract_1hop_2hop_csr` emits canonical unweighted `Graph<f64>`.
- **Orthogonal Hookless `<L, R, K>` Solvers**: All 7 iterative field and force solvers (`TsNetSolver`, `IbUmapSolver`, `TFdpSolver`, `ForceAtlas2Solver`, `FruchtermanReingoldSolver`, `YifanHuSolver`, `LinLogSolver`) use hookless `<L, R, K>` static dispatch (`*Repulsion` + `*StepKernels`) over native 2D SoA `ForceBufferRef`/`ForceBufferMut` views without `Option<CoreResult<()>>` callbacks. `MaxentStressSolver<L, B>` and `StressMajorizationSolver<L, S>` retain 2 type parameters.
- **2026-12-19 Verified Architectural Guardrails**:
  - **Coprime Stride (`0c007902`)**: `scored_12hop_builder.rs` enforces `gcd(step, len) == 1` (`33.38% -> 0.00%` duplicates).
  - **Twin-Coincidence Trap**: `StressMajorizationConfig::min_norm = 1e-4` (`euclidean.rs:325`) skips updates on coincident vertices produced by `PivotMds`; escape requires explicit jitter perturbation.
  - **Normalization Aspect Preservation**: `LayoutNormalization::IsotropicStd` preserves $\rho$ strictly; `PerAxisRobustQuantile` and `KorenSpectral` distort $\rho$.
  - **Hyperbolic Precision**: Prefer `ManifoldKind::HyperbolicLorentz` over `f32` `HyperbolicPoincare` at large scale (`f32` Poincaré saturates around `1.28e5` vertices).

## References

- [v6 Solver, Facade & Binding Patterns](./references/v6_solver_patterns.md): Per-solver internals, spatial refiner/overlap details, Python/WASM modular structure, and 2026-12-19 diagnostics.
- [Legacy v5 Patterns](./references/legacy_v5_patterns.md): Historical `petgraph`-based v5 crate archive.
- [API Freeze Spec](../../../docs/V6_API_FREEZE_SPEC.md) and [Archived Release Plan](../../../docs/archive/V6_RELEASE_PLAN.md).

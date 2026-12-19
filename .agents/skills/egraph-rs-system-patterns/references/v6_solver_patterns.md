# v6 Solver, Facade & Binding Patterns (`egraph-rs`)

Detailed companion reference to [`SKILL.md`](../SKILL.md). All solvers implement `IterativeSolver<Target = ...>`, `LayoutGenerator<Output = ...>`, or `LayoutTransform<Target = ...>` with bit-exact equivalence between `step()` loops and `run()`, zero non-test `.unwrap()`/`panic!`/`unsafe`, and explicit `DeterministicRng::from_seed_u64`.

---

## 1. Neighbor-Preserving & Field Solvers (`crates/layout-neighbor/`)

### `TsNetSolver<L, R, K>` (`src/ts_net/`)
- **Backends & Kernels**: Consolidates explicit `Exact`, `BarnesHut`, `FitFft`, and `LinearFft` repulsion backends alongside `TsNetStepKernels` (`BasicTsNetKernels`) over native 2D SoA `ForceBufferRef`/`ForceBufferMut` views (`FitField2d` / `FitFieldEvaluator` in `egraph-spatial-fft`, `interpolation_order=1` bilinear default vs. `3` cubic). `Auto2d`/`Auto3d` do not exist.
- **Presets & Factorized 1+2-Hop**: `TsNetConfig::pure_2hop()` provides Track A Pure 1+2-Hop adaptive perplexity. `from_graph_row_normalized_with_config*` and `from_graph_row_normalized_with_conformal*` (`RowNormalized12HopConfig`: `TwoHopScoringMode::{UnnormalizedLogDegree, AdamicAdar, Jaccard}`, `TwoHopWeightingMode::{Uniform, EmpiricalRandomWalk}`, `Hop2Budget`, immutable `Arc<UnifiedMetricAnchor>` shared via `Arc::clone`) evaluate factorized attraction without CSR expansion when `dog_reweight.is_none()` and no 1-hop tether is active.
- **2-Hop Sampling & Coprime Stride (`crates/neighborhood/src/knn/capped_2hop_rw.rs`, `scored_12hop_builder.rs`)**:
  - `TwoStepRandomWalk` runs exact-first 2-hop probing (emitting exact pairs whenever `pot <= max_2hop_per_node` or `|H_2(u)| <= max_2hop_per_node`, with $O(1)$ pigeonhole lower-bound skip) before unbiased zero-bounce random walks.
  - `scored_12hop_builder.rs` (`0c007902`) enforces `gcd(step, len) == 1` on `deterministic_stride`, eliminating periodic duplicate collisions (`33.38% -> 0.00%` on 18 hub graphs).

### `TFdpSolver<L, R, K>`, `IbUmapSolver<L, R, K>` (`src/field_layout/`) & `GuMapSolver` (`src/gumap/`)
- `TFdpSolver` (`TFdpConfig`, `RhoSchedule`) and `IbUmapSolver` (`IbUmapConfig` with $c_K = 4$, $\tau_t = 4\alpha_t$, hub damping $\eta_i$) share hookless `<L, R, K>` dispatch with `IbFft`, `BarnesHut`, and `Exact` repulsion backends and zero per-step heap allocations.
- `GuMapSolver` emits canonical undirected `(u, v)`/`(v, u)` (`u < v`) pair order and evaluates gradients via `dist_sq.powf(b)` without per-pair `sqrt`. Standard 2-stage warm-start pipeline: `SgdSolver.sparse_barrier_dog` -> `GuMapSolver` -> `SpatialIntruderRefiner`.

---

## 2. SGD & Sampling-Based Embedding Solvers (`crates/layout-sgd/`, `crates/layout-embedding/`)

### `SgdSolver` & `Sgd2Solver` (`crates/layout-sgd/src/`)
- **Storage & Cache-Blocked Shuffle**: Uses flat `u32` SoA `PackedSymPair<S>` (`HINGE_BIT = 1u32 << 31`) or `PackedGenPair<S>`. Above `BLOCK_SHUFFLE_THRESHOLD = 65_536`, `try_for_each_shuffled_pair` shuffles `BLOCK_SIZE = 16_384` block indices and intra-block slices to preserve cache locality identically across `step()` and `run()`.
- **Constructors**: `full`, `random_pair`, `ortmann_sparse_stress`, `omega`, `sparse_barrier_from_landmarks` / `sparse_barrier_dog` (3-tier 1-hop / 2-hop / DoG-Varadhan hinge barrier with Horvitz-Thompson $\gamma_{\mathrm{eff}}$), and `StreamingNegativeConfig`.
- **`Sgd2Solver`**: Doubly stochastic SGD with squared progress decay $\eta(t) = \max(\eta_{\max}(1-t)^2, \eta_{\min})$ lives as a dedicated solver type alongside `SgdSolver`.
- **Manifold Updates (`ManifoldLayout2d`)**: `SgdSolver::step_manifold` / `run_manifold` support `ManifoldKind::{HyperbolicPoincare, HyperbolicLorentz, Spherical, Torus2d}` with Levi-Civita parallel transport and pole/boundary clamping.
  - **2026-12-19 Precision Boundary**: `f32` `HyperbolicPoincare` saturates around `~1.28e5` vertices (`dist_err ~ 2.14e-5`), whereas `HyperbolicLorentz` reaches `R_max ~ 89.4` in `f32` and `dist_err ~ 1.89e-11` in `f64` (`~1.1e6x` higher precision).

### Dedicated Embedding Solvers (`crates/layout-embedding/src/`)
- Extracted from `layout-sgd` for parallel compilation:
  - `SnapTFdpSolver`: Streams canonical undirected 1-hop edges into flat `u32` `edges_u`, `edges_v`, `edge_order` (12 B/edge base) and samples `negatives_per_edge` ($k=3$) uniform negatives on the fly (`< 1.3 GiB` RSS on 4M-node `com-LiveJournal`).
  - `PacmapGraphSolver`: 3-tier near/mid-near/further graph loss across 3 optimization phases.
  - `LargeVisSolver`, `DrGraphSolver`, and `GraphCneSolver`.

---

## 3. Stress, Force, Multilevel, Routing, Constraints & Refiners

- **Stress (`crates/layout-stress/src/`)**:
  - `StressMajorizationSolver<L, S>` (2 type parameters: layout `L`, solve backend `S` in `{EuclideanPcg, GeodesicGradient}`) uses `BfsWorkspace`/`DijkstraWorkspace` APSP and zero-allocation Jacobi `PcgWorkspace`. **2026-12-19 Finding**: `StressMajorizationConfig::min_norm = 1e-4` (`euclidean.rs:325`) skips updates on coincident twin vertices produced by `PivotMds`; 2D jitter escape is required (e.g., `lesmis SNS 0.09451 -> 0.08433`).
  - `KamadaKawaiSolver` selects the max-gradient vertex per `step()` with `|det| <= 1e-12` Hessian singularity fallback to bounded steepest descent.
  - `MaxentStressSolver<L, B>` retains 2 type parameters.
- **Force-Directed (`crates/layout-force/src/`)**:
  - `ForceAtlas2Solver<L, R, K>`, `YifanHuSolver<L, R, K>` (multilevel `EC + MIVS` canonical `c < cv` edge mirroring for bit-identical `f64` symmetry), `FruchtermanReingoldSolver<L, R, K>`, and `LinLogSolver<L, R, K>` (under `feature = "baselines"`) share hookless `<L, R, K>` dispatch and `ForceBufferRef`/`ForceBufferMut`. `GemSolver` lives here too.
- **Multilevel (`crates/layout-multilevel/src/`)**:
  - `GripSolver`, `CoarseBackbone` (relocated out of `layout-sgd`), and `SfcLayout`.
- **Edge Routing (`crates/edge-routing/src/`)**:
  - `FdebSolver<L>` operates in place on `EdgePolylines<L>` (relocated out of `layout-force`), passes `&graph, &layout` by reference, clamps `acos` inputs to `[-1.0, 1.0]`, and exposes contiguous flat `(edge_offsets, points_x, points_y)` / `to_interleaved_points()` buffers.
- **Constraints, Overlap Removal & Declutter (`crates/layout-constraints/src/`)**:
  - `PrismOverlapRemoval`: Uses unconditional `Delaunay2d::triangulate_edges_into` (`spade` `bulk_load_stable` — no k-NN fallback feature exists), SAP overlap detection, fused 2-RHS split `L+D+U` Symmetric SSOR-PCG (`SparsePcgWorkspace`), magnitude-scaled `coord_ulp` margins, and deterministic 2D scanline QPSC stall fallback (`STALL_NO_IMPROVE_STREAK = 8`).
  - `ConstraintProjector`: Flat `Vec`-backed arena 1D QPSC projector with intrusive linked lists and `VisitStamp` (zero `HashMap`/recursion), plus `generate_layered_constraints`, `project_rectangle_no_overlap_2d`, and `project_clustered_rectangle_no_overlap_2d`.
  - `ForbidOverlapRemoval`, `GTreeOverlapRemoval`, `PfsPrimeOverlapRemoval`, and `TwinDeclutterer` (`LayoutTransform`).
- **Post-Layout Refiners (`crates/layout-refine/src/`)**:
  - `SpatialIntruderRefiner<S, B = BasicSpatialIntruderBackend>`: $O(N \log N)$ `StaticKdTree` active-set refiner targeting strictly `> 2`-hop spatial false positives inside each node's $k_u$-NN ball (`rounds=4`, `k_cap=32`, `margin_scale=1.2`, `w_anchor=1.0`, `w_fn=0.0`, `w_fp=0.2`, `hinge_fp=true`, `seed=42`). Restrict `TwoHopRefinerStrategy` with `non_hub_degree_threshold: None` strictly to bounded-degree meshes (never `lawvis` or hub-dominated graphs).
  - `ScreenedPoissonRefiner<S, B = ScreenedPoissonField2d<S>>`: Open portable `ScreenedPoissonEvaluator<S>` trait boundary.
  - `ClusterRefineSolver`: Community-faithful refinement (not effective as a crossing-reduction pass).
- **Composite Layouts (`crates/layout-composite/src/`)**: `BackboneSolver`, `SelLayoutSolver`, `GroupInABoxSolver`, `CoseSolver`, and `FcoseSolver`.
- **Normalization (`crates/linalg-mds/src/mds/pluggable_norm.rs`)**: `LayoutNormalization::IsotropicStd` preserves aspect ratio $\rho$ strictly; `PerAxisRobustQuantile` and `KorenSpectral` distort $\rho$. Note `PivotMds` (`pivot_kernel.rs:32-40`) omits $\lambda_k^{-1/4}$ scaling (tracked for `Schur-EU_D` + `EVR2` fix in `v6.1.0`).

---

## 4. Facade, CLI, Python & WASM Integration

- **`egraph` Facade (`crates/egraph/src/lib.rs`)**: Re-exports `egraph-core` unconditionally, merges `egraph-linalg`, `egraph-linalg-mds`, and `egraph-linalg-amg` under `egraph::linalg`, and directly hosts `egraph::spatial` and `egraph::layout` (no separate `egraph-spatial`/`egraph-layout` umbrella crates and no `petgraph` feature). `egraph-dataset` stays pure CSR (`embedded` opt-in feature).
- **`egraph-cli` (`crates/cli/`)**: `clap` v4 binary (`egraph`) with `layout`, `metrics`, `cluster`, and `bench` subcommands (2D, 3D, `--dims`, `--manifold` JSON I/O).
- **Python (`crates/python/`)**: One thin `#[pymethods]` dispatch block per `#[pyclass]` (omits `pyo3/multiple-pymethods` to avoid macOS `arm64` `inventory` linker errors). Stubs live under `crates/python/python/egraph/` (`__init__.py`, `interop.py`, `_core.pyi`, `_core_types.{py,pyi}`, and modular `_core_<domain>.{py,pyi}` verified by `mypy --strict` and `stubtest egraph`). Immutable `UnifiedMetricAnchor` handles are shared via `Arc::clone`.
- **WASM (`crates/wasm/`)**: Pure ESM single-`.wasm` package (`f32` `Graph` storage; `weightDtype: "float64"` fails fast; no `legacy` or `petgraph` feature in `crates/wasm`). `crates/wasm/scripts/assemble_pkg.mjs` delegates to `assemble/*.mjs` to emit `pkg/index.js`, `pkg/egraph_wasm.node.js`, `pkg/index.d.ts`, `memory.grow`-resilient `coordsView()` / `edgeOffsetsView()` / `pointsView()`, and `runProgressive(solver, layout, onFrame, options)`.

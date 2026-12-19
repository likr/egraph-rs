# Migrating to `egraph` v6

`egraph` v6 is a clean architectural redesign across Native Rust (Cargo package `egraph-rs` with `[lib] name = "egraph"`), Python (`egraph`), and WebAssembly/TypeScript (`egraph`), targeting strictly single-threaded, deterministic pure CPU execution with zero-copy CSR/SoA data buffers and 100% cross-target parity.

For background on the v6 architecture, see [the API freeze specification](V6_API_FREEZE_SPEC.md), [the v6 release plan](archive/V6_RELEASE_PLAN.md), and [the paper correspondence table](PAPER_MAPPING.md).

---

## Summary of Breaking Changes

| Area | Legacy (`v5` / `v6-alpha.0..3`) | `egraph` v6 |
|---|---|---|
| **Graph representation** | Legacy `Graph` / `DiGraph` storing `Py<PyAny>` or `JsValue` payloads | `Graph` (`u32` CSR indices + numeric weights) + host-side metadata arrays + `egraph.interop` |
| **Coordinate buffers** | `DrawingEuclidean2d` / `DrawingHyperbolic2d` / `DrawingSpherical2d` / `DrawingTorus2d` | `Layout2d`, `Layout3d`, `LayoutNd` (zero-copy `coords(copy=False)` / `coordsView()`), `ManifoldLayout2d`, `EdgePolylines` |
| **Mode, target, dtype & metric selectors** | String literals (`"layout2d"`, `"fit_fft"`, `"sns"`, `"float32"`) | Native typed enums across Rust, Python, and WASM (`TargetKind`, `Dtype` / `WeightDtype`, `ManifoldKind`, `TsNetBackend`, `FieldRepulsionBackend`, `ForceBackend`, `MetricTarget`, etc.) |
| **Overlap removal** | `OverwrapRemoval` ($O(N^2)$) | `PrismOverlapRemoval` ($O(N \log N)$ Delaunay + bounded CG), `PfsPrimeOverlapRemoval` / `TwinDeclutterer` (`LayoutTransform.apply()`) |
| **tsNET family** | `TsNet`, `BhTsNet`, `FitTsNet`, `LTsNet` | Unified `TsNetSolver` (`from_knn`, `from_probabilities`, `from_graph_partial_bfs`, `pure_2hop`, `from_graph_row_normalized`, plus presets `rn_tsnet`, `rn_tsnet_fast`, `rn_tsnet_balanced`, `rn_tsnet_drng`, `graph_tsne`, `l_tsnet`) with explicit `TsNetBackend` (`FitFft`, `LinearFft`, `BarnesHut`, `Exact`), `EntropyKernel`, and `TsNetPipelineSpec` |
| **Stress metric** | Unscaled `stress(drawing, dm)` (`NS`) | Scale-Normalized Stress (`scale_normalized_stress` / `scaleNormalizedStress`, `evaluate_metrics` / `evaluateMetrics`) |
| **WASM packaging** | `egraph/dist/web/egraph_wasm`, UMD/Rollup, $2N$ `x(u)`/`y(u)` FFI loops | Pure ESM (`"type": "module"`), `await init()`, `Graph.fromCsr`, `coordsView()`, `runProgressive()` |
| **Community detection** | `Louvain`, `LabelPropagation`, `SpectralClustering`, `InfoMap` | `louvain_communities`, `label_propagation`, `spectral_clustering`, `kmeans_plus_plus`, `coarsen_graph` (`InfoMap` removed) |
| **Python runtime** | Python `>= 3.6`, optional NumPy | Python `>= 3.10` (`abi3-py310`), required `numpy >= 1.26` |

---

## Non-Breaking Optimizations in `v6.0.0-rc.6`

`v6.0.0-rc.6` introduces internal memory and runtime optimizations with **zero public API or SemVer breaking changes** while preserving strictly single-threaded portable pure Rust:

1. **Two-Pass `UnifiedMetricAnchor` Normalization**: `from_hop_pivots_generic`, `from_f64_pivots`, and `from_embedding_pivots` now normalize in two passes over `dists_f32` without allocating a temporary `Vec<f64>` (`raw_weights`), saving ~167 MiB on 64-pivot `web-NotreDame`.
2. **Immutable `Arc<UnifiedMetricAnchor>` Sharing**: `TsNetCore` holds `Option<Arc<UnifiedMetricAnchor>>` + `active_scale_alpha: f64` (`compute_scale_alpha_*`), so Rust/Python/WASM conformal solvers share anchor buffers via `Arc::clone` with zero deep-clone duplication (`TsNetSolver::metric_anchor(&self)` and `UnifiedMetricAnchor::update_scale_alpha_*` remain unchanged).
3. **Capped 2-Hop Random Walk Fast Paths (`capped_2hop_rw`)**: Adds an $O(1)$ pigeonhole lower-bound skip (`max_deg_w.saturating_sub(deg_u) > max_2hop_per_node`), eliminates `pos_in_row` / `row_weights` / `row_hits` allocations on unweighted builds and `exact_buf` when `max_2hop_per_node == 0`, and cuts `WEIGHTED` exact-first probe overhead while keeping `|H_2(u)| <= max_2hop_per_node` outputs identical.
4. **4-Batch `VTile` CSR Permutation**: Large-graph attraction tile building (`> 1M` edges and `> 4` tiles) builds `VTile`s in 4 batches (`build_vtiles_batched`), reducing peak `wasm32` linear memory on `Large-8` (`web-Stanford` peak `664.5 MiB <= 690 MiB`).
5. **WASM `Uint8Array` & `<= 16`-Pivot Verification**: `UnifiedMetricAnchor.fromHopPivots` is verified under ESM smoke tests with `Uint8Array` (`0xff` unreachable markers), `numAnchorPivots <= 16`, and shared `Arc` multi-solver reuse.
6. **Strict Coprime `deterministic_stride` (`0c007902`)**: `scored_12hop_builder.rs` now enforces `gcd(step, len) == 1`, eliminating periodic duplicates (`33.38% -> 0.00%`) on hub graphs with zero breaking API changes.

---

## Upgrading from `v6.0.0-rc.4` to `v6.0.0-rc.5`

1. **`TwoHopScoringMode::LegacyUnnorm` Renamed to `UnnormalizedLogDegree` (All Targets)**:
   - Replace `TwoHopScoringMode::LegacyUnnorm` (Rust) / `TwoHopScoringMode.LegacyUnnorm` (Python & WASM/TS) with `TwoHopScoringMode::UnnormalizedLogDegree` / `TwoHopScoringMode.UnnormalizedLogDegree`.
2. **Pre-GM SemVer Hardening & Hookless `<L, R, K>` Kernel Cleanup (Rust)**:
   - `CompactPivotDistances` is now `#[non_exhaustive]`; add a wildcard `_` branch to external exhaustive `match` expressions.
   - `CommunityDetector<W: EdgeWeight = f64>` now bounds `W` by `EdgeWeight` instead of `Scalar` (supporting `Graph<()>` through the trait).
   - `TsNetRepulsion` / `FieldRepulsion` / force-solver traits and `ScreenedPoissonRefiner<S, B>` / `SpatialIntruderRefiner<S, B>` use hookless `<L, R, K>` static dispatch with native 2D SoA `ForceBufferRef` / `ForceBufferMut` views (`has_builtin_step_kernels()` and `Option<CoreResult<()>>` hook callbacks were removed).
3. **WASM Options-Object Cleanup for Multi-Array Helpers (WASM/TS)**:
   - Replace positional array arguments in `buildGumap12hopPriorityCsr(numNodes, options)` (`{ u1, v1, d1, u2, v2, d2, tier2Margin? }`) and `SgdSolver.fromPairsWithHinges(numNodes, options)` (`{ springSrc, springTgt, springDij, hingeSrc, hingeTgt, hingeDij, ... }`).
   - Replace `norMetrics(graph, orig, adj, hw, hh)` and `norMetricsWithoutGraph(orig, adj, hw, hh)` with the unified `norMetrics(orig, adj, hw, hh, { graph? })`.

---

## Upgrading from `v6.0.0-rc.3` to `v6.0.0-rc.4`

1. **Explicit `TsNetBackend` Variants Only (`Auto` / `Auto2d` / `Auto3d` Removed Across All Targets)**:
   - Removed `TsNetBackend.Auto`, `TsNetBackend.Auto2d`, `TsNetBackend.Auto3d`, and Rust `Auto2d` / `Auto3d` structs (`DefaultTsNetBackend` now resolves 2D `TsNetSolver` defaults to explicit `LinearFft` and 3D to `BarnesHut`).
   - Pass an explicit backend (`TsNetBackend.FitFft`, `TsNetBackend.LinearFft`, `TsNetBackend.BarnesHut`, or `TsNetBackend.Exact` in Python/WASM; typed backend structs in Rust).
2. **Explicit Learning Rates & `L-tsNET` `(k, uniform_perplexity)` (Zero Hidden Auto-Tuning)**:
   - Removed `TsNetConfig::learning_rate_divisor` (`learningRateDivisor` in WASM) and hidden per-stage LR scaling/clamping; `TsNetConfig::learning_rate` (`default: 200.0`) is applied verbatim unless overridden per stage (`TsNetStage.learning_rate`).
   - For $O(N)$ node-scaled learning rates, pass `learning_rate=tsnet_linear_lr(n)` (`learningRate: tsnetLinearLr(n)` in WASM, `TsNetConfig::with_node_scaled_lrs` / `tsnet_linear_lr` / `tsnet_stability_capped_stage_lr` in Rust) or use node-aware presets (`rn_tsnet`, `rn_tsnet_fast`, `rn_tsnet_balanced`, `rn_tsnet_drng`, `graph_tsne`).
   - `TsNetSolver::l_tsnet*` in Rust now requires explicit `(k, uniform_perplexity)` parameters; call `l_tsnet_knn_params(n)` (`lTsnetKnnParams(n)` in WASM) if you want standard size-clamped defaults.
   - `TsNetConfig::entropy_kernel` is now a concrete `EntropyKernel` value (default `InverseSquaredSoftened`) rather than `Option<EntropyKernel>`.
3. **Composable `LayoutPipeline` & Explicit Pluggable Policies (All Targets)**:
   - Use `LayoutPipeline` / `TsNetPipelineSpec` / `build_tsnet_pipeline` / `run_tsnet_pipeline` in Rust (`egraph::prelude::*`) to compose generators, `LayoutNormalizer` (`LayoutNormalization`), affinity builders (`RowNormalized12HopConfig`, `RowNormalized123HopConfig`, `Hop2Budget`, `OneHopWeightingMode`, `TwoHopScoringMode`, `ChebyshevDogReweightConfig`), `IbFftGridPolicy`, `KernelSofteningPolicy`, `ClearanceIndexKind`, `TwoHopRefinerStrategy`, and `RerankSearchMode`.
   - New `RN-tsNET` presets `rn_tsnet_balanced` (`rnTsnetBalanced`) and `rn_tsnet_drng` (`rnTsnetDrng`) plus new macro/sampled neighborhood metrics (`neighborhood_preservation_1hop_macro`, `sampled_np1_macro`, `sampled_degree_relative_neighborhood_preservation`) are available across Rust, Python, WASM/TS, and CLI.

---

## Upgrading from `v6.0.0-rc.2` to `v6.0.0-rc.3`

1. **`TsNetSolver::probabilities_csr()` Returns `Option` & Factorized 1+2-Hop IR (Rust & WASM/TS)**:
   - Row-normalized `TsNetSolver` constructors (`from_graph_row_normalized*`, `rn_tsnet*`, `graph_tsne`) now store factorized undirected half-storage (`RowNormalized12HopAffinities`) rather than expanding dense symmetric CSR probability vectors upfront.
   - `TsNetSolver::probabilities_csr()` (Rust) now returns `Option<(&[u32], &[u32], &[f64])>` (`Some(...)` for CSR-backed solvers such as `pure_2hop`, `from_knn`, `from_probabilities*`, `from_graph_partial_bfs`, `l_tsnet`; `None` for factorized row-normalized solvers). In WASM/TS, `TsNetSolver.probabilitiesCsr()` returns `SparseProbabilities | undefined`.
   - Use `TsNetSolver::affinity_ir()` (`TsNetAffinityIr::SymmetricWeightedCsr` vs `TsNetAffinityIr::UndirectedFactorized12Hop`), `TsNetSolver::to_sparse_probabilities()` (`toSparseProbabilities()` in WASM), `to_stage_sparse_probabilities(stage_idx)` (`toStageSparseProbabilities(stageIdx)`), `num_edges()` (`numEdges`), and `num_undirected_edges()` (`numUndirectedEdges`).
   - External `TsNetRepulsion<L>` implementations reading `TsNetAttractionParams` now inspect `params.graph()` (`TsNetAttractionGraph::SymmetricWeightedCsr` or `TsNetAttractionGraph::UndirectedFactorized12Hop`) or `params.probabilities_csr() -> Option<...>`, and may override `try_compute_repulsion_2d_soa`, `try_apply_update_with_gains`, and `try_apply_update_2d_soa` for zero-copy 2D SoA stepping.
2. **Unified `max_2hop_per_node = 256` Default for Row-Normalized Affinities (Python & WASM/TS)**:
   - `graph_12hop_row_normalized_probabilities*` (`graph12hopRowNormalizedProbabilities*` in WASM) and `TsNetSolver.from_graph_row_normalized*` (`fromGraphRowNormalized*`) now default `max_2hop_per_node` (`max2hopPerNode`) from `32` to **`256`**, aligning with `TsNetSolver.rn_tsnet` (`rnTsnet`). Pass `max_2hop_per_node=32` (`max2hopPerNode: 32`) explicitly if you need the legacy cap.
3. **`L-tsNET` V1 Preset, Jacobs Adaptive Gains & `TsNetStage.momentum` (All Targets)**:
   - `TsNetConfig::l_tsnet()` / `TsNetSolver.l_tsnet` (`lTsnet`) adopts canonical V1 hyperparameters: two 250-iteration stages (`total_iterations == 500`, `exaggeration = 12.0` / `1.0`, `TsNetStage.momentum = Some(0.5)` / `Some(0.8)`, `lambda_r = 0.0` / `0.6`), `learning_rate = Some(200.0)`, `jacobi_precondition = false`, Jacobs (1988) `adaptive_gains = true`, and `max_step_norm = Some(5.0)` (while removing the hardcoded `50.0` stage learning-rate cap when `lambda_r > 0`).
   - `TsNetConfig::adaptive_gains` (`adaptiveGains` in WASM) and `TsNetStage::momentum: Option<f64>` (`momentum?: number | null`) are exposed across Rust, Python, and WASM/TS.
4. **Coarse-to-Fine `rn_tsnet_fast` / `rnTsnetFast` & `stage_two_hop_caps` (All Targets)**:
   - Added `TsNetConfig::rn_tsnet_fast()` / `TsNetSolver::rn_tsnet_fast` (`rnTsnetFast` in WASM): 500 iterations across `(125, 125, 250)` stages, `learning_rate_divisor = 2.0`, `final_lr_floor = 0.02`, and `coarse_max_2hop_per_node = Some(64)` (`use_coarse_2hop = true` on Stages 0..1).
   - Python and WASM/TS accept `stage_two_hop_caps` (`stageTwoHopCaps`) on `rn_tsnet*` and `from_graph_row_normalized*`, validating `len == stages.len()` and non-decreasing `[coarse <= fine]` monotonicity into `coarse_max_2hop_per_node` and `TsNetStage.use_coarse_2hop`.
5. **`EntropyKernel`, Kernel FFT Cache & `per_axis_robust_normalize_layout_2d` (All Targets)**:
   - Added `EntropyKernel` (`InverseDistanceLinear`, `InverseSquaredSoftened`) uniformly across `Exact`, `BarnesHut` (2D & 3D), `FitFft`, `LinearFft`, `Auto2d`, and `Auto3d`, exposed via `TsNetConfig::entropy_kernel` (`entropy_kernel` in Python, `entropyKernel` in WASM).
   - `FitFieldConfig` and `TsNetConfig` add `kernel_cache_tolerance` (`0.005` default; `0.0` disables caching) and `FitFieldStats::kernel_cache_hits` (`kernelCacheHits` in WASM), paired with `SmoothFft2dWorkspace` mixed-radix `{2, 3, 4, 5}` FFT grids in `egraph-spatial-fft`.
   - Added `per_axis_robust_normalize_layout_2d` / `per_axis_robust_normalize_euclidean_layout` in Rust (`egraph-linalg-mds`, `egraph::linalg`, `egraph::prelude`), `per_axis_robust_normalize_layout_2d` in Python, and `perAxisRobustNormalizeLayout2d` in WASM/TS for independent per-axis median-centering and quantile scaling under extreme aspect ratios.

---

## Upgrading from `v6.0.0-rc.1` to `v6.0.0-rc.2`

1. **Rust `MetricConfig::with_baseline_config` Removal (Rust)**:
   - Replace `MetricConfig::with_baseline_config(...)` with `MetricConfig::with_cluster_baselines(...)`.
2. **Python `SgdSolver.omega` Keyword-Only Parameters (Python)**:
   - `SgdSolver.omega(graph, embedding, *, k=30, min_dist=1e-3, ...)` now requires `k` and `min_dist` to be passed by keyword (`2` positional arguments only).
   - All `32` Python `IterativeSolver` classes now uniformly expose `validate_target(layout)`.
3. **WASM `TsNetSolver` Defaults, `TsNetOptions.stages`, and `dog*` Alias Removal (WASM/TS)**:
   - `TsNetSolver.fromKnn` now defaults `uniformPerplexity = 15.0` and `TsNetSolver.fromGraphPartialBfs` defaults `k = 15, uniformPerplexity = 15.0` (matching Python and docs).
   - Removed the 11 `dog*`-prefixed duplicate option aliases (`dogEpsSim`, `dogDegree`, etc.) in `GuMapOptions`, `IbUmapOptions`, and `SparseBarrierDogOptions`; use canonical unprefixed option names (`epsSim`, `degree`, etc.).
   - `TsNetOptions.stages` is now typed in `index.d.ts`.
4. **`np_num_samples` / `npNumSamples` / `--np-num-samples` & Fail-Fast `originalLayout` Guard (Python, WASM/TS, CLI)**:
   - `evaluate_metrics` (`np_num_samples=None`), `evaluateMetrics` (`MetricConfigOptions.npNumSamples`), and `egraph metrics` (`--np-num-samples`) expose separate neighborhood-preservation sample budgets.
   - Passing `original_layout` / `originalLayout` on `Layout3d`, `LayoutNd`, or `ManifoldLayout2d` now fails fast with `UnsupportedOperation` across Python, WASM/TS, and CLI.
5. **Eades 2017 vs. Hong 2022 / Fang 2025 Proximity Naming & Compound Solvers (All Targets)**:
   - Eades et al. (2017) `S_RNG`/`S_GG` functions use `relative_neighborhood_preservation`/`gabriel_graph_preservation` (WASM: `relativeNeighborhoodPreservation`/`gabrielGraphPreservation`), cleanly separated from Hong et al. (2022) `dGG`/`dRNG` (`degree_*_preservation`) and Fang et al. (2025) `dcGG`/`dcRNG` (`degree_constrained_*_preservation`), alongside new `CoseSolver` / `FcoseSolver` / `FcoseDraftGenerator` compound layout APIs and `TsNetSolver` presets (`pure_2hop`, `rn_tsnet`, `graph_tsne`, `l_tsnet`).

---

## Upgrading from `v6.0.0-beta.5` to `v6.0.0-rc.1`

1. **Privatized Stateful Config Fields (Rust)**:
   - `ArenaQuadtree2d`, `ArenaOctree3d`, `DynamicKdTree`, `StaticKdTree`, `ChebyshevWorkspace`, and `ConstraintProjector` now mark configuration fields private and carry `#[non_exhaustive]`; use `.with_*()` builders, `.set_*()?` setters, and getter methods instead of direct struct field access.
2. **`TsNetRepulsion::try_compute_metric_anchor` Return Type (Rust)**:
   - External `TsNetRepulsion` implementations overriding `try_compute_metric_anchor` return `Option<CoreResult<()>>` (consistent with `try_compute_attraction` and `try_apply_update`: `None` to delegate, `Some(Ok(()))` when populated, `Some(Err(e))` to fail).
3. **Python `IbUmapSolver.current_rho` Removal (Python)**:
   - Remove any references to `IbUmapSolver.current_rho` (the constant-`1.0` dummy getter was removed in `6.0.0rc1` to match Rust and WebAssembly; `TFdpSolver.current_rho` is unaffected).
4. **Cross-Target `RdMds.from_eigenpairs` / `fromEigenpairs` & `lastFftStats()` Parity (Python & WASM/TS)**:
   - Use `RdMds.from_eigenpairs(...)` in Python or `RdMds.fromEigenpairs(...)` + `RdMds.generate(graph?)` in WebAssembly/TypeScript, and inspect FFT telemetry via `TFdpSolver.lastFftStats()` / `IbUmapSolver.lastFftStats()` returning `FieldFftStats`.

---

## Upgrading from `v6.0.0-beta.4` to `v6.0.0-beta.5`

1. **CSR Graph Rename (`CsrGraph` -> `Graph`)**:
   - **Rust**: Replace `CsrGraph` / `CsrGraphBuilder` with `Graph` / `GraphBuilder` (`use egraph::prelude::*;`).
   - **Python**: Replace `eg.CsrGraph` with `eg.Graph` (`eg.Graph.from_csr(...)`, `eg.Graph.from_edges(...)`).
   - **WebAssembly / TypeScript**: Replace `CsrGraph` / `CsrGraphOptions` with `Graph` / `GraphOptions` (`Graph.fromCsr(...)`).
2. **Global Constants -> Struct Fields & Getters/Setters**:
   - Public `pub const` algorithm/tolerance constants in core and domain crates—and the duplicated `DEFAULT_*` JavaScript constants in `crates/wasm`—have been removed in favor of config struct fields, `with_*` builders, getters, `set_*` setters, and `Default` configs (`ManifoldMetric`, `ManifoldLayout2d`, `SpectrumEstimateConfig`, `PerplexityConfig`, `TwinDeclutterOptions`, and solver `*Config` structs).

---

## Upgrading from `<= beta.3` String Modes to `v6.0.0-beta.4` Typed Enums

Earlier v6 prereleases (`<= beta.3`) accepted string literals for solver targets, backends, manifolds, schedules, dtypes, and metric names (e.g., `target="layout3d"`, `backend="fit_fft"`, `targets=["sns", "np2"]`, `weightDtype: "float32"`). **String-based mode selection is abolished** in favor of 37 native typed enums in both Python (`#[pyclass]` on `egraph._core`) and WebAssembly (`#[wasm_bindgen]` C-like enums):

| Concept | Legacy String (`<= beta.3`) | Typed Enum (Python & WASM/TS) |
|---|---|---|
| **Target layout** | `"layout2d"`, `"layout3d"`, `"layout_nd"` / `"layoutNd"`, `"manifold2d"` | `TargetKind.Layout2d`, `TargetKind.Layout3d`, `TargetKind.LayoutNd`, `TargetKind.Manifold2d` |
| **Scalar / weight dtype** | `"float64"`, `"float32"` | Python: `Dtype.Float64` / `Dtype.Float32` (or NumPy `np.float64` / `np.float32`); WASM: `WeightDtype.Float32` |
| **Manifold geometry** | `"hyperbolic"`, `"hyperbolic_lorentz"` / `"hyperbolicLorentz"`, `"spherical"`, `"torus"` | `ManifoldKind.HyperbolicPoincare`, `ManifoldKind.HyperbolicLorentz`, `ManifoldKind.Spherical`, `ManifoldKind.Torus2d` |
| **tsNET backend** | `"auto"`, `"auto2d"`, `"auto3d"`, `"fit_fft"` / `"fitFft"`, `"linear_fft"`, `"barnes_hut"`, `"exact"` | `TsNetBackend.Auto`, `TsNetBackend.Auto2d`, `TsNetBackend.Auto3d`, `TsNetBackend.FitFft`, `TsNetBackend.LinearFft`, `TsNetBackend.BarnesHut`, `TsNetBackend.Exact` |
| **t-FDP / ibUMAP backend** | `"auto"`, `"ib_fft"` / `"ibFft"`, `"barnes_hut"`, `"exact"` | `FieldRepulsionBackend.Auto`, `FieldRepulsionBackend.IbFft`, `FieldRepulsionBackend.BarnesHut`, `FieldRepulsionBackend.Exact` |
| **Force / FR / Stress backends** | `"barnes_hut"`, `"grid"`, `"euclidean_pcg"`, `"geodesic_gradient"` | `ForceBackend.*`, `FrBackend.*`, `StressMajorizationBackend.*` |
| **Quality metric targets** | `["sns", "np2", "crossing_number"]` | `[MetricTarget.ScaleNormalizedStress, MetricTarget.NeighborhoodPreservation2Hop, MetricTarget.CrossingNumber]` |
| **Solver lifecycle status** | `"initialized"`, `"running"`, `"converged"`, `"completed"`, `"failed"` | `SolverStatus.Initialized`, `SolverStatus.Running`, `SolverStatus.Converged`, `SolverStatus.Completed`, `SolverStatus.Failed` |

Additional native enums cover all remaining domain options: `LayoutAxis` (`X`, `Y`), `InterpolationOrder` (`Bilinear`, `Cubic`), `EntropyKernel` (`InverseDistanceLinear`, `InverseSquaredSoftened`), `SuggestedGeometry`, `TwoHopSamplingMode`, `SgdScheduleKind`, `BarrierSymmetry`, `OrtmannPivotStrategy`, `GraphCneObjective`, `LeidenObjective`, `LaplacianKind`, `AmgLaplacianKind`, `LayeringMethod`, `LinLogRepulsion`, `ForbidVariant`, `DensityFieldKernel`, `CoarseEdgeLengthMode`, `CoarseDistanceBackend`, `ClusterRefineMethod`, `BackboneLayoutMode`, `GibBoxLayoutMode`, `GibIntraLayoutMode`, `SfcCurveKind`, `SelWeightMapping`, `SelLayoutBackend`, `CoseRepulsionBackend`, and `FcoseQuality`.

In Python, passing a `str` where an enum is expected raises `TypeError` immediately; in TypeScript/WASM, string arguments fail at compile time under `tsc` and raise `InvalidInput` at runtime.

---

## 1. Legacy `Graph` Host Object Weights Removed -> Host-Side Arrays + CSR `Graph` + `egraph.interop`

Legacy `Graph` and `DiGraph` stored arbitrary Python (`Py<PyAny>`) or JavaScript (`JsValue`) objects on every node and edge, causing per-element FFI allocations, GC pinning, and `petgraph` lookup overhead inside layout loops.

In v6, **`Graph` stores topology (`u32` CSR indices) and optional numeric edge weights only**. Application metadata (labels, colors, node dictionaries, edge attributes) stays in host-side arrays/lists indexed by vertex ID `0..N-1`.

### Python: Before & After

**Before (legacy):**

```python
import networkx as nx
import egraph as eg

nx_graph = nx.karate_club_graph()
graph = eg.Graph()
node_map = {}
for node in nx_graph.nodes:
    node_map[node] = graph.add_node({"label": str(node)})
for u, v in nx_graph.edges:
    graph.add_edge(node_map[u], node_map[v], 1.0)
```

**After (v6):**

```python
import networkx as nx
import numpy as np
import scipy.sparse as sp
import egraph as eg
from egraph.interop import from_networkx, from_scipy_csr

# Option A: Direct NetworkX interop (keep node IDs in `nodes`)
nx_graph = nx.karate_club_graph()
graph, nodes = from_networkx(nx_graph)
node_labels = [str(n) for n in nodes]

# Option B: Direct SciPy CSR matrix interop
adj_csr = sp.csr_matrix(nx.to_scipy_sparse_array(nx_graph, format="csr", dtype=float))
graph_from_scipy = from_scipy_csr(adj_csr)

# Option C: Raw CSR or edge list arrays with zero host objects
indptr = np.array([0, 2, 4, 6], dtype=np.uint32)
indices = np.array([1, 2, 0, 2, 0, 1], dtype=np.uint32)
weights = np.array([1.0, 2.0, 1.0, 1.5, 2.0, 1.5], dtype=np.float64)
tri = eg.Graph.from_csr(indptr, indices, weights, weight_dtype=eg.Dtype.Float64)
```

### WASM / TypeScript: Before & After

**Before (legacy):**

```js
import { Graph } from "egraph";

const graph = new Graph();
const idToNode = new Map();
for (const item of data.nodes) {
  idToNode.set(item.id, graph.addNode(item));
}
for (const edge of data.links) {
  graph.addEdge(idToNode.get(edge.source), idToNode.get(edge.target), edge);
}
```

**After (v6):**

```ts
import init, { Graph, WeightDtype } from "egraph";

await init();

// Keep host metadata in parallel JS arrays indexed by 0..N-1
const nodeMetadata = data.nodes;
const idToIndex = new Map(data.nodes.map((n, idx) => [n.id, idx]));
const edges = new Uint32Array(data.links.length * 2);
const weights = new Float32Array(data.links.length);

data.links.forEach((link, e) => {
  edges[2 * e] = idToIndex.get(link.source)!;
  edges[2 * e + 1] = idToIndex.get(link.target)!;
  weights[e] = link.weight ?? 1.0;
});

const graph = Graph.fromEdgeList(nodeMetadata.length, edges, weights, {
  weightDtype: WeightDtype.Float32,
});
```

---

## 2. `OverwrapRemoval` -> `PrismOverlapRemoval`

Legacy `OverwrapRemoval` (misspelled `Overwrap`) used an $O(N^2)$ heuristic pass. v6 replaces it with **`PrismOverlapRemoval`**, an $O(N \log N)$ Delaunay triangulation + bounded conjugate-gradient proximity stress solver supporting both uniform/per-node radii (`from_radii` / `fromRadii`) and rectangular bounding boxes (`half_widths` / `half_heights`). You can also measure layout preservation distortion via `prism_distortion` / `prismDistortion`.

### Python: Before & After

**Before (legacy):**

```python
import egraph as eg

or_algo = eg.OverwrapRemoval(graph, lambda i: radii[i])
or_algo.iterations = 10
or_algo.apply_with_drawing_euclidean_2d(drawing)
```

**After (v6):**

```python
import numpy as np
import egraph as eg

original = eg.Layout2d.from_coords(layout.coords(copy=True))
radii = np.full(graph.num_nodes, 0.25, dtype=np.float64)

prism = eg.PrismOverlapRemoval.from_radii(
    radii,
    max_iterations=50,
    padding=0.05,
    seed=42,
)
prism.run(layout)

sigma_dist, sigma_disp = eg.prism_distortion(original, layout)
print(f"overlaps={prism.last_overlap_count}, sigma_dist={sigma_dist:.4f}, sigma_disp={sigma_disp:.4f}")
```

For rectangular node boxes, pass `half_widths` and `half_heights` directly:

```python
prism_boxes = eg.PrismOverlapRemoval(half_widths, half_heights, padding=0.05, seed=42)
prism_boxes.run(layout)
```

### WASM / TypeScript: Before & After

**Before (legacy):**

```js
const removal = new OverwrapRemoval(graph, (i) => radii[i]);
removal.applyWithDrawingEuclidean2d(drawing);
```

**After (v6):**

```ts
import { Layout2d, PrismOverlapRemoval, prismDistortion } from "egraph";

const original = Layout2d.fromCoords(layout.coordsView());
const prism = PrismOverlapRemoval.fromRadii(radii, {
  maxIterations: 50,
  padding: 0.05,
  seed: 42,
});
prism.run(layout);

const { sigmaDist, sigmaDisp } = prismDistortion(original, layout);
console.log(prism.lastOverlapCount, sigmaDist, sigmaDisp);
```

---

## 3. `TsNet` / `BhTsNet` / `FitTsNet` / `LTsNet` -> `TsNetSolver`

Legacy v5/alpha split tsNET across four separate classes (`TsNet`, `BhTsNet`, `FitTsNet`, `LTsNet`) with fixed $0.05 N$ perplexity and separate builders. v6 unifies them into **`TsNetSolver`**, supporting typed `TsNetBackend` variants (`Auto`, `Auto2d`, `Auto3d`, `FitFft`, `LinearFft`, `BarnesHut`, `Exact`), cooperative `step()` / `run_steps()` / `run()` execution, `from_knn`, `from_probabilities`, `from_probabilities_with_stages`, and `from_graph_partial_bfs` (as well as `egraph-rs` extensions `pure_2hop`, `from_graph_row_normalized`, and the canonical presets `rn_tsnet` / `rnTsnet` and `rn_tsnet_fast` / `rnTsnetFast` with `w2=0.5, max_2hop_per_node=256`, `graph_tsne` / `graphTsne`, and `l_tsnet` / `lTsnet` V1 with `lr_warmup_steps` / `max_step_norm` / `adaptive_gains` / `current_effective_lr`).

### Python: Before & After

**Before (legacy):**

```python
import egraph as eg

drawing = eg.DrawingEuclidean2d.initial_placement(graph)
rng = eg.Rng.seed_from(42)
tsnet = (
    eg.FitTsNet.builder()
    .perplexity(15.0)
    .iterations_stage1(250)
    .iterations_stage2(250)
    .iterations_stage3(500)
    .build()
)
tsnet.run(drawing, graph, rng)
```

**After (v6):**

```python
import egraph as eg

layout = eg.PivotMds(graph, num_pivots=50, seed=42).generate()
solver = eg.TsNetSolver.from_graph_partial_bfs(
    graph,
    k=15,
    uniform_perplexity=15.0,
    backend=eg.TsNetBackend.FitFft,
    seed=42,
)
solver.run(layout)
```

Custom $k$-NN or precomputed probability matrices remain first-class via `TsNetSolver.from_knn(...)` and `TsNetSolver.from_probabilities(...)`.

### WASM / TypeScript: Before & After

**Before (legacy):**

`TsNet` / `FitTsNet` were unavailable in WASM (`crates/wasm`).

**After (v6):**

```ts
import { PivotMds, TsNetBackend, TsNetSolver, runProgressive } from "egraph";

const layout = new PivotMds({ numPivots: 50, seed: 42 }).generate(graph);
const solver = TsNetSolver.fromGraphPartialBfs(graph, {
  k: 15,
  uniformPerplexity: 15.0,
  backend: TsNetBackend.FitFft,
  seed: 42,
});

await runProgressive(solver, layout, () => {
  draw(layout.coordsView());
}, { frameBudgetMs: 10 });
```

---

## 4. `stress` (`NS`) -> `SNS` (`scale_normalized_stress` / `evaluate_metrics`)

Legacy `stress(drawing, dm)` computed unscaled Normalized Stress (`NS`), which depended on the arbitrary drawing scale (for example, `PivotMds` or `tsNET` coordinate magnitudes compared against unit shortest-path distances) and triggered an $O(N^3)$ `warshall_floyd` pass on every call in WASM `js_stress`.

v6 introduces **Scale-Normalized Stress (`SNS`)**, which analytically solves for the optimal scalar scale $s^* = \frac{\sum w_{ij} d_{ij} \|x_i - x_j\|}{\sum w_{ij} \|x_i - x_j\|^2}$ in closed form, alongside $O(kN)$ pivot-sampled `SNS`, Bentley–Ottmann sweep-line crossings, and `StaticKdTree`-accelerated `NP1`/`NP2` via the selective `evaluate_metrics` / `evaluateMetrics` dispatcher.

### Python: Before & After

**Before (legacy):**

```python
import egraph as eg

dm = eg.all_sources_bfs(graph, 1.0)
raw_stress = eg.stress(drawing, dm)
np2 = eg.neighborhood_preservation_2hop(graph, drawing)
crossings = eg.crossing_number(graph, drawing)
```

**After (v6):**

```python
import egraph as eg

# Closed-form Scale-Normalized Stress (or MetricTarget.SampledScaleNormalizedStress for large graphs)
sns = eg.scale_normalized_stress(graph, layout)

# Or evaluate multiple metrics in one selective pass (skipping unrequested metrics)
report = eg.evaluate_metrics(
    graph,
    layout,
    [
        eg.MetricTarget.ScaleNormalizedStress,
        eg.MetricTarget.NeighborhoodPreservation1Hop,
        eg.MetricTarget.NeighborhoodPreservation2Hop,
        eg.MetricTarget.CrossingNumber,
    ],
    num_pivots=64,
    num_samples=10_000,
    seed=42,
)
print(report["scale_normalized_stress"], report["neighborhood_preservation_2hop"])
```

### WASM / TypeScript: Before & After

**Before (legacy):**

```js
const rawStress = stress(graph, drawing); // Legacy O(N^3) all-pairs Warshall-Floyd + unscaled NS
```

**After (v6):**

```ts
import { MetricTarget, evaluateMetrics, scaleNormalizedStress } from "egraph";

const sns = scaleNormalizedStress(graph, layout);

const report = evaluateMetrics(
  graph,
  layout,
  [
    MetricTarget.ScaleNormalizedStress,
    MetricTarget.NeighborhoodPreservation2Hop,
    MetricTarget.CrossingNumber,
  ],
  { numPivots: 64, numSamples: 10_000, seed: 42 },
);
const record = report.toRecord();
console.log(record.scaleNormalizedStress, record.neighborhoodPreservation2Hop, record.crossingNumber);
```

---

## 5. WASM `fromCsr` / `coordsView()` / `runProgressive()` (`rAF`) + Pure ESM Entrypoints

Legacy WASM builds shipped four duplicate `.wasm` bundles (`dist/web`, `dist/nodejs`, `dist/bundler`, `dist/no-modules`) plus UMD/Rollup output, required per-node `drawing.x(u)` / `drawing.y(u)` FFI calls ($2N$ boundary crossings per frame), and executed layouts synchronously.

v6 ships **a single pure ESM package (`"type": "module"`) with one shared `.wasm` binary** for browsers, bundlers, and Node.js 18+, zero-copy linear-memory views via `layout.coordsView()`, and non-blocking progressive `requestAnimationFrame` execution via `runProgressive()`.

### Before (legacy)

```js
import init, { Graph, DrawingEuclidean2d, FullSgd } from "egraph/dist/web/egraph_wasm";

await init();
const graph = new Graph();
// ... addNode / addEdge ...
const drawing = DrawingEuclidean2d.initialPlacement(graph);
const sgd = new FullSgd().build(graph, () => 1.0);
// Synchronous loop + 2N FFI calls per frame:
for (const u of graph.nodeIndices()) {
  const x = drawing.x(u);
  const y = drawing.y(u);
}
```

### After (v6)

```ts
import init, {
  Graph,
  FieldRepulsionBackend,
  PivotMds,
  TFdpSolver,
  runProgressive,
} from "egraph";

// 1. Initialize the single shared .wasm binary (works in Browser, Vite, and Node 18+)
await init();

// 2. Construct CSR graph in bulk (no per-node/per-edge FFI calls)
const graph = Graph.fromCsr(indptr, indices, weights, { directed: false, sanitize: true });
const layout = new PivotMds({ numPivots: 50, seed: 42 }).generate(graph);
const solver = new TFdpSolver(graph, {
  backend: FieldRepulsionBackend.IbFft,
  iterations: 200,
  seed: 42,
});

// 3. Cooperative rAF loop with zero-copy linear-memory Float32Array view
await runProgressive(
  solver,
  layout,
  ({ iteration, totalIterations, status }) => {
    // Automatically checks wasmMemory().buffer identity in O(1) to prevent memory.grow detach bugs
    const xy = layout.coordsView();
    renderer.updatePositions(xy);
  },
  { frameBudgetMs: 10 },
);
```

---

## Additional v6 Solver & Space Upgrades

- **Sparse Barrier SGD & DoG Landmarks**: Replace `SparseSgd.barrier(...).build_barrier_from_landmark_tables(...)` + manual scheduler loops with `SgdSolver.sparse_barrier_dog(graph, seed=42)` (or `SgdSolver.sparseBarrierDog(graph, { seed: 42 })` in WASM) and `SpatialIntruderRefiner(graph)` for 2D `StaticKdTree` post-refinement.
- **Separated Force, Embedding, Multilevel & Edge-Bundling Solvers**: `TFdpSolver`, `IbUmapSolver`, `GuMapSolver`, `SnapTFdpSolver`, `PacmapGraphSolver`, `LargeVisSolver`, `DrGraphSolver`, `GraphCneSolver`, `Sgd2Solver`, `ForceAtlas2Solver`, `YifanHuSolver`, and `EdgePolylines.straight_line_from_graph(graph, layout)` + `FdebSolver(polylines)` (`step(polylines)` / `run(polylines)`, `polylines.edge_offsets()`, `polylines.points()`).
- **Compound Force & Constrained Solvers (`baselines`)**: `CoseSolver` (`CoseConfig`, `CoseRepulsionBackend`), `FcoseDraftGenerator` (`LayoutGenerator`), and `FcoseSolver` (`FcoseConfig`, `FcoseQuality`, `FcoseConstraints`) share `CompoundHierarchy`, `CompoundNodeBounds`, `CompoundRect`, and `seed = 42` defaults across Rust, Python, and WASM/TS.
- **Non-Euclidean Spaces**: Replace `DrawingHyperbolic2d`, `DrawingSpherical2d`, and `DrawingTorus2d` with `ManifoldLayout2d` (`ManifoldKind.HyperbolicPoincare`, `ManifoldKind.HyperbolicLorentz`, `ManifoldKind.Spherical`, `ManifoldKind.Torus2d`) + explicit `target=TargetKind.Manifold2d` (`target: TargetKind.Manifold2d`) on manifold-capable solvers (`SgdSolver`, `Sgd2Solver`, `PacmapGraphSolver`, `TsNetSolver`, `GuMapSolver`, `StressMajorizationSolver`, `KamadaKawaiSolver`, `FruchtermanReingoldSolver`).

---

## Upgrading from `v6.0.0-alpha.8` to `v6.0.0-alpha.9` (Clean-Break Remediation)

Between `alpha.8` and `6.0.0-alpha.9` (`6.0.0a9`), all cross-target API inconsistencies across Rust, Python, WebAssembly, and `egraph-cli` were resolved with clean breaks.

### 1. Legacy v5 Crate & Feature Removal

- **Workspace Reduced (`45 -> 27` crates in `alpha.9`, finalized to `28` crates in API Freeze)**: All 18 legacy `petgraph-*` crates and the `legacy` Cargo feature flag have been removed.
- **`*_v6` Suffixes Removed**: Unprefixed canonical names are used everywhere; legacy `stress(drawing, dm)` is replaced by `scale_normalized_stress` / `evaluate_metrics`.

### 2. Iteration Argument & Constructor Unification

- **Fixed-iteration solvers -> `iterations`** (`iterations` in Python/WASM):
  - `SgdSolver` (all modes and `reset_schedule` / `resetSchedule`; replaces `t_max`), `TFdpSolver` (replaces `total_iterations` / `totalIterations`), `IbUmapSolver` & `GuMapSolver` (replaces `n_epochs` / `nEpochs`), `SpatialIntruderRefiner` (replaces `rounds`), `ForceAtlas2Solver`, `FruchtermanReingoldSolver`, `LinLogSolver`, `SelLayoutSolver`, `BackboneSolver`, `ScreenedPoissonRefiner`, `TwinDeclutterer`.
  - Read-only progress getter `total_iterations` / `totalIterations` and temperature parameter `GemSolver.t_max` / `GemOptions.tMax` & `coarse_t_max` / `coarseTMax` remain unchanged.
- **Convergent solvers -> `max_iterations` / `maxIterations`**:
  - `StressMajorizationSolver`, `KamadaKawaiSolver`, `GemSolver` (replaces `max_rounds` / `maxRounds`), `ClusterRefineSolver` (replaces `max_rounds` / `maxRounds`), `PrismOverlapRemoval`, `GTreeOverlapRemoval`, `AmgPcgSolver`, `kmeans_plus_plus`, `label_propagation`, and `spectral_clustering` (`max_eigen_iterations`, `kmeans_max_iterations`).
- **Multi-stage / hierarchical solvers (structured names)**:
  - `TsNetSolver`: `stage_iterations` / `stageIterations` (replaces `iterations_stage1..3`).
  - `PacmapGraphSolver`: `phase_iterations` / `phaseIterations` (replaces `phase1_iters`..`phase3_iters`).
  - `YifanHuSolver`: `max_iterations_per_level` / `maxIterationsPerLevel`.
  - `MaxentStressSolver`: `stages`, `steps_per_stage` / `stepsPerStage`.
  - `GripSolver`: `rounds_min`, `rounds_max`.
  - `ForbidOverlapRemoval`: `max_scale_iters`, `sgd_iterations`.
  - `FdebSolver`: `cycles`, `steps_per_cycle` / `stepsPerCycle` (replaces `i0`).
  - `GroupInABoxSolver`: `intra_iterations`, `fd_iterations`.
  - `SpatialRefinerConfig`: `iterations`, `sgd_iterations`.
- **Standard `__new__(graph, ...)` & `seed = 42`**: Every graph solver provides `__new__(graph, ...)` alongside `@staticmethod from_*`, and all stochastic functions/solvers default to `seed = 42`.
- **Decoupled `FdebSolver` & `EdgePolylines`**: Pass `EdgePolylines` into `FdebSolver(polylines)` and run `step(polylines)` / `run_steps(polylines, steps)` / `run(polylines)`.
- **Polymorphic `IterativeSolver` & `runProgressive`**: `step(layout)`, `run_steps(layout, steps)`, `run(layout)`, and WASM `runProgressive(solver, layout, ...)` accept `Layout2d`, `Layout3d`, `LayoutNd`, and `ManifoldLayout2d` directly, removing `SgdSolver.step_manifold` / `run_steps_manifold` / `run_manifold`.

### 3. `labels` Unification & 5 Zero-Copy Cluster Result Classes

- **Parameter Name**: `labels` replaces `community_labels`, `cluster_labels`, and `cluster_ids` across Python, WASM, and CLI (`--labels`).
- **Typed Result Classes**: `louvain_communities`, `leiden_communities`, `kmeans_plus_plus`, `label_propagation`, and `spectral_clustering` now return `LouvainResult`, `LeidenResult`, `KMeansResult`, `LabelPropagationResult`, and `SpectralClusteringResult` instead of raw dicts/tuples:
  - **Python**: zero-copy `.labels` NumPy `uint32` array (plus `.centroids` on `KMeansResult`) and typed attributes (`num_communities`, `modularity`, `quality`, `passes`, `inertia`, `iterations`, `converged`, `k`, `dims`, `num_clusters`, `eigen_iterations`).
  - **WASM**: `labels()` copy, zero-copy `labelsView(): Uint32Array` (`centroidsView(): Float64Array` on `KMeansResult`), and `toRecord()`.

### 4. Unified `MetricReport` & Canonical Keys

- `evaluate_metrics` / `evaluateMetrics` accepts `Layout2d | Layout3d | LayoutNd | ManifoldLayout2d`, `labels`, `original_layout` / `originalLayout`, `sprawlter_half_widths` / `sprawlterHalfWidths`, and `sprawlter_half_heights` / `sprawlterHalfHeights`, returning a typed **`MetricReport`** across Rust, Python, and WASM (`to_dict(include_none=False)` + mapping access in Python; `toRecord()` omitting unrequested keys in WASM).
- **Canonical Keys**: `distance_consistency`/`distanceConsistency`, `distribution_consistency`/`distributionConsistency`, `class_density_measure`/`classDensityMeasure`, `histogram_density_measure`/`histogramDensityMeasure`, `silhouette_score`/`silhouetteScore`, `calinski_harabasz_score`/`calinskiHarabaszScore`, `davies_bouldin_score`/`daviesBouldinScore`, `geodesic_distortion`/`geodesicDistortion`, `crossing_edges`/`crossingEdges`, `torus_crossing_number`/`torusCrossingNumber`, `crossing_edges_torus`/`crossingEdgesTorus`, `prism_sigma_dist`/`prismSigmaDist`, `prism_sigma_disp`/`prismSigmaDisp`, and `nor_oo_nni`/`nor_sp_ch_a`/`nor_gs_bb_iar`/`nor_nm_dm_imse`/`nor_el_rsd` (camelCase in WASM).
- **Shape-Based Proximity Naming (Eades 2017 vs. Hong 2022 vs. Fang 2025)**: Eades et al. (2017) unweighted `S_RNG` / `S_GG` metrics use canonical `relative_neighborhood_preservation` (`relativeNeighborhoodPreservation`) and `gabriel_graph_preservation` (`gabrielGraphPreservation`) across Rust, Python, and WASM (CLI `--targets srng,sgg`), leaving `degree_relative_neighborhood_preservation` / `degree_gabriel_graph_preservation` (`dRNG`/`dGG`, Hong et al. 2022; CLI `--targets drng,dgg`) and `degree_constrained_relative_neighborhood_preservation` / `degree_constrained_gabriel_graph_preservation` (`dcRNG`/`dcGG`, Fang et al. 2025; CLI `--targets dcrng,dcgg`) unambiguous.
- **`MetricReport` Sub-Reports (`LayoutDegeneracy` & `ClusterAreaReport`)**: `MetricReport` pairs uniform scalar summary fields (`layout_degeneracy` / `layoutDegeneracy`, `cluster_area_faithfulness` / `clusterAreaFaithfulness`) with optional structured diagnostic sub-reports `layout_degeneracy_detail` (`layoutDegeneracyDetail`: `LayoutDegeneracy`, including `excess_duplicate_ratio` / `excessDuplicateRatio` and `near_collision_ratio` / `nearCollisionRatio`) and `cluster_area_report` (`clusterAreaReport`: `ClusterAreaReport`), without duplicating flat sub-fields.

### 5. Safety & Quality Defaults

- **`ForbidOverlapRemoval`**: Default `variant` is `ForbidVariant.SparseForbid` ($O(N \log N)$ sparse active set).
- **`GemSolver`**: Default `max_iterations` is `min(4 * N, 400)` (preventing quadratic runaway on large graphs).
- **`TsNetSolver`**:
  - Default `FitFft` backend uses `InterpolationOrder.Cubic` (`3`) and `learning_rate_divisor = 3.0`.
  - `TsNetBackend.Auto` automatically selects `Exact` for `N <= 256` and `LinearFft` for `N > 256` (inspect via `.resolved_backend` / `.resolvedBackend`).
  - `TwoHopSamplingMode::TwoStepRandomWalk` is the unified default across `TwoHopSamplingMode::default()`, `extract_sparse_1hop_2hop_pairs` (`extractSparse1hop2hopPairs*`), `build_capped_12hop_knn` (`buildCapped12hopKnn`), `graph_12hop_row_normalized_probabilities*` (`graph12hopRowNormalizedProbabilities*`, defaulting to `w2=0.5`, `max_2hop_per_node=256` / `max2hopPerNode=256`, with keyword-only `*` hyperparameters after `graph` in Python), and `TsNetSolver.from_graph_row_normalized` (`fromGraphRowNormalized`, defaulting to `max_2hop_per_node=256` / `max2hopPerNode=256`). `apply_relative_distance_floor` (`applyRelativeDistanceFloor`) aligns across Python and WASM with defaults `eps_dist=1e-6` (`epsDist=1e-6`) and `min_ratio=0.5` (`minRatio=0.5`). `TsNetStage` + `from_probabilities_with_stages` enable custom multi-stage schedules, and `TsNetSolver.rn_tsnet` (`rnTsnet` with `w2=0.5`, `max_2hop_per_node=256` / `max2hopPerNode=256`, `lr_warmup_steps=25`, `max_step_norm=2.0`), `TsNetSolver.rn_tsnet_fast` (`rnTsnetFast` with `(125, 125, 250)` stages, `coarse_max_2hop_per_node=64`, `final_lr_floor=0.02`), `TsNetSolver.graph_tsne` (`graphTsne`, `lr_warmup_steps=25`, `max_step_norm=2.0`), and `TsNetSolver.l_tsnet` (`lTsnet` V1 with `(250, 250)` stages, `adaptive_gains=True`, `max_step_norm=5.0`) expose canonical paper presets with `lr_warmup_steps` (`lrWarmupSteps`), `max_step_norm` (`maxStepNorm`), and `current_effective_lr` (`currentEffectiveLr`).
- **`ScreenedPoissonField2d` & `ScreenedPoissonRefiner`**: Default `grid_size = 512` (`gridSize = 512`), `density_grid()` / `densityGrid()` accessor, and 4-scalar `evaluate_in_bounds(layout, min_x, min_y, max_x, max_y)`.
- **`compute_effective_resistances` & `resistance_curvature_flow`**: Safer default exact cutoff `exact_max_nodes = 256` and `jl_dim = 128`.
- **`SgdSolver` Pair Constructors & `max_mu`**:
  - `SgdSolver.from_pairs` and `SgdSolver.from_pairs_with_hinges` enforce keyword-only optional arrays (`dji`, `wij`, `wji`, etc.) in Python and optional `springDji`/`springWij`/`springWji`/`hingeDji`/`hingeWij`/`hingeWji` in WASM; `SgdSolver.from_packed_symmetric` / `fromPackedSymmetric` adds packed symmetric pair input.
  - Default `max_mu = None` (no hidden `mu <= 0.1` clamp).

---

## v6 API Freeze Migration (from `v6.0.0-alpha.9`)

The v6 API Freeze hardens Rust traits, eliminates runtime layout/backend multiplexing, introduces `Layout3d` and `EdgePolylines`, enforces explicit `target` and structured errors across Python/WASM, and locks the **28-crate** workspace (`24` publishable + `4` non-publishable `egraph-{ffi,python,wasm,cli}`).

### 1. Compile-Time Typed Backends (`B`) & Open Traits (Rust)

- **Promoted Backend Type Parameter**: `TsNetSolver<L, B>`, `TFdpSolver<L, B>`, `ForceAtlas2Solver<L, B>`, `LinLogSolver<L, B>`, `YifanHuSolver<L, B>`, `FruchtermanReingoldSolver<L, B>`, `MaxentStressSolver<L, B>`, and `StressMajorizationSolver<L, S>` carry their repulsion/solver backend as a type parameter `B` (defaulted via `DefaultTsNetBackend`, `DefaultTFdpBackend`, `DefaultForceBackend`, `DefaultFrBackend`, `DefaultMaxentBackend`, `DefaultStressStrategy`).
- **Backend Structs & Parameter Separation**: `use_barnes_hut: bool` and runtime backend enums are removed from `*Config`. Parameters live on the backend structs themselves (`BarnesHut::new(theta)`, `FitFft::new(...)`, `LinearFft::new(...)`, `IbFft::new(...)`, `Grid`, `Exact`, `Auto2d`, `Auto3d`, `EuclideanPcg`, `GeodesicGradient`), leaving `Exact` free of unused fields.
- **Compile-Time Fail Fast**: Repulsion traits (`TsNetRepulsion<L>`, `TFdpRepulsion<L>`, `ForceRepulsion<L>`, `FrRepulsion<L>`, `MaxentRepulsion<L>`, `StressMajorizationStrategy<L>`, open `RepulsionBackend<L>`) are implemented only for valid `(L, B)` pairs—e.g. `ForceAtlas2Solver::<LayoutNd<f64>, BarnesHut>` and `TsNetSolver::<Layout3d<f64>, FitFft>` are compile errors, while `ForceAtlas2Solver::<LayoutNd<f64>>::new(&g, cfg)` resolves to `Exact` automatically.
- **Open `SurfaceLayout` Extension & Disambiguation**: External crates can implement `RiemannianLayout` and `RepulsionBackend<SurfaceLayout>` / solver repulsion traits without modifying `egraph`. Because `Exact` and `BarnesHut` exist per domain, access them via `egraph::layout::{neighbor,force,stress}::{Exact, BarnesHut}` (other backends and `Default*` traits are re-exported directly under `egraph::layout::*` and `egraph::prelude::*`).

```rust
use egraph::core::{Graph, IterativeSolver, Layout3d, LayoutNd};
use egraph::layout::{
    ForceAtlas2Config, ForceAtlas2Solver, TsNetConfig, TsNetSolver,
    neighbor::BarnesHut as NeighborBarnesHut,
};

let g = Graph::<()>::from_unweighted_edges(3, &[(0, 1), (1, 2)], false, false)?;
// Resolves DefaultForceBackend -> Exact automatically for LayoutNd
let mut fa2 = ForceAtlas2Solver::<LayoutNd<f64>>::new_unweighted(&g, ForceAtlas2Config::new())?;
let mut l_nd = LayoutNd::<f64>::init(3, 4, 42, 1.0)?;
fa2.run(&mut l_nd)?;

// Explicit 3D Barnes-Hut backend for Layout3d
let mut tsnet = TsNetSolver::<Layout3d<f64>, NeighborBarnesHut>::new_with_backend(
    &g, TsNetConfig::pure_2hop(), NeighborBarnesHut::default(),
)?;
let mut l_3d = Layout3d::<f64>::init(3, 42, 1.0)?;
tsnet.run(&mut l_3d)?;
```

### 2. 4-Layer Geometry, `Layout3d`, `EdgePolylines`, `NodeExtents2d` & 28 Crates

- **4-Layer Geometry Hierarchy**: Open `LayoutStorage` -> `MetricSpace` -> `RiemannianLayout` (adds `exp_map_and_transport(&mut self, i, delta, vec)` so `parallel_transport_into` runs *before* `exp_map`) -> sealed `EuclideanLayout` (`Layout2d<S>`, `Layout3d<S>`, `LayoutNd<S>`).
- **`Layout3d<S>`**: First-class 3D buffer (SoA in Rust, zero-copy `(N, 3)` in Python, interleaved `Float32Array` `coordsView()` in WASM).
- **`EdgePolylines<L>` & `FdebSolver`**: `FdebSolver` mutates `EdgePolylines<L>` (`IterativeSolver<Target = EdgePolylines<L>>`) rather than `Graph` + `Layout*`. Construct polylines via `EdgePolylines::straight_line_from_graph(&graph, &layout)` (Python: `EdgePolylines.straight_line_from_graph(graph, layout)`; WASM: `EdgePolylines.straightLineFromGraph(graph, layout)`), then pass `polylines` into `FdebSolver`.
- **Shared Extents & Pinning (`egraph-core`)**: `NodeExtents2d<'a, S>`, `NodeShape2d<S>`, and `PinMask` unify bounding-shape and fixed-node inputs.
- **28-Crate Workspace & `petgraph` Removal**: `crates/petgraph`, `crates/spatial`, and `crates/layout` are deleted (`egraph::spatial` and `egraph::layout` live on the `egraph` facade); `crates/cluster` is renamed to `crates/clustering`; `crates/edge-routing`, `crates/layout-embedding`, `crates/layout-refine`, and `crates/layout-composite` are added; `egraph-{ffi,python,wasm,cli}` set `publish = false`. `Graph<()>` removes `W: Scalar` bounds from unweighted topology functions, and `GraphBuilder` replaces `petgraph::Graph` incremental construction:

```rust
use egraph::core::{Graph, GraphBuilder};

let mut builder = GraphBuilder::<f64>::new(false);
let u = builder.add_node()?;
let v = builder.add_node()?;
builder.add_weighted_edge(u, v, 1.5)?;
let graph: Graph<f64> = builder.build(true)?;
```

### 3. Explicit `target`, `ManifoldKind` Lock & Separated Classes

- **Explicit `target` in Python & WASM**: Multi-space solvers accept `target=TargetKind.Layout2d | TargetKind.Layout3d | TargetKind.LayoutNd | TargetKind.Manifold2d` (WASM: `target: TargetKind.*`), defaulting to `TargetKind.Layout2d`. Incompatible `(target, backend)` pairs (e.g. `target=TargetKind.Layout3d, backend=TsNetBackend.FitFft` or `target=TargetKind.LayoutNd, backend=ForceBackend.BarnesHut`) fail fast at construction (`UnsupportedOperationError` / `Error.code === "UnsupportedOperation"`). `LayoutNd` no longer branches on `dims == 3` (use `Layout3d` + `TargetKind.Layout3d` for 3D Barnes–Hut). Manifold solvers lock `ManifoldKind` on first `validate_target`/`step`.
- **Separated SGD Classes**: `SgdSolver` retains stress/barrier/pair-buffer engines (including `SgdSolver::from_pair_buffer` with `SgdPairBuffer<S>`). Six algorithms move to standalone classes across Rust, Python, and WASM: `Sgd2Solver`, `PacmapGraphSolver`, `LargeVisSolver`, `DrGraphSolver`, `GraphCneSolver`, and `SnapTFdpSolver`. `FieldLayoutSolver` splits into `TFdpSolver` and `IbUmapSolver`, and `ContinuousFdp` is removed.
- **`LayoutGenerator` & `LayoutTransform`**: `PivotMds`, `ClassicalMds`, `Hde`, `RdMds`, `KorenSpectral`, `CoarseBackbone`, and `SfcLayout` (replacing `SfcLayoutSolver`) implement `LayoutGenerator` (`.generate()` in Rust/Python; `.generate(graph)` in WASM for MDS/spectral generators). `PfsPrimeOverlapRemoval` and `TwinDeclutterer` implement `LayoutTransform` (`.apply(layout)` instead of `.run(layout)`).

### 4. Python & WASM/TS Freeze Contracts

| Area | `alpha.9` | Current API |
|---|---|---|
| **Python errors** | Plain `ValueError` | `EgraphError(ValueError)` + 9 subclasses (`InvalidInputError`, `DimensionMismatchError`, `IndexOutOfBoundsError(EgraphError, IndexError)`, `InvalidCsrError`, `NonFiniteValueError`, `UnsupportedOperationError`, `NumericalBreakdownError`, `BackendUnavailableError`, `DeviceLimitExceededError`) |
| **Python signatures** | Long positional arg lists | `*` keyword-only hyperparameters across 27 functions/constructors; `Protocol`/`TypedDict` in `.pyi` (`LayoutStorage`, `IterativeSolver`, `LayoutGenerator`, `LayoutTransform`); 36 native enum classes |
| **Python results** | Raw `tuple` / `dict[str, Any]` | Frozen Result classes (`KnnBuildResult`, `RhghLandmarksResult`, `AmgSolveResult`, `AmgBatchSolveResult`, `SpectralFilterProjection`, `MetricReport`, `PartitionAgreement`, `NorMetrics`, `ClusterAreaReport`, `LayoutDegeneracy`, `SpectralMomentStats`, `ScreenedPoissonOutput`, `SpatialRefinerStats`) |
| **WASM options & enums** | Positional args; string modes | Trailing `{ ...options }` across 34+ functions; 36 native `#[wasm_bindgen]` enums (`TargetKind`, `WeightDtype`, `ManifoldKind`, `TsNetBackend`, `MetricTarget`, etc.) |
| **WASM errors, seeds & CSR** | `JsError`; `number` seeds; silent `f64` coerce | `Result<T, JsValue>` with `.code: EgraphErrorCode`; `seed?: number \| bigint` (`BigInt` 64-bit parity); strict `WeightDtype.Float32` validation |

---

## Forward Roadmap (`v6.1.0` Deferred Additions)

The following validated capabilities are intentionally deferred to `v6.1.0+` as additive, non-breaking extensions (see [`V6_API_FREEZE_SPEC.md`](V6_API_FREEZE_SPEC.md#72-post-freeze-non-breaking-optimizations-v600-rc6--v610-forward-roadmap)):

- **`Plan 2B` Planar / FEM Mesh Preset**: Explicit planar/FEM mesh preset (`SpatialRefinerConfig::planar_fem_mesh()` with `3x3` proportional-sampling Hinge-FP barrier, `w_2hop = 0.0`, `gamma = 1.5` / `2.0`, and fail-fast topology-skew guard).
- **`TwinClusterScopePolicy` Calibration**: Expose `SameDegreeAndBucket { max_cluster_size }` multi-layer safety guards on `TwinDeclutterer` across Rust, Python, and WASM.
- **Conformal Metric Embedding (CME) & `SurfaceLayout`**: Upstream single-threaded CME core solvers (`CmeField2d`, `ConformalFieldSolver`, `RmsDomainFrame`, $C^3$ conformal lens, cartogram unfolding, Eikonal `Conformal SNS`) and `egraph-surface` (`SurfaceLayout`), keeping parallel/GPU backends in opt-in downstream crates.
- **`CME-DR` (`vector_dr.rs`) & Browser LOD (`tools/cme_lab.html`)**: High-dimensional point-cloud dimensionality reduction (`RandomFourierStudentT` + Signed CME) and WASM + WebGPU Semantic LOD integration.
- **2026-12-19 Promotion Candidates**: `TwoHopScoringMode::PowerDegreePenalty { alpha, seamless_ht }`, `IbUmap` anti-collapse presets (`b > 1`) + saddle-node diagnostics, `ConformalPreconditionerPolicy::PQNormalized`, `bridge_reattach`, `StressMajorizationConfig::min_norm` twin-jitter escape, PivotMDS `Schur-EU_D` + `EVR2` fix, and `sns_bounds`/`np_bounds`/`stress_duality` diagnostics.

---

## Further Reading

- [Algorithm & Feature Paper Mapping](PAPER_MAPPING.md)
- [Python README](../crates/python/README.md)
- [WASM README](../crates/wasm/README.md)
- [API Freeze Specification](V6_API_FREEZE_SPEC.md)
- [Archived v6 Release Plan](archive/V6_RELEASE_PLAN.md)

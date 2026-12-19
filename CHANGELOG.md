# Changelog

All notable changes to `egraph-rs` (`egraph` on PyPI and npm) will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- **Strict Coprime `deterministic_stride` (`egraph-neighborhood`, `0c007902`)**: Enforced `gcd(step, len) == 1` in `scored_12hop_builder.rs`, eliminating periodic duplicate collisions on hub graphs (`33.38% -> 0.00%` duplicates across 18 hub graphs).

### Changed

- **Non-Breaking Memory & Speed Optimizations (`78d3d7dd..8cfb5f93`)**: Two-pass `UnifiedMetricAnchor` normalization (`~167 MiB` saved on 64-pivot `web-NotreDame`), immutable `Arc<UnifiedMetricAnchor>` sharing across Rust/Python/WASM conformal solvers, `capped_2hop_rw` pigeonhole fast paths, and 4-batch `VTile` CSR permutation (`web-Stanford` WASM peak `664.5 MiB <= 690 MiB`).

## [6.0.0-rc.5] - 2026-12-14

### Added

- **Conformal Factorized Row-Normalized tsNET (`egraph-layout-neighbor`, `egraph-python`, `egraph-wasm`)**:
  - Added `TsNetSolver::from_graph_row_normalized_with_conformal` (plus `*_and_backend`, `*_and_kernels`, and `*_and_backend_and_kernels` variants in Rust, and Python/WASM bindings) combining factorized 1+2-hop row-normalized attraction with `UnifiedMetricAnchor`.
- **Empirical 2-Hop Random-Walk Weighting & Spectral Coordinate Transforms (`egraph-neighborhood`, `egraph-linalg`, `egraph-linalg-mds`, `egraph-python`, `egraph-wasm`)**:
  - Added opt-in `TwoHopWeightingMode` (`Uniform`, `EmpiricalRandomWalk`) and updated `capped_2hop_rw` to perform exact 2-hop probing before falling back to random-walk sampling when budgets exceed local degree limits.
  - Added `SpectralCoords`, `SpectralCoordsConfig`, `SpectralCoordsReport`, and `SpectralFilter` (plus preconditioned eigen solver hooks across `egraph-linalg` / `egraph-linalg-mds`) and exposed them across Rust, Python, and WASM/TypeScript.
- **Portable Engine Traits & Native 2D SoA Force Views (`egraph-core`, `egraph-spatial-fft`, `egraph-layout-force`, `egraph-layout-neighbor`, `egraph-layout-refine`)**:
  - Added `ForceBufferRef<'a>` and `ForceBufferMut<'a>` (`Soa2d`, `Soa3d`, `Interleaved`) in `egraph-core`, open engine traits (`Fft2dEngine<C>`, `R2cFft2dEngine`, `FitFieldEvaluator<S>`, `ScreenedPoissonEvaluator<S>`, `SpatialIntruderBackend<S>`), and parameterized `ScreenedPoissonRefiner<S, B>` and `SpatialIntruderRefiner<S, B>`.

### Changed

- **Pre-GM SemVer & Community Detector Bounds (`egraph-linalg`, `egraph-clustering`, `egraph-neighborhood`, `egraph-wasm`)**:
  - Marked `CompactPivotDistances` `#[non_exhaustive]` in `egraph-linalg` / `egraph-linalg-mds`.
  - Relaxed `CommunityDetector<W: EdgeWeight = f64>` and `Louvain`, `Leiden`, `LabelPropagation`, and `SpectralClustering` to `EdgeWeight` so unweighted `Graph<()>` graphs are supported through the trait interface.
  - Renamed `TwoHopScoringMode::LegacyUnnorm` to `TwoHopScoringMode::UnnormalizedLogDegree` across Rust, Python, and WASM/TypeScript.
  - Replaced legacy WASM multi-argument wrappers with options-object APIs on `buildGumap12hopPriorityCsr(numNodes, options)` and `SgdSolver.fromPairsWithHinges(numNodes, options)`, and unified `norMetrics(origLayout, adjustedLayout, halfWidths, halfHeights, options?)` (removing `norMetricsWithoutGraph`).
- **Strictly Portable Pure-Rust Core & Hookless `<L, R, K>` Dispatch (`egraph-spatial-fft`, `egraph-layout-force`, `egraph-layout-neighbor`, `scripts/check_invariants.sh`)**:
  - Removed all `aarch64` NEON intrinsics from `crates/` and enforced a static ban on `std::arch`, `target_arch`, and `target_feature` inside `crates/` via `scripts/check_invariants.sh`; platform-specific SIMD/parallel accelerators attach externally via open pluggable traits.
  - Unified all seven iterative field and force solvers (`TsNetSolver`, `IbUmapSolver`, `TFdpSolver`, `ForceAtlas2Solver`, `FruchtermanReingoldSolver`, `YifanHuSolver`, `LinLogSolver`) onto orthogonal hookless `<L, R, K>` static dispatch (`*Repulsion` + `*StepKernels`) with native 2D SoA force buffers, removing `Option<CoreResult<()>>` hook callbacks and `has_builtin_step_kernels()`.

### Fixed

- **Documentation & WASM Browser CI (`egraph-layout-neighbor`, `.github/workflows/ci.yml`, `.github/workflows/release.yml`, `crates/wasm/tests/playwright_smoke.mjs`)**:
  - Aligned the `TsNetConfig::entropy_kernel` doc comment with its default (`EntropyKernel::InverseDistanceLinear`).
  - Keyed the Playwright browser cache by the resolved installed Playwright version, ensured `playwright install --with-deps chromium` runs idempotently, and limited the macOS Chrome fallback in `playwright_smoke.mjs` to `darwin` so Linux launch failures surface directly.

## [6.0.0-rc.4] - 2026-12-07

### Added

- **Composable Zero-Fallback Layout Pipelines (`egraph-rs`)**:
  - Added `LayoutPipeline`, `TsNetPipelineSpec`, `TsNetPipelineRun`, `AffinityStage`, `InitialLayoutStage`, `MetricAnchorStage`, `PostTransformStage`, `build_tsnet_pipeline`, and `run_tsnet_pipeline` in `egraph-rs` (`egraph::pipeline` and `egraph::prelude`) for explicit, inspectable composition of initialization, normalization, affinity construction, repulsion, anchoring, and post-layout refinement.
- **Explicit Pluggable Policies & Presets (`egraph-neighborhood`, `egraph-linalg-mds`, `egraph-spatial-fft`, `egraph-layout-constraints`, `egraph-layout-refine`, `egraph-layout-neighbor`, `egraph-python`, `egraph-wasm`, `egraph-cli`)**:
  - Exposed explicit policy types and constructors across Rust, Python, WASM/TS, and CLI: `Hop2Budget` (`Uncapped`, `Capped`, `Pure`), `OneHopWeightingMode` (`Uniform`, `EndpointSymNorm`), `TwoHopScoringMode` (`LegacyUnnorm`, `AdamicAdar`, `Jaccard`), `RowNormalized12HopConfig`, `RowNormalized123HopConfig`, `ChebyshevDogReweightConfig`, `RerankSearchMode`, `LayoutNormalization` / `LayoutNormalizer`, `IbFftGridPolicy`, `KernelSofteningPolicy`, `ClearanceIndexKind` (`KdTree`, `SortedX`), `TwoHopRefinerStrategy`, `reweight_edges_degree_penalty`, `tsnet_linear_lr` (`tsnetLinearLr`), `tsnet_stability_capped_stage_lr`, `l_tsnet_knn_params` (`lTsnetKnnParams`), and `TsNetConfig::with_node_scaled_lrs` / `continuous_exag_cosine` / `stage3_decay_tether_to_zero` / per-stage `w2`, `hop2_budget`, and `learning_rate` overrides (`stageW2`, `stageHop2Budgets`).
  - Added `TsNetConfig::rn_tsnet_balanced` / `TsNetSolver::rn_tsnet_balanced` (`rnTsnetBalanced`) and `TsNetConfig::rn_tsnet_drng` / `TsNetSolver::rn_tsnet_drng` (`rnTsnetDrng`).
- **Additional Proximity & Neighborhood Metrics (`egraph-metrics-geometry`, `egraph-metrics`, `egraph-python`, `egraph-wasm`, `egraph-cli`)**:
  - Added `neighborhood_preservation_1hop_macro` (`MetricTarget::NeighborhoodPreservation1HopMacro`), `sampled_np1_macro` (`MetricTarget::SampledNp1Macro`), and `sampled_degree_relative_neighborhood_preservation` (`MetricTarget::SampledDegreeRelativeNeighborhoodPreservation`).

### Changed

- **Zero Silent Fallbacks & Zero Hidden Auto-Tuning Across Core & Bindings**:
  - Removed `TsNetBackend::{Auto, Auto2d, Auto3d}` (and `Auto2d` / `Auto3d` backend structs in Rust), requiring callers to specify explicit repulsion backends (`FitFft`, `LinearFft`, `BarnesHut`, or `Exact`).
  - Removed `TsNetConfig::learning_rate_divisor` and hidden stage learning-rate auto-scaling/clamping: `TsNetConfig::learning_rate` (default `200.0`) is now used verbatim unless callers set explicit stage learning rates, call `with_node_scaled_lrs` / `tsnet_linear_lr` (`tsnetLinearLr`), or select node-count-aware presets (`rn_tsnet`, `rn_tsnet_fast`, `rn_tsnet_balanced`, `rn_tsnet_drng`, `graph_tsne`).
  - Required explicit `(k, uniform_perplexity)` on `TsNetSolver::l_tsnet*` (with `l_tsnet_knn_params` / `lTsnetKnnParams` for callers requesting standard clamped sizing) and explicit `entropy_kernel: EntropyKernel` without backend-dependent overrides, while eliminating silent fallback paths across `egraph-layout-*`, `egraph-neighborhood`, `egraph-linalg-*`, and `egraph-spatial-*`.
- **Algebraic, Neighborhood, FFT & Kernel Optimizations**:
  - Accelerated PivotMDS (`egraph-linalg`, `egraph-linalg-mds`) with compact BFS, tridiagonal QR, and kernel-major projections; optimized exact 1+2-hop extraction, bucketed CSR construction, and pair affinity building (`egraph-neighborhood`); improved smooth/R2C FFT binning, KD-tree queries, and `TwinDeclutterer` (`egraph-spatial-fft`, `egraph-spatial-trees`, `egraph-layout-constraints`); and added cache-tiled `f64`/`f32` attraction kernels and NEON 2D updates (`egraph-layout-neighbor`).

### Fixed

- **Preset Parameter Propagation & Packaging/Demo Alignment**:
  - Fixed `rn_tsnet_balanced` / `rn_tsnet_drng` preset schedules, fail-fast anchor validation, and preset `hop2_budget` / `SampledCapped` propagation across Python, WASM/TS, and CLI.
  - Included integration test files in `egraph-metrics-geometry` package metadata, updated Sphinx docs for explicit `TsNetBackend` usage, and passed explicit `tsnetLinearLr` in the `examples/web` tsNET demos.

## [6.0.0-rc.3] - 2026-12-04

### Added

- **Coarse-to-Fine `rn_tsnet_fast` & `stage_two_hop_caps` (`egraph-layout-neighbor`, `egraph-python`, `egraph-wasm`, `egraph-cli`)**:
  - Added `TsNetConfig::rn_tsnet_fast()` / `TsNetSolver::rn_tsnet_fast` (`rnTsnetFast` in WASM, `--method rn-tsnet-fast` in CLI) with a 500-iteration `(125, 125, 250)` schedule, `learning_rate_divisor = 2.0`, `final_lr_floor = 0.02`, and `coarse_max_2hop_per_node = Some(64)` (`use_coarse_2hop = true` on Stages 0–1).
  - Exposed `stage_two_hop_caps` (`stageTwoHopCaps` in WASM) on `rn_tsnet*` and `from_graph_row_normalized*`, validating `len == stages.len()` and non-decreasing `[coarse <= fine]` monotonicity.
- **Factorized 1+2-Hop `K3` / `TsNetAffinityIr` & 2D SoA Repulsion (`egraph-neighborhood`, `egraph-layout-neighbor`, `egraph-wasm`)**:
  - Eliminated dense 1+2-hop intermediate buffers via `RowNormalized12HopAffinities`, `TsNetAffinityIr` (`SymmetricWeightedCsr` vs `UndirectedFactorized12Hop`), and factorized `K3` affinity evaluation across `egraph-neighborhood` and `egraph-layout-neighbor`.
  - Added `TsNetAttractionGraph`, `TsNetSolver::affinity_ir()`, `to_sparse_probabilities()` (`toSparseProbabilities()`), `to_stage_sparse_probabilities()` (`toStageSparseProbabilities()`), `num_edges()` (`numEdges`), and `num_undirected_edges()` (`numUndirectedEdges`), plus zero-copy 2D SoA repulsion and gain-update hooks (`try_compute_repulsion_2d_soa`, `try_apply_update_with_gains`, `try_apply_update_2d_soa`) on `TsNetRepulsion<L>`.
- **Smooth `{2, 3, 5}` FFT, Compact Bilinear Binning, Kernel FFT Cache & `EntropyKernel` (`egraph-spatial-fft`, `egraph-spatial-trees`, `egraph-layout-neighbor`, `egraph-python`, `egraph-wasm`, `egraph-cli`)**:
  - Added `SmoothFft2dWorkspace` mixed-radix `{2, 3, 4, 5}` FFT grids, compact bilinear gather binning, and `kernel_cache_tolerance` (`0.005` default; `0.0` disables) with `FitFieldStats::kernel_cache_hits` (`kernelCacheHits` in WASM) in `egraph-spatial-fft`.
  - Added `EntropyKernel` (`InverseDistanceLinear`, `InverseSquaredSoftened`) uniformly across `Exact`, `BarnesHut` (2D `ArenaQuadtree2d` and 3D `ArenaOctree3d`), `FitFft`, `LinearFft`, `Auto2d`, and `Auto3d`, exposed via `TsNetConfig::entropy_kernel` across Rust, Python, WASM/TS, and CLI (`--tsnet-entropy-kernel`).
- **`per_axis_robust_normalize_layout_2d` (`egraph-linalg-mds`, `egraph-rs`, `egraph-python`, `egraph-wasm`)**:
  - Added `per_axis_robust_normalize_layout_2d` / `per_axis_robust_normalize_euclidean_layout` (`perAxisRobustNormalizeLayout2d` in WASM/TS) for independent per-axis median-centering and quantile scaling under extreme aspect ratios.

### Changed

- **Canonical V1 `l_tsnet` Hyperparameters & Jacobs Adaptive Gains (`egraph-layout-neighbor`, `egraph-python`, `egraph-wasm`, `egraph-cli`)**:
  - Updated `TsNetConfig::l_tsnet()` / `TsNetSolver.l_tsnet` (`lTsnet`) to canonical V1 hyperparameters: two 250-iteration stages (`total_iterations = 500`, `exaggeration = 12.0` / `1.0`, `TsNetStage.momentum = Some(0.5)` / `Some(0.8)`, `lambda_r = 0.0` / `0.6`), `learning_rate = Some(200.0)`, `jacobi_precondition = false`, Jacobs (1988) `adaptive_gains = true` (`--tsnet-adaptive-gains` in CLI), and `max_step_norm = Some(5.0)` (removing the hardcoded `50.0` stage learning-rate cap when `lambda_r > 0`).
- **`TsNetSolver::probabilities_csr()` Return Type (`egraph-layout-neighbor`, `egraph-wasm`)**:
  - `TsNetSolver::probabilities_csr()` now returns `Option<(&[u32], &[u32], &[f64])>` (`Some(...)` for CSR-backed solvers; `None` for factorized row-normalized solvers; `SparseProbabilities | undefined` in WASM/TS).
- **Unified `max_2hop_per_node = 256` Default (`egraph-neighborhood`, `egraph-layout-neighbor`, `egraph-python`, `egraph-wasm`)**:
  - Aligned `graph_12hop_row_normalized_probabilities*` and `TsNetSolver.from_graph_row_normalized*` default `max_2hop_per_node` (`max2hopPerNode`) from `32` to `256`, matching `rn_tsnet`.

### Fixed

- **`max_step_norm=None` Handling in `TsNetSolver` Presets (`egraph-layout-neighbor`, `egraph-python`, `egraph-wasm`)**:
  - Honored explicit `max_step_norm = None` (`null`) instead of falling back to the preset default cap.

## [6.0.0-rc.2] - 2026-12-01

### Added

- **Unbiased 2-Hop Neighborhood Sampling & Paired-Real `f32` FFT (`egraph-neighborhood`, `egraph-spatial-fft`)**:
  - Eliminated vertex-ID ordering bias and zero-bounce waste in capped 2-hop extraction (`egraph-neighborhood`).
  - Added a paired-real `f32` FFT path in `FitField2d<f32>` (`egraph-spatial-fft`), accelerating single-precision field repulsion.
- **`TsNetConfig` Safety Valves & Canonical Presets (`egraph-layout-neighbor`, `egraph-python`, `egraph-wasm`, `egraph-cli`)**:
  - Added `lr_warmup_steps`, `max_step_norm`, and `current_effective_lr` safety controls alongside canonical presets `pure_2hop`, `rn_tsnet`, `graph_tsne`, and `l_tsnet` (plus WASM `lambdaRStage2`, CLI `--method rn-tsnet` / `graph-tsne` / `l-tsnet`, and typed `TsNetOptions.stages` in TypeScript `.d.ts`).
- **Compound Force Solvers (`CoSE` / `fCoSE`) & Degree-Shape Proximity Metrics (`dGG`/`dRNG`/`dcGG`/`dcRNG`)**:
  - Added Doğrusöz et al. (2009) `CoseSolver` and Balcı & Doğrusöz (2022) `FcoseDraftGenerator` + `FcoseSolver` (`CompoundHierarchy`, `CompoundNodeBounds`, `CompoundRect`, `FcoseConstraints`, `FcoseQuality`, `CoseRepulsionBackend`) across `egraph-layout-composite`, `egraph-rs`, Python, WASM/TS, and CLI.
  - Added Hong et al. (2022) `dGG`/`dRNG` (`degree_gabriel_graph_preservation`, `degree_relative_neighborhood_preservation`) and Fang et al. (2025) `dcGG`/`dcRNG` (`degree_constrained_gabriel_graph_preservation`, `degree_constrained_relative_neighborhood_preservation`) across `egraph-metrics-geometry`, `egraph-metrics`, Python, WASM/TS, and CLI.
- **Detailed `MetricReport` Diagnostics & Separate NP Sampling Budget**:
  - Exposed `layout_degeneracy_detail` and `cluster_area_report` (`ClusterAreaReport`) on `MetricReport` across Rust, Python, WASM/TS, and CLI detailed JSON output.
  - Added `np_num_samples` (`evaluate_metrics` in Python), `npNumSamples` (`MetricConfigOptions` in WASM/TS), and `--np-num-samples` (`egraph metrics` in CLI) matching `MetricConfig::np_num_samples`.
- **Python `IterativeSolver.validate_target` & Generator `__repr__`**:
  - Exposed `validate_target(layout)` uniformly across all 32 Python `IterativeSolver` classes and the `IterativeSolver` `Protocol`, and implemented `__repr__` on `Hde`, `ClassicalMds`, `PivotMds`, `RdMds`, and `KorenSpectral`.

### Changed

- **Pre-GA Cross-Target API Alignment & Cleanup**:
  - Unified `TwoHopSamplingMode::default()` to `TwoStepRandomWalk`, removed dead `rn_w2`/`rn_max_2hop` fields from `TsNetConfig`, and standardized `CoseConfig`/`FcoseConfig` `seed = 42` and `CompoundNodeBounds` defaults across Rust, Python, and WASM/TS.
  - Aligned Eades et al. (2017) `S_RNG`/`S_GG` function names (`relative_neighborhood_preservation` / `gabriel_graph_preservation`, `relativeNeighborhoodPreservation` / `gabrielGraphPreservation`) cleanly distinct from Hong et al. (2022) `dGG`/`dRNG` and Fang et al. (2025) `dcGG`/`dcRNG`, and removed legacy CLI aliases and flat duplicate `MetricReport` fields.
  - Removed duplicate `MetricConfig::with_baseline_config` in `egraph-metrics`, standardizing all callers on `MetricConfig::with_cluster_baselines`.
  - Aligned WASM `TsNetSolver.fromKnn` (`uniformPerplexity = 15.0`) and `TsNetSolver.fromGraphPartialBfs` (`k = 15`, `uniformPerplexity = 15.0`) defaults with Python and documentation, and removed the 11 duplicate `dog*`-prefixed WASM option aliases (`dogEpsSim`, etc.).
  - Moved `k` and `min_dist` after `*` (keyword-only) in Python `SgdSolver.omega(graph, embedding, *, k=30, min_dist=0.001, ...)`.
  - Hardened `evaluate_metrics` (Python) and `evaluateMetrics` (WASM/TS) to fail fast with `UnsupportedOperation` when `original_layout` / `originalLayout` is passed on non-2D layouts (`Layout3d`, `LayoutNd`, `ManifoldLayout2d`), and `InvalidInput` on `Layout2d` if `originalLayout` is not a `Layout2d` instance.
  - Clarified 3D layout/metrics support (`2D, 3D, N-D, or manifold`) in `egraph-cli` help text.

### Fixed

- **Cumulative `TwinDeclutterer` Telemetry & `tsNET` Preset Edge Cases**:
  - Preserved cumulative moved node counts across `TwinDeclutterer` passes (`egraph-layout-constraints`).
  - Fixed Python `TsNetSolver.rn_tsnet(..., rn_max_2hop=None)` to request uncapped 2-hop sampling and preserved the 2-stage schedule in WASM `TsNetSolver.lTsnet`.

## [6.0.0-rc.1] - 2026-11-30

### Added

- **Cross-Target `RdMds.from_eigenpairs` / `RdMds.fromEigenpairs` & `FieldFftStats` Parity (`egraph-python`, `egraph-wasm`)**:
  - Exposed `RdMds.from_eigenpairs` in Python (`crates/python`) and `RdMds.fromEigenpairs` + `RdMds.generate(graph?)` in WebAssembly/TypeScript (`crates/wasm`) alongside `RdMdsFromEigenpairsOptions`, matching Rust `RdMds::from_eigenpairs`.
  - Exported `FieldFftStats` and `lastFftStats()` on `TFdpSolver` and `IbUmapSolver` in WebAssembly/TypeScript (`crates/wasm`), matching Rust and Python.
- **Sparse Metric Anchor Hook (`egraph-layout-neighbor`, `egraph-rs`)**:
  - Added `TsNetMetricAnchorParams` (`#[non_exhaustive]`) and `TsNetRepulsion::try_compute_metric_anchor` returning `Option<CoreResult<()>>` (consistent with `try_compute_attraction` and `try_apply_update`) for external surface/manifold anchor overrides.

### Changed

- **Spatial FFT, IB-FFT, Metric Anchor & Ortmann SGD Performance (`egraph-spatial-fft`, `egraph-layout-neighbor`, `egraph-layout-sgd`)**:
  - Upgraded `Fft2dWorkspace` to Radix-4/2 Cooley-Tukey FFTs with precomputed bit-reversal swaps, tiled column transforms, and pruned 2D transforms; added `G_dual` dual-cell CSR particle binning in `IbFft2d` and fused `FitField2d` gather-scatter kernels.
  - Added internal `ActiveAnchorCsr` sparse active-entry indexing to `UnifiedMetricAnchor` for active-only anchor force evaluation.
  - Streamed `OrtmannSparseProblem` / `SgdSolver::ortmann_sparse_stress*` pairs directly into `PairStorage` via `ProblemPairSink`, eliminating intermediate pair-vector allocations.
- **SemVer Config Encapsulation (`egraph-spatial-trees`, `egraph-linalg`, `egraph-layout-constraints`)**:
  - Privatized configurable fields and added `#[non_exhaustive]` on `ArenaQuadtree2d`, `ArenaOctree3d`, `DynamicKdTree`, `StaticKdTree`, `ChebyshevWorkspace`, and `ConstraintProjector`, standardizing on validated `with_*` builders, `set_* -> CoreResult<()>` setters, and getters (while keeping `Complex64`/`Complex32` value fields public).
- **Removed Python `IbUmapSolver.current_rho` Dummy Getter (`egraph-python`)**:
  - Removed the obsolete constant-`1.0` `IbUmapSolver.current_rho` property and `.pyi` stub entry, aligning Python with Rust and WebAssembly (`TFdpSolver.current_rho` remains unchanged).

### Fixed

- **Release Workflow Classifier & Conditional `--pre` Validation (`.github/workflows/release.yml`, `scripts/packaging_checks.py`)**:
  - Enforced strict `Development Status` classifier checks across `alpha` (`3 - Alpha`), `beta`/`rc` (`4 - Beta`), and GA (`5 - Production/Stable`) tags in both `release.yml` and `scripts/packaging_checks.py`, and gated `--pre` in GitHub Release PyPI instructions on `is_prerelease == 'true'`.

## [6.0.0-beta.5] - 2026-11-29

### Added

- **Conformal `TsNetSolver`, Spectral & AMG Extensions, Integer Pivot Distances, and Hub Damping (`egraph-linalg`, `egraph-linalg-amg`, `egraph-linalg-mds`, `egraph-layout-neighbor`, `egraph-layout-sgd`, `egraph-spatial-fft`, `egraph-python`, `egraph-wasm`)**:
  - Added `v0`-deflated shift-invert eigensolving (`AmgPcgInverseOperator`, `smallest_eigenpairs_from_inverse_operator`) and preconditioned Generalized Davidson eigensolving (`GeneralizedDavidsonEigen`, `smallest_sym_laplacian_eigenpairs_preconditioned`, `smallest_sym_laplacian_eigenpairs_amg`) with `RdMds::from_eigenpairs` integration.
  - Added integer pivot distance constructors and 2D embeddability reporting (`PivotMds::from_pivot_distances_u32`, `PivotMds::generate_with_report`, `PivotMdsReport`, `OrtmannSparseProblem::from_pivots_u32`), conformal `TsNetSolver` extensions (`TsNetSolver::from_probabilities_with_conformal_and_backend`, `FieldRepulsionKernel::GeneralizedCauchy`, `extract_1hop_tether_weights`, `UnifiedMetricAnchor`, `MetricAnchorWeighting`, `TsNetConfig::conformal_gamma_preset`), and `IbUmapHubDamping` across Rust, Python, WASM/TS, and parity tests.
  - Added 26 embedded literature benchmark graphs and `load_dataset` helpers (`egraph-dataset`, `egraph-rs`, `egraph-cli`, `egraph-python`).
- **Literature Citations & Single-Feature Web Demo Pages (`docs/PAPER_MAPPING.md`, `examples/web/`, Sphinx, `notebooks/`)**:
  - Updated Random-Pair Stress SGD, $\Omega$ Resistance-Distance SGD, and `RdMds` citations to Onoue (2026) IEEE TVCG, documented major unimplemented literature in `docs/UNIMPLEMENTED_PAPERS.md`, and split `examples/web/` into 32 single-feature pages including `/sgd-random-pair`.

### Changed

- **Renamed `CsrGraph` / `CsrGraphBuilder` -> `Graph` / `GraphBuilder` Workspace-Wide**:
  - Renamed `CsrGraph` and `CsrGraphBuilder` to `Graph` and `GraphBuilder` across all 28 crates, Python (`egraph.Graph`), `.pyi` stubs, WASM/TS (`Graph`, `GraphOptions`), CLI, parity tests, tutorials, and issue templates.
- **Migrated Public & Internal Constants into Configurable Struct Fields**:
  - Removed public solver/layout `pub const` items across core and domain crates, moving Poincaré tolerances (`ManifoldMetric`, `ManifoldLayout2d`), spectral estimation defaults (`SpectrumEstimateConfig`), perplexity parameters (`PerplexityConfig`), and solver/layout/tree/metric constants into config struct fields with getters, `set_*` setters, `with_*` builders, and `validate()` checks.
  - Removed all 76 duplicated `DEFAULT_*` constants from `crates/wasm` so Python, WASM/TS, and CLI bindings derive defaults directly from Rust core `*Config::default()` structs, aligned `IbUmapConfig` defaults (`max_2hop_per_node = 32`), exposed `Sgd2Solver::config`, unified `EdgeWeight` (`Graph<()>`) across layout and coarsening crates, and added reusable quadtree/octree traversal stacks in `egraph-spatial-trees` and `egraph-layout-force`.

### Fixed

- **Constraint Scaling & Binding Input Validation (`egraph-layout-constraints`, `egraph-python`, `egraph-wasm`)**:
  - Scaled non-overlapping `FORBID` target distances by `cur_scale` in `egraph-layout-constraints`.
  - Hardened Python and WASM/TS container/pivot extractors to reject booleans, non-plain containers, unsigned integer hop arrays on `from_f64_pivots`, and invalid dimensions/NaNs eagerly at construction.

## [6.0.0-beta.4] - 2026-11-29

### Added

- **Unweighted `CsrGraph<()>` Support, Solver IR Accessors & MDS/Eigen Hooks (`egraph-core`, `egraph-linalg*`, `egraph-layout-*`, `egraph-rs`)**:
  - Added sealed `egraph_core::EdgeWeight` (`()`, `f32`, `f64`) enabling unweighted `CsrGraph<()>` construction across `linalg`, `linalg-mds`, `neighborhood`, `IbUmapSolver`, `TFdpSolver`, `SgdSolver`, and `OrtmannSparseProblem`.
  - Completed read-only problem IR accessors across layout solvers, exposed `TFdpSolver::rep_scale`, `TsNetConfig::compute_stage_lr`, `IbUmapConfig.repulsive_eps`, `PivotMds::from_pivot_distances`, `OrtmannSparseProblem::from_pivots`, `SgdSolver::ortmann_sparse_stress_from_pivots`, `RdMds::from_eigenpairs` / `subspace_dim`, and `egraph_linalg::smallest_eigenpairs_from_inverse_operator`.
  - Added `[f64; 8]` stack fast path and explicit coincident-point no-op contract to `RiemannianLayout::move_pair_radial`.
- **Literature Mapping & Published Tutorials (`docs/PAPER_MAPPING.md`, Sphinx, `notebooks/`)**:
  - Added `docs/PAPER_MAPPING.md` and Sphinx paper references mapping all algorithms and quality metrics to peer-reviewed/preprint literature while clearly distinguishing `egraph-rs` extensions.
  - Restructured Sphinx tutorials (`crates/python/docs/source/`) and 9 English Google Colab notebooks (`notebooks/01..09_*.ipynb`) focusing on published algorithms with typed enum APIs.
- **Revamped Web Demo & Deployment Config (`examples/web/`, `netlify.toml`)**:
  - Modernized the interactive Vite + React + D3 WebAssembly demo (`examples/web/`) across 17 algorithm/geometry pages—including 3D `Layout3d`, `EdgePolylines`, non-Euclidean manifolds, live metrics, updated `playwright_smoke.mjs`, and `netlify.toml`.

### Changed

- **Abolished String-Based Mode Selectors Across Python, WASM/TS, and CLI**:
  - Replaced string mode/target/dtype/backend/metric parameters with 34 native PyO3 enum classes (`#[pyclass(eq, eq_int, frozen, hash, from_py_object)]` + `Dtype` / NumPy dtypes) in `crates/python`, 34 `#[wasm_bindgen]` C-like enums (`TargetKind`, `WeightDtype`, `ManifoldKind`, `TsNetBackend`, `MetricTarget`, etc.) in `crates/wasm` with strict TypeScript `.d.ts` definitions, `clap::ValueEnum` in `egraph-cli`, and updated cross-target parity checks.
- **Relaxed Repulsion & Strategy Trait Bounds (`egraph-layout-{neighbor,force,stress}`)**:
  - Removed `: Clone` super-bounds from 9 repulsion and strategy traits in favor of conditional `impl Clone` on solvers.
- **Documentation English Unification & Metadata Cleanup**:
  - Unified `docs/V6_API_FREEZE_SPEC.md`, `docs/archive/*.md`, and all notebooks in English, removed redundant `homepage` fields from workspace `Cargo.toml` manifests (enforced in `scripts/packaging_checks.py`), and stripped internal workflow/non-repository references across docs and examples.

## [6.0.0-beta.3] - 2026-11-28

### Changed

- **Monorepo crates.io Publishing Hardening & Prerelease Pinning (all 24 publishable crates)**:
  - Pinned all 24 `[workspace.dependencies]` internal `egraph*` references in root `Cargo.toml` to exact `version = "=6.0.0-beta.3"` (enforced by `scripts/packaging_checks.py` whenever a workspace version contains `-`).
  - Removed `"dataset-embedded"` from `egraph-rs` `default` features (keeping opt-in `dataset-embedded` and adding `"serde"` to `full`).
  - Added dedicated per-crate `README.md` files (with `egraph-rs` facade recommendations and absolute-only URLs) across all 23 publishable subcrates (`readme = "README.md"`), and converted `crates/egraph/README.md` links to absolute URLs.
  - Added explicit `include` globs across all 24 publishable `Cargo.toml` manifests and replaced `crates/clustering`'s cross-crate test CSV `include_str!` paths with `[dev-dependencies] egraph-dataset`.
- **`docs.rs` Feature Badges (`doc_cfg`)**:
  - Enabled `#![cfg_attr(docsrs, feature(doc_cfg))]` and `#[cfg_attr(docsrs, doc(cfg(...)))]` across all 11 feature-bearing publishable crates (`egraph-core`, `egraph-dataset`, `egraph-rs`, `egraph-layout-{composite,constraints,force,multilevel,refine,stress}`, `egraph-metrics`, `egraph-metrics-cluster`).
- **crates.io Sparse Index & Rate-Limit Hardening (`scripts/bootstrap_crates_io.py`, `.github/workflows/release.yml`)**:
  - Migrated `query_crates_io_state` to query `https://index.crates.io/` exclusively, added a `>= 1.0s` (`1 req/s`) `RateLimiter` + non-empty `User-Agent` guard for `crates.io/api/` requests, fixed existing-crate `429` retry fallback to use `existing_sleep_seconds` (`65s`), set `timeout-minutes: 30` on `publish-crates`, and added unit tests (`scripts/test_bootstrap_crates_io.py`, `scripts/test_packaging_checks.py`).

## [6.0.0-beta.2] - 2026-11-28

### Added

- **Core Geometry, Permutation & Backend Error Seams (`egraph-core`, `egraph-ffi`, `egraph-python`, `egraph-wasm`)**:
  - Added `RiemannianLayout::move_pair_radial` with zero-cost fast-path overrides on `Layout2d`, `Layout3d`, `LayoutNd`, and `ManifoldLayout2d`, delegating `move_pair_toward` consistently across Euclidean and non-Euclidean geometries.
  - Added `CsrGraph<W>::permute_nodes` and `Layout{2d,3d,Nd}::{permute, unpermute}` with strict bijection validation.
  - Added `CoreError::BackendUnavailable` and `CoreError::DeviceLimitExceeded` (`#[non_exhaustive]`) across `egraph-core`, `egraph-ffi`, Python `EgraphError` subclasses, and WASM `EgraphErrorCode`, alongside clarified `RepulsionBackend` documentation.
- **SGD Problem IR & Encapsulation Seams (`egraph-layout-sgd`, `egraph-rs`)**:
  - Added read-only `SgdPairBuffer::iter()`, `SgdPairRecord`, `SgdPairKind`, `SgdScheduleConfig::evaluate`, `OrtmannSparseProblem`, `build_ortmann_sparse_problem` (separating read-only `one_sided` pivot pairs from merged `two_sided` pairs), and `SgdSolver::{schedule_config, eta_bounds, iter_pairs}` while keeping `PackedSymPair` / `HINGE_BIT` strictly `pub(crate)`.
- **Zero-Copy Solver IR Accessors (`egraph-layout-neighbor`, `egraph-layout-force`)**:
  - Added zero-copy problem IR accessors (`TsNetSolver::probabilities_csr`, `TFdpSolver::edge_csr`, `IbUmapSolver::{edge_csr, hub_eta, ab_params}`, `ForceAtlas2Solver::{edges, masses}`, and `GuMapSolver::{edges, ab_params}`) across Rust, Python, and WASM.
- **crates.io Packaging, CI & OIDC Release Automation**:
  - Added `LICENSE` files, `homepage`, `documentation` (`docs.rs`), `readme` (`crates/egraph/README.md` + root `README.md`), curated `keywords`/`categories`, and `[package.metadata.docs.rs]` across all 24 publishable crates.
  - Added `scripts/packaging_checks.py` (`--strict-metadata` validation), `scripts/bootstrap_crates_io.py` (idempotent rate-limit-aware 7-tier topological crates.io bootstrapper), `cargo publish --workspace --dry-run --locked` in `ci.yml`, and the OIDC `publish-crates` job (`crates-release` environment via `rust-lang/crates-io-auth-action@v1`) in `release.yml`.

### Changed

- **crates.io Facade Package Rename (`egraph` -> `egraph-rs`)**:
  - Renamed the Rust facade package in `crates/egraph/Cargo.toml` from `egraph` to `egraph-rs` while preserving `[lib] name = "egraph"` so all `use egraph::prelude::*;` imports remain unchanged, and added a Rust Quick Start section to `README.md` and `crates/egraph/README.md`.
- **Unified `IbUmapSolver<L, B>` Backends (`egraph-layout-neighbor`, `egraph-cli`, Python, WASM)**:
  - Unified `IbUmapSolver` on compile-time typed repulsion backends (`IbUmapSolver<L, B>`, open `IbUmapRepulsion<L>`, `DefaultIbUmapBackend`, `IbUmapBackend2d`) with `SolverStatus::Failed` terminal handling and `target` / `backend` options across Python and WASM.

### Fixed

- **Cooperative Step-0 & Numerical Stability Hardening**:
  - Enforced `run_steps(target, 0)` non-mutation contracts, terminal `SolverStatus::Failed` propagation on breakdown, and overflow guards across layout solvers, backed by opaque-box E2E suites across Rust, Python, and WASM.
- **SemVer CI Rename Guard**:
  - Updated `.github/workflows/ci.yml` `semver-checks` to map `egraph-rs -> crates/egraph` and verify matching baseline `[package].name` before invoking `cargo-semver-checks`.

## [6.0.0-beta.1] - 2026-11-28

### Added

- **4-Layer Geometry Traits & First-Class `Layout3d<S>` / `EdgePolylines<L>` (`egraph-core`, `egraph-edge-routing`)**:
  - Added open `LayoutStorage` -> `MetricSpace` -> `RiemannianLayout` (with `exp_map_and_transport` so `parallel_transport_into` executes before `exp_map`) and sealed `EuclideanLayout` (`Layout2d<S>`, `Layout3d<S>`, `LayoutNd<S>`) backed by hidden zero-cost `EuclideanStorageRef`/`EuclideanStorageMut` views.
  - Added `Layout3d<S>` (SoA `{x, y, z}` in Rust, zero-copy `(N, 3)` NumPy views in Python, interleaved `Float32Array` `coordsView()` in WASM) and `EdgePolylines<L>` with new `crates/edge-routing` (`egraph-edge-routing`) housing `FdebSolver<L>` (`IterativeSolver<Target = EdgePolylines<L>>`).
  - Added `NodeExtents2d<'a, S>`, `NodeShape2d<S>`, `PinMask`, `CsrGraphBuilder<W>`, `CsrGraph<()>` unweighted constructors, `NearestNeighborIndex`/`SpatialIndex`, `LinearOperator<S>`, `CommunityDetector`/`Clusterer`, `SgdPairBuffer<S>`, and opt-in `serde` feature on core/facade crates.
- **28-Crate Parallel Workspace & CI Acceleration**:
  - Split `layout-embedding` (`PacmapGraphSolver`, `LargeVisSolver`, `DrGraphSolver`, `GraphCneSolver`, `SnapTFdpSolver`), `layout-refine` (`SpatialIntruderRefiner`, `ScreenedPoissonRefiner`, `ClusterRefineSolver`), `layout-composite` (`BackboneSolver`, `SelLayoutSolver`, `GroupInABoxSolver`), and `edge-routing`; renamed `crates/cluster` -> `crates/clustering`; eliminated thin umbrellas `crates/spatial` and `crates/layout` (`egraph::spatial` and `egraph::layout` live on the `egraph` facade).
  - Consolidated 28 `crates/wasm/tests/` binaries into a single `wasm_suite` integration test binary, batched `wasm32` checks in `scripts/check_invariants.sh`, and parallelized `ci.yml` (`rust-core` + `rust-feature-matrix` + `semver-checks` + `uv`/npm/Playwright caching), cutting CI duration from ~12.5m to ~4.6m.

### Changed

- **Compile-Time Typed Backends & Open Repulsion Traits**:
  - Promoted repulsion/strategy backends to type parameter `B` (`TsNetSolver<L, B>`, `TFdpSolver<L, B>`, `ForceAtlas2Solver<L, B>`, `LinLogSolver<L, B>`, `YifanHuSolver<L, B>`, `FruchtermanReingoldSolver<L, B>`, `MaxentStressSolver<L, B>`, `StressMajorizationSolver<L, S>`) with open repulsion traits and associated `Default*Backend` types (`Auto2d` on `Layout2d`, `Auto3d` on `Layout3d`, `Exact` on `LayoutNd`), eliminating runtime `TypeId::of` dispatch, dead `theta`/`ibfft` config fields, and invalid `(L, B)` combinations at compile time.
- **Role-Separated Traits & One-Algorithm-Per-Type**:
  - Unified `IterativeSolver { type Target: ?Sized }` (with `run_steps(target, 0)` pre-validation, `SolverStatus::Failed`, `total_iterations() -> Option<usize>`, and `&mut T`/`Box<T>` blanket impls), `LayoutGenerator { type Output }` (`PivotMds`, `ClassicalMds`, `Hde`, `RdMds`, `KorenSpectral`, `CoarseBackbone`, `SfcLayout`), and `LayoutTransform { type Target: ?Sized }` (`PfsPrimeOverlapRemoval`, `TwinDeclutterer`).
  - Split `FieldLayoutSolver` into `TFdpSolver` and `IbUmapSolver`, separated `Sgd2Solver` + the 5 `layout-embedding` classes from `SgdSolver`, made `TsNetConfig` use variable-length `stages: Vec<TsNetStage>`, standardized `u32` layer/cluster IDs and `&[T]` inputs, and generalized `metrics*` over `MetricSpace`/`EuclideanLayout` with additive `eval-baselines` (`ClusterBaselineConfig`/`ClusterBaselineReport`) and separated `np_num_samples`/`np_seed`.
- **SemVer Hardening, MSRV `1.88` & Publishing Metadata**:
  - Declared workspace `rust-version = "1.88"` and metadata across all 24 publishable library crates (setting `publish = false` on `egraph-{ffi,python,wasm,cli}`), added `#[non_exhaustive]` across public enums/configs/reports/errors, removed `Copy` from evolvable config/report/stats/stage/result structs, encapsulated `SparseProbabilities` and `Sparse12HopPairs`, sealed `pub mod` internals behind flat crate-root re-exports, curated `egraph::prelude`, and switched Python classifiers to `Development Status :: 4 - Beta`.
- **Python, WASM/TS & Repo Layout Freeze**:
  - Python: Added explicit `target=` parameter (`"layout2d" | "layout3d" | "layout_nd" | "manifold2d"`) with fail-fast validation, UAF-safe `PyEdgePolylines`, `EgraphError(ValueError)` with 7 typed subclasses, keyword-only `*` hyperparameters, frozen Result structs, and modernized `.pyi` (`Protocol`/`TypedDict`/`Literal`) verified via `mypy --strict` and `stubtest`.
  - WASM/TS: Migrated all 620 error sites from `JsError` to `Result<T, JsValue>` with `.code: EgraphErrorCode`, converted 34+ multi-arg functions to `{ ...options }`, standardized strict `camelCase` tokens, added `number | bigint` 64-bit seeds, enforced `weightDtype: "float32"`, and updated `memory.grow`-safe `Layout3d`/`EdgePolylines` views.
  - Moved `js/` -> `examples/web/` (flat depth-2 Vite layout), moved historical plans into `docs/archive/`, separated `egraph-dataset` into lightweight `dataset` vs opt-in `dataset-embedded` (`9` CSVs excluded from `.wasm`), and updated `notebooks/01..09_*.ipynb` + Sphinx/TypeDoc docs.

### Fixed

- **Non-Euclidean Manifold Geometry & Mixed-Layout Soundness**:
  - Implemented closed-form Levi-Civita `parallel_transport_into` + `exp_map_and_transport` across `Torus2d`, `Spherical`, `HyperbolicPoincare`, and extreme-radius-safe `HyperbolicLorentz`; fixed `KamadaKawaiSolver` tangent Hessian positive-definiteness check, `TsNetSolver` velocity parallel transport, `PacmapGraphSolver` rotation-invariant Riemannian Adam, and `Sgd2Solver` `SO(2)`-invariant trace preconditioning; eradicated 2D/ND scratch aliasing bugs (`ActiveLayoutKind` removed, `LayoutNd` `dims == 3` branch removed, `ManifoldKind` locked per solver).

### Removed

- **`petgraph`, `ContinuousFdp`, `delaunay` Feature Fallback & Redundant Shims**:
  - Deleted `crates/petgraph` and all `petgraph` dependencies across the workspace, removed `ContinuousFdp` and the `delaunay` feature (making `spade` unconditional), eliminated `MetricLayout`/`SgdScheduleWindowLayout`/`NdSpatialIndex`/`*_nd`/`*_manifold` duplicates, sealed `TorusLayoutView` (removing implicit `Layout2d` impl), and encapsulated `ChaCha8Rng`/`RngCore` behind `DeterministicRng`.

## [6.0.0-alpha.9] - 2026-11-27

### Added

- **3D & $N$-Dimensional Layout Engine (`egraph-spatial-trees`, `egraph-layout*`, `egraph-metrics*`, Python, WASM, CLI)**:
  - Added `ArenaOctree3d` (3D Barnes–Hut), `DynamicKdTree`, `LayoutNd` (`.dims`, `copy()`, `get()`, `set()`, `normalize_std()`), `evaluate_metrics_nd`, and **11 $N$-D-capable solvers** (`SgdSolver`, `TsNetSolver`, `GuMapSolver`, `StressMajorizationSolver`, `KamadaKawaiSolver`, `MaxentStressSolver`, `FruchtermanReingoldSolver`, `LinLogSolver`, `ForceAtlas2Solver`, `YifanHuSolver`, `FdebSolver`).
- **Non-Euclidean Manifold Engine (`egraph-core`, `egraph-spatial-crossings`, `egraph-layout*`, `egraph-metrics*`, Python, WASM, CLI)**:
  - Added `ManifoldKind::HyperbolicLorentz` (`"hyperbolic_lorentz"` + `to_poincare_layout()`), physical `ManifoldMetric` (`scale`, `aspect`, `set_scale()`, `set_aspect()`, `set_torus_extents()`, `rescale_geodesic()`), **6 manifold solvers** (`SgdSolver`, `TsNetSolver`, `GuMapSolver`, `StressMajorizationSolver`, `KamadaKawaiSolver`, `FruchtermanReingoldSolver`), `geodesic_distortion`, exact spherical/hyperbolic/torus geodesic crossings (`crossing_edges_torus`, `crossing_edges_spherical`, `crossing_edges_hyperbolic`), `torus_spectral_phase_init`, `torus_auto_pan`, `torus_edge_segments`, `torus_layout_edge_segments`, and `SgdSolver.reset_schedule` / `run_schedule_window`.
- **Unified Metrics & Zero-Copy Cluster Result Classes (`egraph-metrics`, `egraph-clustering`, Python, WASM)**:
  - Added typed `MetricReport` returned by `evaluate_metrics` / `evaluateMetrics` across 2D, $N$-D, and manifold spaces (`to_dict(include_none=False)` / `toRecord()`).
  - Replaced raw tuple/dict clustering returns with 5 typed zero-copy Result classes: `LouvainResult`, `LeidenResult`, `KMeansResult`, `LabelPropagationResult`, and `SpectralClusteringResult`.
- **Neighborhood, Solvers, Decluttering, Interop & Datasets**:
  - Added `TsNetBackend::Auto` (`"auto"`, `.resolved_backend`), `TwoStepRandomWalk` mode in `TsNetSolver.from_graph_row_normalized`, `TsNetStage` + `TsNetSolver.from_probabilities_with_stages`, `SgdSolver.from_packed_symmetric`, `TwinDeclutterer` / `declutter_twins_2d`, `transitive_reduction`, `symmetric_eigen_jacobi`, `DijkstraWorkspace` (`dijkstra_single_source`, `all_pairs_dijkstra`), `CsrGraph` inspection helpers (`__len__`, `edges()`, `has_edge()`, `edge_weight()`, `is_connected()`, `weight_dtype`), `egraph.interop.to_igraph` & expanded `to_networkx(layout=...)`, `list_datasets` / `dataset_catalog` / `dataset_info` + 7 synthetic graph generators, and `egraph-cli` subcommands/flags (`tsnet-rn`, `twin-declutter`, `--dims`, `--manifold`).
- **Documentation, Tutorials & Release Build Profiles**:
  - Completed 251/251 Sphinx API coverage with doctests, updated `docs/MIGRATION_V6.md`, added 9 Google Colab tutorial notebooks (`notebooks/01..09_*.ipynb`), and added `[profile.dist-release]` (`lto = "thin"`, `codegen-units = 1`) in `Cargo.toml` for published release wheels.

### Changed

- **Cross-Target Clean-Break Unification**: Standardized fixed-iteration solvers on `iterations`, convergent solvers on `max_iterations`, multi-stage solvers on structured names (`stage_iterations`, `phase_iterations`, `steps_per_cycle`), clustering/metric arguments on `labels`, stochastic defaults on `seed = 42`, decoupled `FdebSolver(graph)`, and polymorphic `IterativeSolver::step` / `run_steps` / `run` and WASM `runProgressive` across `Layout2d`, `LayoutNd`, and `ManifoldLayout2d`.
- **Safer & Smarter Defaults**: Set `ForbidOverlapRemoval` default to `"sparse_forbid"`, `GemSolver` default `max_iterations = min(4 * N, 400)`, `TsNetSolver` `"fft"` defaults to `interpolation_order = 3` and `learning_rate_divisor = 3.0`, `ScreenedPoissonField2d` default `grid_size = 512`, `EffectiveResistanceConfig` defaults to `exact_max_nodes = 256` and `jl_dim = 128`, and `SgdSolver` default `max_mu = None`.
- **Verification Performance**: Split `[profile.release]` to parallel `lto = false` for fast local/CI checks (reserving LTO + single CGU for `[profile.dist-release]` and `[profile.wasm-release]`) and batched `scripts/verify.sh --rust` feature matrices.

### Fixed

- **Numerical & Cross-Target Precision Hardening**: Stabilized Euclidean and torus sweep-line crossings across full finite `f64` exponents, hardened Lorentz distance/log/exp/midpoint across extreme scales and high ratios (`lorentz_scaled_cross` 2-FMA scaling, single-step subnormal `scale_pow2`, `[1, 2) * f64::MAX` multiplication order in `lorentz_exp_map`, subnormal continuity, and `wasm32` software-FMA parity), guarded `TwinDeclutterer` against large-coordinate overflow, locked layout kind/dims across `SgdSolver` and `GuMapSolver`, and ensured `npm ci --prefix crates/wasm` installs `tsc` before `node_esm_smoke.mjs` in CI and release pipelines.

### Removed

- **Legacy v5 Workspace & Compatibility Shims**: Removed all 18 legacy `petgraph-*` crates and `--features legacy` shims (`45 -> 27` clean v6 crates), `*_v6` suffixes, legacy `SgdSolver.{step,run_steps,run}_manifold` methods, and `remove_cycle`.

## [6.0.0-alpha.8] - 2026-11-26

### Added

- **G-CAF v2 Cluster Area Faithfulness (`egraph-metrics`, `egraph`, `egraph-cli`, Python, WASM)**:
  - Added `cluster_area_faithfulness`, `cluster_area_faithfulness_detail`, and `MetricTarget::ClusterAreaFaithfulness` (`gcaf`) with $O(N + K)$ CSR bucketing, `VisitStamp` sparse grid reuse, deterministic shuffled Welzl MEC normalization, Stevens $\gamma$ scaling, positive arbitrary `target_weights`, `effective_boundary_r95` / `g_eff` reporting, and 8-connected spatial coherence.
  - Added `egraph metrics` CLI `--gcaf-*` hyperparameter flags, `--gcaf-detail` JSON reporting, `adjusted-patch-nig` target registration, and automatic `gcaf` / `adjusted-patch-nig` expansion under `--targets all` when `--community-labels` is supplied.
- **Phase W1 Priority Baselines (`baselines` & `eval-baselines` features)**:
  - Implemented strictly single-threaded native `Leiden` community detection (Modularity & CPM) in `egraph-clustering`.
  - Implemented Noack (2007) `LinLogSolver` (`NodeRepulsion` / `EdgeRepulsion`), `FruchtermanReingoldSolver`, `ForceAtlas2Config::prevent_overlap`, Quadrilateral Simmelian `BackboneSolver`, Cai (2024) `ClusterRefineSolver`, `GroupInABoxSolver` (Squarified Treemap area allocation), `GTreeOverlapRemoval`, and `ForbidOverlapRemoval` in `egraph-layout`, exposed across Rust, Python, WASM, and CLI.
  - Added `cluster_baselines` quality metrics (`CQ-kmeans`, `CQ-HAC`, `ARI`, `AMI`, `HOM`, `V-Measure`, `FMI`, `DSC`, `DC`, `CDM`, `HDM`, `SepMe`, `M_NH`, `Silhouette`, `Calinski-Harabasz`, `Davies-Bouldin`, `Pairwise Distance-Overlap Error`, `Sprawlter-NN`, and Chen et al. 2020 NOR-5 metrics).
- **Phase W2 Layout & Spectral Diversity Baselines**:
  - Added Harel–Koren High-Dimensional Embedding (`HDE` in `egraph-linalg`), Ortmann Sparse Stress (`SgdSolver::ortmann_sparse_stress`), `MaxentStressSolver` (using `AmgPcgSolver` + general $q$-power Barnes–Hut `ArenaQuadtree2d`), deterministic alias-table negative-sampling DR presets (`SgdSolver::{largevis, drgraph, graph_cne}`), `GripSolver`, `GemSolver`, `SelLayoutSolver`, `PfsPrimeOverlapRemoval`, and `SfcLayoutSolver`, with cross-target parity checks (`scripts/parity_harness.py`) and WASM integration tests (`v6_w1`, `v6_w2`).

### Changed

- **WASM Packaging Policy**: Removed the `600 KiB` WASM gzip size limit enforcement gate from invariant scripts, CI/release workflows, and templates while retaining informational size reporting.
- **Specification Clarifications**: Documented exact spec distinctions for `ForceAtlas2Config::linlog_mode` (Jacomy 2014 attraction vs. Noack 2007 `LinLog`), `SgdSolver::sgd2` (diagonal-preconditioned stress SGD), `proximity.rs` (`S_RNG` / `S_GG`, Eades et al. 2017 unweighted shape metrics), and `project_clustered_rectangle_no_overlap_2d` (single-shot rigid cluster-AABB VPSC post-processing).

### Fixed

- **G-CAF v2 Boundary & Numerical Hardening**: Clamped `g_eff` rather than silently shrinking `boundary_r95` when `g_max > 510`, updated `spatial_coherence` to peak-protected single-pass active thresholding, aligned Step 3 deconvolution/density resolution targets with `p[k]` for Stevens $\gamma \ne 1$ and custom weights, fixed `proximity.rs` `-0.0` diameter and edge cases, ensured strict orthogonal-order preservation (`oo_nni == 0`) in `PfsPrimeOverlapRemoval`, and relaxed `mec_100k_circle_timing` wall-clock thresholds for shared CI runners.

## [6.0.0-alpha.7] - 2026-11-24

### Added

- **Python `egraph.__version__` Export**: Exposed `egraph.__version__` in PEP 440 form (`6.0.0a7`, derived from `CARGO_PKG_VERSION`) via `egraph._core` and re-exported it in `egraph/__init__.py` and `_core.pyi`.
- **Stage 1 W1-W3 Core, Initialization & Neighborhood Constructors**:
  - Added Poincare Mobius centroid centering (`poincare_mobius_add`, `ManifoldLayout2d` safe centroid initialization / projection) in `egraph-core`, Python, and WASM.
  - Added `robust_normalize_layout_2d`, streaming `PivotMds` low-memory projection, degree-decayed `graph_12hop_row_normalized_probabilities`, and capped `build_capped_12hop_knn` across Rust, Python, and WASM.
  - Added `keep_all_1hop` / `max_1hop_per_node`, `degree_weight_beta`, and external landmark distance support on `PacmapGraphConfig` / `SgdSolver.pacmap_graph`, plus opt-in short-range minimum-separation hinge (`min_sep_ratio`, `w_sep`) on `SpatialIntruderRefiner`.
- **Stage 1 W3 Geometric & Quality Metrics (`egraph-metrics`, `egraph-cli`, Python, WASM)**:
  - Added `crosslessness`, `sampled_crosslessness`, `minimum_angle`, `minimum_angle_summary`, `layout_degeneracy`, `adjusted_patch_nig`, `adjusted_patch_nig_multiscale`, `landmark_stratified_rta`, `landmark_stratified_rta_detail`, and `landmark_stratified_rta_from_landmarks`, along with `egraph-cli` targets (`crosslessness`, `minimum-angle`, `layout-degeneracy`, `rta`) and geometric oracle tests.
- **Stage 2A Non-SPD Ideal Distances & Resistance Curvature Flow (`egraph-linalg`, `egraph-neighborhood`)**:
  - Ported and hardened strictly single-threaded pure-Rust `AmgPcgSolver` on `CsrMatrix` (`egraph-linalg`), standalone `anisotropic_laplacian` ($L_\alpha$) with dynamic spectrum scaling, `chebyshev_heat_spmv_matrix`, `chebyshev_dog_jl_embedding_matrix`, `compute_effective_resistances`, and Devriendt–Lambiotte `resistance_curvature_flow` integrated with `ManifoldLayout2d`.
  - Added `compute_pivoted_rhgh_landmarks` (`RHGH` / `BFSR`) and `compute_regularized_dog_varadhan_landmarks_from_matrix`.
- **Stage 2B Coarse Louvain Area Reservation & Screened Poisson Density Field (`egraph-spatial`, `egraph-clustering`, `egraph-layout`)**:
  - Added multi-level Louvain coarsening (`louvain_coarsen`, `project_clustered_layout_with_radii`, `align_clustered_centroids`) and coarse backbone initialization (`coarse_backbone_init`) with edge-length-first area reservation.
  - Added `f32` R2C FFT `ScreenedPoissonField2d` and `ScreenedPoissonRefiner` unilateral upper-bound density refinement across Rust, Python, and WASM.
- **Cross-Target Documentation & Parity**: Documented Stage 1, 2A, and 2B APIs in Sphinx reference (`crates/python/docs/source/api/`), updated WASM TypeScript definitions (`assemble_pkg.mjs`), and extended `scripts/parity_harness.py` for full Rust / Python / WASM parity.

### Changed

- **WASM Bundle Budget Liberation (`W0`)**: Removed `egraph-dataset` embedded CSVs from `egraph-wasm`, enabled `[profile.wasm-release] lto = "fat"`, generalized `parse_csr_csv<W: Scalar>`, and switched `js/examples` embedded graph loaders to async JSON imports to keep `egraph_wasm_bg.wasm` well below the `600 KiB` gzipped budget.
- **Solver Memory & Parameter Improvements (`W2`)**: Reduced peak allocation in `GuMapSolver` / `IbUmapSolver` (staged drops, `f32` edge weights, zero `raw_edges`) and `FieldLayoutSolver::step()` (eliminated per-step `self.mode.clone()`), updated `ForceAtlas2Config` / `YifanHuConfig` default `theta` (`1.2`) and `YifanHuConfig` convergence parameters, clamped `FdebSolver` displacement (`(alpha * kp).min(0.45)`), and upgraded `sampled_scale_normalized_stress` to degree-stratified pivot selection (64–128 default pivots).

### Fixed

- **Small-Graph `TsNetSolver` Stage 3 Stability & Closed-Twin Separation**: Aligned `TsNetSolver` Stage 3 `learning_rate` cap ($2N$ for $N < 100$), fixed `YifanHuConfig` step-ratio convergence stagnation, corrected `PacmapGraphConfig` undirected 1-hop duplicate registration, and eliminated closed-twin zero-length edge collapse in `SpatialIntruderRefiner`.
- **`RHGH` / `BFSR` & `AmgPcgSolver` Correctness**: Resolved four `RHGH` / `BFSR` scaling/pivot bugs and six `AmgPcgSolver` solver defects under strictly single-threaded deterministic execution.

## [6.0.0-alpha.6] - 2026-11-23

### Added

- **Row-Normalized 1+2-Hop tsNET (`TsNetSolver.from_graph_row_normalized` / `TsNetSolver.fromGraphRowNormalized`)**: Added `graph_12hop_row_normalized_probabilities` and `TsNetSolver` constructor supporting `w2` weighting and optional `max_2hop_per_node` capping across Rust, Python, and WASM.
- **Sparse 1+2-Hop Pair Extraction (`extract_sparse_1hop_2hop_pairs` / `extractSparse1hop2hopPairs`)**: Exposed `Sparse12HopPairs` and `extract_sparse_1hop_2hop_pairs(graph, max_2hop_per_node=32, seed=42)` in `egraph::prelude`, Python, and WASM.
- **Precomputed-Landmark Graph UMAP Constructors (`GuMapSolver.from_landmarks` / `IbUmapSolver.from_landmarks`)**: Added landmark-reusing constructors (`from_landmarks` / `fromLandmarks`, default `max_2hop_per_node=32`) across Rust, Python, and WASM.
- **PaCMAP-Graph 1-Hop Full Retention (`keep_all_1hop` / `keepAll1hop`)**: Added `keep_all_1hop` option on `PacmapGraphConfig` and `SgdSolver.pacmap_graph` / `SgdSolver.pacmapGraph` to preserve all 1-hop edges beyond `n_neighbors`.
- **Sampled Neighborhood Preservation (`sampled_np1` / `sampled_np2`, `sampledNp1` / `sampledNp2`)**: Added deterministic vertex-sampled 1-hop and 2-hop neighborhood preservation metrics to `egraph-metrics`, `evaluate_metrics` / `evaluateMetrics`, `egraph-cli` (`sampled-np1`, `sampled-np2`), Python, and WASM.
- **Spatial Refiner 2-Hop Anchoring & Dynamic `k_cap`**: Added `w_anchor2`, `k_cap_decay`, `k_cap_min`, `current_k_cap` / `currentKCap`, and `set_k_cap` / `setKCap` on `SpatialIntruderRefiner`.

### Changed

- **Automatic $O(N)$ tsNET `learning_rate` Scaling**: Switched `TsNetConfig.learning_rate` and Python `TsNetSolver` constructor defaults to `None` (resolving to $\max(200.0, N / 3.0)$ with a Stage 3 stability cap of $2N$ for $N < 100$).
- **Streaming `SweepLineCrossings` & Halved `SpatialIntruderRefiner` Memory**: Eliminated global `PairSet` materialization in `SweepLineCrossings::{count, count_edges, summarize, summarize_edges}` and eliminated the double-buffered pair vectors in `SpatialIntruderRefiner`.

### Fixed

- **Row-Normalized Perplexity Symmetrization**: Fixed `compute_knn_probabilities(..., row_normalize=True)` (`SymmetrizationMode::RowNormalized`) so row normalization applies to the symmetric support matrix rather than collapsing back to `StandardTsne`.
- **`pacmap_graph` FP 2-Hop Exclusion**: Excluded 2-hop neighbors (`has_common_neighbor`) during `SgdSolver.pacmap_graph` further-pair (`FP`) sampling.
- **WASM `sampledCrossingNumber` Docstring**: Corrected default `numSamples` documentation from `10000` to `4096`.

### Removed

- **Python `InfoMap` Binding**: Removed the legacy `InfoMap` PyO3 placeholder class (`crates/python/src/clustering/infomap.rs`) and its Python exports/stubs, aligning Python with WASM and `v6.0.0-alpha.5` release notes.

## [6.0.0-alpha.5] - 2026-11-23

`v6.0.0-alpha.5` (`6.0.0a5` on PyPI, `6.0.0-alpha.5` with `--tag next` on npm) delivers a clean architectural redesign across Native Rust, Python (PyO3 `abi3-py310`), and WebAssembly (`wasm-bindgen` pure ESM), achieving 100% cross-target feature parity under strictly single-threaded, deterministic pure CPU Rust execution. Prior tag `v6.0.0-alpha.4` remained unpublished after a `check_invariants.sh` lockfile-stderr bug was fixed prior to `v6.0.0-alpha.5`.

### Added

- **Workspace & Core Architecture (`egraph-core`, `egraph-ffi`, `egraph-petgraph`, `egraph-dataset`, `egraph`, `egraph-cli`)**:
  - Zero-copy `u32`-indexed `CsrGraph` and Structure-of-Arrays `Layout2d`, `LayoutNd`, and `ManifoldLayout2d` (Poincare hyperbolic disk, spherical, 2D torus).
  - Cooperative `IterativeSolver` execution (`step()`, `run_steps(k)` / `runSteps(k)`, `run()`) for non-blocking `requestAnimationFrame` browser rendering via `runProgressive`.
  - Explicit deterministic `u64` seeded RNG (`DeterministicRng::from_seed_u64`), `CoreError` structured error handling, and unified feature-gated `egraph` facade + `clap`-based `egraph-cli`.
- **Spatial & Quality Metrics (`egraph-spatial`, `egraph-metrics`)**:
  - `IbFft2d` ($p=1$ default, `G_dual` non-periodic convolution) and fused `FitField2d` (halving particle forward 2D FFT calls), `ArenaQuadtree2d`, `StaticKdTree`, `SweepLineCrossings`, `RectangleOverlapSweep`, and `spade`-backed `Delaunay2d` (`delaunay` feature).
  - Selective `evaluate_metrics` / `evaluateMetrics`: closed-form and pivot-sampled Scale-Normalized Stress (`SNS`), sweep-line crossing numbers (`crossing_edges`, `crossing_edges_torus`), `StaticKdTree`-backed `NP1` / `NP2` / Gabriel / Node Resolution, `prism_distortion`, `drng_preservation`, and `dgg_preservation`.
- **Linear Algebra & Neighborhoods (`egraph-linalg`, `egraph-neighborhood`)**:
  - Zero-allocation 3-vector `ChebyshevWorkspace` with adaptive polynomial degree and PSD-projected regularized DoG (`R1`/`R2`) + JL embeddings, `SubspaceEigen`, built-in `std = 1.0` normalized `PivotMds`, Koren degree-normalized spectral initialization, and core-first `MaxMinSp`.
  - Pure 1+2-hop non-duplicated CSR extraction (`extract_1hop_2hop_csr`), node-wise adaptive perplexity, 2-stage spectral reranked $k$-NN & Hybrid Adaptive $k$-NN, `lambda`-rescaling, `fuzzy_simplicial_set`, and `GuMap` 1+2-hop priority CSR.
- **Adaptive tsNET, Sparse Barrier SGD & Unified Force Layouts (`egraph-layout`, `egraph-clustering`)**:
  - Adaptive tsNET: Unified `TsNetSolver` (`pure_2hop`, `from_knn`, `from_probabilities`, `from_graph_partial_bfs`) with `ibFFT`, Barnes-Hut, and Exact backends.
  - Regularized Chebyshev DoG & Sparse Barrier SGD: Regularized Chebyshev DoG + 3-tier `SparseBarrier` `SgdSolver`, `GuMapSolver`, and 2D `StaticKdTree` `SpatialIntruderRefiner` (`hinge_fp=True`, `w_fn=0.0` defaults).
  - Unified force & multilevel solvers: `TFdpSolver` (`ibFFT`), `IbUmapSolver`, `SgdSolver.snap_t_fdp` (edge-incident $k=3$ negative sampling), `SgdSolver.pacmap_graph`, `SgdSolver.sgd2`, `ForceAtlas2Solver`, `YifanHuSolver` (`EC+MIVS`), `StressMajorizationSolver`, `KamadaKawaiSolver`, `FdebSolver`, $O(N \log N)$ `PrismOverlapRemoval`, `SeparationConstraint`, and DAG layering (`cycle_edges`, `remove_cycles`, `assign_layers`, `generate_layered_constraints`).
  - Pure Rust community detection and coarsening: `kmeans_plus_plus`, `spectral_clustering`, `louvain_communities`, `label_propagation`, `coarsen_graph`, and `project_clustered_layout`.
- **Python & WebAssembly Tooling / Docs / Demos**:
  - Python `egraph.interop` (`from_scipy_csr`, `to_scipy_csr`, `from_networkx`, `to_networkx`, `from_igraph`), complete PEP 484/561 `_core.pyi` + `py.typed` (`mypy --strict` and `stubtest` verified), and Sphinx documentation + `doctest`.
  - WASM pure ESM single-`.wasm` package (`pkg/index.js`, `pkg/egraph_wasm.node.js`, `pkg/index.d.ts`) with `Layout2d.coordsView()` (`memory.grow` detach-safe) and `runProgressive`, TypeDoc API reference, and updated `js/examples` Vite + React demos.
  - Migration guide at `docs/MIGRATION_V6.md`.

### Changed

- **Strictly Single-Threaded Pure Rust**: Removed `rayon`, `linfa`, `serde-wasm-bindgen` (default WASM build), and host-object (`Py<PyAny>` / `JsValue`) storage from core solvers; aligned `ndarray` (`0.17`, `default-features = false`) across the workspace.
- **Python Packaging**: Upgraded to PyO3 `0.28` (`abi3-py310`, `requires-python = ">=3.10"`) with runtime `numpy >= 1.26` dependency.
- **WASM Packaging**: Consolidated duplicate `dist/*` / UMD / Rollup outputs into a single `wasm-opt -Oz` optimized ESM `.wasm` bundle (`<= 600 KiB` gzipped) shared across browsers, bundlers, and Node.js 18+.
- **Breaking API Renames**: `OverwrapRemoval` -> `PrismOverlapRemoval`; `TsNet` / `BhTsNet` / `FitTsNet` / `LTsNet` -> `TsNetSolver`; unscaled `stress` -> Scale-Normalized Stress (`SNS`).

### Removed

- Removed legacy `InfoMap` clustering placeholder and legacy dead workflow/crate scaffolding (`crates/layout/random`).

### Notes

- **Adaptive 1+2-Hop Interpolation Default**: `TsNetSolver.pure_2hop` defaults to `interpolation_order=1` (bilinear `ibFFT` for fast interactive/browser execution), while `interpolation_order=3` provides cubic interpolation.
- **4M-Node Streaming Memory Profile**: `SgdSolver.snap_t_fdp` provides streaming `< 1.3 GiB` Peak RSS execution on 4M-node graphs (`com-LiveJournal`).

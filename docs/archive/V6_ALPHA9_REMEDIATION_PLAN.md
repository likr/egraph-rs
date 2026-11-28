# `egraph` `v6.0.0-alpha.9` Remediation, Feature Expansion & Cross-Target Parity Plan *(Archived)*

**Date**: 2026-11-26 / **Baseline**: `v6.0.0-alpha.8` (45-crate workspace)  
**Target Milestone**: **`v6.0.0-alpha.9`** (prerelease channel; `beta` / `v6.0.0` GA promotion and crates.io publication handled in subsequent phases)  
**Repository Scope**: Scoped strictly to `egraph-rs`.  
**Execution Constraints**: Maintain 100% feature parity across Native Rust, Python (PyO3), and WebAssembly (`wasm-bindgen`), strictly single-threaded pure CPU execution (no `rayon`, `std::thread`, Web Workers, `SharedArrayBuffer`, GPU/CUDA/WebGPU, or C/Fortran FFI), and deterministic explicit-seed RNG.

> [!IMPORTANT]
> This archived planning document integrates 60 remediation items across six categories (**A**: 8 bugs, **B**: 13 interface unifications, **C**: 14 numerical/complexity/ergonomic traps, **D**: 11 3D/$N$-D/manifold/Rust exposure items, **E**: 5 documentation/tutorial items, **F**: 9 adaptive tsNET / manifold / DAG / decluttering items `F1`–`F9`). General 2D coupled linear constraint projection (`LinearConstraintProjector`) was explicitly deferred beyond `alpha.9`.

---

## 1. Executive Summary & Architectural Decisions (D1–D11)

| No. | Area | Decision |
|---|---|---|
| **D1** | **Remediation Scope (60 Items)** | Deliver Categories **A** (8 bug fixes), **B** (13 API unifications), **C** (14 numerical/ergonomic fixes), **D** (11 3D/$N$-D/manifold/Rust additions), **E** (5 documentation items), and **F** (`F1`–`F9`) in a single milestone while deferring `LinearConstraintProjector` to post-`alpha.9`. |
| **D2** | **Cross-Target Parity & Tutorials** | Maintain 100% parity across Native Rust, Python (`crates/python`), WebAssembly/TypeScript (`crates/wasm`), CLI (`crates/cli`), and `scripts/parity_harness.py`, and synchronize `notebooks/01..09_*.ipynb` and `notebooks/README.md`. |
| **D3** | **Clean-Break Consolidation** | Consolidate onto canonical APIs without carrying legacy compatibility shims toward GA (updating Rust, Python, WASM, CLI, `.pyi`, `.d.ts`, and `notebooks/` together). |
| **D4** | **Legacy v5 Crate & Feature Removal** | Delete all 18 legacy `petgraph-*` crates (`crates/algorithm/*`, `crates/clustering`, `crates/drawing`, `crates/edge-bundling/fdeb`, `crates/layout/*`, `crates/linalg/kernel`, `crates/quality-metrics`), remove the `legacy` WASM feature and legacy Python modules/tests, retain `crates/petgraph` (`egraph-petgraph`) temporarily, and drop `*_v6` suffixes (`45 -> 27` crates). |
| **D5** | **Iteration Parameter Naming (B2)** | Standardize single-budget solvers on **`iterations`** (fixed-iteration solvers) or **`max_iterations`** (convergent solvers), and multi-stage/hierarchical solvers on structured names (`stage_iterations`, `phase_iterations`, `max_iterations_per_level`, `stages`/`steps_per_stage`, `rounds_min`/`rounds_max`, `max_scale_iters`/`sgd_iterations`, `cycles`/`steps_per_cycle`, `intra_iterations`/`fd_iterations`). |
| **D6** | **Cluster Label Parameter & Zero-Copy Result Classes (B6)** | Standardize all label parameters to **`labels`** (removing `community_labels`, `cluster_labels`, `cluster_ids`). Return zero-copy Result classes across all 5 clustering functions (`LouvainResult`, `LeidenResult`, `KMeansResult`, `LabelPropagationResult`, `SpectralClusteringResult`), backed by `Py<PyArray1<u32>>` in Python and `labelsView()` in WASM. |
| **D7** | **Unified `MetricReport` & Canonical Keys (B12, D7, F7)** | Unify Python `evaluate_metrics` with Rust/WASM by returning **`MetricReport`** with canonical attribute/dict names (camelCase in WASM `toRecord()`), returning `None`/`undefined` for unrequested targets and integrating `nor_metrics`, `prism_distortion`, `crossing_edges`, `torus_crossing_number`, `crossing_edges_torus`, `geodesic_distortion`, `sprawlter_half_widths`/`heights`, and extended `LayoutDegeneracy`. |
| **D8** | **Safety-First Defaults & Adaptive tsNET/Declutter (C & F1–F3)** | Adopt `ManifoldMetric { scale, aspect }` on `ManifoldLayout2d`, forbid clamping `Spherical` `mu <= 0.1` (`max_mu: Option<f64> = None`), raise `EffectiveResistanceConfig` to `exact_max_nodes = 256, jl_dim = 128` with calibrated `torus_std_threshold` and `deg_cv < 0.02`, set `TsNetSolver` `"fft"` `interpolation_order = 3`, `ScreenedPoissonConfig::grid_size = 512`, `ForbidConfig::variant = SparseForbid`, `GemConfig::max_rounds = min(4*N, 400)`, plus **F1** (`TsNetBackend::Auto` + `learning_rate_divisor=3.0`), **F2** (`TwoStepRandomWalk` + leaf filtering), and **F3** (`TwinDeclutterer`). |
| **D9** | **Full 3D / $N$-D Engine & Generic `IterativeSolver` (D1, B3)** | Add single-threaded zero-allocation `ArenaOctree3d<S>` in `crates/spatial-trees`, support 3D/$N$-D across 11 iterative solvers and $N$-D metrics, generalize `IterativeSolver<S, L = Layout2d<S>>`, and support `Layout2d` / `LayoutNd` / `ManifoldLayout2d` polymorphically in WASM `runProgressive`. |
| **D10** | **Full Non-Euclidean Manifold Engine (D2, F4–F8)** | Support `HyperbolicPoincare`, `HyperbolicLorentz` (**F4**), `Spherical`, and `Torus2d` with `ManifoldMetric` across 6 solvers (`SgdSolver`, `StressMajorizationSolver`, `KamadaKawaiSolver`, `TsNetSolver`, `GuMapSolver`, `FruchtermanReingoldSolver`), geodesic quality metrics (`GeodesicDistortion` **F7**), spherical/hyperbolic/torus geodesic crossings, `torus_edge_segments`/`torus_auto_pan` (**F6**), `reset_schedule`/`run_schedule_window` (**F5**), and `torus_spectral_phase_init` (**F8**). |
| **D11** | **Rust Primitives, DAG Reduction, CLI & Docs (D3–D11, E1–E5, F8–F9)** | Expose `DijkstraWorkspace`, MDS/Laplacian/Chebyshev primitives, `from_probabilities_with_stages`, `from_packed_symmetric`, detailed evaluation structs, exact DAG `transitive_reduction` (**F9**), `CsrGraph` inspection methods and `f32` weights, `Layout2d.copy()`, `u32` `indptr` + `SparseProbabilities.from_csr`, `to_igraph` + 3D/Manifold `to_networkx`, `list_datasets()` + synthetic generators, `egraph-cli` extensions, and updated docs/notebooks. |

---

## 2. Complete 60-Item Traceability Matrix

| ID | Summary | Milestone | Primary Crates / Files | Resolution Summary |
|---|---|---|---|---|
| **A1** | `inspect.signature(eg.FdebSolver)` `ValueError` | M1 | `crates/python/src/solvers/edge_bundling.rs` | Replace `2.0/3.0` expression in `text_signature` with numeric literal; verify all public signatures automatically |
| **A2** | `leiden_communities(..., objective="cpm")` inflated `modularity` | M1 | `crates/cluster/src/leiden/solver.rs` | Compute `LeidenResult::modularity` at $\gamma = 1.0$ while storing objective score in `quality` |
| **A3** | `AmgPcgSolver.from_graph_laplacian(..., kind="random_walk")` false accept | M1 | `crates/python/src/linalg/amg_helpers.rs` | Restrict parser to symmetric Laplacians (`combinatorial`, `symmetric_normalized`) |
| **A4** | `SgdSolver.from_pairs_with_hinges` missing `= None` | M1 | `crates/python/src/solvers/sgd.rs` | Make `hinge_*` positional and `spring_dji`/`wij`/`wji` keyword-only with `= None` |
| **A5** | `crossing_angle_with_crossing_edges` docstring mismatch | M1 | `crates/metrics-geometry/src/crossings/`, `crates/python/src/metrics/stress_crossings.rs` | Align docstrings and `crossing_angle_from_pairs` with $\sum \cos^2 \theta$ |
| **A6** | `evaluate_metrics(..., ideal_edge_length=...)` ignored on weighted graphs | M1 | `crates/metrics/src/dispatcher/evaluate.rs` | Scale edge weights consistently when `ideal_edge_length` is specified |
| **A7** | `compute_knn_probabilities` rejected 0D `np.array(15.0)` | M1 | `crates/python/src/array_extract.rs` | Extract scalar from 0D NumPy arrays in `extract_perplexities` |
| **A8** | `GTreeOverlapRemoval(..., compact_t_max=1.0)` undocumented constraint | M1 | `crates/layout-constraints/src/gtree/config.rs`, `.pyi`/`.d.ts` | Document `compact_t_max > 1.0` constraint across docstrings and stubs |
| **B1** | Split solver constructors (`__new__` vs `@staticmethod`) and missing `seed=` | M2, M5 | `crates/python/src/solvers/*.rs`, `crates/wasm/src/*.rs` | Provide standard `__new__(graph, ...)` with `seed=42` alongside `from_*` factories |
| **B2** | Proliferation of iteration argument names (14+ variants) | M2, M5 | `crates/layout-*`, `crates/python`, `crates/wasm` | Unify on `iterations`, `max_iterations`, and structured multi-stage names (D5) |
| **B3** | Cooperative stepping & `IterativeSolver` trait asymmetry | M2, M3, M4, M5 | `crates/core/src/solver.rs`, `crates/layout-*`, Python, WASM | Generalize `IterativeSolver<S, L = Layout2d<S>>`, unify `FdebSolver`, and make WASM `runProgressive` polymorphic |
| **B4** | Buffer API asymmetry across `Layout2d` / `LayoutNd` / `ManifoldLayout2d` | M2, M5 | `crates/core/src/{layout,manifold}`, Python, WASM | Unify `init`, `copy`, `get`/`set`, `coords(copy=False)`/`coordsView()`, `normalize_std`, `__len__`, `kind` |
| **B5** | Inconsistent backend & FFT option names | M2, M5 | `crates/layout-neighbor`, `crates/layout-force`, Python, WASM | Standardize `interpolation_order`, `intervals`, `min_grid_dim`, `max_grid_dim`, `last_fft_stats()`, `backend` |
| **B6** | Split label parameter names & community return types | M2, M5 | `crates/cluster`, `crates/metrics*`, `crates/layout*`, `crates/cli`, Python, WASM | Unify parameter name to `labels` and return zero-copy Result classes (D6) |
| **B7** | CSR `indptr` dtype mismatch & missing `SparseProbabilities.from_csr` | M2, M5 | `crates/neighborhood`, Python, WASM | Standardize `indptr` to `Vec<u32>` / `uint32` / `Uint32Array` and add `from_csr` |
| **B8** | Parameter & getter asymmetries across sibling classes | M2, M5 | `crates/layout-*`, `crates/linalg-mds`, `crates/neighborhood`, Python, WASM | Standardize `sigma_tolerance`, `max_2hop_per_node=32`, `dims`, `GuMapSolver.{a,b,ab}`, `min_degree`, `RhghLandmarks` |
| **B9** | `np.ndarray`-only inputs (rejecting `Layout2d`/`LayoutNd`) | M2, M5 | `crates/python/src/{neighborhood/knn.rs,solvers/sgd_core.rs,solvers/sgd_pacmap.rs}` | Accept `Layout2d | LayoutNd | np.ndarray` via `extract_coords_any` |
| **B10** | DAG & separation constraint API inconsistencies | M1, M2, M5 | `crates/layout-constraints`, Python, WASM | Remove `remove_cycle`, reject undirected graphs in `generate_layered_constraints`, make `project_1d` return `None` |
| **B11** | Duplicate `*_v6` names & legacy `stress` trap | M1, M5 | `crates/python`, `crates/wasm`, docs, `scripts/parity/` | Drop `*_v6` suffixes and replace `stress` with `scale_normalized_stress` |
| **B12** | Key/type mismatch between `evaluate_metrics` and standalone metrics | M2, M5 | `crates/metrics`, Python, WASM | Return `MetricReport` with canonical field names across all 3 targets (D7) |
| **B13** | `ClusterRefineSolver` vs `refine_cluster_layout` & `interop` symmetry | M2, M5 | `crates/layout-multilevel/src/cluster_refine/`, `interop.py` | Add `graph=None` to `refine_cluster_layout` and align `from_igraph`/`to_igraph` |
| **C1** | `ManifoldLayout2d` metric ownership (`ManifoldMetric`) | M4, M5 | `crates/core/src/manifold`, `crates/layout-sgd`, Python, WASM | Store `ManifoldMetric { scale, aspect }` on `ManifoldLayout2d<S>`, scale `clamp_manifold_tangent_step`, add `rescale_geodesic` |
| **C2** | `SgdSolver.from_pairs` positional `dji=None` binding bug | M2, M5 | `crates/python/src/solvers/sgd.rs` | Make reverse-direction and weight arguments keyword-only |
| **C3** | `SgdSolver` manifold gaps, hyperbolic origin deadlock & `Spherical` `mu` guard | M4, M5 | `crates/layout-sgd`, `crates/core/src/manifold`, Python, WASM | Enable all 17 SGD modes on manifolds; preserve `Spherical` `step_scale = 1.0` (`max_mu: Option<f64> = None`) |
| **C4** | `resistance_curvature_flow` JL noise torus misclassification | M2 | `crates/linalg-amg/src/resistance_curvature/config.rs` | Raise `exact_max_nodes=256`, `jl_dim=128`, calibrate `torus_std_threshold`, enforce `deg_cv < 0.02`, add $O(\lvert E \rvert)$ curvature check |
| **C5** | `adjusted_patch_nig` silent `0.0` on sparse/small graphs | M2 | `crates/metrics-cluster/src/community/`, Python, WASM | Add diagnostic `adjusted_patch_nig_detail` |
| **C6** | `GripSolver.run(layout)` silent initial-coordinate overwrite | M2, M5 | `crates/layout-multilevel/src/grip/`, Python, WASM | Document MIS placement behavior and add empty/uninitialized guards |
| **C7** | `TFdpSolver` `"ibfft"` grid blowup & `TsNetSolver` `"fft"` order 1 | M2 | `crates/layout-neighbor`, `crates/spatial-fft`, Python, WASM | Default `TsNetSolver` `"fft"` to `interpolation_order=3`, add span normalization guards to `TFdpSolver` |
| **C8** | `bfs` `np.inf` → `u32::MAX` conversion hazard (RTA) | M1, M5 | `crates/python/src/metrics/cluster_eval.rs` | Accept `float64` arrays with `np.inf` directly in `landmark_stratified_rta_from_landmarks` |
| **C9** | `ScreenedPoisson` 68 MB default & missing `density_grid()` | M2, M5 | `crates/spatial-fft/src/screened_poisson/`, Python, WASM | Default `grid_size = 512`, expose `density_grid()`, standardize `evaluate_in_bounds` |
| **C10** | `GemSolver` / `ForbidOverlapRemoval` / `classical_mds` complexity defaults | M2 | `crates/layout-force`, `crates/layout-constraints`, `crates/linalg-mds` | Default `ForbidConfig` to `SparseForbid`, cap `GemConfig::max_rounds = min(4*N, 400)` |
| **C11** | `parse_csr_csv` unweighted 2-column restriction | M1, M2 | `crates/dataset/src/lib.rs`, Python, WASM | Support both `u,v` and weighted `u,v,w` CSV rows |
| **C12** | Directed graphs, edge-weight handling & `SelLayoutSolver` internal configs | M2, M5 | `crates/layout-multilevel`, `crates/layout-sgd` | Add `use_weights` on `extract_quadrilateral_backbone`, expose `SelLayoutSolver` sub-configs |
| **C13** | `GroupInABoxSolver("force_directed")` bounds overflow | M2, M5 | `crates/layout-multilevel/src/group_in_a_box/` | Add `fit_bounds: bool = True` and clarify `GibBox` properties |
| **C14** | `normalize_std` definition & `sns_from_distances` symmetry validation | M1, M2 | `crates/core/src/layout.rs`, `crates/metrics-geometry/src/stress/sns.rs` | Validate distance matrix symmetry and document `normalize_std` |
| **D1** | Missing 3D/$N$-D iterative solvers & metrics | M3, M5 | `crates/spatial-trees`, `crates/layout-*`, `crates/metrics*`, Python, WASM | Add `ArenaOctree3d`, 11 $N$-D solvers, and $N$-D metrics |
| **D2** | Missing manifold geodesic metrics & multi-solver support | M4, M5 | `crates/core/src/manifold`, `crates/layout-*`, `crates/metrics*`, Python, WASM | Support 6 manifold solvers, geodesic metrics, and spherical/hyperbolic/torus crossings |
| **D3** | Unexposed `DijkstraWorkspace` | M2, M5 | `crates/python/src/metrics/`, `crates/wasm/src/` | Expose `dijkstra_single_source` / `all_pairs_dijkstra` |
| **D4** | Unexposed MDS & linear algebra primitives | M2, M5 | `crates/python/src/linalg/`, `crates/wasm/src/linalg_*.rs` | Expose `classical_mds*`, `pivot_mds*`, Laplacian builders, `ChebyshevDogKernel`, `symmetric_eigen_jacobi` |
| **D5** | Unexposed solver constructors | M2, M5 | `crates/python/src/solvers/`, `crates/wasm/src/` | Expose `from_probabilities_with_stages` (`TsNetStage`) and `from_packed_symmetric` |
| **D6** | Unexposed evaluation detail structs & scalar metrics | M2, M5 | `crates/metrics-cluster`, Python, WASM | Expose `*_detail`, `ideal_edge_lengths_from_distances`, `scale_normalized_stress_from_pairs`, `crosslessness_from_count`, `max_crossing_pairs`, `histogram_density_measure` |
| **D7** | Missing `evaluate_metrics` targets | M2, M5 | `crates/metrics/src/dispatcher/`, Python, WASM | Integrate `nor_metrics`, `prism_distortion`, `crossing_edges`, `torus_crossing_number`, `crossing_edges_torus` |
| **D8** | Missing `CsrGraph` inspection methods & `f32` weight support | M2, M5 | `crates/core/src/csr/`, Python, WASM | Add `__len__`, `edges()`, `has_edge()`, `edge_weight()`, `is_connected()`, `f32` weight storage |
| **D9** | Missing `Layout2d.copy()` & `SparseProbabilities.from_csr()` | M2, M5 | `crates/python`, `crates/wasm` | Implement `.copy()` across layouts and `SparseProbabilities.from_csr` |
| **D10** | Missing `egraph.interop.to_igraph` & 3D/Manifold `to_networkx` | M5 | `crates/python/python/egraph/interop.py` | Implement `to_igraph` and support all layout types in `to_networkx` |
| **D11** | Built-in dataset catalog & synthetic generators | M2, M5 | `crates/dataset`, Python, WASM | Add `list_datasets()` and 7 deterministic synthetic generators |
| **E1** | PyPI stable `0.3.1` vs v6 prerelease channel | M6 | `pyproject.toml`, `docs/archive/V6_RELEASE_PLAN.md` | Release `v6.0.0-alpha.9` (`--pre`) and defer stable `6.0.0` promotion to GA |
| **E2** | Legacy v5 Quick Start in root `README.md` | M6 | `README.md` | Update Quick Start and workspace overview for v6 |
| **E3** | Legacy v5 snippets in Sphinx tutorials | M1, M6 | `crates/python/docs/source/tutorial/*.rst` | Remove legacy doctests and update tutorials to v6 APIs |
| **E4** | Missing Sphinx API reference pages | M1, M6 | `crates/python/docs/source/api/*.rst` | Document all new solvers, metrics, 3D/manifold APIs, `MetricReport`, and Result classes |
| **E5** | Sphinx-to-notebook links & Colab notebook sync | M6 | `crates/python/docs/source/examples/index.rst`, `notebooks/*.ipynb` | Link and synchronize `notebooks/01..09_*.ipynb` |
| **F1** | `TsNetBackend::Auto` & smooth LR scaling | M2, M5 | `crates/layout-neighbor/src/ts_net/`, Py, WASM, CLI | Auto-select `Exact` ($N \le 256$) or `LinearFft` ($N > 256$) and scale LR via `10.0.max(N / divisor)` |
| **F2** | `TwoStepRandomWalk` 2-hop sampling + dead-end leaf filter | M2, M5 | `crates/neighborhood/src/knn/`, `crates/layout-neighbor`, Py, WASM, CLI | Add `TwoHopSamplingMode` and `max_bridge_degree` without altering legacy `extract_sparse_1hop_2hop_pairs` |
| **F3** | `TwinDeclutterer` / `declutter_twins_2d` | M2, M5 | `crates/layout-constraints/src/twin_declutter/`, Py, WASM, CLI | Spatial-hash Union-Find + cluster-centroid KD-tree + golden-angle Vogel spiral decluttering |
| **F4** | `ManifoldKind::HyperbolicLorentz` | M4, M5 | `crates/core/src/manifold/`, `crates/layout-*`, `crates/metrics*`, Py, WASM | Add 2D Gans hyperboloid model avoiding Poincaré disk clamping limits plus `to_poincare_layout()` |
| **F5** | `SgdSolver` schedule reset & window execution | M2, M4, M5 | `crates/layout-sgd/src/sgd/`, Py, WASM | Add `reset_schedule` and `run_schedule_window` for reusable pair buffers |
| **F6** | `TorusCrossing` extensions, `torus_edge_segments` & `torus_auto_pan` | M4, M5 | `crates/spatial-crossings`, `crates/metrics-geometry`, `crates/core/src/manifold`, Py, WASM | Add rectangular $(L_x, L_y)$ aspect support, endpoint/angle fields, and optimal cut `torus_auto_pan` |
| **F7** | `GeodesicDistortion` & `LayoutDegeneracy` extensions | M2, M4, M5 | `crates/metrics`, `crates/metrics-geometry`, Py, WASM | Add Miller et al. (2024) Eq. 2 `geodesic_distortion` and `excess_duplicate_ratio` / `near_collision_ratio` |
| **F8** | `torus_spectral_phase_init` & `egraph-cli` extensions | M4, M5 | `crates/core/src/manifold/`, `crates/cli`, Py, WASM | Add spectral phase initialization and CLI flags (`tsnet-rn`, `twin-declutter`, `--manifold`) |
| **F9** | Exact DAG `transitive_reduction` | M2, M5 | `crates/layout-constraints`, Py, WASM, `scripts/parity/` | Remove redundant DAG edges while preserving the feasible constraint region |

---

## 3. Architecture & Detailed Design Summary

### 3.1 Legacy v5 Removal & Harness Synchronization (D4)

All 18 legacy `petgraph-*` crates, the `legacy` Cargo feature in `crates/wasm`, and legacy Python modules/tests were removed, reducing the workspace from 45 crates to 27 crates (later finalized to 28 crates in the API freeze) and aligning `verify.sh`, `check_invariants.sh`, `scripts/parity/`, and `.github/workflows/{ci,release}.yml`.

### 3.2 Unified Naming, Constructors, Buffers & Result Contracts (B1–B13, D3–D11)

- **Constructors & `IterativeSolver`**: All solvers expose `Solver(graph, ...)` with `seed = 42` alongside `@staticmethod from_*` factories; `IterativeSolver<S, L = Layout2d<S>>` unifies 2D, $N$-D, and manifold solvers, and WASM `runProgressive` drives all coordinate buffers polymorphically via `coordsView()`.
- **Iteration Parameter Names (B2)**: Fixed-iteration solvers use `iterations`; convergent solvers use `max_iterations`; multi-stage solvers use `stage_iterations`, `phase_iterations`, `max_iterations_per_level`, `stages`/`steps_per_stage`, `rounds_min`/`rounds_max`, `max_scale_iters`/`sgd_iterations`, `cycles`/`steps_per_cycle`, and `intra_iterations`/`fd_iterations`.
- **Zero-Copy Buffers & `ManifoldMetric` (B4, B7, B9, C1, D8, D9, F4, F8)**: `CsrGraph` adds `__len__`, `edges()`, `has_edge()`, `edge_weight()`, `is_connected()`, and `f32` weight storage; `ManifoldLayout2d<S>` owns `ManifoldMetric { scale, aspect }` with `set_scale`, `set_torus_extents`, `rescale_geodesic`, `HyperbolicLorentz`, and `torus_spectral_phase_init`; `KnnGraph` and `SparseProbabilities` standardize `indptr` on `Vec<u32>`.
- **Zero-Copy Community Results & `MetricReport` (B6, B12, D7, F7)**: All 5 clustering functions return typed Result classes (`LouvainResult`, `LeidenResult`, `KMeansResult`, `LabelPropagationResult`, `SpectralClusteringResult`) with zero-copy `labels` buffers; `evaluate_metrics` returns `MetricReport`.

### 3.3 Safety & Default Improvements (Category C & F1–F9)

- **C1 / C3**: `ManifoldMetric` scales `clamp_manifold_tangent_step` without mutating pair tables; `Spherical` maintains `step_scale = 1.0` (`max_mu: Option<f64> = None`).
- **C4**: `EffectiveResistanceConfig` sets `exact_max_nodes = 256`, `jl_dim = 128`, dynamic JL-calibrated `torus_std_threshold`, `deg_cv < 0.02`, and closed-surface $O(\lvert E \rvert)$ curvature checks.
- **C7 / F1 / F2**: `TsNetSolver` `"fft"` defaults to `interpolation_order = 3` while `TsNetBackend::Auto` switches `N <= 256 -> Exact`, `N > 256 -> LinearFft` ($p=1$) with smooth `learning_rate_divisor = 3.0`; `TwoStepRandomWalk` adds dead-end leaf filtering without altering `extract_sparse_1hop_2hop_pairs`.
- **F3 / F6 / F7 / F9**: `TwinDeclutterer` resolves exact/near-duplicate vertices via spatial-hash Union-Find, cluster-centroid `StaticKdTree`, and golden-angle Vogel spirals (`min_pair_rel = 5e-7`, `max_passes = 4`); `TorusCrossing` supports rectangular $(L_x, L_y)$ tori with `torus_auto_pan`; `GeodesicDistortion` and `LayoutDegeneracy` extend `MetricReport`; `transitive_reduction` eliminates redundant DAG constraints.

---

## 4. Milestone Roadmap (M1–M6)

Implementation proceeded strictly **Rust-Core-First**:

1. **M1**: Legacy v5 removal, strict invariant enforcement, and Category A bug fixes.
2. **M2**: Core API unification, default improvements, linear algebra/neighborhood primitives, and `F1`/`F2`/`F3`/`F5`/`F9`.
3. **M3**: Full 3D / $N$-D engine (`ArenaOctree3d`, 11 $N$-D solvers, $N$-D metrics).
4. **M4**: Full non-Euclidean manifold engine (`ManifoldMetric`, `HyperbolicLorentz`, 6 manifold solvers, geodesic metrics, spherical/hyperbolic/torus crossings).
5. **M5**: Parallel Python (PyO3/`.pyi`/`interop`), WASM (`wasm-bindgen`/`.d.ts`/`runProgressive`), CLI, and 3-target parity (`scripts/parity/`).
6. **M6**: Documentation, Sphinx `doctest`, and tutorial notebook synchronization prior to release tagging.

---

## 5. Verification Gates

| Stage | Command | Pass Criteria |
|---|---|---|
| **Fast Core** | `./scripts/verify.sh --fast` | `cargo fmt --check`, `egraph-core` / `egraph-ffi` tests green |
| **Full Rust** | `./scripts/verify.sh --rust` | All workspace `clippy -D warnings` & `nextest` green |
| **Invariants** | `./scripts/check_invariants.sh --mode strict` | Zero `rayon`/`linfa`/`wgpu`/`std::thread`/`thread_rng`/`from_entropy`, wasm32 check green |
| **Python** | `./scripts/verify.sh --python` | `maturin` + `unittest` + `mypy --strict` + `stubtest` green |
| **WASM** | `./scripts/verify.sh --wasm --build-wasm` | `wasm-pack test --node` + `assemble_pkg.mjs` + Node ESM + Playwright green |
| **Cross-Target Parity** | `./scripts/verify.sh --parity` | Native / Python / WASM determinism, golden parity, and adversarial inputs green |
| **Docs & Examples** | `./scripts/verify.sh --docs` | Sphinx HTML + `doctest`, TypeDoc, and `examples/web` Vite build green |

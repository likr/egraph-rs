# `egraph` v6.0.0-alpha.4 Architecture Redesign & PyPI / npm Release Plan *(Archived)*

**Date**: 2026-11-22 / **Target Release**: `v6.0.0-alpha.4` (PyPI `6.0.0a4` & npm `6.0.0-alpha.4`)  
**Execution Constraints**: Strictly single-threaded pure CPU execution across Native Rust, Python (PyO3), and WebAssembly (`wasm-bindgen`)—no `rayon`, `std::thread`, Web Workers, `SharedArrayBuffer`, GPU/CUDA/WebGPU, or C/Fortran FFI.

---

## 1. Executive Summary & Design Decisions (D1–D10)

This archived plan guided the initial v6 clean-break redesign across `Cargo.toml`, `crates/python/pyproject.toml`, and `crates/wasm/package.json` through milestones M0–M6.

| No. | Area | Decision |
|---|---|---|
| **D1** | **Scope & Version** | Complete workspace reorganization, native Rust ports of 1+2-hop adaptive tsNET, Chebyshev DoG + sparse barrier SGD, unified force/embedding models (`t-FDP`, `SNAP-tFDP`, `ibUMAP`, `PaCMAP-Graph`, `ForceAtlas2`, `Yifan Hu`, `PRISM`), cross-target parity, docs/demos, and full regression checks for `v6.0.0-alpha.4`. |
| **D2** | **Clean-Break Compatibility** | Remove host objects (`Py<PyAny>` / `JsValue`) and direct `petgraph` coupling from Rust core solvers, standardize on CSR topology + numeric weights, rename `OverwrapRemoval` → `PrismOverlapRemoval`, unify `TsNet` classes into `TsNetSolver`, and provide `docs/MIGRATION_V6.md`. |
| **D3** | **Default Floating-Point Precision** | Default WASM to `f32`, Python to `f64` with first-class `dtype="float32"`, and Native Rust to generic `S: Scalar`, while guaranteeing `f64` precision inside Chebyshev recurrences, eigensolvers, perplexity binary search, and `SNS` accumulators. |
| **D4** | **Auxiliary Features** | Retain non-Euclidean `ManifoldLayout2d`, `Layering`, and `Fdeb` across all three targets; drop the unimplemented `InfoMap` placeholder. |
| **D5** | **Incremental Milestones** | Build and verify pure-Rust spatial/metrics, linalg/neighborhood, core layouts/clustering, and unified force/multilevel engines sequentially before releasing PyPI/npm prereleases. |
| **D6** | **PyPI (`egraph`) Spec** | Publish `egraph` with `abi3-py310` (`requires-python = ">=3.10"`), required `numpy`, optional `interop`/`viz` extras, wheels for Linux (`x86_64`/`aarch64`), macOS (`arm64`/`x86_64`), Windows (`x64`), and `sdist`. |
| **D7** | **npm (`egraph`) Spec** | Publish `egraph` as a pure ESM package (`"type": "module"`) sharing a single `wasm-opt -Oz` `.wasm` binary across browsers, bundlers, and Node.js 18+, eliminating duplicate `dist/*`, `no-modules`, Rollup 2, and UMD builds. |
| **D8** | **Release Channel** | Target PyPI (`--pre`) and npm (`--tag next`) prereleases first, deferring `beta`, `rc`, `v6.0.0` GA, and crates.io publication until post-alpha stabilization. |
| **D9** | **CI/CD Tags & Auth** | Trigger synchronized releases on `v6.*` tags via GitHub Actions Trusted Publishing (OIDC) without long-lived tokens. |
| **D10** | **Documentation & Demos** | Unify Sphinx Docs (`crates/python/netlify.toml`, `doctest`), repair browser demos, generate TypeDoc API docs, write `docs/MIGRATION_V6.md`, and archive this plan under `docs/`. |

---

## 2. Core Architectural Principles

### 2.1 Non-Negotiable Engineering Invariants

1. **Strictly Single-Threaded Pure Rust**: Forbid `rayon`, `std::thread`, Web Workers, `SharedArrayBuffer`, CUDA/WebGPU, and C/Fortran FFI; configure `ndarray` with `default-features = false` and verify with `cargo tree` and `clippy.toml`.
2. **Deterministic Explicit RNG**: Forbid `rand::thread_rng()` and `StdRng::from_entropy()`; require explicit `u64` seeds so WASM never relies on OS entropy (`getrandom`).
3. **Zero-Copy Flat CSR / SoA & Zero-Allocation Loops**: Replace `petgraph` + `HashMap` lookups in inner loops with `u32`-indexed `CsrGraph` and SoA `Layout2d` buffers, preallocated workspaces (`VisitStamp`, 3-vector Chebyshev buffers, `Fft2dWorkspace`, `ArenaQuadtree2d`), and flat FFI views (`egraph-ffi`).
4. **Cooperative Stepping (`IterativeSolver::step()`)**: Implement `step()` / `run_steps(k)` / `status()` across all iterative solvers to support non-blocking `requestAnimationFrame` execution in browsers.

### 2.2 Workspace Reorganization Summary

Reorganized the legacy 22-crate layout into a clean layered DAG (`egraph-core`, `egraph-petgraph`, `egraph-spatial`, `egraph-linalg`, `egraph-neighborhood`, `egraph-layout`, `egraph-clustering`, `egraph-metrics`, `egraph-dataset`, `egraph` facade, `egraph-cli`, `egraph-ffi`, `egraph-python`, `egraph-wasm`), later refined into the 28-crate architecture in the API freeze specification.

### 2.3 Algorithmic & Metric Modernization Summary

- **Neighborhood-Preserving & Diffusion Pipelines**: Pure 1+2-hop CSR with node-wise adaptive perplexity, 2-stage spectral reranked $k$-NN, $\lambda$-rescaling, row-normalized symmetrization, regularized Chebyshev DoG + JL Varadhan landmarks, 3-tier sparse barrier SGD, `GuMap` 1+2-hop priority CSR, and 2D `StaticKdTree` spatial intruder refinement.
- **Unified Force, Embedding & Overlap Solvers**: `ibFFT` ($p=1$ + `G_dual` non-periodic convolution), `t-FDP`, `SNAP-tFDP`, `ibUMAP`, `PaCMAP-Graph`, `ForceAtlas2`, `Yifan Hu`, `PRISM` ($O(N \log N)$ Delaunay + bounded CG), replacing legacy $O(N^2)$ `overwrap-removal` and fixing `bfs` OOB panics and `KamadaKawai` `det == 0` loops.
- **Quality Metrics**: Closed-form optimal `Scale-Normalized Stress (SNS)` and $O(kN)$ sampled `SNS`, Bentley–Ottmann sweep-line crossings, `StaticKdTree` `NP1`/`NP2`/Gabriel/`dRNG`/`dGG`, and `PRISM` distortion with selective evaluation.

---

## 3. PyPI (`egraph`) Packaging & Distribution

- Adopted maturin hybrid layout (`crates/python/python/egraph/`) with `abi3-py310`, `requires-python = ">=3.10"`, mandatory `numpy >= 1.26`, optional `interop`/`viz`/`docs` extras, GIL release via `py.detach`, `.pyi` stubs verified by `stubtest`/`mypy --strict`, and PyPI OIDC Trusted Publishing (`pypi-release` environment).

---

## 4. npm (`egraph`) ESM & Zero-Copy WASM Design

- Replaced 4 duplicate `.wasm` bundles (`dist/bundler`, `dist/no-modules`, `dist/nodejs`, `dist/web`) and Rollup UMD builds with a single pure-ESM `.wasm` binary shared across browsers (`pkg/index.js`) and Node.js 18+ (`pkg/egraph_wasm.node.js`), optimized with `wasm-opt -Oz`.
- Exposed `memory.grow`-safe linear-memory `Float32Array` views (`coordsView()`) and `runProgressive()` for 10 ms-budget `requestAnimationFrame` rendering, publishing via npm OIDC Trusted Publishing (`npm-release` environment, `--tag next` for prereleases).

---

## 5. Phased Milestones (Step 0 / M0–M6)

```mermaid
flowchart LR
    S0["Step 0: Baseline branch merge"] --> M0["M0: Workspace, core/ffi, CI"]
    M0 --> M1["M1: spatial & metrics"]
    M1 --> M2["M2: linalg & neighborhood"]
    M2 --> M3["M3: layout core & clustering"]
    M3 --> M4["M4: Unified force, multilevel & bundling"]
    M4 --> M5["M5: Facade, 3-target parity, docs & demos"]
    M5 --> M6["M6: Full regression & v6.0.0-alpha.4 release"]
```

- **M0**: `edition = "2024"`, `egraph-core`/`egraph-ffi`, `abi3-py310`, pure-ESM WASM skeleton, `ci.yml`/`release.yml`.
- **M1**: `egraph-spatial` (`IbFft2d`, `FitField2d`, `ArenaQuadtree2d`, `StaticKdTree`, `SweepLineCrossings`) + `egraph-metrics` (`SNS`, crossings, `NP1`/`NP2`).
- **M2**: `egraph-linalg` (3-vector `ChebyshevWorkspace`, `SubspaceEigen`, normalized `PivotMds`, Koren spectral, `MaxMinSp`, `DijkstraWorkspace`) + `egraph-neighborhood`.
- **M3**: `TsNetSolver`, `SgdSolver` (with 3-tier sparse barrier & manifold support), `GuMapSolver`, `SpatialIntruderRefiner`, `StressMajorization`, `KamadaKawai`, `egraph-clustering`.
- **M4**: `t-FDP`, `ibUMAP`, `SNAP-tFDP`, `PaCMAP-Graph`, `ForceAtlas2`, `Yifan Hu`, `PRISM`, `SeparationConstraint`, `Layering`, `Fdeb`.
- **M5**: `egraph` facade, `egraph-cli`, `egraph.interop`, `.pyi`/`.d.ts`, `runProgressive`, Sphinx docs, TypeDoc, browser demos.
- **M6**: Large-scale regression verification (including 4M-node `SNAP-tFDP` memory profiling), cross-target parity, clean-environment wheel/npm smoke tests, and OIDC publication.

---

## 6. GitHub Actions CI/CD Design

- **`.github/workflows/ci.yml`**: `rust-core` (`fmt`, `clippy -D warnings`, `test`, single-thread & `cargo tree` dependency checks), 3-OS `python-matrix` (`maturin`, `pytest`, `mypy --strict`, `stubtest`, Sphinx `doctest`), `wasm-pipeline` (`wasm32` check, `wasm-pack test --node`, Playwright smoke, Vite demo build), and `docs-check`.
- **`.github/workflows/release.yml`**: Triggered on `v6.*` tags (`verify-tag-and-version`, `build-wheels`, `build-sdist`, `build-wasm`, `publish-pypi`, `publish-npm`, `github-release`) using GitHub Environments (`pypi-release`, `npm-release`) and OIDC.

---

## 7. Documentation, Demo & Migration Deliverables

- Consolidated Sphinx Docs configuration under `crates/python/netlify.toml` with live `doctest` CI enforcement.
- Migrated browser interactive demos to pure ESM `coordsView()` + `runProgressive` (`rAF`).
- Generated TypeDoc TypeScript API documentation from `pkg/index.d.ts`.
- Authored `docs/MIGRATION_V6.md` covering `Graph` → `CsrGraph`, `OverwrapRemoval` → `PrismOverlapRemoval`, `TsNet*` → `TsNetSolver`, `stress` → `SNS`, and WASM ESM migration.

---

## 8. Release Checklist & Rollback Policy

- **Never force-push or move published Git tags (`v6.*`)**, and never overwrite published PyPI/npm versions.
- If a critical regression is discovered post-release, yank the PyPI prerelease or update/deprecate the npm `next` tag, fix on `master`, verify all CI gates, and publish the next sequential tag.

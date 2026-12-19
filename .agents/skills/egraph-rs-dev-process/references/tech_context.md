# Technical Context: `egraph-rs`

This reference document outlines the technical environment, folder architecture, toolchain, and constraints for `egraph-rs` (active spec: `docs/V6_API_FREEZE_SPEC.md`, archived roadmap: `docs/archive/V6_RELEASE_PLAN.md`).

## Technologies Used

### Core Technologies
- **Rust (`edition = "2024"` workspace-wide)**: Primary implementation language.
- **Cargo + `sccache` + `cargo-nextest`**: Dependency management, cached parallel compilation across worktrees, and fast test runner.
- **PyO3 + `maturin` + `uv` (Python `>=3.10`, `abi3-py310`)**: Isolated per-worktree `.venv` Python bindings with `numpy`, `scipy`, `pytest`, `mypy`, `ruff`.
- **WebAssembly (`wasm32-unknown-unknown`, `wasm-bindgen`, `wasm-pack`, `binaryen`/`wasm-opt`) + Node.js / ESM**: Browser and Node.js WASM integration targeting a single-binary ESM bundle.

### Key Directories
- `crates/` — 28 workspace crates (`24` publishable + `4` `publish = false`: `egraph-ffi`, `egraph-python`, `egraph-wasm`, `egraph-cli`).
- `scripts/` — Worktree, venv, invariant-check, tiered verification (`verify.sh`, `verify_helpers.py`), and cross-target parity harness (`parity_harness.py`, `parity/*.py` 38 modules) scripts.
- `docs/` — API freeze spec, migration guide, and archived plans (`docs/V6_API_FREEZE_SPEC.md`, `docs/MIGRATION_V6.md`, `docs/archive/`).
- `examples/web/` — JavaScript/ESM Vite interactive examples and datasets (`examples/web/dataset/`).
- `.agents/` — Workspace knowledge index (`AGENTS.md`) and agent skills (`skills/*`).

## Hard Architectural Constraints

1. **Strictly Single-Threaded Plain CPU Execution**:
   - No `rayon`, no `std::thread`, no Web Workers / `SharedArrayBuffer` requirement, no GPU (`CUDA` / `WebGPU` / `wgpu`), and no C/Fortran FFI dependencies in core crates.
   - `ndarray` must use `default-features = false` so `rayon` is never activated transitively.
   - Runtime thread-pool caps (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `RAYON_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`) are enforced by `scripts/verify.sh`.
2. **Equal First-Class Native / Python / WASM Parity**:
   - Deterministic `u64`-seeded RNGs everywhere (`thread_rng` / `from_entropy` forbidden in core `src/`).
   - Cooperative `step()` / `run_steps(k)` execution for non-blocking single-thread browser rendering.
   - Fallible boundary validation (`Result` / `PyValueError` / `JsError` — never panicking or poisoning WASM instances).
   - System dependency guard: `RUST_FONTCONFIG_DLOPEN=1` required when building/testing crates that transitively reference `fontconfig`.

## Open Engineering Backlog (as of `0c007902`)

1. **Portable Pure-Rust Core Invariant (`std::arch = 0`)**:
   - All SIMD, multithreading, and GPU acceleration remain strictly outside `egraph-rs` (in `egraph-next`) behind open core extension traits (`Fft2dEngine`, `R2cFft2dEngine`, `FitFieldEvaluator`, `ScreenedPoissonEvaluator`, `*Repulsion`, `*StepKernels`, `SpatialIntruderBackend`).
2. **Pre-`v6.0.0-rc.6` Readiness (`78d3d7dd..0c007902`)**:
   - Memory/speed optimizations (`8cfb5f93`) and strict coprime `deterministic_stride` (`0c007902`, `33.38% -> 0.00%` hub-graph duplicate elimination) are landed on `master`; the 11-file version bump and PyPI/npm/crates.io release remain gated on explicit user approval.
3. **`v6.1.0` Non-Breaking Promotion Candidates (from `egraph-next` / 2026-12-19 Studies)**:
   - `TwoHopScoringMode::PowerDegreePenalty { alpha, seamless_ht }`, `IbUmap` anti-collapse presets (`b > 1`) + saddle-node diagnostics, `ConformalPreconditionerPolicy::PQNormalized`, `TwinClusterScopePolicy` + Hessian-guided decluttering (after equal-squared-displacement normalization), `bridge_reattach`, `StressMajorizationConfig::min_norm` twin-jitter escape, PivotMDS `Schur-EU_D` + `EVR2` fix, theoretical bound diagnostics (`sns_bounds`/`np_bounds`/`stress_duality`), and opt-in CME core integration.

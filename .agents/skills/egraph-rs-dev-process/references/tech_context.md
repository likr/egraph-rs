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

## Open Engineering Backlog (as of `b644d9a4`)

1. **Symmetric Cross-Architecture SIMD Parity (`x86_64` AVX2+FMA & `wasm32` `simd128`)**:
   - Hand-written SIMD kernels for cache-tiled attraction, 2D coordinate update, and R2C/Smooth FFT binning currently exist only for `aarch64` NEON (`x86_64` and `wasm32` SIMD paths are 0). Mirroring these kernels across `x86_64` AVX2+FMA and `wasm32` `simd128` offers ~2x speedup headroom on `x86_64` hosts (`ostrich`) and browser/Node.js WASM (`web-Stanford`).
2. **CPU 1T Evaluation of `CsrGraph::permute_nodes` (Morton Z-Order)**:
   - While pre-layout Morton reindexing degraded GPU CUDA SELL-32 runtime by `-17%`, its cache-locality impact on strictly single-threaded CPU solvers remains unmeasured and requires isolated paired benchmarks before adoption.
3. **Core Bridge Bottlenecks (from `#9285` §5 Audit)**:
   - Optimize `OrtmannSparseProblem::from_pivots` with L1 tiling and `u64` bitmasking (currently `18–21x` slower 1T vs. external extensions), finalize `apply_block` eigensolver interfaces, and expose `PivotMds` 2D scaling factor $\rho_{2\mathrm{D}}$ cleanly for downstream parallel adapters.
4. **Pre-GA API Polish & Downstream CME Upstreaming**:
   - Sync `docs/V6_API_FREEZE_SPEC.md`, `docs/MIGRATION_V6.md`, and the IEEE PacificVis 2027 VisNotes manuscript (`RN-tsNET`) with the `b644d9a4` pluggable preset/policy removals and additions before locking `v6.0.0` GA; defer `egraph-next-core` CME integration (`CmeField2d`, Cartogram Unfolding, opt-in backend crates) to `v6.1+` / `v7`.

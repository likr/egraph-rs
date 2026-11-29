# `egraph-dataset`

Embedded benchmark datasets and synthetic graph generators for `egraph-rs`.

> **Recommended Entry Point**: `egraph-dataset` is a component crate of **`egraph-rs`**. Most Rust users should install **`egraph-rs`** (`cargo add egraph-rs@6.0.0-beta.5`) and import items via `use egraph::prelude::*;` (or `use egraph::dataset::...;`).

## Overview

Provides strictly single-threaded, pure-Rust CSR loaders for **35 classic and literature benchmark graphs** (covering the complete 20-graph `tsNET` / `DRGraph` core suite, the 7-graph `Fast-tsNET` / `Fast-GUMAP` mesh suite, classic SuiteSparse structural/power-grid networks, SNAP social/collaboration graphs, and Facebook100 `Caltech36`), CSV parsers (`parse_csr_csv`, `parse_unweighted_csr_csv`), catalog metadata (`dataset_catalog`, `dataset_info`, `list_datasets`), name-based lookup (`load_dataset`), and deterministic synthetic graph generators (`generate_sbm_graph`, `generate_layered_dag`, `generate_torus_grid`, `generate_spherical_icosphere`, `generate_spherical_grid`, `generate_hyperbolic_tree`, `generate_weighted_graph`).

## Direct Dependency (Minimal / Advanced Use)

```bash
cargo add egraph-dataset@6.0.0-beta.5
```

## Feature Flags

All embedded benchmark datasets are opt-in (`default = []`):

| Feature | Purpose |
|---|---|
| `embedded` | Enables all 35 embedded CSR benchmark dataset loaders and `load_dataset(name)` |
| **SuiteSparse / Meshes & Power Grids** (`1138_bus`, `3elt`, `EVA`, `USpowerGrid`, `bcsstk09`, `cage8`, `can_96`, `crack`, `dwt_72`, `dwt_419`, `dwt_1005`, `dwt_2680`, `fe_4elt2`, `mesh3e1`, `nasa1824`, `plat1919`, `poli`, `qh882`, `rajat11`, `visbrazil`) | Individual embedded SuiteSparse / classic benchmark loaders (`dataset_*`) |
| **SNAP / Social & Collaboration** (`Caltech36`, `ca-GrQc`, `ca-HepTh`, `email-Eu-core`, `facebook`, `jazz`, `karate`, `lastfm_asia`, `lesmis`, `netscience`, `oflights`) | Individual embedded social, collaboration, and routing benchmark loaders (`dataset_*`) |
| **Canonical Synthetic / Fractal** (`block_2000`, `grid17`, `price_1000`, `sierpinski3d`) | Individual embedded synthetic/fractal benchmark loaders from tsNET, DRGraph, GRIP, and Walshaw (`dataset_*`) |

## Links

- **API Documentation**: [docs.rs/egraph-dataset](https://docs.rs/egraph-dataset)
- **Unified Facade Crate**: [docs.rs/egraph-rs](https://docs.rs/egraph-rs)
- **Source**: [crates/dataset on GitHub](https://github.com/likr/egraph-rs/tree/master/crates/dataset)
- **License**: MIT ([LICENSE](https://github.com/likr/egraph-rs/blob/master/crates/dataset/LICENSE))

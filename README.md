# egraph

A fast, strictly single-threaded pure-CPU graph drawing and layout library for **Native Rust** (`egraph-rs`), **Python** (`abi3-py310`), **WebAssembly/TypeScript** (pure ESM), and the **`egraph` CLI** (`6.0.0-rc.4`).

## Choosing an Algorithm

| Goal | Algorithms |
|---|---|
| **Fast algebraic / spectral initialization** | `PivotMds` (Brandes & Pich, 2007), `ClassicalMds` (Torgerson, 1952), `Hde` (Harel & Koren, 2004), `RdMds` (Onoue, 2026), `KorenSpectral` (Koren, 2005) |
| **Global distance & stress fidelity** | `StressMajorizationSolver` (Gansner et al., 2005), `KamadaKawaiSolver` (Kamada & Kawai, 1989), `MaxentStressSolver` (Gansner et al., 2013), `SgdSolver` (`full`, Zheng et al., 2019; `ortmann_sparse_stress`, Ortmann et al., 2016; `random_pair` and `omega`, Onoue, 2026) |
| **Local neighborhood preservation** | `TsNetSolver` (`pure_2hop`, `rn_tsnet`, `rn_tsnet_fast`, `rn_tsnet_balanced`, `rn_tsnet_drng`, `graph_tsne`, `l_tsnet`; Kruiger et al., 2017; Meidiana et al., 2025), `TFdpSolver` (Zhong et al., 2024), `IbUmapSolver` (Chen et al., 2026), `GuMapSolver` (Meidiana & Hong, 2025), `SnapTFdpSolver` (Chen et al., 2026), `LargeVisSolver` (Tang et al., 2016), `DrGraphSolver` (Zhu et al., 2021), `GraphCneSolver` (Böhm et al., 2022; Böhm et al., 2025) |
| **Force-directed & multilevel** | `ForceAtlas2Solver` (Jacomy et al., 2014), `YifanHuSolver` (Hu, 2005), `FruchtermanReingoldSolver` (Fruchterman & Reingold, 1991), `LinLogSolver` (Noack, 2007), `GemSolver` (Frick et al., 1995), `GripSolver` (Gajer & Kobourov, 2002) |
| **Communities, compound graphs, backbones & DAGs** | `leiden_communities` (Traag et al., 2019), `louvain_communities` (Blondel et al., 2008), `GroupInABoxSolver` (Rodrigues et al., 2011; Chaturvedi et al., 2014), `CoseSolver` (Doğrusöz et al., 2009), `FcoseSolver` + `FcoseDraftGenerator` (Balcı & Doğrusöz, 2022), `BackboneSolver` (Nocaj et al., 2015), `SelLayoutSolver` (Xue et al., 2025), `ClusterRefineSolver` (Cai et al., 2024), DAG layering & VPSC |
| **Post-processing & edge routing** | `PrismOverlapRemoval` (Gansner & Hu, 2010), `GTreeOverlapRemoval` (Nachmanson et al., 2016), `ForbidOverlapRemoval` (Giovannangeli et al., 2023), `PfsPrimeOverlapRemoval` (Hayashi et al., 1998), `EdgePolylines` + `FdebSolver` (Holten & van Wijk, 2009) |
| **3D, $N$-D & non-Euclidean spaces** | `Layout3d` + `ArenaOctree3d`, `LayoutNd`, `ManifoldLayout2d` (Poincaré disk, Lorentz hyperboloid, sphere $S^2$, flat 2D torus) |
| **Layout quality evaluation** | `evaluate_metrics` -> `MetricReport` (`SNS`, `geodesic_distortion`, `NP1`/`NP2` with separate `np_num_samples`, crossings, `S_RNG`/`S_GG`, `dGG`/`dRNG`, `dcGG`/`dcRNG`, `DSC`, `Silhouette`, `NOR`, `Sprawlter-NN`) |

## Core Architecture (v6)

- **Zero-Copy CSR & SoA Buffers**: `Graph` (`u32` topology + optional `f64`/`f32` edge weights), `Layout2d`, `Layout3d`, `LayoutNd`, `ManifoldLayout2d`, and `EdgePolylines`.
- **Strictly Single-Threaded & Deterministic**: Pure CPU Rust with explicit `seed=42` defaults, zero `rayon` / `std::thread` / Web Workers / `SharedArrayBuffer`, and cooperative `step()` / `run_steps()` / `run()` execution.
- **Typed Enums & Ecosystem Interop**: Native typed enum selectors across Rust, Python, and TypeScript, structured error hierarchies, and `egraph.interop` conversions for SciPy CSR, NetworkX, and python-igraph.
- **Complete Literature Attribution**: See [docs/PAPER_MAPPING.md](docs/PAPER_MAPPING.md) for the one-implementation, one-paper correspondence table and [docs/UNIMPLEMENTED_PAPERS.md](docs/UNIMPLEMENTED_PAPERS.md) for major graph-drawing literature not yet implemented.

## Quick Start (Rust / crates.io)

**Package: `egraph-rs` (`6.0.0-rc.4`, library crate `egraph`)**

```bash
cargo add egraph-rs@6.0.0-rc.4
```

```rust
use egraph::prelude::*;

fn main() -> Result<(), CoreError> {
    let graph = Graph::<f64>::from_unweighted_edges(
        6,
        &[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)],
        false,
        false,
    )?;

    let mut layout: Layout2d<f64> = PivotMds::<Layout2d<f64>>::from_config(
        &graph,
        PivotMdsConfig::new().with_num_pivots(6).with_seed(42),
    )
    .generate()?;

    TFdpSolver::<Layout2d<f64>>::new(
        &graph,
        TFdpConfig::new().with_alpha(0.1).with_iterations(200).with_seed(42),
    )?
    .run(&mut layout)?;

    let report = evaluate_metrics(
        &graph,
        &layout,
        &[
            MetricTarget::ScaleNormalizedStress,
            MetricTarget::NeighborhoodPreservation2Hop,
            MetricTarget::CrossingNumber,
        ],
        &MetricConfig::default(),
    )?;
    println!("SNS={:?}, NP2={:?}", report.scale_normalized_stress, report.neighborhood_preservation_2hop);
    Ok(())
}
```

See [crates/egraph/README.md](crates/egraph/README.md) for Rust feature flags and `Layout3d` / `EdgePolylines` examples.

## Quick Start (Python)

**Version: `6.0.0-rc.4` (`6.0.0rc4`)**

```bash
pip install --pre "egraph[interop,viz]==6.0.0rc4"
```

```python
import numpy as np
import egraph as eg
from egraph.interop import to_igraph, to_networkx

# Build a Graph from CSR arrays (or from_edges / load_dataset / egraph.interop)
indptr = np.array([0, 2, 4, 6, 8, 10, 12], dtype=np.uint32)
indices = np.array([1, 5, 0, 2, 1, 3, 2, 4, 3, 5, 4, 0], dtype=np.uint32)
graph = eg.Graph.from_csr(indptr, indices)

# Initialize with PivotMDS and optimize with bounded Student-t FDP (Zhong et al., 2024)
layout = eg.PivotMds(graph, num_pivots=6, seed=42).generate()
solver = eg.TFdpSolver(
    graph,
    alpha=0.1,
    backend=eg.FieldRepulsionBackend.Auto,
    iterations=200,
    seed=42,
)
solver.run(layout)

# Zero-copy NumPy view (shape: (6, 2))
coords = layout.coords(copy=False)

# Selective MetricReport evaluation using typed MetricTarget enums
report = eg.evaluate_metrics(
    graph,
    layout,
    [
        eg.MetricTarget.ScaleNormalizedStress,
        eg.MetricTarget.NeighborhoodPreservation2Hop,
        eg.MetricTarget.CrossingNumber,
    ],
)
print(report.scale_normalized_stress, report.neighborhood_preservation_2hop, report.crossing_number)

# Convert to NetworkX or python-igraph with attached coordinates
nx_g = to_networkx(graph, layout=layout)
ig_g = to_igraph(graph, layout=layout)
```

For 3D, $N$-D, non-Euclidean manifolds, and edge bundling, specify typed `TargetKind` / `ManifoldKind` enums (or `EdgePolylines` for `FdebSolver`):

```python
layout_3d = eg.Layout3d.init(graph.num_nodes, seed=42)
eg.ForceAtlas2Solver(graph, target=eg.TargetKind.Layout3d, iterations=100, seed=42).run(layout_3d)

lorentz = eg.ManifoldLayout2d.init(eg.ManifoldKind.HyperbolicLorentz, graph.num_nodes, seed=42)
eg.SgdSolver.full(graph, target=eg.TargetKind.Manifold2d, iterations=60, seed=42).run(lorentz)
poincare = lorentz.to_poincare_layout()

polylines = eg.EdgePolylines.straight_line_from_graph(graph, layout)
eg.FdebSolver(polylines, cycles=4, steps_per_cycle=20).run(polylines)
```

See [crates/python/README.md](crates/python/README.md) and the [Python Sphinx Documentation](https://egraph-py-docs.netlify.app/) for full Python usage, and [notebooks/README.md](notebooks/README.md) for interactive Google Colab tutorials.

## Quick Start (WebAssembly / TypeScript)

```bash
npm install egraph
```

```ts
import init, {
  Graph,
  FieldRepulsionBackend,
  MetricTarget,
  PivotMds,
  TFdpSolver,
  evaluateMetrics,
  runProgressive,
} from "egraph";

await init();

const graph = Graph.fromEdgeList(4, new Uint32Array([0, 1, 1, 2, 2, 3, 3, 0]));
const layout = new PivotMds({ numPivots: 4, seed: 42 }).generate(graph);
const solver = new TFdpSolver(graph, {
  alpha: 0.1,
  backend: FieldRepulsionBackend.IbFft,
  iterations: 200,
  seed: 42,
});

await runProgressive(solver, layout, () => {
  const xy = layout.coordsView(); // Zero-copy Float32Array over WASM linear memory
  console.log(xy[0], xy[1]);
}, { frameBudgetMs: 10 });

const report = evaluateMetrics(graph, layout, [
  MetricTarget.ScaleNormalizedStress,
  MetricTarget.NeighborhoodPreservation2Hop,
  MetricTarget.CrossingNumber,
]);
console.log(report.toRecord());
```

See [crates/wasm/README.md](crates/wasm/README.md) for browser, bundler, and Node.js 18+ examples.

## CLI (`egraph-cli`)

Build and invoke the single-threaded CLI (`layout`, `metrics`, `cluster`, `bench`):

```bash
cargo run --release -p egraph-cli -- layout --dataset karate --method tfdp --output layout.json
cargo run --release -p egraph-cli -- layout --dataset lesmis --method sgd-full --overlap-removal prism
cargo run --release -p egraph-cli -- layout --dataset karate --method sgd-full --manifold hyperbolic-lorentz
cargo run --release -p egraph-cli -- layout --dataset karate --method fa2 --dims 3
cargo run --release -p egraph-cli -- metrics --dataset karate --layout layout.json --targets sns,np2,crossings
cargo run --release -p egraph-cli -- cluster --dataset karate --method leiden-mod
cargo run --release -p egraph-cli -- bench --dataset 1138_bus --method sgd-ortmann
```

## Workspace Structure (28 Crates)

`egraph-rs` consists of **28 workspace crates**: **24 publishable library crates** (including the `egraph-rs` facade crate exposing `[lib] name = "egraph"`) and **4 non-publishable crates** (`egraph-ffi`, `egraph-cli`, `egraph-python`, `egraph-wasm`):

```text
egraph-rs/
├── crates/
│   ├── core/                    # egraph-core: Graph, GraphBuilder, Layout2d/3d/Nd, ManifoldLayout2d, EdgePolylines, NodeExtents2d, PinMask, DeterministicRng
│   ├── dataset/                 # egraph-dataset: 35 embedded literature benchmark graphs (opt-in `embedded` feature) & synthetic generators
│   ├── spatial-trees/           # egraph-spatial-trees: NearestNeighborIndex/SpatialIndex, StaticKdTree, DynamicKdTree, ArenaOctree3d, Delaunay2d
│   ├── spatial-fft/             # egraph-spatial-fft: FFT & ibFFT frequency-domain spatial kernels
│   ├── spatial-crossings/       # egraph-spatial-crossings: Sweep-line, sealed TorusView, torus, spherical, and hyperbolic crossings
│   ├── linalg/                  # egraph-linalg: LinearOperator, CsrMatrix, Laplacians, DijkstraWorkspace, Chebyshev kernels
│   ├── edge-routing/            # egraph-edge-routing: FdebSolver<L> operating in place on EdgePolylines<L>
│   ├── linalg-amg/              # egraph-linalg-amg: AMG-PCG, effective resistances, resistance curvature flow
│   ├── linalg-mds/              # egraph-linalg-mds: LayoutGenerator structs (ClassicalMds, PivotMds, Hde, RdMds, KorenSpectral)
│   ├── neighborhood/            # egraph-neighborhood: Partial-BFS k-NN, conditional probabilities, fuzzy simplicial sets, row-normalized affinities
│   ├── clustering/              # egraph-clustering: Louvain, Leiden, Spectral, Label Propagation, K-Means++, coarsening
│   ├── layout-sgd/              # egraph-layout-sgd: SgdSolver (Full, RandomPair, Ortmann sparse stress, Omega)
│   ├── layout-embedding/        # egraph-layout-embedding: LargeVisSolver, DrGraphSolver, GraphCneSolver, SnapTFdpSolver
│   ├── layout-neighbor/         # egraph-layout-neighbor: TsNetSolver, GuMapSolver, TFdpSolver, IbUmapSolver with typed repulsion backends
│   ├── layout-stress/           # egraph-layout-stress: StressMajorizationSolver (EuclideanPcg/GeodesicGradient), KamadaKawaiSolver, MaxentStressSolver
│   ├── layout-force/            # egraph-layout-force: ForceAtlas2Solver, YifanHuSolver, LinLogSolver, FruchtermanReingoldSolver, GemSolver
│   ├── layout-constraints/      # egraph-layout-constraints: Layering, VPSC/1D constraints, PRISM/GTree/Forbid, PfsPrime overlap removal
│   ├── layout-multilevel/       # egraph-layout-multilevel: GripSolver, SfcLayout, multilevel placement
│   ├── layout-refine/           # egraph-layout-refine: ClusterRefineSolver and post-layout refinement utilities
│   ├── layout-composite/        # egraph-layout-composite: BackboneSolver, SelLayoutSolver, GroupInABoxSolver, CoseSolver, FcoseSolver, FcoseDraftGenerator
│   ├── metrics-geometry/        # egraph-metrics-geometry: SNS, geodesic distortion, crossings, NP1/NP2, S_RNG/S_GG, dGG/dRNG, dcGG/dcRNG, PRISM distortion
│   ├── metrics-cluster/         # egraph-metrics-cluster: DSC, DC, CDM, SepMe, Silhouette, ARI/AMI, CQ, Sprawlter-NN, NOR
│   ├── metrics/                 # egraph-metrics: MetricReport & selective evaluate_metrics dispatcher
│   ├── egraph/                  # egraph-rs ([lib] name = "egraph"): Public Rust facade crate (re-exporting spatial, edge_routing, linalg, layout, etc.)
│   ├── ffi/                     # egraph-ffi (publish=false): ErrorKind/FfiError & zero-copy InterleavedLayout2d/3d/EdgePolylines ABI helpers
│   ├── cli/                     # egraph-cli (publish=false): `layout`, `metrics`, `cluster`, `bench`
│   ├── python/                  # egraph-python (publish=false): PyO3 `abi3-py310` bindings, `EgraphError` hierarchy, Sphinx docs
│   └── wasm/                    # egraph-wasm (publish=false): `wasm-bindgen` pure ESM bindings, `.code` errors, TypeDoc
├── docs/                        # Paper mapping (PAPER_MAPPING.md), unimplemented literature (UNIMPLEMENTED_PAPERS.md), API freeze spec, migration guide
├── examples/web/                # Browser/Vite demos and datasets
├── notebooks/                   # Interactive Colab tutorial notebooks
└── scripts/                     # Unified verification, invariants, parity, and worktree tooling
```

See [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) for detailed crate descriptions and [docs/MIGRATION_V6.md](docs/MIGRATION_V6.md) for upgrading from v5 or earlier v6 prereleases.

## Development & Verification

Provision the isolated Python environment once (`./scripts/setup_venv.sh` or `make venv-setup`), then use `./scripts/verify.sh` (or `Makefile` targets):

```bash
# Tier 0: Fast crate-level feedback (fmt, clippy -D warnings, nextest, thread scan)
./scripts/verify.sh --fast --crate egraph-layout-neighbor

# Tier 1: Full Rust release matrix, Python (wheel + unittest + mypy --strict + stubtest), and WASM
./scripts/verify.sh --rust
./scripts/verify.sh --python
./scripts/verify.sh --wasm --build-wasm

# Tier 2: Strict single-thread/wasm32/metadata invariants, cross-target parity, and docs
./scripts/check_invariants.sh --mode strict
./scripts/verify.sh --parity
./scripts/verify.sh --docs --build-wasm

# Tier 3: Full integrated sign-off
./scripts/verify.sh --all --build-wasm --docs
```

Equivalent `Makefile` shortcuts include `make verify-fast`, `make verify-all`, `make invariants-strict`, `make parity`, `make python-build`, `make python-test`, `make python-docs`, `make python-doctest`, `make wasm-build`, and `make wasm-test`. See [CONTRIBUTING.md](CONTRIBUTING.md) for engineering invariants and contribution rules.

## Documentation & Resources

- **Paper Correspondence Table**: [docs/PAPER_MAPPING.md](docs/PAPER_MAPPING.md)
- **Major Unimplemented Literature**: [docs/UNIMPLEMENTED_PAPERS.md](docs/UNIMPLEMENTED_PAPERS.md)
- **Python Docs (Sphinx)**: https://egraph-py-docs.netlify.app/
- **Migration Guide (v5 / alpha.9 -> API Freeze / Typed Enums)**: [docs/MIGRATION_V6.md](docs/MIGRATION_V6.md)
- **Interactive Tutorials (Colab)**: [notebooks/README.md](notebooks/README.md)
- **Python Package README**: [crates/python/README.md](crates/python/README.md)
- **WebAssembly Package README**: [crates/wasm/README.md](crates/wasm/README.md)
- **Rust API Docs**: `cargo doc --workspace --no-deps --open`
- **Browser Examples**: `npm --prefix examples/web run dev`

## License

MIT

## Citation

If you use `egraph` in your research, please cite:

```bibtex
@software{egraph,
  title = {egraph: High-Performance Graph Drawing Library},
  author = {Yosuke Onoue},
  year = {2025},
  url = {https://github.com/likr/egraph-rs}
}
```

# egraph - High-Performance Graph Drawing Library

[![Documentation](https://img.shields.io/badge/docs-latest-blue.svg)](https://egraph-py-docs.netlify.app/)
[![Python Version](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Version: 6.0.0-beta.3**

**egraph** is a fast, strictly single-threaded graph drawing and layout library for Python powered by pure CPU Rust (`abi3-py310`). It provides zero-copy Compressed Sparse Row (`CsrGraph`) and Structure-of-Arrays (`Layout2d`, `Layout3d`, `LayoutNd`, `ManifoldLayout2d`, `EdgePolylines`) bindings, deterministic seeded execution (`seed=42` default), structured `EgraphError` exceptions, native Rust-backed enum classes (`TargetKind`, `Dtype`, `ManifoldKind`, `TsNetBackend`, `MetricTarget`, etc.), and neighborhood-preserving, force-directed, 3D/$N$-dimensional, and non-Euclidean layouts.

## Key Features

- **Zero-Copy CSR & SoA Buffers**: `CsrGraph.from_csr`, `CsrGraph.from_edges` (with `weight_dtype=Dtype.Float64 | Dtype.Float32` or NumPy `np.float64` / `np.float32`, `__len__`, `edges()`, `has_edge()`, `edge_weight()`, `is_connected()`), `Layout2d`, `Layout3d` (zero-copy `(N, 3)` NumPy views), `LayoutNd` (`.dims`), `ManifoldLayout2d`, and UAF-safe `EdgePolylines`.
- **3D & $N$-Dimensional Engine**: `Layout3d` (`target=TargetKind.Layout3d` with `ArenaOctree3d` Barnes–Hut), `LayoutNd` (`target=TargetKind.LayoutNd`, `DynamicKdTree`), and explicit `target`-selected solvers (`SgdSolver`, `Sgd2Solver`, `PacmapGraphSolver`, `TsNetSolver`, `GuMapSolver`, `StressMajorizationSolver`, `KamadaKawaiSolver`, `MaxentStressSolver`, `FruchtermanReingoldSolver`, `LinLogSolver`, `ForceAtlas2Solver`, `YifanHuSolver`, `TFdpSolver`, `LargeVisSolver`, `DrGraphSolver`, `GraphCneSolver`, `SnapTFdpSolver`, plus `FdebSolver` on `EdgePolylines`) with $N$-D evaluation metrics.
- **Non-Euclidean Manifold Engine**: `ManifoldLayout2d` across `ManifoldKind.HyperbolicPoincare` (Poincaré disk), `ManifoldKind.HyperbolicLorentz` (Lorentz hyperboloid + `to_poincare_layout()`), `ManifoldKind.Spherical` ($S^2$), and `ManifoldKind.Torus2d` ($T^2$ with `torus_spectral_phase_init`, `torus_auto_pan`, `torus_edge_segments`, `torus_layout_edge_segments`), physical `ManifoldMetric` (`scale`, `aspect`, `set_scale`, `set_torus_extents`, `rescale_geodesic`), `target=TargetKind.Manifold2d` solvers, `geodesic_distortion`, and hyperbolic/spherical/torus geodesic crossings.
- **Ecosystem Interop (`egraph.interop`)**: Direct conversion helpers `from_scipy_csr`, `to_scipy_csr`, `from_networkx`, `to_networkx(layout=...)`, `from_igraph`, and `to_igraph(layout=...)` supporting `Layout2d`, `Layout3d`, `LayoutNd`, and `ManifoldLayout2d`.
- **Published Layout, Multilevel & Edge-Bundling Models**: `SgdSolver` (`full`, `random_pair`, `ortmann_sparse_stress`, `omega`), `StressMajorizationSolver`, `KamadaKawaiSolver`, `MaxentStressSolver`, `TsNetSolver` (`from_knn`, `from_probabilities`, `from_probabilities_with_stages`, `from_graph_partial_bfs` with `TsNetBackend`), `TFdpSolver` (`FieldRepulsionBackend.IbFft`), `IbUmapSolver` (`from_knn`, `from_fuzzy_set`), `GuMapSolver` (`from_knn`, `from_fuzzy_set`, `partial_bfs_knn`), `SnapTFdpSolver`, `LargeVisSolver`, `DrGraphSolver`, `GraphCneSolver`, `ForceAtlas2Solver`, `YifanHuSolver`, `LinLogSolver`, `FruchtermanReingoldSolver`, `GemSolver`, `GripSolver`, `SelLayoutSolver`, `BackboneSolver`, `GroupInABoxSolver`, `ClusterRefineSolver`, `LayoutGenerator` structs (`ClassicalMds`, `PivotMds`, `Hde`, `RdMds`, `KorenSpectral`, `SfcLayout`), and `EdgePolylines` + `FdebSolver(polylines)` (`step(polylines)` / `run(polylines)`).
- **Advanced & Experimental Extensions**: `egraph-rs` also includes `TsNetSolver.pure_2hop`, `TsNetSolver.from_graph_row_normalized`, `SgdSolver.sparse_barrier_dog`, `GuMapSolver.from_graph_dog`, `Sgd2Solver`, `PacmapGraphSolver`, `SpatialIntruderRefiner`, `ScreenedPoissonField2d` / `ScreenedPoissonRefiner`, `TwinDeclutterer`, `CoarseBackbone`, and `ChebyshevDogKernel`. See [PAPER_MAPPING.md](https://github.com/likr/egraph-rs/blob/master/docs/PAPER_MAPPING.md) for literature attribution.
- **Overlap Removal & Constraints**: $O(N \log N)$ Delaunay `PrismOverlapRemoval`, `GTreeOverlapRemoval`, `ForbidOverlapRemoval` (default `ForbidVariant.SparseForbid`), `PfsPrimeOverlapRemoval`, `transitive_reduction`, `SeparationConstraint` 1D/2D projection, and DAG layering (`cycle_edges`, `remove_cycles`, `assign_layers`, `generate_layered_constraints`).
- **Structured `EgraphError` Hierarchy & Typed Enums**: `EgraphError(ValueError)` with 9 typed subclasses (`InvalidInputError`, `DimensionMismatchError`, `IndexOutOfBoundsError(EgraphError, IndexError)`, `InvalidCsrError`, `NonFiniteValueError`, `UnsupportedOperationError`, `NumericalBreakdownError`, `BackendUnavailableError`, `DeviceLimitExceededError`), 34 native enum classes (`TargetKind`, `Dtype`, `ManifoldKind`, `TsNetBackend`, `MetricTarget`, etc.), keyword-only `*` hyperparameters, `.pyi` `Protocol`/`TypedDict` stubs (`LayoutStorage`, `IterativeSolver`, `LayoutGenerator`, `LayoutTransform`), and frozen Result classes.
- **Community Detection & Coarsening (5 Zero-Copy Result Classes)**: `louvain_communities` (`LouvainResult`), `leiden_communities` (`LeidenResult`), `kmeans_plus_plus` (`KMeansResult`), `label_propagation` (`LabelPropagationResult`), and `spectral_clustering` (`SpectralClusteringResult`), plus `coarsen_graph` and `squarified_treemap`.
- **Selective Quality Metrics (`MetricReport`)**: `evaluate_metrics` returning a `MetricReport` across 2D, $N$-D, and manifold spaces—covering Scale-Normalized Stress (`scale_normalized_stress`), `geodesic_distortion`, sweep-line crossings, spherical/hyperbolic/torus crossings, `NP1`/`NP2`, `prism_distortion`, `layout_degeneracy`, Eades et al. (2017) `S_RNG`/`S_GG` (`drng_preservation`, `dgg_preservation`), `cluster_area_faithfulness`, `landmark_stratified_rta`, `adjusted_patch_nig`, `nor_metrics`, `sprawlter_nn`, and cluster separation baselines.
- **Linear Algebra & Datasets**: `DijkstraWorkspace` (`dijkstra_single_source`, `all_pairs_dijkstra`), `classical_mds`, `pivot_mds`, `hde`, `rd_mds`, `laplacian` / `combinatorial_laplacian` / `symmetric_normalized_laplacian` / `random_walk_laplacian` / `shifted_normalized_laplacian`, `AmgPcgSolver`, `compute_effective_resistances`, `resistance_curvature_flow`, `list_datasets` / `dataset_catalog` / `dataset_info`, and 7 synthetic generators.
- **Strictly Single-Threaded & Deterministic**: Pure CPU Rust with explicit `seed` parameters (`seed=42` default), zero `rayon`, zero `std::thread`, and zero C/Fortran FFI dependencies.

## Installation

### Requirements

- **Python**: `>= 3.10` (`abi3-py310`)
- **Required**: `numpy >= 1.26`
- **Optional extras**:
  - `interop`: `scipy >= 1.11`, `networkx >= 3.0`, `igraph >= 0.11`
  - `viz`: `matplotlib >= 3.7`, `networkx >= 3.0`
  - `docs`: `sphinx >= 8.0`, `sphinx-rtd-theme >= 2.0`

### Installing from PyPI (Pre-release)

```bash
pip install --pre "egraph==6.0.0b3"
# With SciPy/NetworkX/igraph/matplotlib support:
pip install --pre "egraph[interop,viz]==6.0.0b3"
```

### Building from Source

```bash
git clone https://github.com/likr/egraph-rs.git
cd egraph-rs/crates/python
pip install "maturin>=1.7,<2.0" "numpy>=1.26"
maturin develop --release
```

## Quick Start

### 1. CSR Construction, `TFdpSolver` (Zhong et al., 2023), and `MetricReport`

```python
import numpy as np
import egraph as eg

# Build an undirected cycle graph (0 - 1 - 2 - 3 - 4 - 5 - 0) via CSR arrays
indptr = np.array([0, 2, 4, 6, 8, 10, 12], dtype=np.uint32)
indices = np.array([1, 5, 0, 2, 1, 3, 2, 4, 3, 5, 4, 0], dtype=np.uint32)
graph = eg.CsrGraph.from_csr(indptr, indices)

# Initialize layout with PivotMDS and optimize with bounded Student-t FDP
layout = eg.PivotMds(graph, num_pivots=6, seed=42).generate()
solver = eg.TFdpSolver(
    graph,
    backend=eg.FieldRepulsionBackend.Auto,
    iterations=200,
    seed=42,
)
solver.run(layout)

# Zero-copy NumPy view (shape: (N, 2))
coords = layout.coords(copy=False)
print("Coordinates shape:", coords.shape)

# Evaluate Scale-Normalized Stress (SNS), 2-hop NP2, and crossings -> MetricReport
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
```

### 2. SciPy CSR, NetworkX & igraph Interoperability (`egraph.interop`)

```python
import networkx as nx
import scipy.sparse as sp
import egraph as eg
from egraph.interop import from_networkx, from_scipy_csr, to_igraph, to_networkx

# From NetworkX
nx_graph = nx.karate_club_graph()
g_nx, _nodes = from_networkx(nx_graph)

# From SciPy CSR matrix
adj_csr = nx.to_scipy_sparse_array(nx_graph, format="csr", dtype=float)
g_sp = from_scipy_csr(sp.csr_matrix(adj_csr))

layout = eg.PivotMds(g_sp, num_pivots=16, seed=42).generate()
eg.SgdSolver.full(g_sp, iterations=60, seed=42).run(layout)
print(
    eg.evaluate_metrics(
        g_sp,
        layout,
        [eg.MetricTarget.ScaleNormalizedStress, eg.MetricTarget.NeighborhoodPreservation2Hop],
    ).to_dict()
)

# Export back to NetworkX or python-igraph with coordinates attached
nx_out = to_networkx(g_sp, layout=layout)
ig_out = to_igraph(g_sp, layout=layout)
```

### 3. `Layout3d`, `EdgePolylines`, Non-Euclidean Manifolds & `EgraphError`

```python
import numpy as np
import egraph as eg

edges = [(i, (i + 1) % 12) for i in range(12)] + [(0, 6), (3, 9)]
graph = eg.CsrGraph.from_edges(12, edges)

# 2D stress layout + PRISM overlap removal
layout_2d = eg.PivotMds(graph, num_pivots=8, seed=42).generate()
eg.SgdSolver.full(graph, iterations=60, seed=42).run(layout_2d)
radii = np.full(graph.num_nodes, 0.15, dtype=np.float64)
eg.PrismOverlapRemoval.from_radii(radii, max_iterations=50, seed=42).run(layout_2d)

# 3D Layout3d optimization (explicit target=TargetKind.Layout3d + Barnes-Hut)
layout_3d = eg.Layout3d.init(graph.num_nodes, seed=42)
eg.ForceAtlas2Solver(graph, target=eg.TargetKind.Layout3d, iterations=100, seed=42).run(layout_3d)

# Edge bundling via EdgePolylines + FdebSolver
polylines = eg.EdgePolylines.straight_line_from_graph(graph, layout_2d)
eg.FdebSolver(polylines, cycles=3, steps_per_cycle=20).run(polylines)
print("Bundled control points:", polylines.points(copy=False).shape)

# Non-Euclidean Lorentz hyperboloid -> Poincaré disk projection
lorentz = eg.ManifoldLayout2d.init(eg.ManifoldKind.HyperbolicLorentz, graph.num_nodes, seed=42)
eg.SgdSolver.full(graph, target=eg.TargetKind.Manifold2d, iterations=60, seed=42).run(lorentz)
poincare = lorentz.to_poincare_layout()
print("Geodesic distortion:", eg.geodesic_distortion(graph, poincare))

# Fail-fast typed error handling
try:
    eg.TsNetSolver.from_graph_partial_bfs(
        graph,
        k=4,
        target=eg.TargetKind.Layout3d,
        backend=eg.TsNetBackend.FitFft,
    )
except eg.UnsupportedOperationError as exc:
    print("Rejected incompatible (target, backend):", exc)
```

## Migration & Literature Attribution

See [docs/MIGRATION_V6.md](https://github.com/likr/egraph-rs/blob/master/docs/MIGRATION_V6.md) for upgrading from v5, earlier v6 prereleases, and string-based modes to typed enums, and [docs/PAPER_MAPPING.md](https://github.com/likr/egraph-rs/blob/master/docs/PAPER_MAPPING.md) for the complete algorithm-to-literature mapping table.

## Documentation & Development

Full documentation is available at **https://egraph-py-docs.netlify.app/**, and interactive Google Colab tutorials live under [notebooks/README.md](https://github.com/likr/egraph-rs/blob/master/notebooks/README.md).

```bash
# Run Python unit tests, mypy --strict, and stubtest from repo root
./scripts/verify.sh --python

# Build Sphinx HTML and doctests locally
python -m sphinx -b html crates/python/docs/source crates/python/docs/_build/html
python -m sphinx -b doctest crates/python/docs/source crates/python/docs/_build/doctest
```

## License

This project is licensed under the MIT License - see the [LICENSE](https://github.com/likr/egraph-rs/blob/master/LICENSE) file for details.

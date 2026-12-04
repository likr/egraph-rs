# egraph

Fast, strictly single-threaded graph drawing and layout library implemented in pure Rust and WebAssembly (`wasm-bindgen`), distributed as a pure ESM package sharing a single `.wasm` binary across browsers, bundlers, and Node.js 18+.

## Install

```bash
npm install egraph
```

## Architecture Highlights (v6)

- **Pure ESM & Single `.wasm`**: Modern `"exports"` entrypoints for browsers/bundlers (`./pkg/index.js`) and Node.js 18+ (`./pkg/egraph_wasm.node.js`), sharing a single `wasm-opt -Oz` optimized `.wasm` binary.
- **Strictly Single-Threaded**: Pure CPU Rust with deterministic seeded execution (`seed = 42` default), zero `rayon`, zero `std::thread`, zero Web Workers, and zero `SharedArrayBuffer`.
- **Zero-Copy Linear Memory Views**: `coordsView()` on `Layout2d`, `Layout3d`, `LayoutNd`, and `ManifoldLayout2d` (plus `edgeOffsetsView()` / `pointsView()` on `EdgePolylines`, `labelsView()` on all 5 clustering result classes, and `centroidsView()` on `KMeansResult`) returns a cached typed-array view directly over WebAssembly linear memory and automatically refreshes if `memory.grow` detaches the `ArrayBuffer`.
- **Target-Checked Cooperative Execution & TS Contracts**: TypeScript interfaces (`LayoutStorage`, `IterativeSolver`, `LayoutGenerator`, `LayoutTransform`), typed `#[wasm_bindgen]` enums (`TargetKind`, `WeightDtype`, `ManifoldKind`, `TsNetBackend`, `EntropyKernel`, `FieldRepulsionBackend`, `ForceBackend`, `MetricTarget`, `SolverStatus`, etc.), `step(layout)`, `runSteps(layout, k)`, `run(layout)`, and `runProgressive(solver, layout, onFrame, options?)`.
- **Strict `camelCase`, `BigInt` Seeds, `.code` Errors & `f32` CSR**: `number | bigint` 64-bit seeds, structured `Error` `.code` (`EgraphErrorCode`), and strict `WeightDtype.Float32` validation on `Graph`.
- **Comprehensive Layout, 3D & Non-Euclidean Engines**: `SgdSolver` (`full`, `randomPair`, `ortmannSparseStress`, `omega`), `StressMajorizationSolver`, `KamadaKawaiSolver`, `MaxentStressSolver`, `TsNetSolver` (`fromKnn`, `fromProbabilities`, `fromProbabilitiesWithStages`, `fromGraphPartialBfs`, `pure2Hop`, `fromGraphRowNormalized`, `rnTsnet`, `rnTsnetFast`, `graphTsne`, `lTsnet`, with `EntropyKernel`, `adaptiveGains`, `kernelCacheTolerance`, `stageTwoHopCaps`, `probabilitiesCsr()`, and `toSparseProbabilities()`), `TFdpSolver`, `IbUmapSolver`, `GuMapSolver`, `SnapTFdpSolver`, `LargeVisSolver`, `DrGraphSolver`, `GraphCneSolver`, `ForceAtlas2Solver`, `YifanHuSolver`, `LinLogSolver`, `FruchtermanReingoldSolver`, `GemSolver`, `GripSolver`, `SelLayoutSolver`, `BackboneSolver`, `GroupInABoxSolver`, `ClusterRefineSolver`, `CoseSolver`, `FcoseSolver`, `FcoseDraftGenerator`, `Layout3d` + `ArenaOctree3d`, `DynamicKdTree`, `EdgePolylines` + `FdebSolver(polylines)`, `ManifoldLayout2d` (`ManifoldKind.HyperbolicLorentz`, `toPoincareLayout`, `metric()` (`ManifoldMetricRecord`), `torusAutoPan`, geodesic crossings), `LayoutGenerator`s (`ClassicalMds`, `PivotMds`, `Hde`, `RdMds`, `KorenSpectral`, `SfcLayout`, `FcoseDraftGenerator`), `PfsPrimeOverlapRemoval`, `perAxisRobustNormalizeLayout2d`, `evaluateMetrics` / `MetricReport` (`toRecord()`, `npNumSamples`, `dGG`/`dRNG` via `degreeGabrielGraphPreservation` / `degreeRelativeNeighborhoodPreservation`, `dcGG`/`dcRNG` via `degreeConstrainedGabrielGraphPreservation` / `degreeConstrainedRelativeNeighborhoodPreservation`), `listDatasets` / synthetic generators, and `DijkstraWorkspace`.

## Quick Start (Browser / Bundler ESM)

```js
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

// Build an undirected CSR graph (0 - 1 - 2 - 3 - 0)
const indptr = new Uint32Array([0, 2, 4, 6, 8]);
const indices = new Uint32Array([1, 3, 0, 2, 1, 3, 2, 0]);
const graph = Graph.fromCsr(indptr, indices);

// Initialize with normalized PivotMDS (f32 Layout2d)
const layout = new PivotMds({ numPivots: 4, seed: 42 }).generate(graph);

// Run t-FDP (Zhong et al., 2024) progressively in requestAnimationFrame
const solver = new TFdpSolver(graph, {
  alpha: 0.1,
  backend: FieldRepulsionBackend.IbFft,
  iterations: 200,
  seed: 42,
});

await runProgressive(
  solver,
  layout,
  ({ iteration, totalIterations }) => {
    const xy = layout.coordsView(); // Zero-copy Float32Array [x0, y0, x1, y1, ...]
    console.log(`frame ${iteration}/${totalIterations}, node0=(${xy[0]}, ${xy[1]})`);
  },
  { frameBudgetMs: 10 },
);

// Selectively evaluate quality metrics -> MetricReport
const report = evaluateMetrics(graph, layout, [
  MetricTarget.ScaleNormalizedStress,
  MetricTarget.NeighborhoodPreservation2Hop,
  MetricTarget.CrossingNumber,
]);
console.log(report.toRecord());
```

## Node.js 18+ ESM

The same `"egraph"` import automatically resolves to the Node ESM loader via `"exports"`:

```js
import init, { Graph, FieldRepulsionBackend, PivotMds, TFdpSolver } from "egraph";

await init();

const graph = Graph.fromEdgeList(4, new Uint32Array([0, 1, 1, 2, 2, 3, 3, 0]));
const layout = new PivotMds({ numPivots: 4, seed: 42 }).generate(graph);
const solver = new TFdpSolver(graph, {
  alpha: 0.1,
  backend: FieldRepulsionBackend.IbFft,
  iterations: 200,
  seed: 42,
});
solver.run(layout);

const xy = layout.coordsView();
console.log(Array.from(xy));
```

## Solver & Engine Examples

### Neighborhood, Force & Embedding Models

```js
import {
  FieldRepulsionBackend,
  ForceAtlas2Solver,
  ForceBackend,
  SgdSolver,
  SnapTFdpSolver,
  TFdpSolver,
  TsNetBackend,
  TsNetSolver,
} from "egraph";

// tsNET from Partial BFS k-NN (Meidiana et al., 2025)
const tsnet = TsNetSolver.fromGraphPartialBfs(graph, {
  k: 4,
  uniformPerplexity: 3.0,
  backend: TsNetBackend.Auto2d,
  seed: 42,
});
tsnet.run(layout);

// t-FDP with ibFFT repulsion (Zhong et al., 2024)
const tfdp = new TFdpSolver(graph, {
  alpha: 0.1,
  backend: FieldRepulsionBackend.IbFft,
  iterations: 200,
  seed: 42,
});
tfdp.run(layout);

// ForceAtlas2 with Barnes–Hut (Jacomy et al., 2014)
const fa2 = new ForceAtlas2Solver(graph, {
  backend: ForceBackend.BarnesHut,
  iterations: 200,
  theta: 0.5,
  seed: 42,
});
fa2.run(layout);

// Full-stress SGD (Zheng et al., 2019) and SNAP-tFDP (Chen et al., 2026)
SgdSolver.full(graph, { iterations: 60, seed: 42 }).run(layout);
new SnapTFdpSolver(graph, { iterations: 100, seed: 42 }).run(layout);
```

### `Layout3d`, `EdgePolylines` (`FdebSolver`), `BigInt` Seeds & Non-Euclidean Manifolds

```js
import {
  ArenaOctree3d,
  EdgePolylines,
  FdebSolver,
  ForceAtlas2Solver,
  ForceBackend,
  Layout3d,
  ManifoldKind,
  ManifoldLayout2d,
  SgdSolver,
  TargetKind,
  TsNetBackend,
  TsNetSolver,
  geodesicDistortion,
  runProgressive,
} from "egraph";

// 3D Layout3d with 64-bit BigInt seed, target: TargetKind.Layout3d, and ArenaOctree3d
const layout3d = Layout3d.init(graph.numNodes(), { seed: 42n });
new ForceAtlas2Solver(graph, {
  target: TargetKind.Layout3d,
  backend: ForceBackend.BarnesHut,
  iterations: 100,
  seed: 42n,
}).run(layout3d);

const octree = new ArenaOctree3d();
octree.build(layout3d);
const repulsion = octree.computeCoulombRepulsion(0.5);

// Edge bundling via EdgePolylines + FdebSolver
const polylines = EdgePolylines.straightLineFromGraph(graph, layout);
const fdeb = new FdebSolver(polylines, { cycles: 3, stepsPerCycle: 15 });
fdeb.run(polylines);
console.log("bundled points:", polylines.edgeOffsetsView().length, polylines.pointsView().length);

// Hyperbolic Lorentz hyperboloid -> Poincaré disk + explicit target: TargetKind.Manifold2d
const lorentz = ManifoldLayout2d.init(ManifoldKind.HyperbolicLorentz, graph.numNodes(), { seed: 42 });
await runProgressive(
  SgdSolver.full(graph, { target: TargetKind.Manifold2d, iterations: 60, seed: 42 }),
  lorentz,
);
const poincare = lorentz.toPoincareLayout();
console.log("geodesicDistortion:", geodesicDistortion(graph, poincare));

// Torus layout + optimal boundary auto-pan (Chen et al., 2020)
const torus = ManifoldLayout2d.init(ManifoldKind.Torus2d, graph.numNodes(), { seed: 42 });
SgdSolver.full(graph, { target: TargetKind.Manifold2d, iterations: 60, seed: 42 }).run(torus);
const panned = torus.torusAutoPan(graph);
console.log(panned.coordsView().length);

// Structured error codes (.code: EgraphErrorCode) on invalid (target, backend) pairs
try {
  TsNetSolver.fromGraphPartialBfs(graph, {
    target: TargetKind.Layout3d,
    backend: TsNetBackend.FitFft,
  });
} catch (err) {
  console.error("Error code:", err.code); // "UnsupportedOperation"
}
```

### Clustering (`labelsView()`), Overlap Removal & Datasets

```js
import {
  Layout2d,
  PrismOverlapRemoval,
  generateSbmGraph,
  leidenCommunities,
  listDatasets,
  prismDistortion,
} from "egraph";

// Synthetic SBM graph ({ ...options }) + zero-copy LeidenResult.labelsView()
const { graph: sbmGraph, labels: groundTruth } = generateSbmGraph(
  new Uint32Array([12, 12]),
  { pIntra: 0.5, pInter: 0.05, seed: 42 },
);
const leiden = leidenCommunities(sbmGraph, { seed: 42 });
const labels = leiden.labelsView();
console.log("datasets:", listDatasets().length, "communities:", leiden.numCommunities, labels.length, groundTruth.length);

// Overlap removal (PRISM)
const original = Layout2d.fromCoords(layout.coordsView());
const radii = new Float32Array(graph.numNodes()).fill(0.25);
const prism = PrismOverlapRemoval.fromRadii(radii, {
  maxIterations: 50,
  padding: 0.05,
  seed: 42,
});
prism.run(layout);

const distortion = prismDistortion(original, layout);
console.log(prism.lastOverlapCount, distortion.sigmaDist, distortion.sigmaDisp);
```

### Linalg, `LayoutGenerator`s & Shortest Paths

```js
import {
  ClassicalMds,
  DijkstraWorkspace,
  LaplacianKind,
  PivotMds,
  TargetKind,
  classicalMds,
  combinatorialLaplacian,
  laplacian,
  pivotMds,
} from "egraph";

const ws = new DijkstraWorkspace(graph.numNodes());
const dists = ws.dijkstraFrom(graph, 0);
const mdsNd = classicalMds(graph, 3);
const mds3d = new ClassicalMds({ target: TargetKind.Layout3d }).generate(graph);
const mds2d = new PivotMds({ numPivots: 4, seed: 42 }).generate(graph);
const mds2dFn = pivotMds(graph, { numPivots: 4, seed: 42 });
const lap = combinatorialLaplacian(graph);
const normLap = laplacian(graph, LaplacianKind.SymmetricNormalized);
console.log(dists.length, mdsNd.dims, mds3d.len(), mds2d.numNodes, mds2dFn.numNodes, lap.nnz, normLap.nnz);
```

## Migration & Literature Attribution

See [docs/MIGRATION_V6.md](https://github.com/likr/egraph-rs/blob/master/docs/MIGRATION_V6.md) for upgrading from v5, earlier v6 prereleases, and string-based modes to typed enums, [docs/PAPER_MAPPING.md](https://github.com/likr/egraph-rs/blob/master/docs/PAPER_MAPPING.md) for the complete algorithm-to-literature mapping table, and [docs/UNIMPLEMENTED_PAPERS.md](https://github.com/likr/egraph-rs/blob/master/docs/UNIMPLEMENTED_PAPERS.md) for major graph-drawing literature not yet implemented.

## License

MIT

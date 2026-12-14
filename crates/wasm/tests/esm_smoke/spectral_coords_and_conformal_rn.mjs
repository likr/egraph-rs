import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { assertJsError, makeCircleCoords, makeGridGraph } from "./helpers.mjs";

export function runSpectralCoordsAndConformalRnSmoke({ eg }) {
  const {
    Layout2d,
    LayoutNd,
    SgdScheduleKind,
    SgdSolver,
    SolverStatus,
    SpectralCoords,
    SpectralCoordsConfig,
    SpectralCoordsReport,
    SpectralFilter,
    TsNetBackend,
    TsNetSolver,
    TsNetStage,
    TwoHopSamplingMode,
    TwoHopScoringMode,
    TwoHopWeightingMode,
    UnifiedMetricAnchor,
    bfsSingleSource,
    graph12hopRowNormalizedProbabilities,
    graph12hopRowNormalizedProbabilitiesWithOptions,
    smallestSymLaplacianEigenpairsAmg,
  } = eg;

  const grid = makeGridGraph(eg, 4, 5);
  const n = grid.numNodes();

  // 1. SpectralFilter, SpectralCoordsConfig, SpectralCoordsReport, SpectralCoords
  const eig = smallestSymLaplacianEigenpairsAmg(grid, {
    nModes: 5,
    tol: 1e-8,
    maxIterations: 80,
    seed: 42,
  });
  const lams = eig.lambdas();

  const fKoren = SpectralFilter.koren();
  const fRes = SpectralFilter.resistance();
  const fBf = SpectralFilter.biharmonicFractional(1.5, 0.2);
  const fDm = SpectralFilter.diffusionMap(2.0);
  assert.equal(fKoren.kind, "koren");
  assert.equal(fRes.kind, "resistance");
  assert.equal(fBf.kind, "biharmonicFractional");
  assert.equal(fBf.alpha, 1.5);
  assert.equal(fBf.cTau, 0.2);
  assert.equal(fDm.kind, "diffusionMap");
  assert.equal(fDm.time, 2.0);

  for (const [filter, expW0] of [
    [fKoren, 1.0],
    [fRes, lams[0] ** -0.5],
    [fBf, (lams[0] ** 1.5 + 0.2 * lams[0]) ** -0.5],
    [fDm, Math.exp(-2.0 * lams[0])],
  ]) {
    const cfg = new SpectralCoordsConfig({
      numModes: 4,
      filter,
      scaleOneHopMedian: true,
    });
    assert.equal(cfg.numModes, 4);
    assert.equal(cfg.scaleOneHopMedian, true);

    const sc = SpectralCoords.fromEigenpairs(eig, { graph: grid, config: cfg });
    assert(sc instanceof SpectralCoords);
    assert.equal(sc.numNodes, n);
    assert.equal(sc.dim, 4);
    const coords = sc.coords;
    assert(coords instanceof Float64Array);
    assert.equal(coords.length, n * 4);

    const rep = sc.report;
    assert(rep instanceof SpectralCoordsReport);
    assert.equal(rep.numNodes, n);
    assert.equal(rep.requestedModes, 4);
    assert.equal(rep.usedModes, 4);
    assert(rep.lambdasUsed instanceof Float64Array);
    assert(rep.filterWeights instanceof Float64Array);
    assert(Math.abs(rep.filterWeights[0] - expW0) < 1e-12);
    assert(rep.rawOneHopMedian !== undefined && rep.rawOneHopMedian > 0);
    assert(Math.abs(rep.appliedScale * rep.rawOneHopMedian - 1.0) < 1e-12);

    const l2 = sc.toLayout2d();
    const lnd = sc.toLayoutNd();
    assert(l2 instanceof Layout2d);
    assert(lnd instanceof LayoutNd);
    assert.equal(l2.numNodes, n);
    assert.equal(lnd.numNodes, n);
    assert.equal(lnd.dims, 4);

    lnd.free();
    l2.free();
    rep.free();
    sc.free();
    cfg.free();
  }

  // Plain-object config + no graph
  const scPlain = SpectralCoords.fromEigenpairs(eig, {
    config: { numModes: 3, filter: { kind: "diffusionMap", time: 1.0 }, applyDegInvSqrt: false },
  });
  assert.equal(scPlain.dim, 3);
  assert.equal(scPlain.report.rawOneHopMedian, undefined);
  assert.equal(scPlain.report.appliedScale, 1.0);
  scPlain.free();

  // Fail-fast SpectralFilter / SpectralCoords errors
  assertJsError(() => SpectralFilter.biharmonicFractional(0.0, 0.2), "bf alpha=0", "InvalidInput");
  assertJsError(() => SpectralFilter.diffusionMap(-1.0), "dm time=-1", "InvalidInput");
  assertJsError(
    () => SpectralCoords.fromEigenpairs(eig, { config: { scaleOneHopMedian: true } }),
    "scaleOneHopMedian without graph",
    "InvalidInput",
  );
  assertJsError(
    () => SpectralCoords.fromEigenpairs(eig, { graph: "not_a_graph" }),
    "SpectralCoords invalid graph",
    "InvalidInput",
  );
  const emptyG = eg.Graph.fromEdgeList(1, new Uint32Array([]));
  const eig1 = smallestSymLaplacianEigenpairsAmg(emptyG, { nModes: 2 });
  const scZero = SpectralCoords.fromEigenpairs(eig1);
  assert.equal(scZero.dim, 0);
  assertJsError(() => scZero.toLayoutNd(), "SpectralCoords dim=0 toLayoutNd", "InvalidInput");
  scZero.free();
  eig1.free();
  emptyG.free();

  fKoren.free();
  fRes.free();
  fBf.free();
  fDm.free();
  eig.free();

  // 2. SgdSolver.fromPairsWithHinges options-object refactor + validation
  const sHinges = SgdSolver.fromPairsWithHinges(2, {
    springSrc: [],
    springTgt: [],
    springDij: [],
    hingeSrc: new Uint32Array([0]),
    hingeTgt: new Uint32Array([1]),
    hingeDij: new Float32Array([2.0]),
    hingeDji: new Float32Array([2.0]),
    hingeWij: new Float32Array([1.0]),
    hingeWji: new Float32Array([1.0]),
    iterations: 5,
    kind: SgdScheduleKind.Constant,
    stepScale: 0.5,
  });
  const lHinge = Layout2d.fromCoords([0, 0, 0.5, 0]);
  sHinges.step(lHinge);
  assert(lHinge.x(1) - lHinge.x(0) > 0.5);
  lHinge.free();
  sHinges.free();
  assertJsError(() => SgdSolver.fromPairsWithHinges(2), "fromPairsWithHinges missing options", "InvalidInput");
  assertJsError(
    () => SgdSolver.fromPairsWithHinges(2, { springSrc: [], springTgt: [], springDij: [] }),
    "fromPairsWithHinges missing hinges",
    "InvalidInput",
  );

  // 3. Plan 2A TwoHopWeightingMode + Plan 1A conformal TsNetSolver.fromGraphRowNormalized*
  const pEmp = graph12hopRowNormalizedProbabilities(grid, {
    w2: 0.5,
    max2hopPerNode: 8,
    twoHopWeighting: TwoHopWeightingMode.EmpiricalRandomWalk,
    seed: 42,
  });
  const pEmpOpts = graph12hopRowNormalizedProbabilitiesWithOptions(grid, {
    w2: 0.5,
    max2hopPerNode: 8,
    twoHopWeighting: TwoHopWeightingMode.EmpiricalRandomWalk,
    seed: 42,
  });
  assert.deepEqual(Array.from(pEmp.values()), Array.from(pEmpOpts.values()));
  pEmpOpts.free();

  assertJsError(
    () =>
      graph12hopRowNormalizedProbabilitiesWithOptions(grid, {
        max2hopPerNode: 8,
        mode: TwoHopSamplingMode.DegreeOrderedHubSuppressed,
        twoHopWeighting: TwoHopWeightingMode.EmpiricalRandomWalk,
      }),
    "EmpiricalRandomWalk + DegreeOrderedHubSuppressed",
    "InvalidInput",
  );

  const pivots = new Uint32Array([0, 4, 10, 15, 19]);
  const pivDists = new Float64Array(pivots.length * n);
  for (let k = 0; k < pivots.length; k += 1) {
    pivDists.set(bfsSingleSource(grid, pivots[k]), k * n);
  }
  const anchor = UnifiedMetricAnchor.fromF64Pivots(n, pivots, pivDists);
  const stages = [new TsNetStage(4, { exaggeration: 2.0, lambdaMetric: 0.25 })];
  const initCoords = makeCircleCoords(n, 1.0);

  const sOpt = TsNetSolver.fromGraphRowNormalizedWithOptions(grid, {
    w2: 0.5,
    max2hopPerNode: 8,
    twoHopScoring: TwoHopScoringMode.UnnormalizedLogDegree,
    twoHopWeighting: TwoHopWeightingMode.EmpiricalRandomWalk,
    metricAnchor: anchor,
    stages,
    backend: TsNetBackend.Exact,
    seed: 42,
  });
  const sConf = TsNetSolver.fromGraphRowNormalizedWithConformal(grid, anchor, {
    w2: 0.5,
    max2hopPerNode: 8,
    twoHopWeighting: TwoHopWeightingMode.EmpiricalRandomWalk,
    stages,
    backend: TsNetBackend.Exact,
    seed: 42,
  });
  const sProb = TsNetSolver.fromProbabilitiesWithConformal(pEmp, stages, null, anchor, {
    backend: TsNetBackend.Exact,
    seed: 42,
  });
  const lOpt = Layout2d.fromCoords(initCoords);
  const lConf = Layout2d.fromCoords(initCoords);
  const lProb = Layout2d.fromCoords(initCoords);
  assert.equal(sOpt.run(lOpt), SolverStatus.Completed);
  assert.equal(sConf.run(lConf), SolverStatus.Completed);
  assert.equal(sProb.run(lProb), SolverStatus.Completed);
  assert.deepEqual(Array.from(lOpt.coordsView()), Array.from(lConf.coordsView()));
  assert.deepEqual(Array.from(lOpt.coordsView()), Array.from(lProb.coordsView()));

  assertJsError(
    () =>
      TsNetSolver.fromGraphRowNormalizedWithConformal(grid, anchor, {
        stages: [new TsNetStage(2, { coercive1hop: 0.5 })],
      }),
    "fromGraphRowNormalizedWithConformal active 1-hop tether rejected",
    "InvalidInput",
  );
  assertJsError(
    () => TsNetSolver.fromGraphRowNormalized(grid, { metricAnchor: "not_an_anchor" }),
    "fromGraphRowNormalized invalid metricAnchor",
    "InvalidInput",
  );

  // 4. UnifiedMetricAnchor.fromHopPivots with Uint8Array (0xff unreachable) and numAnchorPivots <= 16.
  const u8PivDists = new Uint8Array(pivots.length * n);
  u8PivDists.fill(0xff);
  for (let k = 0; k < pivots.length; k += 1) {
    const row = bfsSingleSource(grid, pivots[k]);
    for (let v = 0; v < n; v += 1) {
      if (Number.isFinite(row[v]) && row[v] < 0xff) {
        u8PivDists[k * n + v] = row[v];
      }
    }
  }
  const u8Anchor16 = UnifiedMetricAnchor.fromHopPivots(n, pivots, u8PivDists, {
    numAnchorPivots: 4,
    weighting: { kind: "relativeLongRangeGated", medianFrac: 0.35, power: 1.0 },
  });
  assert.equal(u8Anchor16.numNodes, n);
  assert.equal(u8Anchor16.pivots().length, 4);
  assert.equal(u8Anchor16.pivotDistances().length, 4 * n);
  assert.equal(u8Anchor16.weights().length, 4 * n);
  // Mark one pair unreachable (0xff) and verify distance/weight are 0.
  const u8WithUnreach = new Uint8Array([0, 1, 0xff, 2, 2, 0xff, 1, 0]);
  const aUnreach = UnifiedMetricAnchor.fromHopPivots(4, [0, 3], u8WithUnreach, {
    numAnchorPivots: 2,
  });
  assert.equal(aUnreach.pivotDistances()[2], 0);
  assert.equal(aUnreach.weights()[2], 0);
  assert.equal(aUnreach.pivotDistances()[5], 0);
  assert.equal(aUnreach.weights()[5], 0);
  // Share u8Anchor16 across two conformal solvers without cloning backing data.
  const sSharedA = TsNetSolver.fromGraphRowNormalizedWithConformal(grid, u8Anchor16, {
    w2: 0.5,
    max2hopPerNode: 8,
    stages,
    backend: TsNetBackend.Exact,
    seed: 42,
  });
  const sSharedB = TsNetSolver.fromGraphRowNormalizedWithConformal(grid, u8Anchor16, {
    w2: 0.5,
    max2hopPerNode: 8,
    stages,
    backend: TsNetBackend.Exact,
    seed: 42,
  });
  const lSharedA = Layout2d.fromCoords(initCoords);
  const lSharedB = Layout2d.fromCoords(initCoords);
  assert.equal(sSharedA.run(lSharedA), SolverStatus.Completed);
  assert.equal(sSharedB.run(lSharedB), SolverStatus.Completed);
  assert.deepEqual(Array.from(lSharedA.coordsView()), Array.from(lSharedB.coordsView()));
  lSharedB.free();
  lSharedA.free();
  sSharedB.free();
  sSharedA.free();
  aUnreach.free();
  u8Anchor16.free();

  // Verify index.d.ts cleanliness: norMetricsWithoutGraph & LegacyUnnorm absent; new exports present
  const dtsText = readFileSync(new URL("../../pkg/index.d.ts", import.meta.url), "utf8");
  assert(!dtsText.includes("norMetricsWithoutGraph"));
  assert(!dtsText.includes("LegacyUnnorm"));
  assert(!dtsText.includes("export function _norMetricsWithGraph"));
  assert(!dtsText.includes("export function _norMetricsNoGraph"));
  assert(dtsText.includes("export class SpectralCoords {"));
  assert(dtsText.includes("static fromGraphRowNormalizedWithConformal("));
  assert(dtsText.includes("buildGumap12hopPriorityCsr(numNodes: number, options: Gumap12hopPriorityCsrOptions): KnnGraph;"));
  assert(dtsText.includes("static fromPairsWithHinges(numNodes: number, options: SgdPairsWithHingesOptions): SgdSolver;"));

  lProb.free();
  lConf.free();
  lOpt.free();
  sProb.free();
  sConf.free();
  sOpt.free();
  for (const st of stages) st.free();
  anchor.free();
  pEmp.free();
  grid.free();
}

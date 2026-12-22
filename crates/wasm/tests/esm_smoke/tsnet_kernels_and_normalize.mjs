import assert from "node:assert/strict";
import { assertJsError, makeCircleCoords, makeGridGraph } from "./helpers.mjs";

export function runTsnetKernelsAndNormalizeSmoke({ eg }) {
  const {
    EntropyKernel,
    Graph,
    KernelCompensationPolicy,
    Layout2d,
    Layout3d,
    SolverStatus,
    TargetKind,
    TsNetBackend,
    TsNetSolver,
    TsNetStage,
    perAxisRobustNormalizeLayout2d,
  } = eg;

  const grid = makeGridGraph(eg, 4, 4);
  const init16 = makeCircleCoords(16, 0.5);

  // 1. rnTsnetFast + stageTwoHopCaps + factorized IR accessors
  const hubEdges = [];
  for (let v = 1; v <= 90; v += 1) {
    hubEdges.push(0, v, v, v === 90 ? 1 : v + 1);
  }
  const hub91 = Graph.fromEdgeList(91, new Uint32Array(hubEdges));
  const fast = TsNetSolver.rnTsnetFast(hub91, {
    backend: TsNetBackend.Exact,
    stageIterations: [2, 2, 2],
    stageTwoHopCaps: [4, 4, 32],
    seed: 42,
  });
  assert.equal(fast.totalIterations, 6);
  assert.equal(fast.probabilitiesCsr(), undefined);
  const pCoarse = fast.toStageSparseProbabilities(0);
  const pFine = fast.toStageSparseProbabilities(2);
  const pFull = fast.toSparseProbabilities();
  assert.equal(pFine.nnz, pFull.nnz);
  assert(pCoarse.nnz < pFine.nnz);
  assert.equal(fast.numEdges, 2 * fast.numUndirectedEdges);

  const lFast = Layout2d.fromCoords(makeCircleCoords(91, 0.5));
  assert.equal(fast.run(lFast), SolverStatus.Completed);
  assert(lFast.isAllFinite());

  assertJsError(
    () => TsNetSolver.rnTsnetFast(hub91, { stageIterations: [2, 2, 2], stageTwoHopCaps: [32, 4, 32] }),
    "non-monotonic stageTwoHopCaps",
    "InvalidInput",
  );
  assertJsError(
    () => TsNetSolver.rnTsnetFast(hub91, { stageIterations: [2, 2, 2], stageTwoHopCaps: [4, 16, 32] }),
    "3-level stageTwoHopCaps",
    "InvalidInput",
  );
  assertJsError(
    () => TsNetSolver.rnTsnetFast(hub91, { stageIterations: [2, 2, 2], stageTwoHopCaps: [4, 32] }),
    "mismatched length stageTwoHopCaps",
    "InvalidInput",
  );

  // 2. CSR solver probabilitiesCsr() + TsNetStage momentum/useCoarse2hop
  const pure = TsNetSolver.pure2Hop(grid, { backend: TsNetBackend.Exact, stageIterations: [2, 2, 2] });
  const pureProbs = pure.probabilitiesCsr();
  assert(pureProbs !== undefined);
  assert.equal(pureProbs.nnz, pure.numEdges);
  assert.equal(pure.numEdges, 2 * pure.numUndirectedEdges);

  const st = new TsNetStage(3, { lambdaR: 0.6, momentum: 0.5, useCoarse2hop: true });
  assert.equal(st.momentum, 0.5);
  assert.equal(st.useCoarse2hop, true);
  assertJsError(() => new TsNetStage(3, { momentum: 1.0 }), "TsNetStage momentum=1.0", "InvalidInput");

  // 3. EntropyKernel + adaptiveGains + kernelCacheTolerance + FitFieldStats.kernelCacheHits
  for (const ek of [EntropyKernel.InverseDistanceLinear, EntropyKernel.InverseSquaredSoftened]) {
    const s = TsNetSolver.pure2Hop(grid, {
      backend: TsNetBackend.FitFft,
      stageIterations: [2, 2, 2],
      lambdaRStage3: 0.6,
      adaptiveGains: true,
      entropyKernel: ek,
      seed: 42,
    });
    const l = Layout2d.fromCoords(init16);
    assert.equal(s.run(l), SolverStatus.Completed);
    assert(l.isAllFinite());
    l.free();
    s.free();

    const s3 = TsNetSolver.pure2Hop(grid, {
      target: TargetKind.Layout3d,
      backend: TsNetBackend.BarnesHut,
      stageIterations: [2, 2, 2],
      lambdaRStage3: 0.6,
      entropyKernel: ek,
      seed: 42,
    });
    const l3 = Layout3d.init(16, { seed: 42 });
    assert.equal(s3.run(l3), SolverStatus.Completed);
    assert(l3.isAllFinite());
    l3.free();
    s3.free();
  }

  const sCached = TsNetSolver.rnTsnet(grid, {
    backend: TsNetBackend.FitFft,
    stageIterations: [2, 2, 2],
    lambdaRStage3: 0.6,
    learningRate: 0.01,
    kernelCacheTolerance: 0.005,
    seed: 42,
  });
  const sUncached = TsNetSolver.rnTsnet(grid, {
    backend: TsNetBackend.FitFft,
    stageIterations: [2, 2, 2],
    lambdaRStage3: 0.6,
    learningRate: 0.01,
    kernelCacheTolerance: 0.0,
    seed: 42,
  });
  const lCached = Layout2d.fromCoords(init16);
  const lUncached = Layout2d.fromCoords(init16);
  sCached.run(lCached);
  sUncached.run(lUncached);
  const cachedStats = sCached.lastFftStats();
  const uncachedStats = sUncached.lastFftStats();
  assert(cachedStats && cachedStats.kernelCacheHits > 0);
  assert(uncachedStats && uncachedStats.kernelCacheHits === 0);
  assert(sCached.totalFft2dCalls < sUncached.totalFft2dCalls);

  // 3b. KernelCompensationPolicy (HockneyEastwoodOptimalNonneg)
  const kcOpt = KernelCompensationPolicy.hockneyEastwoodOptimalNonneg(0.75);
  assert.equal(kcOpt.kind, "hockneyEastwoodOptimalNonneg");
  assert.equal(kcOpt.blend, 0.75);
  assertJsError(
    () => KernelCompensationPolicy.hockneyEastwoodOptimalNonneg(1.5),
    "KernelCompensationPolicy invalid blend",
    "InvalidInput",
  );
  const sKc = TsNetSolver.rnTsnet(grid, {
    backend: TsNetBackend.LinearFft,
    stageIterations: [2, 2, 2],
    gridPolicy: { kind: "fixed", nx: 64, ny: 64 },
    kernelCompensation: kcOpt,
    seed: 42,
  });
  assert.equal(sKc.kernelCompensation?.kind, "hockneyEastwoodOptimalNonneg");
  const lKc = Layout2d.fromCoords(init16);
  assert.equal(sKc.run(lKc), SolverStatus.Completed);
  assert(lKc.isAllFinite());
  lKc.free();
  sKc.free();
  kcOpt.free();

  // 4. perAxisRobustNormalizeLayout2d
  const aniso = Layout2d.fromCoords(
    new Float32Array([-1000, -1, -500, -0.5, 0, 0, 500, 0.5, 1000, 1, 1e6, 1e4]),
  );
  perAxisRobustNormalizeLayout2d(aniso, { targetStd: 1.0, quantile: 0.75, seed: 42 });
  assert(aniso.isAllFinite());
  const view = aniso.coordsView();
  assert(Math.abs(view[0]) < 20 && Math.abs(view[1]) < 20);
  assertJsError(
    () => perAxisRobustNormalizeLayout2d(aniso, { quantile: 1.0 }),
    "perAxisRobustNormalizeLayout2d quantile=1.0",
    "InvalidInput",
  );

  aniso.free();
  cachedStats.free();
  uncachedStats.free();
  lCached.free();
  lUncached.free();
  sCached.free();
  sUncached.free();
  st.free();
  pureProbs.free();
  pure.free();
  lFast.free();
  pCoarse.free();
  pFine.free();
  pFull.free();
  fast.free();
  hub91.free();
  grid.free();
}

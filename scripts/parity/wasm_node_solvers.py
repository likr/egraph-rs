"""Node.js ESM parity checks for WASM clustering, manifold, force, overlap, and layering solvers."""

from __future__ import annotations

WASM_NODE_SOLVERS_JS = """
if (typeof mod.TsNetSolver === 'function') {
  const solverSymbols = [
    'CoarsenedGraphResult',
    'GuMapSolver',
    'KMeansResult',
    'KamadaKawaiSolver',
    'LouvainResult',
    'ManifoldLayout2d',
    'SgdSolver',
    'SparseBarrierStats',
    'SpatialIntruderRefiner',
    'SpatialRefinerRoundStats',
    'SpatialRefinerStats',
    'StressMajorizationSolver',
    'TsNetSolver',
    'coarsenGraph',
    'kmeansPlusPlus',
    'labelPropagation',
    'louvainCommunities',
    'projectClusteredLayout',
    'spectralClustering',
  ];
  for (const sym of solverSymbols) {
    assert.equal(typeof indexMod[sym], 'function', `index.js must export ${sym}`);
    assert.equal(typeof mod[sym], 'function', `node entry must export ${sym}`);
  }

  const bbEdges = [];
  for (const off of [0, 6]) {
    for (let i = 0; i < 6; i += 1) {
      for (let j = i + 1; j < 6; j += 1) bbEdges.push(off + i, off + j);
    }
  }
  bbEdges.push(5, 6);
  const bb = CsrGraph.fromEdgeList(12, new Uint32Array(bbEdges));
  const km = mod.kmeansPlusPlus([10, 10, 10.2, 9.8, 9.8, 10.1, -10, -10, -9.9, -10.2, -10.1, -9.8], 6, 2, { k: 2, maxIterations: 100, tol: 1e-4, nInit: 3, seed: 42 });
  assert.deepEqual(Array.from(km.labels()), [0, 0, 0, 1, 1, 1]);
  assert.ok(km.labelsView() instanceof Uint32Array);
  assert.ok(km.centroidsView() instanceof Float64Array);
  const spRes = mod.spectralClustering(bb, { k: 2, maxEigenIterations: 300, eigenTol: 1e-4, kmeansMaxIterations: 100, kmeansTol: 1e-4, seed: 42 });
  assert.deepEqual(Array.from(spRes.labels()), [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]);
  assert.ok(spRes.labelsView() instanceof Uint32Array);
  const lv = mod.louvainCommunities(bb, { maxPasses: 100, resolution: 1.0, minModularityGain: 1e-7, seed: 42 });
  assert.equal(lv.numCommunities, 2);
  assert.ok(lv.labelsView() instanceof Uint32Array);
  const lpaRes = mod.labelPropagation(bb, 100, 42);
  assert.deepEqual(Array.from(lpaRes.labels()), [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]);
  assert.ok(lpaRes.labelsView() instanceof Uint32Array);
  const coarse = mod.coarsenGraph(bb, [100, 100, 100, 100, 100, 100, 999, 999, 999, 999, 999, 999]);
  assert.equal(coarse.numClusters, 2);
  const cl = Layout2d.fromCoords(new Float32Array([-2, 0, 2, 0]));
  const proj = mod.projectClusteredLayout(cl, coarse.nodeToCoarse(), { spreadRadius: 0.2, seed: 42 });
  assert.equal(proj.len(), 12);
  proj.free?.();
  cl.free?.();
  coarse.free?.();
  lpaRes.free?.();
  lv.free?.();
  spRes.free?.();
  km.free?.();

  const g16Edges = [];
  for (let r = 0; r < 4; r += 1) {
    for (let c = 0; c < 4; c += 1) {
      const u = r * 4 + c;
      if (c + 1 < 4) g16Edges.push(u, u + 1);
      if (r + 1 < 4) g16Edges.push(u, u + 4);
    }
  }
  const g16 = CsrGraph.fromEdgeList(16, new Uint32Array(g16Edges));
  const initArr = new Float32Array(32);
  for (let i = 0; i < 16; i += 1) {
    initArr[2 * i] = 0.7 * Math.cos(0.83 * i + 0.15) + 0.11 * i / 16.0;
    initArr[2 * i + 1] = 0.6 * Math.sin(1.13 * i - 0.21) - 0.09 * i / 16.0;
  }

  const tsR = mod.TsNetSolver.pure2Hop(g16, { backend: mod.TsNetBackend.FitFft, stageIterations: [4, 4, 4], seed: 42 });
  const tsS = mod.TsNetSolver.pure2Hop(g16, { backend: mod.TsNetBackend.FitFft, stageIterations: [4, 4, 4], seed: 42 });
  const lR = Layout2d.fromCoords(initArr);
  const lS = Layout2d.fromCoords(initArr);
  assert.equal(tsR.run(lR), mod.SolverStatus.Completed);
  tsS.runSteps(lS, 5);
  while (!tsS.isFinished) tsS.step(lS);
  assert.deepEqual(Array.from(lR.coordsView()), Array.from(lS.coordsView()));
  tsR.free?.();
  tsS.free?.();
  lR.free?.();
  lS.free?.();

  const ml = mod.ManifoldLayout2d.fromCoords(mod.ManifoldKind.Torus2d, new Float32Array([1.2, -0.1, 0.9, 0.2]));
  assert.equal(ml.kind, mod.ManifoldKind.Torus2d);
  ml.projectAll();
  assert.ok(ml.geodesicDistance(0, 1) >= 0);
  ml.free?.();

  const sgdR = mod.SgdSolver.sparseBarrierDog(g16, { degree: 15, numLandmarks: 8, iterations: 8, seed: 42 });
  const sgdL = Layout2d.fromCoords(initArr);
  assert.equal(sgdR.run(sgdL), mod.SolverStatus.Completed);
  assert.ok(sgdL.isAllFinite());
  sgdR.free?.();
  sgdL.free?.();

  const dirG = CsrGraph.fromEdgeList(3, new Uint32Array([0, 1, 1, 2]), null, true, true);
  let threwDir = false;
  try {
    mod.spectralClustering(dirG, { k: 2 });
  } catch (err) {
    assert.ok(!(err instanceof WebAssembly.RuntimeError));
    threwDir = true;
  }
  assert.ok(threwDir, 'spectralClustering must reject directed graphs');
  dirG.free?.();
  g16.free?.();
  bb.free?.();
}

if (typeof mod.TFdpSolver === 'function') {
  const forcePostprocSymbols = [
    'EdgePolylines',
    'FdebSolver',
    'ForceAtlas2Solver',
    'IbUmapSolver',
    'Layout3d',
    'PacmapGraphSolver',
    'PrismOverlapRemoval',
    'SeparationConstraint',
    'Sgd2Solver',
    'SnapTFdpSolver',
    'TFdpSolver',
    'YifanHuSolver',
    'assignLayers',
    'cycleEdges',
    'generateLayeredConstraints',
    'project1d',
    'projectClusteredRectangleNoOverlap2d',
    'projectLayoutAxis',
    'projectRectangleNoOverlap2d',
    'removeCycles',
  ];
  for (const sym of forcePostprocSymbols) {
    assert.equal(typeof indexMod[sym], 'function', `index.js must export ${sym}`);
    assert.equal(typeof mod[sym], 'function', `node entry must export ${sym}`);
  }
  assert.equal(typeof indexMod.runProgressive, 'function', 'index.js must export runProgressive');
  assert.equal(typeof indexMod.LayoutNd, 'function', 'index.js must export LayoutNd');
  assert.equal(typeof indexMod.LayoutNd.prototype.coordsView, 'function', 'LayoutNd must expose coordsView()');

  const g16Edges = [];
  for (let r = 0; r < 4; r += 1) {
    for (let c = 0; c < 4; c += 1) {
      const u = r * 4 + c;
      if (c + 1 < 4) g16Edges.push(u, u + 1);
      if (r + 1 < 4) g16Edges.push(u, u + 4);
    }
  }
  const g16 = CsrGraph.fromEdgeList(16, new Uint32Array(g16Edges));
  const init16 = new Float32Array(32);
  for (let i = 0; i < 16; i += 1) {
    init16[2 * i] = 0.7 * Math.cos(0.83 * i + 0.15) + 0.11 * i / 16.0;
    init16[2 * i + 1] = 0.6 * Math.sin(1.13 * i - 0.21) - 0.09 * i / 16.0;
  }

  const checkStepEqRun = (mkSolver, initArr, stepChunk, label) => {
    const sr = mkSolver();
    const ss = mkSolver();
    const lr = Layout2d.fromCoords(initArr);
    const ls = Layout2d.fromCoords(initArr);
    const stR = sr.run(lr);
    assert.ok(stR === mod.SolverStatus.Completed || stR === mod.SolverStatus.Converged, `${label} run status=${stR}`);
    ss.runSteps(ls, stepChunk);
    while (!ss.isFinished) ss.step(ls);
    assert.deepEqual(Array.from(lr.coordsView()), Array.from(ls.coordsView()), `${label} step != run`);
    assert.equal(lr.isAllFinite(), true, `${label} non-finite`);
    sr.free?.();
    ss.free?.();
    lr.free?.();
    ls.free?.();
  };

  for (const bk of [mod.FieldRepulsionBackend.IbFft, mod.FieldRepulsionBackend.BarnesHut, mod.FieldRepulsionBackend.Exact]) {
    checkStepEqRun(() => new mod.TFdpSolver(g16, { backend: bk, iterations: 8, seed: 42 }), init16, 3, `TFdp/${bk}`);
    checkStepEqRun(() => new mod.IbUmapSolver(g16, { backend: bk, iterations: 6, seed: 42 }), init16, 2, `IbUmap/${bk}`);
  }
  checkStepEqRun(() => new mod.SnapTFdpSolver(g16, { iterations: 8, negativesPerEdge: 3, seed: 42 }), init16, 3, 'SnapTFdpSolver');
  checkStepEqRun(() => new mod.PacmapGraphSolver(g16, { nNeighbors: 5, phaseIterations: [3, 3, 4], seed: 42 }), init16, 4, 'PacmapGraphSolver');
  checkStepEqRun(() => new mod.Sgd2Solver(g16, { iterations: 8, batchSize: 16, seed: 42 }), init16, 3, 'Sgd2Solver');
  checkStepEqRun(() => mod.SgdSolver.full(g16, { iterations: 8, kind: mod.SgdScheduleKind.Squared, seed: 42 }), init16, 3, 'Sgd.squared');
  checkStepEqRun(() => new mod.ForceAtlas2Solver(g16, { iterations: 8, backend: mod.ForceBackend.BarnesHut, seed: 42 }), init16, 3, 'FA2/bh');
  checkStepEqRun(() => new mod.ForceAtlas2Solver(g16, { iterations: 8, backend: mod.ForceBackend.Exact, seed: 42 }), init16, 3, 'FA2/exact');
  checkStepEqRun(() => new mod.YifanHuSolver(g16, { maxIterationsPerLevel: 8, minCoarsenSize: 6, minCoarsenRatio: 0.9, seed: 42 }), init16, 3, 'YifanHu');

  const prismInit = init16.map((v) => v * 0.15);
  checkStepEqRun(() => mod.PrismOverlapRemoval.fromRadii(new Float32Array(16).fill(0.4), { maxIterations: 40, seed: 42 }), prismInit, 2, 'PRISM');

  // EdgePolylines + FdebSolver step() == run() and input layout reuse
  const fdebInit = new Float32Array(32);
  for (let r = 0; r < 4; r += 1) {
    for (let c = 0; c < 4; c += 1) {
      fdebInit[2 * (r * 4 + c)] = c;
      fdebInit[2 * (r * 4 + c) + 1] = r;
    }
  }
  const lFdeb = Layout2d.fromCoords(fdebInit);
  const polyR = mod.EdgePolylines.straightLineFromGraph(g16, lFdeb);
  const polyS = mod.EdgePolylines.straightLineFromGraph(g16, lFdeb);
  const fdebR = new mod.FdebSolver(polyR, { cycles: 2, stepsPerCycle: 6 });
  const fdebS = new mod.FdebSolver(polyS, { cycles: 2, stepsPerCycle: 6 });
  assert.equal(fdebR.run(polyR), mod.SolverStatus.Completed);
  fdebS.step(polyS);
  fdebS.runSteps(polyS, 3);
  while (!fdebS.isFinished) fdebS.step(polyS);
  assert.deepEqual(Array.from(polyR.edgeOffsetsView()), Array.from(polyS.edgeOffsetsView()));
  assert.deepEqual(Array.from(polyR.pointsView()), Array.from(polyS.pointsView()));
  assert.deepEqual(Array.from(lFdeb.coordsView()), Array.from(fdebInit));
  fdebR.free?.();
  fdebS.free?.();
  polyR.free?.();
  polyS.free?.();
  lFdeb.free?.();

  // runProgressive parity vs run()
  const pRun = new mod.ForceAtlas2Solver(g16, { iterations: 6, backend: mod.ForceBackend.Exact, seed: 42 });
  const pProg = new mod.ForceAtlas2Solver(g16, { iterations: 6, backend: mod.ForceBackend.Exact, seed: 42 });
  const lpRun = Layout2d.fromCoords(init16);
  const lpProg = Layout2d.fromCoords(init16);
  pRun.run(lpRun);
  const frames = [];
  const pCtx = await indexMod.runProgressive(pProg, lpProg, (ctx) => frames.push(ctx.iteration), { frameBudgetMs: 10, stepsPerYield: 1 });
  assert.equal(pCtx.status, mod.SolverStatus.Completed);
  assert.ok(frames.length >= 1);
  assert.deepEqual(Array.from(lpRun.coordsView()), Array.from(lpProg.coordsView()));
  pRun.free?.(); pProg.free?.(); lpRun.free?.(); lpProg.free?.();

  // Constraints & layering smoke + adversarial JsError checks
  const c0 = new mod.SeparationConstraint(0, 1, 2.0);
  const arr1d = new Float32Array([1.0, 0.0]);
  mod.project1d(arr1d, [c0]);
  assert.ok(arr1d[1] - arr1d[0] >= 2.0 - 1e-5);
  c0.free?.();

  const cyc = CsrGraph.fromEdgeList(4, new Uint32Array([0, 1, 1, 2, 2, 0, 1, 3]), null, true, true);
  assert.ok(mod.cycleEdges(cyc).length >= 2);
  const dag = mod.removeCycles(cyc);
  assert.equal(mod.cycleEdges(dag).length, 0);
  const layersNs = mod.assignLayers(dag, mod.LayeringMethod.NetworkSimplex);
  assert.equal(layersNs.length, 4);
  const lCs = mod.generateLayeredConstraints(dag, layersNs, 2.0);
  const lDag = Layout2d.zeros(4);
  mod.projectLayoutAxis(lDag, mod.LayoutAxis.Y, lCs);
  for (const c of lCs) c.free?.();
  lDag.free?.();
  dag.free?.();
  cyc.free?.();

  const badL = Layout2d.zeros(3);
  const g3 = CsrGraph.fromEdgeList(3, new Uint32Array([0, 1]));
  const poly16 = mod.EdgePolylines.straightLineFromGraph(g16, Layout2d.zeros(16));
  const polyBad = mod.EdgePolylines.straightLineFromGraph(g3, badL);
  assertNonPanicError('force tfdp bad backend', () => new mod.TFdpSolver(g16, { backend: 'bad' }));
  assertNonPanicError('force tfdp dim mismatch', () => new mod.TFdpSolver(g16).step(badL));
  assertNonPanicError('force ibumap zero tau', () => new mod.IbUmapSolver(g16, { tauScale: 0 }));
  assertNonPanicError('force snapTFdp bad rhoPower', () => new mod.SnapTFdpSolver(g16, { rhoPower: 0 }));
  assertNonPanicError('force pacmapGraph bad nNeighbors', () => new mod.PacmapGraphSolver(g16, { nNeighbors: 0 }));
  assertNonPanicError('force sgd2 bad batchSize', () => new mod.Sgd2Solver(g16, { batchSize: 0 }));
  assertNonPanicError('force fa2 bad jitter', () => new mod.ForceAtlas2Solver(g16, { jitterTolerance: 0 }));
  assertNonPanicError('force yh bad stepRatio', () => new mod.YifanHuSolver(g16, { stepRatio: 1.0 }));
  assertNonPanicError('force prism len mismatch', () => new mod.PrismOverlapRemoval(new Float32Array([1, 1]), new Float32Array([1])));
  assertNonPanicError('force constraint nan', () => new mod.SeparationConstraint(0, 1, Number.NaN));
  assertNonPanicError('force assignLayers undir', () => mod.assignLayers(g16, mod.LayeringMethod.LongestPath));
  assertNonPanicError('force fdeb dim mismatch', () => new mod.FdebSolver(poly16).step(polyBad));
  polyBad.free?.();
  poly16.free?.();
  g3.free?.();
  badL.free?.();
  g16.free?.();
}
"""

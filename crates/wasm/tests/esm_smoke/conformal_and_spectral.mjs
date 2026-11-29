import assert from "node:assert/strict";

function buildGrid(eg, rows, cols) {
  const n = rows * cols;
  const edges = [];
  for (let r = 0; r < rows; r += 1) {
    for (let c = 0; c < cols; c += 1) {
      const u = r * cols + c;
      if (c + 1 < cols) edges.push(u, u + 1);
      if (r + 1 < rows) edges.push(u, u + cols);
    }
  }
  return eg.CsrGraph.fromEdgeList(n, new Uint32Array(edges));
}

function pivotBfsFlat(eg, graph, pivots) {
  const n = graph.numNodes();
  const out = new Float64Array(pivots.length * n);
  for (let k = 0; k < pivots.length; k += 1) {
    const row = eg.bfsSingleSource(graph, pivots[k]);
    out.set(row, k * n);
  }
  return out;
}

export function runConformalAndSpectralSmoke({ eg }) {
  const grid = buildGrid(eg, 5, 5);
  const n = grid.numNodes();
  const pivots = new Uint32Array([0, 4, 12, 20, 24]);
  const distF64 = pivotBfsFlat(eg, grid, pivots);
  const distU32 = Uint32Array.from(distF64, (d) => (Number.isFinite(d) ? d : 0xffffffff));
  const distU16 = Uint16Array.from(distF64, (d) => (Number.isFinite(d) ? d : 0xffff));
  const distU8 = Uint8Array.from(distF64, (d) => (Number.isFinite(d) ? d : 0xff));

  // 1. PivotMds.fromPivotDistances + generateWithReport across f64/u32/u16/u8.
  const pmF64 = eg.PivotMds.fromPivotDistances(distF64, n, pivots.length, { seed: 42 });
  const repRes = pmF64.generateWithReport();
  const lF64 = repRes.layout();
  const rep = repRes.report();
  assert(lF64 instanceof eg.Layout2d);
  assert(rep.embeddability2d > 0.5 && rep.embeddability2d <= 1.0);
  assert(Math.abs(rep.explainedVarianceRatio(2) - rep.embeddability2d) < 1e-12);
  assert(rep.eigenvalues().length > 0);

  for (const buf of [distU32, distU16, distU8]) {
    const pmInt = eg.PivotMds.fromPivotDistances(buf, n, pivots.length, { seed: 42 });
    const lInt = pmInt.generate();
    assert(lInt instanceof eg.Layout2d);
    const c1 = lF64.coordsView();
    const c2 = lInt.coordsView();
    for (let i = 0; i < c1.length; i += 1) {
      assert(Math.abs(c1[i] - c2[i]) < 1e-5);
    }
  }

  // 2. SgdSolver.ortmannSparseStressFromPivots across f64/u32/u16/u8.
  const baseLayout = eg.Layout2d.init(n, { seed: 7 });
  const sF64 = eg.SgdSolver.ortmannSparseStressFromPivots(grid, pivots, distF64, {
    iterations: 10,
    seed: 11,
  });
  const lSgdF64 = baseLayout.copy();
  sF64.run(lSgdF64);
  for (const buf of [distU32, distU16, distU8]) {
    const sInt = eg.SgdSolver.ortmannSparseStressFromPivots(grid, pivots, buf, {
      iterations: 10,
      seed: 11,
    });
    const lInt = baseLayout.copy();
    sInt.run(lInt);
    const c1 = lSgdF64.coordsView();
    const c2 = lInt.coordsView();
    for (let i = 0; i < c1.length; i += 1) {
      assert(Math.abs(c1[i] - c2[i]) < 1e-5);
    }
  }

  // 3. AMG-PCG Generalized Davidson Laplacian eigensolver.
  const eig = eg.smallestSymLaplacianEigenpairsAmg(grid, {
    nModes: 3,
    tol: 1e-4,
    maxIterations: 40,
    seed: 42,
  });
  assert.equal(eig.numModes, 3);
  assert.equal(eig.lambdas().length, 3);
  assert.equal(eig.vectors().length, n * 3);
  assert(eig.lambdas().every((v) => Number.isFinite(v) && v > 0));

  // 4. IbUmapSolver hub damping modes + hubEta() accessor.
  const probs = eg.graph12hopRowNormalizedProbabilities(grid);
  const umapNone = eg.IbUmapSolver.fromFuzzySet(probs, {
    backend: eg.FieldRepulsionBackend.Exact,
    iterations: 5,
    hubDampingMode: eg.IbUmapHubDamping.none(),
    repulsiveEps: 0.1,
  });
  assert(umapNone.hubEta().every((v) => v === 1.0));

  const umapMed = eg.IbUmapSolver.fromFuzzySet(probs, {
    backend: eg.FieldRepulsionBackend.Exact,
    iterations: 5,
    hubDampingMode: eg.IbUmapHubDamping.medianRowSum(),
    normalizeAttractionByMedianRowSum: true,
  });
  const lUmap = eg.Layout2d.init(n, { seed: 42 });
  umapMed.run(lUmap);
  assert(lUmap.isAllFinite());
  assert.throws(
    () =>
      eg.IbUmapSolver.fromFuzzySet(probs, {
        hubDampingMode: eg.IbUmapHubDamping.medianRowSum(),
        hubEta: new Float64Array(n).fill(1.0),
      }),
    (err) => err?.code === "InvalidInput",
  );

  // 5. Conformal TsNetSolver + extract1hopTetherWeights + UnifiedMetricAnchor + repulsion kernels.
  const tether = eg.extract1hopTetherWeights(grid, probs, { degreeExponent: 2.0 });
  assert.equal(tether.length, probs.nnz);
  const anchor = eg.UnifiedMetricAnchor.fromHopPivots(n, pivots, distU16, {
    numAnchorPivots: 4,
    weighting: eg.MetricAnchorWeighting.relativeLongRangeGated(0.25, 2.0),
  });
  assert.equal(anchor.numNodes, n);
  assert.equal(anchor.pivots().length, 4);

  const stage = new eg.TsNetStage(6, {
    exaggeration: 2.0,
    lambdaKl: 1.0,
    lambdaMetric: 0.25,
    coercive1hop: 0.5,
    spring1hop: 0.1,
    springDeadzone: 0.2,
  });
  assert.equal(stage.lambdaMetric, 0.25);
  assert.equal(stage.coercive1hop, 0.5);

  for (const kernel of [
    eg.FieldRepulsionKernel.cauchy(),
    eg.FieldRepulsionKernel.generalizedCauchy(1.5),
    eg.FieldRepulsionKernel.screenedCauchy(0.35, 2.0),
  ]) {
    const ts = eg.TsNetSolver.fromProbabilitiesWithConformal(probs, [stage], tether, anchor, {
      backend: eg.TsNetBackend.LinearFft,
      repulsionKernel: kernel,
      finalLrFloor: 0.25,
      alphaUpdateInterval: 2,
      seed: 42,
    });
    const lTs = eg.Layout2d.init(n, { seed: 42 });
    ts.run(lTs);
    assert(lTs.isAllFinite());
  }

  assert.throws(
    () =>
      eg.TsNetSolver.fromProbabilitiesWithConformal(
        probs,
        [new eg.TsNetStage(4)],
        null,
        null,
        {
          backend: eg.TsNetBackend.BarnesHut,
          repulsionKernel: eg.FieldRepulsionKernel.generalizedCauchy(1.5),
        },
      ),
    (err) => err?.code === "UnsupportedOperation",
  );
}

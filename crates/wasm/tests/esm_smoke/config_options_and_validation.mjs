import assert from "node:assert/strict";
import { assertJsError, makeGridGraph } from "./helpers.mjs";

export function runConfigOptionsAndValidationSmoke({ eg }) {
  const g = makeGridGraph(eg, 4, 4);

  // 1. IbUmapSolver default max2hopPerNode == 32
  {
    const sDef = new eg.IbUmapSolver(g);
    const s32 = new eg.IbUmapSolver(g, { max2hopPerNode: 32 });
    const lDef = eg.Layout2d.init(16, 42);
    const l32 = eg.Layout2d.init(16, 42);
    sDef.run(lDef);
    s32.run(l32);
    assert.deepEqual(Array.from(lDef.coordsView()), Array.from(l32.coordsView()));
    assertJsError(
      () => new eg.IbUmapSolver(g, { tier2Margin: 0.0 }),
      "IbUmapSolver invalid tier2Margin",
      "InvalidInput",
    );
    l32.free();
    lDef.free();
    s32.free();
    sDef.free();
  }

  // 2. ManifoldLayout2d.poincareEps + setPoincareEps + metric().poincareEps
  {
    const m = eg.ManifoldLayout2d.init(eg.ManifoldKind.HyperbolicPoincare, 6, { seed: 7 });
    m.setPoincareEps(1e-4);
    assert(Math.abs(m.poincareEps - 1e-4) < 1e-7);
    assert(Math.abs(m.metric().poincareEps - 1e-4) < 1e-7);
    assertJsError(() => m.setPoincareEps(0.0), "poincareEps=0", "InvalidInput");
    assertJsError(() => m.setPoincareEps(1.0), "poincareEps=1", "InvalidInput");
    m.free();
  }

  // 3. ArenaOctree3d & DynamicKdTree options, Proxy 2-arg ctor, getters/setters
  {
    const oct = new eg.ArenaOctree3d({
      maxDepth: 24,
      coincidentDistSq: 1e-10,
      entropyMinDist: 1e-5,
      traversalStackCap: 128,
    });
    assert.equal(oct.maxDepth, 24);
    assert.equal(oct.traversalStackCap, 128);
    oct.setMaxDepth(16);
    oct.setTraversalStackCap(64);
    assert.equal(oct.maxDepth, 16);
    assert.equal(oct.traversalStackCap, 64);
    assertJsError(() => new eg.ArenaOctree3d({ maxDepth: 0 }), "octree maxDepth=0", "InvalidInput");
    oct.free();

    const nd = eg.LayoutNd.fromCoords(
      4,
      3,
      new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 1]),
    );
    const kdProxy = new eg.DynamicKdTree(nd, { leafSize: 4 });
    assert.equal(kdProxy.leafSize, 4);
    kdProxy.setLeafSize(2);
    assert.equal(kdProxy.leafSize, 2);
    assertJsError(() => kdProxy.setLeafSize(0), "kdtree leafSize=0", "InvalidInput");
    const kdFlat = eg.DynamicKdTree.fromFlat(new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), 4, 2, {
      leafSize: 3,
    });
    assert.equal(kdFlat.leafSize, 3);
    kdFlat.free();
    kdProxy.free();
    nd.free();
  }

  // 4. ConstraintProjectorOptions, TwinDeclutterOptions, SpatialRefinerOptions (BigInt + number), Sgd2 getters
  {
    const coords = new Float32Array([2.0, 0.0]);
    const cs = [new eg.SeparationConstraint(0, 1, 2.0)];
    eg.project1d(coords, cs, { violationTol: 1e-5, splitLmTol: 1e-6 });
    assert(coords[1] - coords[0] >= 2.0 - 1e-5);
    assertJsError(
      () => eg.project1d(coords, cs, { violationTol: -1e-4 }),
      "project1d negative violationTol",
      "InvalidInput",
    );
    for (const c of cs) c.free();

    const dup = eg.Layout2d.fromCoords(new Float32Array([0, 0, 0, 0, 1, 1]));
    const td = new eg.TwinDeclutterer({ epsRel: 1e-4, degenerateDiagEps: 1e-12 });
    eg.declutterTwins2d(dup, { degenerateDiagEps: 1e-12 });
    assertJsError(
      () => new eg.TwinDeclutterer({ degenerateDiagEps: -1.0 }),
      "TwinDeclutterer negative degenerateDiagEps",
      "InvalidInput",
    );
    td.free();
    dup.free();

    const ref = new eg.SpatialIntruderRefiner(g, {
      maxWeightRatio: 100.0,
      exact2hopFloorWork: 1024n,
      exact2hopLinearFactor: 64,
    });
    ref.free();
    assertJsError(
      () => new eg.SpatialIntruderRefiner(g, { exact2hopFloorWork: -1n }),
      "SpatialIntruderRefiner negative BigInt",
      "InvalidInput",
    );

    const sgd2 = new eg.Sgd2Solver(g);
    assert(sgd2.damping > 0);
    assert(sgd2.batchSize > 0);
    assert(sgd2.stepScale > 0);
    assert(sgd2.eps > 0);
    sgd2.free();
  }

  // 5. Representative fail-fast validation across synced options
  {
    assertJsError(
      () => new eg.TsNetSolver(g, { minLambdaSum: 0.0 }),
      "TsNetSolver minLambdaSum=0",
      "InvalidInput",
    );
    assertJsError(
      () => new eg.GuMapSolver(g, { gradClamp: -1.0 }),
      "GuMapSolver gradClamp=-1",
      "InvalidInput",
    );
    assertJsError(
      () => new eg.StressMajorizationSolver(g, { backtrackAlphas: [] }),
      "StressMajorization empty backtrackAlphas",
      "InvalidInput",
    );
    assertJsError(
      () => eg.findAbParams(null, null, { abFitNumSamples: 0 }),
      "findAbParams abFitNumSamples=0",
      "InvalidInput",
    );
  }

  g.free();
}

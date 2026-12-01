import assert from "node:assert/strict";
import { assertJsError, readPkgText } from "./helpers.mjs";

// Verify CoSE, fCoSE, FcoseDraftGenerator, and augmentGraphWithClusterParents
export async function runCoseAndFcoseSmoke({ eg, webPkg }) {
  const {
    Graph,
    Layout2d,
    CoseSolver,
    FcoseDraftGenerator,
    FcoseSolver,
    CoseRepulsionBackend,
    FcoseQuality,
    SolverStatus,
    augmentGraphWithClusterParents,
    runProgressive,
  } = eg;

  for (const name of ["CoseSolver", "FcoseDraftGenerator", "FcoseSolver", "augmentGraphWithClusterParents"]) {
    assert.equal(typeof eg[name], "function", `missing eg.${name}`);
    assert.equal(typeof webPkg[name], "function", `missing webPkg.${name}`);
  }

  const dtsText = await readPkgText("index.d.ts");
  assert(dtsText.includes("export interface CoseOptions {"));
  assert(dtsText.includes("export interface FcoseOptions {"));
  assert(dtsText.includes("export interface CompoundRectRecord {"));
  assert(dtsText.includes("export interface AugmentedClusterGraphResult {"));
  assert(!dtsText.includes("options: any"));
  assert(!dtsText.includes("constraints: any"));

  // 1. augmentGraphWithClusterParents + CoseSolver (compound hierarchy, Int32Array parents, step == run)
  const baseG = Graph.fromEdgeList(
    6,
    new Uint32Array([0, 1, 1, 2, 3, 4, 4, 5, 2, 3]),
  );
  const aug = augmentGraphWithClusterParents(baseG, [10, 10, 10, 20, 20, 20]);
  assert(aug.graph instanceof Graph);
  assert(aug.parents instanceof Int32Array);
  assert.equal(aug.graph.numNodes(), 8);
  assert.deepEqual(Array.from(aug.parents), [6, 6, 6, 7, 7, 7, -1, -1]);

  const coseOpts = {
    parents: aug.parents,
    maxIterations: 20,
    idealEdgeLength: 40,
    padding: 12,
    repulsionBackend: CoseRepulsionBackend.Exact,
    seed: 42n,
  };
  const coseStep = new CoseSolver(aug.graph, coseOpts);
  const coseRun = new CoseSolver(aug.graph, coseOpts);
  assert.equal(coseStep.numNodes, 8);
  assert.equal(coseStep.status, SolverStatus.Initialized);
  assert.equal(coseStep.totalIterations, 20);
  assert.equal(coseStep.isFinished, false);

  const lCoseStep = Layout2d.zeros(8);
  const lCoseRun = Layout2d.zeros(8);
  while (!coseStep.isFinished) {
    coseStep.step(lCoseStep);
  }
  const stRun = coseRun.run(lCoseRun);
  assert(stRun === SolverStatus.Completed || stRun === SolverStatus.Converged);
  assert.deepEqual(Array.from(lCoseStep.coordsView()), Array.from(lCoseRun.coordsView()));

  // Verify compound bounds containment + padding
  const bounds = coseRun.compoundBounds();
  assert.equal(bounds.length, 8);
  const c6 = bounds[6];
  for (const child of [0, 1, 2]) {
    const cr = bounds[child];
    assert(cr.minX >= c6.minX + 12 - 1e-4);
    assert(cr.maxX <= c6.maxX - 12 + 1e-4);
    assert(cr.minY >= c6.minY + 12 - 1e-4);
    assert(cr.maxY <= c6.maxY - 12 + 1e-4);
  }

  // runProgressive compatibility
  const coseProg = new CoseSolver(aug.graph, { parents: aug.parents, maxIterations: 10, seed: 7 });
  const lCoseProg = Layout2d.zeros(8);
  const progCtx = await runProgressive(coseProg, lCoseProg, null, { maxStepsPerFrame: 4 });
  assert.equal(coseProg.isFinished, true);
  assert(progCtx.iteration > 0);
  lCoseProg.free();
  coseProg.free();

  // 2. Empty compound node via compoundFlags + (number | null)[] parents
  const emptyFlagSolver = new CoseSolver(aug.graph, {
    parents: [6, 6, 6, 7, 7, 7, null, null],
    compoundFlags: [false, false, false, false, false, false, true, true],
    widths: [20, 20, 20, 20, 20, 20, 50, 50],
    heights: [20, 20, 20, 20, 20, 20, 50, 50],
    maxIterations: 8,
    seed: 11,
  });
  const lEmptyFlag = Layout2d.zeros(8);
  emptyFlagSolver.run(lEmptyFlag);
  assert.equal(lEmptyFlag.isAllFinite(), true);
  lEmptyFlag.free();
  emptyFlagSolver.free();

  // Verify default seed = 42 for both CoseSolver and FcoseSolver
  const coseDefSeed = new CoseSolver(aug.graph, { parents: aug.parents, maxIterations: 8 });
  const coseSeed42 = new CoseSolver(aug.graph, { parents: aug.parents, maxIterations: 8, seed: 42 });
  const lCoseDef = Layout2d.zeros(8);
  const lCose42 = Layout2d.zeros(8);
  coseDefSeed.run(lCoseDef);
  coseSeed42.run(lCose42);
  assert.deepEqual(Array.from(lCoseDef.coordsView()), Array.from(lCose42.coordsView()));
  lCoseDef.free();
  lCose42.free();
  coseDefSeed.free();
  coseSeed42.free();

  const fcoseDefSeed = new FcoseSolver(aug.graph, { parents: aug.parents, maxIterations: 8 });
  const fcoseSeed42 = new FcoseSolver(aug.graph, { parents: aug.parents, maxIterations: 8, seed: 42 });
  const lFcoseDef = Layout2d.zeros(8);
  const lFcose42 = Layout2d.zeros(8);
  fcoseDefSeed.run(lFcoseDef);
  fcoseSeed42.run(lFcose42);
  assert.deepEqual(Array.from(lFcoseDef.coordsView()), Array.from(lFcose42.coordsView()));
  lFcoseDef.free();
  lFcose42.free();
  fcoseDefSeed.free();
  fcoseSeed42.free();

  // 3. FcoseDraftGenerator & FcoseSolver with constraints (C^f, C^a, C^r)
  const fcoseOpts = {
    parents: aug.parents,
    quality: FcoseQuality.Proof,
    maxIterations: 15,
    samplingSize: 8,
    seed: 123n,
    constraints: {
      fixed: [[0, -100, 0]],
      horizontalAlignments: [[0, 1]],
      verticalAlignments: [[3, 4]],
      relativeHorizontal: [{ u: 0, v: 3, gap: 60 }],
      relativeVertical: [[3, 5, 40]],
    },
  };
  const draftGen = new FcoseDraftGenerator(aug.graph, fcoseOpts);
  const draftLayout = draftGen.generate();
  assert.equal(draftLayout.len(), 8);
  assert.equal(draftLayout.isAllFinite(), true);
  assert.equal(draftGen.compoundBounds().length, 8);
  const dView = draftLayout.coordsView();
  assert(Math.abs(dView[0] - (-100)) < 1e-3 && Math.abs(dView[1]) < 1e-3);
  assert(Math.abs(dView[1] - dView[3]) < 1e-3, "horizontalAlignment y[0]==y[1]");
  assert(Math.abs(dView[6] - dView[8]) < 1e-3, "verticalAlignment x[3]==x[4]");
  assert(dView[6] - dView[0] >= 60 - 1e-3, "relativeHorizontal x[3]-x[0]>=60");
  assert(dView[11] - dView[7] >= 40 - 1e-3, "relativeVertical y[5]-y[3]>=40");
  draftLayout.free();
  draftGen.free();

  const fcoseStep = new FcoseSolver(aug.graph, fcoseOpts);
  const fcoseRun = new FcoseSolver(aug.graph, fcoseOpts);
  const lFcoseStep = Layout2d.zeros(8);
  const lFcoseRun = Layout2d.zeros(8);
  while (!fcoseStep.isFinished) {
    fcoseStep.step(lFcoseStep);
    const v = lFcoseStep.coordsView();
    assert(Math.abs(v[0] - (-100)) < 1e-3 && Math.abs(v[1]) < 1e-3);
    assert(Math.abs(v[1] - v[3]) < 1e-3);
    assert(Math.abs(v[6] - v[8]) < 1e-3);
    assert(v[6] - v[0] >= 60 - 1e-3);
    assert(v[11] - v[7] >= 40 - 1e-3);
  }
  fcoseRun.run(lFcoseRun);
  assert.deepEqual(Array.from(lFcoseStep.coordsView()), Array.from(lFcoseRun.coordsView()));
  assert.equal(fcoseRun.compoundBounds().length, 8);

  // 4. Fail-fast validation with structured .code
  assertJsError(() => new CoseSolver(aug.graph, { maxIterations: 0 }), "Cose maxIterations=0", "InvalidInput");
  assertJsError(() => new FcoseSolver(aug.graph, { maxIterations: 0 }), "Fcose maxIterations=0", "InvalidInput");
  assertJsError(() => new FcoseDraftGenerator(aug.graph, { maxIterations: 0 }), "Draft maxIterations=0", "InvalidInput");
  assertJsError(
    () => new CoseSolver(aug.graph, { parents: [1, 0, -1, -1, -1, -1, -1, -1] }),
    "Cose parent cycle",
    "InvalidInput",
  );
  assertJsError(
    () => new CoseSolver(aug.graph, { parents: [99, -1, -1, -1, -1, -1, -1, -1] }),
    "Cose out-of-bounds parent",
    "IndexOutOfBounds",
  );
  const badEdgeG = Graph.fromEdgeList(2, new Uint32Array([0, 1]));
  assertJsError(
    () => new CoseSolver(badEdgeG, { parents: [1, -1] }),
    "Cose ancestor-descendant edge",
    "InvalidInput",
  );
  badEdgeG.free();

  assertJsError(
    () => new FcoseSolver(aug.graph, { parents: aug.parents, constraints: { fixed: [[6, 0, 0]] } }),
    "Fcose fixed targeting compound",
    "InvalidInput",
  );
  assertJsError(
    () => new FcoseSolver(aug.graph, {
      parents: aug.parents,
      constraints: {
        relativeHorizontal: [[0, 1, 10], [1, 0, 10]],
      },
    }),
    "Fcose constraint cycle",
    "InvalidInput",
  );

  assertJsError(
    () => new FcoseSolver(aug.graph, {
      parents: aug.parents,
      constraints: {
        relativeHorizontal: [{ left: 0, right: 3, gap: 10 }],
      },
    }),
    "Fcose legacy left/right constraint rejected",
    "InvalidInput",
  );
  assertJsError(
    () => new FcoseSolver(aug.graph, {
      parents: aug.parents,
      constraints: {
        relativeVertical: [{ top: 3, bottom: 5, gap: 10 }],
      },
    }),
    "Fcose legacy top/bottom constraint rejected",
    "InvalidInput",
  );

  const shortL = Layout2d.zeros(3);
  const nanL = Layout2d.zeros(8);
  nanL.coordsView()[0] = Number.NaN;
  assertJsError(() => coseRun.runSteps(shortL, 0), "runSteps(target, 0) mismatch", "DimensionMismatch");
  assertJsError(() => fcoseRun.step(nanL), "Fcose step NaN", "NonFiniteValue");

  shortL.free();
  nanL.free();
  lFcoseStep.free();
  lFcoseRun.free();
  fcoseStep.free();
  fcoseRun.free();
  lCoseStep.free();
  lCoseRun.free();
  coseStep.free();
  coseRun.free();
  aug.graph.free();
  baseG.free();
}

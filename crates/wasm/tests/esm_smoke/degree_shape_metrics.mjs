import assert from "node:assert/strict";
import { assertJsError } from "./helpers.mjs";

function edgeSet(flat) {
  const s = new Set();
  for (let i = 0; i < flat.length; i += 2) {
    s.add(`${flat[i]}:${flat[i + 1]}`);
  }
  return s;
}

// Verify Hong 2022 (dGG, dRNG) and Fang 2025 (dcGG, dcRNG) across all 4 layout types & evaluateMetrics
export function runDegreeShapeMetricsSmoke({ eg, webPkg }) {
  const {
    Graph,
    Layout2d,
    Layout3d,
    LayoutNd,
    ManifoldLayout2d,
    ManifoldKind,
    MetricTarget,
    degreeGabrielGraphPreservation,
    degreeGabrielGraphEdges,
    degreeRelativeNeighborhoodPreservation,
    degreeRelativeNeighborhoodEdges,
    degreeConstrainedGabrielGraphPreservation,
    degreeConstrainedGabrielGraphEdges,
    degreeConstrainedRelativeNeighborhoodPreservation,
    degreeConstrainedRelativeNeighborhoodEdges,
    gabrielGraphPreservation,
    relativeNeighborhoodPreservation,
    evaluateMetrics,
  } = eg;

  for (const name of [
    "degreeGabrielGraphPreservation",
    "degreeGabrielGraphEdges",
    "degreeRelativeNeighborhoodPreservation",
    "degreeRelativeNeighborhoodEdges",
    "degreeConstrainedGabrielGraphPreservation",
    "degreeConstrainedGabrielGraphEdges",
    "degreeConstrainedRelativeNeighborhoodPreservation",
    "degreeConstrainedRelativeNeighborhoodEdges",
  ]) {
    assert.equal(typeof eg[name], "function", `missing eg.${name}`);
    assert.equal(typeof webPkg[name], "function", `missing webPkg.${name}`);
  }

  // Star-plus-bridge fixture where legacy S_GG differs from degree-aware dGG / dcGG
  const g = Graph.fromEdgeList(
    8,
    new Uint32Array([
      0, 1, 0, 2, 0, 3, 0, 4, 0, 5,
      1, 2, 2, 3, 3, 4, 4, 5, 5, 1,
      5, 6, 6, 7, 7, 1,
    ]),
  );
  const coords2d = new Float32Array([
    0.0, 0.0,
    1.0, 0.0,
    0.3, 0.95,
    -0.8, 0.58,
    -0.8, -0.58,
    0.3, -0.95,
    1.5, -1.2,
    1.8, 0.2,
  ]);
  const coords3d = new Float32Array(24);
  for (let i = 0; i < 8; i += 1) {
    coords3d[3 * i] = coords2d[2 * i];
    coords3d[3 * i + 1] = coords2d[2 * i + 1];
    coords3d[3 * i + 2] = (i % 3) * 0.2;
  }

  const l2d = Layout2d.fromCoords(coords2d);
  const l3d = Layout3d.fromCoords(coords3d);
  const lnd = LayoutNd.fromCoords(8, 3, coords3d);
  const lmani = ManifoldLayout2d.init(ManifoldKind.Spherical, 8, { seed: 42, scale: 0.35 });

  // Eades 2017 unweighted shape-based S_GG / S_RNG
  assert(Number.isFinite(gabrielGraphPreservation(g, l2d)));
  assert(Number.isFinite(relativeNeighborhoodPreservation(g, l2d)));

  // Polymorphic calls across all 4 layout classes + optional proximityNumSectors forms
  for (const layout of [l2d, l3d, lnd, lmani]) {
    const qSgg = gabrielGraphPreservation(g, layout);
    const qSgg8 = gabrielGraphPreservation(g, layout, 8);
    const qSggObj = gabrielGraphPreservation(g, layout, { proximityNumSectors: 8 });
    const qSrng = relativeNeighborhoodPreservation(g, layout);
    const qSrng8 = relativeNeighborhoodPreservation(g, layout, 8);
    const qSrngObj = relativeNeighborhoodPreservation(g, layout, { proximityNumSectors: 8 });
    const qDgg = degreeGabrielGraphPreservation(g, layout);
    const qDgg8 = degreeGabrielGraphPreservation(g, layout, 8);
    const qDggObj = degreeGabrielGraphPreservation(g, layout, { proximityNumSectors: 8 });
    const qDrng = degreeRelativeNeighborhoodPreservation(g, layout);
    const qDcgg = degreeConstrainedGabrielGraphPreservation(g, layout);
    const qDcrng = degreeConstrainedRelativeNeighborhoodPreservation(g, layout);

    for (const v of [qSgg, qSgg8, qSggObj, qSrng, qSrng8, qSrngObj, qDgg, qDgg8, qDggObj, qDrng, qDcgg, qDcrng]) {
      assert(Number.isFinite(v) && v >= 0.0 && v <= 1.0);
    }
    assert(Math.abs(qSgg - qSgg8) < 1e-12);
    assert(Math.abs(qSgg - qSggObj) < 1e-12);
    assert(Math.abs(qSrng - qSrng8) < 1e-12);
    assert(Math.abs(qSrng - qSrngObj) < 1e-12);
    assert(Math.abs(qDgg - qDgg8) < 1e-12);
    assert(Math.abs(qDgg - qDggObj) < 1e-12);

    const eDgg = degreeGabrielGraphEdges(g, layout);
    const eDrng = degreeRelativeNeighborhoodEdges(g, layout);
    const eDcgg = degreeConstrainedGabrielGraphEdges(g, layout);
    const eDcrng = degreeConstrainedRelativeNeighborhoodEdges(g, layout);

    for (const arr of [eDgg, eDrng, eDcgg, eDcrng]) {
      assert(arr instanceof Uint32Array);
      assert.equal(arr.length % 2, 0);
    }

    const sDgg = edgeSet(eDgg);
    const sDrng = edgeSet(eDrng);
    const sDcgg = edgeSet(eDcgg);
    const sDcrng = edgeSet(eDcrng);
    for (const key of sDrng) {
      assert(sDgg.has(key), `dRNG edge ${key} must be in dGG`);
    }
    for (const key of sDcrng) {
      assert(sDcgg.has(key), `dcRNG edge ${key} must be in dcGG`);
    }

    // Verify degree-constrained capacity invariant: deg_S(v) <= deg_G(v)
    const indptr = g.indptr();
    for (const edges of [eDcgg, eDcrng]) {
      const counts = new Uint32Array(8);
      for (let i = 0; i < edges.length; i += 1) {
        counts[edges[i]] += 1;
      }
      for (let v = 0; v < 8; v += 1) {
        assert(counts[v] <= indptr[v + 1] - indptr[v], `dc capacity violated at node ${v}`);
      }
    }
  }

  // evaluateMetrics integration & MetricReport camelCase getters / toRecord()
  const report = evaluateMetrics(
    g,
    l2d,
    [
      MetricTarget.DegreeRelativeNeighborhoodPreservation,
      MetricTarget.DegreeGabrielGraphPreservation,
      MetricTarget.DegreeConstrainedRelativeNeighborhoodPreservation,
      MetricTarget.DegreeConstrainedGabrielGraphPreservation,
    ],
    { proximityNumSectors: 12 },
  );
  assert(Math.abs(report.degreeRelativeNeighborhoodPreservation - degreeRelativeNeighborhoodPreservation(g, l2d, 12)) < 1e-12);
  assert(Math.abs(report.degreeGabrielGraphPreservation - degreeGabrielGraphPreservation(g, l2d, 12)) < 1e-12);
  assert(Math.abs(report.degreeConstrainedRelativeNeighborhoodPreservation - degreeConstrainedRelativeNeighborhoodPreservation(g, l2d, 12)) < 1e-12);
  assert(Math.abs(report.degreeConstrainedGabrielGraphPreservation - degreeConstrainedGabrielGraphPreservation(g, l2d, 12)) < 1e-12);

  const rec = report.toRecord();
  assert.deepEqual(Object.keys(rec).sort(), [
    "degreeConstrainedGabrielGraphPreservation",
    "degreeConstrainedRelativeNeighborhoodPreservation",
    "degreeGabrielGraphPreservation",
    "degreeRelativeNeighborhoodPreservation",
  ]);
  report.free();

  // Fail-fast error checks
  const shortLayout = Layout2d.zeros(3);
  const nanLayout = Layout2d.fromCoords(coords2d);
  nanLayout.coordsView()[0] = Number.NaN;
  assertJsError(() => gabrielGraphPreservation(g, l2d, 0), "sGG sectors=0", "InvalidInput");
  assertJsError(() => relativeNeighborhoodPreservation(g, l2d, "8"), "sRNG sectors string", "InvalidInput");
  assertJsError(() => degreeGabrielGraphPreservation(g, shortLayout), "dGG dim mismatch", "DimensionMismatch");
  assertJsError(() => degreeRelativeNeighborhoodEdges(g, nanLayout), "dRNG NaN", "NonFiniteValue");
  assertJsError(() => degreeConstrainedGabrielGraphPreservation(g, l2d, 0), "sectors=0", "InvalidInput");
  assertJsError(() => degreeConstrainedRelativeNeighborhoodEdges(g, l2d, "8"), "sectors string", "InvalidInput");

  shortLayout.free();
  nanLayout.free();
  lmani.free();
  lnd.free();
  l3d.free();
  l2d.free();
  g.free();
}

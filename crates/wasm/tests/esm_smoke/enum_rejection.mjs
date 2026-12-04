import assert from "node:assert/strict";
import { assertJsError, makeGridGraph } from "./helpers.mjs";

const ALL_37_ENUMS = [
  ["TargetKind", { Layout2d: 0, Layout3d: 1, LayoutNd: 2, Manifold2d: 3 }],
  ["WeightDtype", { Float32: 0 }],
  ["ManifoldKind", { HyperbolicPoincare: 0, HyperbolicLorentz: 1, Spherical: 2, Torus2d: 3 }],
  ["LayoutAxis", { X: 0, Y: 1 }],
  ["InterpolationOrder", { Bilinear: 1, Cubic: 3 }],
  ["SolverStatus", { Initialized: 0, Running: 1, Converged: 2, Completed: 3, Failed: 4 }],
  ["SuggestedGeometry", { Hyperbolic: 0, Spherical: 1, Torus: 2, Euclidean: 3 }],
  ["TsNetBackend", { Auto: 0, Auto2d: 1, Auto3d: 2, Exact: 3, BarnesHut: 4, FitFft: 5, LinearFft: 6 }],
  ["EntropyKernel", { InverseDistanceLinear: 0, InverseSquaredSoftened: 1 }],
  ["FieldRepulsionBackend", { Auto: 0, IbFft: 1, BarnesHut: 2, Exact: 3 }],
  ["ForceBackend", { Auto: 0, Exact: 1, BarnesHut: 2 }],
  ["FrBackend", { Auto: 0, Exact: 1, BarnesHut: 2, Grid: 3 }],
  ["StressMajorizationBackend", { Auto: 0, EuclideanPcg: 1, GeodesicGradient: 2 }],
  ["TwoHopSamplingMode", { DegreeOrderedHubSuppressed: 0, TwoStepRandomWalk: 1 }],
  ["SgdScheduleKind", { Exponential: 0, Linear: 1, Quadratic: 2, Reciprocal: 3, Constant: 4, Squared: 5 }],
  ["BarrierSymmetry", { SymMax: 0, SymAvg: 1 }],
  ["OrtmannPivotStrategy", { KmeansSp: 0, MaxminRandomSp: 1, MaxminSp: 2 }],
  ["GraphCneObjective", { InfoNce: 0, NegTSne: 1 }],
  ["LeidenObjective", { Modularity: 0, Cpm: 1 }],
  ["LaplacianKind", { Combinatorial: 0, SymmetricNormalized: 1, RandomWalk: 2 }],
  ["AmgLaplacianKind", { Combinatorial: 0, SymmetricNormalized: 1 }],
  ["LayeringMethod", { LongestPath: 0, NetworkSimplex: 1 }],
  ["LinLogRepulsion", { EdgeRepulsion: 0, NodeRepulsion: 1 }],
  ["ForbidVariant", { Forbid: 0, ForbidPrime: 1, SparseForbid: 2 }],
  ["DensityFieldKernel", { ScreenedPoisson: 0, SingleGaussian: 1 }],
  ["CoarseEdgeLengthMode", { ConductanceInverse: 0, ResistanceCurvatureFlow: 1 }],
  ["CoarseDistanceBackend", { Rhgh: 0, ChebyshevDog: 1, ShortestPath: 2 }],
  ["ClusterRefineMethod", { Kmeans: 0, Hac: 1 }],
  ["BackboneLayoutMode", { StressMajorization: 0, Sgd: 1 }],
  ["GibBoxLayoutMode", { SquarifiedTreemap: 0, ForceDirected: 1 }],
  ["GibIntraLayoutMode", { Fr: 0, SgdFull: 1, YifanHu: 2 }],
  ["SfcCurveKind", { Hilbert: 0, Morton: 1 }],
  ["SelWeightMapping", { Sigmoid: 0, Linear: 1, Tanh: 2, CustomLogistic: 3, Binary: 4 }],
  ["SelLayoutBackend", { Fr: 0, TFdp: 1 }],
  [
    "MetricTarget",
    {
      ScaleNormalizedStress: 0,
      SampledScaleNormalizedStress: 1,
      GeodesicDistortion: 2,
      CrossingNumber: 3,
      CrossingEdges: 4,
      CrossingAngle: 5,
      SampledCrossingNumber: 6,
      Crosslessness: 7,
      SampledCrosslessness: 8,
      TorusCrossingNumber: 9,
      CrossingEdgesTorus: 10,
      NeighborhoodPreservation1Hop: 11,
      NeighborhoodPreservation2Hop: 12,
      SampledNp1: 13,
      SampledNp2: 14,
      GabrielGraphProperty: 15,
      NodeResolution: 16,
      RelativeNeighborhoodPreservation: 17,
      GabrielGraphPreservation: 18,
      AspectRatio: 19,
      AngularResolution: 20,
      MinimumAngle: 21,
      MinimumAngleA1: 22,
      LayoutDegeneracy: 23,
      IdealEdgeLengths: 24,
      PrismDistortion: 25,
      AdjustedPatchNig: 26,
      ClusterAreaFaithfulness: 27,
      LandmarkStratifiedRta: 28,
      DistanceConsistency: 29,
      DistributionConsistency: 30,
      ClassDensityMeasure: 31,
      HistogramDensityMeasure: 32,
      SepmeKnng: 33,
      SepmeRng: 34,
      SepmeGab: 35,
      SepmeGong: 36,
      NeighborhoodHit: 37,
      SilhouetteScore: 38,
      CalinskiHarabaszScore: 39,
      DaviesBouldinScore: 40,
      CqKmeansAri: 41,
      CqKmeansAmi: 42,
      CqHacHom: 43,
      CqHacAmi: 44,
      PairwiseDistanceOverlapError: 45,
      SprawlterNn: 46,
      NorMetrics: 47,
      DegreeRelativeNeighborhoodPreservation: 48,
      DegreeGabrielGraphPreservation: 49,
      DegreeConstrainedRelativeNeighborhoodPreservation: 50,
      DegreeConstrainedGabrielGraphPreservation: 51,
    },
  ],
  ["CoseRepulsionBackend", { Grid: 0, Exact: 1 }],
  ["FcoseQuality", { Default: 0, Proof: 1 }],
];

export function runEnumValidationSmoke({ eg, webPkg }) {
  // 1. Verify all 37 enums are exported on both Node loader and web index.js
  for (const [enumName, expectedVariants] of ALL_37_ENUMS) {
    for (const [pkgLabel, pkg] of [["eg", eg], ["webPkg", webPkg]]) {
      const enumObj = pkg[enumName];
      assert.equal(typeof enumObj, "object", `missing enum ${enumName} on ${pkgLabel}`);
      assert(enumObj !== null, `null enum ${enumName} on ${pkgLabel}`);
      for (const [variant, discriminant] of Object.entries(expectedVariants)) {
        assert.equal(
          enumObj[variant],
          discriminant,
          `${pkgLabel}.${enumName}.${variant} expected ${discriminant}, got ${enumObj[variant]}`,
        );
      }
    }
  }

  const {
    AmgPcgSolver,
    BackboneSolver,
    ClusterRefineSolver,
    CoarseBackbone,
    CoseSolver,
    FcoseDraftGenerator,
    FcoseSolver,
    Graph,
    ForbidOverlapRemoval,
    ForceAtlas2Solver,
    FruchtermanReingoldSolver,
    GraphCneSolver,
    GroupInABoxSolver,
    IbUmapSolver,
    Layout2d,
    ManifoldLayout2d,
    ScreenedPoissonField2d,
    SelLayoutSolver,
    SfcLayout,
    SgdSolver,
    StressMajorizationSolver,
    TFdpSolver,
    TsNetSolver,
    assignLayers,
    evaluateMetrics,
    extractSparse1hop2hopPairsWithMode,
    laplacian,
    leidenCommunities,
    projectLayoutAxis,
  } = eg;

  const grid = makeGridGraph(eg, 3, 3);
  const layout = Layout2d.init(9, 42);
  const labels = new Uint32Array([0, 0, 0, 0, 1, 1, 1, 1, 1]);
  const dag = Graph.fromEdgeList(4, new Uint32Array([0, 1, 1, 2, 2, 3]), undefined, true, false);
  const radii = new Float32Array(9).fill(0.2);

  // 2. Reject string mode/target/dtype/metric arguments with InvalidInput
  const rejections = [
    ["Graph weightDtype string", () => Graph.fromCsr(new Uint32Array([0, 1, 2]), new Uint32Array([1, 0]), undefined, { weightDtype: "float32" })],
    ["Graph weightDtype float64 out of range", () => Graph.fromCsr(new Uint32Array([0, 1, 2]), new Uint32Array([1, 0]), undefined, { weightDtype: 1 })],
    ["ManifoldLayout2d.zeros string", () => ManifoldLayout2d.zeros("spherical", 4)],
    ["ManifoldLayout2d.init string", () => ManifoldLayout2d.init("torus2d", 4, { seed: 1 })],
    ["ManifoldLayout2d.fromLayout string", () => ManifoldLayout2d.fromLayout("hyperbolicPoincare", layout)],
    ["ManifoldLayout2d.fromCoords string", () => ManifoldLayout2d.fromCoords("hyperbolicLorentz", new Float32Array([0, 0, 0.1, 0.1]))],
    ["ManifoldLayout2d.randomInit string", () => ManifoldLayout2d.randomInit("spherical", 4, { seed: 1 })],
    ["ManifoldLayout2d.zeros out-of-range int", () => ManifoldLayout2d.zeros(99, 4)],
    ["projectLayoutAxis string", () => projectLayoutAxis(layout, "x", [])],
    ["assignLayers positional string", () => assignLayers(dag, "longestPath")],
    ["assignLayers options string", () => assignLayers(dag, { method: "networkSimplex" })],
    ["laplacian string", () => laplacian(grid, "combinatorial")],
    ["AmgPcgSolver.fromGraphLaplacian string", () => AmgPcgSolver.fromGraphLaplacian(grid, "combinatorial")],
    ["AmgPcgSolver.fromGraphLaplacian RandomWalk rejected", () => AmgPcgSolver.fromGraphLaplacian(grid, eg.LaplacianKind.RandomWalk)],
    ["evaluateMetrics string target", () => evaluateMetrics(grid, layout, ["neighborhoodPreservation2Hop"])],
    ["evaluateMetrics out-of-range int", () => evaluateMetrics(grid, layout, [999])],
    ["TsNetSolver backend string", () => TsNetSolver.pure2Hop(grid, { backend: "fitFft" })],
    ["TsNetSolver target string", () => TsNetSolver.pure2Hop(grid, { target: "layout2d" })],
    ["TsNetSolver interpolationOrder string", () => TsNetSolver.pure2Hop(grid, { interpolationOrder: "bilinear" })],
    ["TsNetSolver interpolationOrder invalid int 2", () => TsNetSolver.pure2Hop(grid, { interpolationOrder: 2 })],
    ["TsNetSolver entropyKernel string", () => TsNetSolver.pure2Hop(grid, { entropyKernel: "inverseDistanceLinear" })],
    ["TsNetSolver entropyKernel invalid int 2", () => TsNetSolver.pure2Hop(grid, { entropyKernel: 2 })],
    ["TFdpSolver backend string", () => new TFdpSolver(grid, { backend: "ibFft" })],
    ["IbUmapSolver backend string", () => new IbUmapSolver(grid, { backend: "barnesHut" })],
    ["ForceAtlas2Solver backend string", () => new ForceAtlas2Solver(grid, { backend: "barnesHut" })],
    ["FruchtermanReingoldSolver backend string", () => new FruchtermanReingoldSolver(grid, { backend: "grid" })],
    ["StressMajorizationSolver backend string", () => StressMajorizationSolver.fromGraph(grid, { backend: "euclideanPcg" })],
    ["extractSparse1hop2hopPairsWithMode mode string", () => extractSparse1hop2hopPairsWithMode(grid, { mode: "TwoStepRandomWalk" })],
    ["TsNetSolver.fromGraphRowNormalized mode string", () => TsNetSolver.fromGraphRowNormalized(grid, { mode: "TwoStepRandomWalk" })],
    ["SgdSolver kind string", () => SgdSolver.full(grid, { kind: "exponential" })],
    ["SgdSolver barrierSym string", () => SgdSolver.sparseBarrierDog(grid, { barrierSym: "symAvg" })],
    ["SgdSolver pivotStrategy string", () => SgdSolver.ortmannSparseStress(grid, { pivotStrategy: "kmeansSp" })],
    ["GraphCneSolver objective string", () => new GraphCneSolver(grid, { objective: "infoNce" })],
    ["leidenCommunities objective string", () => leidenCommunities(grid, { objective: "modularity" })],
    ["ForbidOverlapRemoval variant string", () => ForbidOverlapRemoval.fromRadii(radii, { variant: "sparseForbid" })],
    ["ScreenedPoissonField2d kernel string", () => new ScreenedPoissonField2d({ kernel: "screenedPoisson" })],
    ["CoarseBackbone edgeLengthMode string", () => new CoarseBackbone(grid, { edgeLengthMode: "conductanceInverse" })],
    ["CoarseBackbone distanceBackend string", () => new CoarseBackbone(grid, { distanceBackend: "rhgh" })],
    ["ClusterRefineSolver method string", () => ClusterRefineSolver.fromGraph(grid, labels, { method: "kmeans" })],
    ["BackboneSolver layoutMode string", () => new BackboneSolver(grid, { layoutMode: "sgd" })],
    ["GroupInABoxSolver boxMode string", () => new GroupInABoxSolver(grid, labels, { boxMode: "squarifiedTreemap" })],
    ["GroupInABoxSolver intraMode string", () => new GroupInABoxSolver(grid, labels, { intraMode: "fr" })],
    ["SfcLayout curve string", () => new SfcLayout(grid, { curve: "hilbert" })],
    ["SelLayoutSolver mapping string", () => new SelLayoutSolver(grid, { mapping: "sigmoid" })],
    ["SelLayoutSolver layoutBackend string", () => new SelLayoutSolver(grid, { layoutBackend: "fr" })],
    ["CoseSolver repulsionBackend string", () => new CoseSolver(grid, { repulsionBackend: "exact" })],
    ["FcoseDraftGenerator quality string", () => new FcoseDraftGenerator(grid, { quality: "proof" })],
    ["FcoseSolver quality string", () => new FcoseSolver(grid, { quality: "proof" })],
    ["FcoseSolver repulsionBackend string", () => new FcoseSolver(grid, { repulsionBackend: "grid" })],
    ["Enum float discriminant rejected", () => new TFdpSolver(grid, { backend: 1.5 })],
    ["Enum negative discriminant rejected", () => new TFdpSolver(grid, { backend: -1 })],
    ["Enum boolean discriminant rejected", () => new TFdpSolver(grid, { backend: true })],
  ];

  for (const [label, fn] of rejections) {
    assertJsError(fn, label, "InvalidInput");
  }

  dag.free();
  layout.free();
  grid.free();
}

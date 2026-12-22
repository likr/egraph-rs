export const clusterFieldTypeDecls = `export interface CoarseLouvainOptions {
  maxCoarseNodes?: number | null;
  resolution?: number | null;
  resolutionDecay?: number | null;
  maxPasses?: number | null;
  minModularityGain?: number | null;
  maxOuterRounds?: number | null;
  seed?: number | bigint | null;
}

export interface RhghLandmarkOptions {
  gamma?: number | null;
  pExp?: number | null;
  numLandmarks?: number | null;
  minDegree?: number | null;
  numProbes?: number | null;
  relTol?: number | null;
  maxIterations?: number | null;
  normalize1hop?: boolean | null;
  seed?: number | bigint | null;
}

export interface CoarseBackboneOptions extends CoarseLouvainOptions {
  edgeLengthMode?: CoarseEdgeLengthMode | null;
  distanceBackend?: CoarseDistanceBackend | null;
  alpha?: number | null;
  c0?: number | null;
  kappa?: number | null;
  gammaW?: number | null;
  gammaM?: number | null;
  muOv?: number | null;
  mGap?: number | null;
  coarsePivots?: number | null;
  coarseNegPerNode?: number | null;
  coarseTMax?: number | null;
  rhghGamma?: number | null;
  rhghP?: number | null;
  rcfSteps?: number | null;
  rcfEta?: number | null;
  jitterScale?: number | null;
  gammaTether?: number | null;
  targetStd?: number | null;
  robustQuantile?: number | null;
}

export interface PacmapBackboneOptions extends PacmapGraphOptions, CoarseBackboneOptions {}

export interface ScreenedPoissonOptions {
  kernel?: DensityFieldKernel | null;
  gridSize?: number | null;
  paddingFactor?: number | null;
  marginRatio?: number | null;
  sigmaRatio?: number | null;
  sigma?: number | null;
  screeningLengthRatio?: number | null;
  kappa?: number | null;
  rhoMaxFactor?: number | null;
  rhoMax?: number | null;
  exactAdjoint?: boolean | null;
}

export interface ScreenedPoissonRefinerOptions extends ScreenedPoissonOptions {
  iterations?: number | null;
  stepSize?: number | null;
  momentum?: number | null;
  maxStepRatio?: number | null;
  anchorWeight?: number | null;
  gammaTether?: number | null;
  recenter?: boolean | null;
  energyTol?: number | null;
  seed?: number | bigint | null;
}

export interface Sgd2Options {
  target?: TargetKind | null;
  iterations?: number | null;
  eps?: number | null;
  stepScale?: number | null;
  maxMu?: number | null;
  batchSize?: number | null;
  damping?: number | null;
  seed?: number | bigint | null;
}

export interface ForceAtlas2Options {
  target?: TargetKind | null;
  backend?: ForceBackend | null;
  iterations?: number | null;
  theta?: number | null;
  useBarnesHut?: boolean | null;
  linlogMode?: boolean | null;
  strongGravity?: boolean | null;
  gravity?: number | null;
  scalingRatio?: number | null;
  edgeWeightInfluence?: number | null;
  outboundAttractionDistribution?: boolean | null;
  jitterTolerance?: number | null;
  maxDisplacement?: number | null;
  preventOverlap?: boolean | null;
  defaultNodeRadius?: number | null;
  nodeRadii?: Float64Array | Float32Array | number[] | null;
  defaultMaxDisplacementBase?: number | null;
  coulombEpsSq?: number | null;
  minSpeed?: number | null;
  overlapDprimeMin?: number | null;
  overlapRepulsionK?: number | null;
  overlapQuadtreeMaxDepth?: number | null;
  overlapQuadtreeCoincidentSq?: number | null;
  seed?: number | bigint | null;
}

export interface LeidenOptions {
  objective?: LeidenObjective | null;
  resolution?: number | null;
  randomness?: number | null;
  maxPasses?: number | null;
  minQualityGain?: number | null;
  seed?: number | bigint | null;
}

export interface LeidenRecord {
  labels: Uint32Array;
  numCommunities: number;
  quality: number;
  modularity: number;
  passes: number;
}

export interface LinLogOptions {
  target?: TargetKind | null;
  backend?: ForceBackend | null;
  iterations?: number | null;
  repulsionModel?: LinLogRepulsion | null;
  attractionExponent?: number | null;
  repulsionExponent?: number | null;
  theta?: number | null;
  useBarnesHut?: boolean | null;
  gravity?: number | null;
  edgeWeightInfluence?: number | null;
  maxDisplacement?: number | null;
  isolatedNodeMass?: number | null;
  defaultMaxDisplacementBase?: number | null;
  coulombEpsSq?: number | null;
  minSpeed?: number | null;
  maxSpeed?: number | null;
  quadtreeMaxDepth?: number | null;
  quadtreeCoincidentDistSq?: number | null;
  seed?: number | bigint | null;
}

export interface FruchtermanReingoldOptions {
  target?: TargetKind | null;
  iterations?: number | null;
  backend?: FrBackend | null;
  k?: number | null;
  area?: number | null;
  initialTemperature?: number | null;
  gravity?: number | null;
  theta?: number | null;
  coincidentDistSq?: number | null;
  coincidentPerturbDist?: number | null;
  bhEpsSq?: number | null;
  gravityAnchorLimit?: number | null;
  seed?: number | bigint | null;
}

export interface BackboneOptions {
  retainRatio?: number | null;
  umstWeightScale?: number | null;
  nonBackboneWeightScale?: number | null;
  useWeights?: boolean | null;
  simmelianPolicy?: SimmelianBackbonePolicy | null;
  layoutMode?: BackboneLayoutMode | null;
  iterations?: number | null;
  weightTieEps?: number | null;
  seed?: number | bigint | null;
}

export interface BackboneRecord {
  umstEdges: Uint32Array;
  backboneEdges: Uint32Array;
  simmelianWeights: Float64Array;
  edgeWeights: Float64Array;
}

export interface ClusterRefineOptions {
  method?: ClusterRefineMethod | null;
  maxIterations?: number | null;
  kmeansNInit?: number | null;
  kmeansMaxIterations?: number | null;
  shiftStep?: number | null;
  margin?: number | null;
  geomEps?: number | null;
  seed?: number | bigint | null;
}

export interface GroupInABoxOptions {
  boxMode?: GibBoxLayoutMode | null;
  intraMode?: GibIntraLayoutMode | null;
  totalWidth?: number | null;
  totalHeight?: number | null;
  boxPadding?: number | null;
  intraIterations?: number | null;
  fdIterations?: number | null;
  fitBounds?: boolean | null;
  geomEps?: number | null;
  clusterWeights?: Float64Array | Float32Array | number[] | null;
  seed?: number | bigint | null;
}

export interface GibBoxRecord {
  clusterId: number;
  xMin: number;
  xMax: number;
  yMin: number;
  yMax: number;
  nodeCount: number;
  weight: number;
}

export interface GTreeOptions {
  maxIterations?: number | null;
  padding?: number | null;
  compactTMax?: number | null;
  minEdgeDist?: number | null;
  maxStage2FinalIters?: number | null;
  seed?: number | bigint | null;
}

export interface ForbidOptions {
  variant?: ForbidVariant | null;
  maxScaleIters?: number | null;
  sgdIterations?: number | null;
  sparseK?: number | null;
  overlapWeightK?: number | null;
  scaleStep?: number | null;
  padding?: number | null;
  minEdgeDist?: number | null;
  minTargetDist?: number | null;
  sgd2Eps?: number | null;
  seed?: number | bigint | null;
}

export interface KMeansOptions {
  k?: number | null;
  maxIterations?: number | null;
  tol?: number | null;
  nInit?: number | null;
  seed?: number | bigint | null;
}

export interface LouvainOptions {
  maxPasses?: number | null;
  resolution?: number | null;
  minModularityGain?: number | null;
  seed?: number | bigint | null;
}

export interface SpectralClusteringOptions {
  k?: number | null;
  maxEigenIterations?: number | null;
  eigenTol?: number | null;
  kmeansMaxIterations?: number | null;
  kmeansTol?: number | null;
  seed?: number | bigint | null;
}

export interface TreemapOptions {
  width?: number | null;
  height?: number | null;
  x?: number | null;
  y?: number | null;
}

export interface ProjectClusteredLayoutOptions {
  spreadRadius?: number | null;
  jitterScale?: number | null;
  seed?: number | bigint | null;
}

export interface PartitionAgreementRecord {
  ari: number;
  ami: number;
  homogeneity: number;
  completeness: number;
  vMeasure: number;
  fmi: number;
}

export interface ClassDensityRecord {
  cdm: number;
  hdm: number;
}

export interface NorMetricsRecord {
  ooNni: number;
  spChA: number;
  gsBbIar: number;
  nmDmImse: number;
  elRsd: number;
}
`;

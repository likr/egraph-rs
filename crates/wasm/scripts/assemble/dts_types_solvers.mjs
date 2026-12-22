export const solverEnumAndPrimaryTypeDecls = `export interface AmgPcgOptions {
  relTol?: number | null;
  absTol?: number | null;
  maxIterations?: number | null;
  theta?: number | null;
  maxLevels?: number | null;
  maxCoarseSize?: number | null;
  preSweeps?: number | null;
  postSweeps?: number | null;
  maxAggSize?: number | null;
  diagEps?: number | null;
  eigEps?: number | null;
  symTol?: number | null;
  residualRecomputeInterval?: number | null;
  stalledCoarsestSgsSweeps?: number | null;
  smootherDiagEps?: number | null;
  jacobiCoarsestMaxSweeps?: number | null;
  jacobiCoarsestTol?: number | null;
  cyclePolicy?: AmgCyclePolicy | null;
  seed?: number | bigint | null;
  randomizeTies?: boolean | null;
  nearNullspace?: Float64Array | number[] | null;
}

export interface EffectiveResistanceOptions {
  jlDim?: number | null;
  seed?: number | bigint | null;
  weightsAreLengths?: boolean | null;
  exact?: boolean | null;
  exactMaxNodes?: number | null;
  maxExactNodes?: number | null;
  exactJacobiMaxSweeps?: number | null;
  exactJacobiTol?: number | null;
  linkResistanceEps?: number | null;
  eigEps?: number | null;
  relTol?: number | null;
  maxIterations?: number | null;
}

export interface ResistanceCurvatureFlowOptions extends EffectiveResistanceOptions {
  steps?: number | null;
  eta?: number | null;
  kappaMax?: number | null;
  minEdgeLength?: number | null;
  hyperbolicThreshold?: number | null;
  sphericalThreshold?: number | null;
  torusStdThreshold?: number | null;
  torusDegCvThreshold?: number | null;
}

export interface TsNetOptions {
  target?: TargetKind | null;
  backend?: TsNetBackend | null;
  stages?: readonly (TsNetStage | TsNetStageOptions)[] | null;
  stageIterations?: readonly number[] | Uint32Array | null;
  learningRate?: number | null;
  perplexityC?: number | null;
  minPerplexity?: number | null;
  maxPerplexity?: number | null;
  exaggeration?: number | null;
  lambdaCStage1?: number | null;
  lambdaCStage2?: number | null;
  lambdaCStage3?: number | null;
  lambdaRStage2?: number | null;
  lambdaRStage3?: number | null;
  momentum?: number | null;
  epsilonR?: number | null;
  theta?: number | null;
  quadtreeMaxDepth?: number | null;
  coincidentDistSq?: number | null;
  minTotalZ?: number | null;
  entropyMinDist?: number | null;
  minLambdaSum?: number | null;
  power?: number | null;
  sigmaIters?: number | null;
  sigmaTolerance?: number | null;
  rowNormalize?: boolean | null;
  jacobiPrecondition?: boolean | null;
  intervals?: number | null;
  interpolationOrder?: InterpolationOrder | null;
  minGridDim?: number | null;
  maxGridDim?: number | null;
  gridPolicy?: IbFftGridPolicy | { kind: string; nx?: number; ny?: number; intervals?: number; minGridDim?: number; maxGridDim?: number } | null;
  softeningPolicy?: KernelSofteningPolicy | { kind: string; softeningSq?: number; scale?: number } | null;
  kernelCompensation?: KernelCompensationPolicy | { kind: string; scale?: number; blend?: number } | null;
  repulsionKernel?: FieldRepulsionKernel | FieldRepulsionKernelLike | null;
  finalLrFloor?: number | null;
  alphaUpdateInterval?: number | null;
  lrWarmupSteps?: number | null;
  maxStepNorm?: number | null;
  adaptiveGains?: boolean | null;
  entropyKernel?: EntropyKernel | null;
  kernelCacheTolerance?: number | null;
  continuousExagCosine?: boolean | null;
  stage3DecayTetherToZero?: boolean | null;
  coarseMax2hopPerNode?: number | null;
  accelPolicy?: FieldAccelPolicy | FieldAccelPolicyLike | null;
  scaleNormalizedPolish?: ScaleNormalizedPolishConfig | ScaleNormalizedPolishOptions | null;
  amariAlpha?: number | null;
  exaggerationSchedule?: ExaggerationSchedulePolicy | { kind: string; margin?: number } | null;
  releaseDamping?: ExaggerationReleasePolicy | { kind: string } | null;
  seed?: number | bigint | null;
}

export interface TsNetRnOptions extends TsNetOptions {
  w2?: number | null;
  max2hopPerNode?: number | null;
  stageTwoHopCaps?: readonly (number | null)[] | null;
  hop2Budget?: Hop2Budget | { kind: string; alpha?: number } | null;
  oneHopWeighting?: OneHopWeightingMode | { kind: string; exp?: number } | null;
  twoHopScoring?: TwoHopScoringMode | null;
  twoHopWeighting?: TwoHopWeightingMode | null;
  use2hopPathScores?: boolean | null;
  stageW2?: readonly (number | null)[] | null;
  stageHop2Budgets?: readonly (Hop2Budget | { kind: string; alpha?: number } | null)[] | null;
  bridgeComp?: BridgeCompConfig | BridgeCompensationOptions | null;
}

export interface TsNetRowNormalizedOptions extends TsNetRnOptions {
  degreeBeta?: number | null;
  degDecay?: number | null;
  mode?: TwoHopSamplingMode | null;
  maxBridgeDegree?: number | null;
  metricAnchor?: UnifiedMetricAnchor | null;
}

export interface TsNetKnnOptions extends TsNetOptions {
  perplexities?: Float64Array | number[] | null;
  uniformPerplexity?: number | null;
}

export interface TsNetPartialBfsOptions extends TsNetOptions {
  k?: number | null;
  uniformPerplexity?: number | null;
}

export interface TsNetStageOptions {
  iterations?: number | null;
  exaggeration?: number | null;
  lambdaKl?: number | null;
  lambdaC?: number | null;
  lambdaR?: number | null;
  lambdaMetric?: number | null;
  coercive1hop?: number | null;
  spring1hop?: number | null;
  springDeadzone?: number | null;
  momentum?: number | null;
  learningRate?: number | null;
  w2?: number | null;
  hop2Budget?: Hop2Budget | { kind: string; alpha?: number } | null;
  useCoarse2hop?: boolean | null;
}

export interface SgdScheduleOptions {
  target?: TargetKind | null;
  iterations?: number | null;
  eps?: number | null;
  kind?: SgdScheduleKind | null;
  stepScale?: number | null;
  maxMu?: number | null;
  seed?: number | bigint | null;
}

export interface SgdPairsOptions extends SgdScheduleOptions {
  dji?: Float32Array | number[] | null;
  wij?: Float32Array | number[] | null;
  wji?: Float32Array | number[] | null;
}

export interface SgdPairsWithHingesOptions extends SgdScheduleOptions {
  springSrc: Uint32Array | number[];
  springTgt: Uint32Array | number[];
  springDij: Float32Array | number[];
  hingeSrc: Uint32Array | number[];
  hingeTgt: Uint32Array | number[];
  hingeDij: Float32Array | number[];
  springDji?: Float32Array | number[] | null;
  springWij?: Float32Array | number[] | null;
  springWji?: Float32Array | number[] | null;
  hingeDji?: Float32Array | number[] | null;
  hingeWij?: Float32Array | number[] | null;
  hingeWji?: Float32Array | number[] | null;
}

export interface SgdPackedSymmetricOptions extends SgdScheduleOptions {
  weights?: Float32Array | number[] | null;
  isHinge?: Uint8Array | number[] | null;
}

export interface RandomPairSgdOptions extends SgdScheduleOptions {
  pairsPerNode?: number | null;
}

export interface OmegaSgdOptions extends SgdScheduleOptions {
  k?: number | null;
  minDist?: number | null;
}

export interface StreamingNegativeOptions extends SgdScheduleOptions {
  negativesPerNode?: number | null;
  targetDistance?: number | null;
  weight?: number | null;
  hingeOnly?: boolean | null;
}

export interface SparseBarrierOptions extends SgdScheduleOptions {
  pivots?: Uint32Array | number[] | null;
  max2hopPerNode?: number | null;
  hingeRepulsion?: boolean | null;
  deltaRel?: number | null;
  barrierSym?: BarrierSymmetry | null;
  omega1?: number | null;
  omega2?: number | null;
  gammaNon2?: number | null;
  htRepulsion?: boolean | null;
  minRatio?: number | null;
  epsDist?: number | null;
  negPerNode?: number | null;
  numPivots?: number | null;
  corePivots?: boolean | null;
  degreeWeightBeta?: number | null;
}

export interface SparseBarrierDogOptions extends SparseBarrierOptions {
  degree?: number | null;
  numLandmarks?: number | null;
  minDegree?: number | null;
  jlDim?: number | null;
  degreeNormalize?: boolean | null;
  pExp?: number | null;
  epsPsd?: number | null;
  epsSim?: number | null;
  tCoarse?: number | null;
  t1?: number | null;
  t2?: number | null;
  alpha?: number | null;
  betaFloor?: number | null;
  powerIters?: number | null;
  powerSafetyFactor?: number | null;
  lanczosSteps?: number | null;
  safetyFactor?: number | null;
  lanczosSafetyFactor?: number | null;
}

export interface GuMapOptions {
  target?: TargetKind | null;
  iterations?: number | null;
  negativeSampleRate?: number | null;
  learningRate?: number | null;
  minDist?: number | null;
  spread?: number | null;
  a?: number | null;
  b?: number | null;
  sigmaIters?: number | null;
  sigmaTolerance?: number | null;
  symmetricNegative?: boolean | null;
  tier2Margin?: number | null;
  minDistSqClamp?: number | null;
  repulsiveDistSqEps?: number | null;
  gradClamp?: number | null;
  epsDist?: number | null;
  seed?: number | bigint | null;
}

export interface GuMapDogOptions extends GuMapOptions {
  max2hopPerNode?: number | null;
  degree?: number | null;
  numLandmarks?: number | null;
  minDegree?: number | null;
  jlDim?: number | null;
  degreeNormalize?: boolean | null;
  pExp?: number | null;
  epsPsd?: number | null;
  epsSim?: number | null;
  tCoarse?: number | null;
  t1?: number | null;
  t2?: number | null;
  alpha?: number | null;
  betaFloor?: number | null;
  powerIters?: number | null;
  powerSafetyFactor?: number | null;
  lanczosSteps?: number | null;
  safetyFactor?: number | null;
  lanczosSafetyFactor?: number | null;
}

export interface GuMapLandmarksOptions extends GuMapOptions {
  max2hopPerNode?: number | null;
}

export interface SpatialRefinerOptions {
  iterations?: number | null;
  kCap?: number | null;
  marginScale?: number | null;
  wAnchor?: number | null;
  wAnchor2?: number | null;
  wFn?: number | null;
  wFp?: number | null;
  fnShrink?: number | null;
  roundDecay?: number | null;
  kCapDecay?: number | null;
  kCapMin?: number | null;
  sgdIterations?: number | null;
  eps?: number | null;
  hingeFp?: boolean | null;
  minSepRatio?: number | null;
  wSep?: number | null;
  maxWeightRatio?: number | null;
  twoHopStrategy?: TwoHopRefinerStrategy | { kind: string; nonHubDegreeThreshold?: number | null; max2hopPerNode?: number } | null;
  seed?: number | bigint | null;
}

export interface StressMajorizationOptions {
  target?: TargetKind | null;
  backend?: StressMajorizationBackend | null;
  epsilon?: number | null;
  maxIterations?: number | null;
  pcgTolerance?: number | null;
  pcgMaxIterations?: number | null;
  minNorm?: number | null;
  backtrackAlphas?: Float64Array | number[] | null;
  sparsification?: StressSparsificationPolicy | { kind: string; epsilon?: number; seed?: number | bigint } | null;
}

export interface KamadaKawaiOptions {
  target?: TargetKind | null;
  eps?: number | null;
  maxInnerIters?: number | null;
  maxIterations?: number | null;
  hessianDetTol?: number | null;
  minSeparation?: number | null;
  maxNewtonStep?: number | null;
}

export interface TFdpOptions {
  target?: TargetKind | null;
  backend?: FieldRepulsionBackend | null;
  iterations?: number | null;
  learningRate?: number | null;
  momentum?: number | null;
  theta?: number | null;
  quadtreeMaxDepth?: number | null;
  coincidentDistSq?: number | null;
  minTotalZ?: number | null;
  entropyMinDist?: number | null;
  alpha?: number | null;
  gamma?: number | null;
  rhoStart?: number | null;
  rhoEnd?: number | null;
  rhoPower?: number | null;
  interpolationOrder?: InterpolationOrder | null;
  intervals?: number | null;
  minGridDim?: number | null;
  maxGridDim?: number | null;
  seed?: number | bigint | null;
}

export interface IbUmapOptions {
  target?: TargetKind | null;
  max2hopPerNode?: number | null;
  backend?: FieldRepulsionBackend | null;
  iterations?: number | null;
  learningRate?: number | null;
  minDist?: number | null;
  spread?: number | null;
  a?: number | null;
  b?: number | null;
  cK?: number | null;
  repulsiveEps?: number | null;
  tauScale?: number | null;
  tier2Margin?: number | null;
  minDistSqClamp?: number | null;
  epsDist?: number | null;
  hubDamping?: boolean | null;
  hubDampingMode?: IbUmapHubDamping | IbUmapHubDampingLike | null;
  hubEta?: Float64Array | number[] | null;
  normalizeAttractionByMedianRowSum?: boolean | null;
  theta?: number | null;
  quadtreeMaxDepth?: number | null;
  coincidentDistSq?: number | null;
  minTotalZ?: number | null;
  entropyMinDist?: number | null;
  sigmaIters?: number | null;
  sigmaTolerance?: number | null;
  degrees?: Uint32Array | number[] | null;
  interpolationOrder?: InterpolationOrder | null;
  intervals?: number | null;
  minGridDim?: number | null;
  maxGridDim?: number | null;
  degree?: number | null;
  numLandmarks?: number | null;
  minDegree?: number | null;
  jlDim?: number | null;
  degreeNormalize?: boolean | null;
  pExp?: number | null;
  epsPsd?: number | null;
  epsSim?: number | null;
  tCoarse?: number | null;
  t1?: number | null;
  t2?: number | null;
  alpha?: number | null;
  betaFloor?: number | null;
  powerIters?: number | null;
  powerSafetyFactor?: number | null;
  lanczosSteps?: number | null;
  safetyFactor?: number | null;
  lanczosSafetyFactor?: number | null;
  seed?: number | bigint | null;
}

export interface SnapTFdpOptions {
  target?: TargetKind | null;
  iterations?: number | null;
  negativesPerEdge?: number | null;
  learningRate?: number | null;
  alpha?: number | null;
  repulsionScale?: number | null;
  rhoStart?: number | null;
  rhoEnd?: number | null;
  rhoPower?: number | null;
  degreeBeta?: number | null;
  boundedAttraction?: boolean | null;
  maxAttrStep?: number | null;
  maxRepStep?: number | null;
  seed?: number | bigint | null;
}
`;

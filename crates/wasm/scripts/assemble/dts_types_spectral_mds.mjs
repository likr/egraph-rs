export const spectralMdsAndNeighborhoodTypeDecls = `export interface ChebyshevDogKernelOptions {
  t1?: number | null;
  t2?: number | null;
  alpha?: number | null;
  betaFloor?: number | null;
  degree?: number | null;
  numLandmarks?: number | null;
  minDegree?: number | null;
  jlDim?: number | null;
  epsPsd?: number | null;
  lambdaMax?: number | null;
  tailL1Tol?: number | null;
  tileCols?: number | null;
  seed?: number | bigint | null;
}

export interface PacmapGraphOptions {
  target?: TargetKind | null;
  nNeighbors?: number | null;
  mnRatio?: number | null;
  fpRatio?: number | null;
  phaseIterations?: readonly [number, number, number] | Uint32Array | number[] | null;
  learningRate?: number | null;
  keepAll1hop?: boolean | null;
  max1hopPerNode?: number | null;
  degreeWeightBeta?: number | null;
  numLandmarks?: number | null;
  adamBeta1?: number | null;
  adamBeta2?: number | null;
  adamEps?: number | null;
  smoothPhase3MnDecay?: boolean | null;
  resetAdamOnPhase?: boolean | null;
  seed?: number | bigint | null;
}

export interface ClassicalMdsOptions {
  target?: TargetKind | null;
  dims?: number | null;
  eigEps?: number | null;
  tol?: number | null;
  maxSweeps?: number | null;
}

export interface PivotMdsGeneratorOptions {
  target?: TargetKind | null;
  dims?: number | null;
  numPivots?: number | null;
  minDegree?: number | null;
  targetStd?: number | null;
  tileNodes?: number | null;
  pivots?: Uint32Array | number[] | null;
  seed?: number | bigint | null;
}

export interface RdMdsGeneratorOptions {
  target?: TargetKind | null;
  dims?: number | null;
  eigEps?: number | null;
  tol?: number | null;
  maxIterations?: number | null;
  degreeNormalize?: boolean | null;
  targetStd?: number | null;
  seed?: number | bigint | null;
}

export interface RdMdsFromEigenpairsOptions {
  target?: TargetKind | null;
  dims?: number | null;
  eigEps?: number | null;
  degreeNormalize?: boolean | null;
  targetStd?: number | null;
  seed?: number | bigint | null;
  numNodes?: number | null;
}

export interface KorenSpectralGeneratorOptions {
  target?: TargetKind | null;
  dims?: number | null;
  targetStd?: number | null;
  tol?: number | null;
  maxIterations?: number | null;
  seed?: number | bigint | null;
}

export interface DogVaradhanOptions {
  degree?: number | null;
  coarseDegree?: number | null;
  numLandmarks?: number | null;
  minDegree?: number | null;
  jlDim?: number | null;
  lambdaMax?: number | null;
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

export interface ChebyshevHeatSpmvOptions {
  degree?: number | null;
  lambdaMax?: number | null;
  lanczosSteps?: number | null;
  safetyFactor?: number | null;
  tailL1Tol?: number | null;
  tileCols?: number | null;
  seed?: number | bigint | null;
}

export interface ChebyshevDogJlOptions {
  jlDim?: number | null;
  degree?: number | null;
  degreeNormalize?: boolean | null;
  epsPsd?: number | null;
  t1?: number | null;
  t2?: number | null;
  alpha?: number | null;
  lambdaMax?: number | null;
  lanczosSteps?: number | null;
  safetyFactor?: number | null;
  tailL1Tol?: number | null;
  tileCols?: number | null;
  scaleVec?: Float64Array | number[] | null;
  seed?: number | bigint | null;
}

export interface AnisotropicLaplacianOptions {
  alpha?: number | null;
  beta?: number | null;
  degreeReg?: number | null;
  degreeCap?: number | null;
  reweightedDegreeNorm?: boolean | null;
}

export interface SpectralEigenOptions {
  nModes?: number | null;
  tol?: number | null;
  maxIterations?: number | null;
  subspaceDim?: number | null;
  laplacianShift?: number | null;
  maxSweeps?: number | null;
  seed?: number | bigint | null;
}

export interface SpectralEmbeddingOptions {
  dim?: number | null;
  p?: number | null;
  t?: number | null;
  tol?: number | null;
  maxIterations?: number | null;
  eigEps?: number | null;
  seed?: number | bigint | null;
}

export interface TwoHopModeOptions {
  max2hopPerNode?: number | null;
  mode?: TwoHopSamplingMode | null;
  maxBridgeDegree?: number | null;
  seed?: number | bigint | null;
}

export interface PerplexityOptions {
  c?: number | null;
  minPerplexity?: number | null;
  maxPerplexity?: number | null;
}

export interface HybridAdaptiveKnnOptions {
  kFactor?: number | null;
  marginGap?: number | null;
  coarseDim?: number | null;
  rerankFactor?: number | null;
  k?: number | null;
  maxRowK?: number | null;
}

export interface KnnProbabilitiesOptions {
  power?: number | null;
  sigmaIters?: number | null;
  sigmaTolerance?: number | null;
  minProbSum?: number | null;
  perplexityMargin?: number | null;
  rowNormalize?: boolean | null;
}

export interface FuzzySimplicialSetOptions {
  sigmaIters?: number | null;
  sigmaTolerance?: number | null;
  fuzzyThreshold?: number | null;
}

export interface FindAbParamsOptions {
  abFitNumSamples?: number | null;
}

export interface Gumap12hopPriorityCsrOptions {
  u1: Uint32Array | number[];
  v1: Uint32Array | number[];
  d1: Float64Array | number[];
  u2: Uint32Array | number[];
  v2: Uint32Array | number[];
  d2: Float64Array | number[];
  tier2Margin?: number | null;
}

export interface RobustNormalizeOptions {
  targetStd?: number | null;
  quantile?: number | null;
  seed?: number | bigint | null;
}
`;

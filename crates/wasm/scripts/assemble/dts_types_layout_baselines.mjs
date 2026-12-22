export const layoutBaselineAndProgressiveTypeDecls = `export interface HdeOptions {
  target?: TargetKind | null;
  dims?: number | null;
  dimensions?: number | null;
  seed?: number | bigint | null;
  tol?: number | null;
  maxSweeps?: number | null;
  normalize?: boolean | null;
  pivots?: Uint32Array | number[] | null;
}

export interface HdeNdOptions extends HdeOptions {
  outputDims?: number | null;
}

export interface OrtmannSparseStressOptions {
  target?: TargetKind | null;
  numPivots?: number | null;
  pivotStrategy?: OrtmannPivotStrategy | null;
  iterations?: number | null;
  etaMax?: number | null;
  etaMin?: number | null;
  eps?: number | null;
  seed?: number | bigint | null;
}

export interface LargeVisOptions {
  target?: TargetKind | null;
  iterations?: number | null;
  negativeSamples?: number | null;
  gamma?: number | null;
  initialLr?: number | null;
  minLr?: number | null;
  degreeExponent?: number | null;
  symmetricNegative?: boolean | null;
  seed?: number | bigint | null;
}

export interface DrGraphOptions {
  target?: TargetKind | null;
  kOrder?: number | null;
  negativeSamples?: number | null;
  b?: number | null;
  gammaCoarse?: number | null;
  gammaFine?: number | null;
  coarsenStopRatio?: number | null;
  iterations?: number | null;
  initialLr?: number | null;
  minLr?: number | null;
  symmetricNegative?: boolean | null;
  seed?: number | bigint | null;
}

export interface GraphCneOptions {
  target?: TargetKind | null;
  objective?: GraphCneObjective | null;
  negativeSamples?: number | null;
  iterations?: number | null;
  initialLr?: number | null;
  minLr?: number | null;
  repulsionWeight?: number | null;
  rowNormalize?: boolean | null;
  seed?: number | bigint | null;
}

export interface MaxentStressOptions {
  target?: TargetKind | null;
  backend?: ForceBackend | null;
  q?: number | null;
  alphaInit?: number | null;
  alphaDecay?: number | null;
  alphaMin?: number | null;
  stages?: number | null;
  stepsPerStage?: number | null;
  tol?: number | null;
  cgTol?: number | null;
  cgMaxIters?: number | null;
  theta?: number | null;
  useBarnesHut?: boolean | null;
  epsSq?: number | null;
  collapsedSpanEps?: number | null;
  minNormSqSum?: number | null;
  seed?: number | bigint | null;
}

export interface GripOptions {
  roundsMin?: number | null;
  roundsMax?: number | null;
  localNeighborhoodSize?: number | null;
  repulsionScale?: number | null;
  edgeLength?: number | null;
  tempR?: number | null;
  tempS?: number | null;
  minSeparationSqFactor?: number | null;
  coincidentSqFactor?: number | null;
  treemapPadding?: number | null;
  seed?: number | bigint | null;
}

export interface GemOptions {
  edgeLength?: number | null;
  gravity?: number | null;
  tInit?: number | null;
  tMax?: number | null;
  tMin?: number | null;
  maxIterations?: number | null;
  oscillationAngle?: number | null;
  rotationAngle?: number | null;
  oscillationSensitivity?: number | null;
  rotationSensitivity?: number | null;
  perturbation?: number | null;
  minDistSq?: number | null;
  minNorm?: number | null;
  seed?: number | bigint | null;
}

export interface SelOptions {
  treeDepth?: number | null;
  pqMaxPops?: number | null;
  mapping?: SelWeightMapping | null;
  layoutBackend?: SelLayoutBackend | null;
  iterations?: number | null;
  unassignedEntropySentinel?: number | null;
  seed?: number | bigint | null;
  frConfig?: FruchtermanReingoldOptions | null;
  tFdpConfig?: TFdpOptions | null;
}

export interface PfsPrimeOptions {
  padding?: number | null;
  seed?: number | bigint | null;
}

export interface SfcOptions {
  curve?: SfcCurveKind | null;
  scale?: number | null;
  resolutionOrder?: number | null;
  maxOrder?: number | null;
  seed?: number | bigint | null;
}

export interface CompoundRectRecord {
  centerX: number;
  centerY: number;
  width: number;
  height: number;
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
}

export interface AugmentedClusterGraphResult {
  graph: Graph;
  parents: Int32Array;
}

export interface CoseOptions {
  parents?: Int32Array | Uint32Array | readonly (number | null | undefined)[] | null;
  compoundFlags?: readonly boolean[] | Uint8Array | null;
  widths?: Float32Array | Float64Array | readonly number[] | null;
  heights?: Float32Array | Float64Array | readonly number[] | null;
  padding?: number | null;
  defaultNodeWidth?: number | null;
  defaultNodeHeight?: number | null;
  seed?: number | bigint | null;
  maxIterations?: number | null;
  idealEdgeLength?: number | null;
  nestingFactor?: number | null;
  edgeElasticity?: number | null;
  repulsionStrength?: number | null;
  repulsionRange?: number | null;
  gravityStrength?: number | null;
  compoundGravityStrength?: number | null;
  initialTemperature?: number | null;
  coolingFactor?: number | null;
  convergenceThreshold?: number | null;
  maxDisplacement?: number | null;
  incremental?: boolean | null;
  repulsionBackend?: CoseRepulsionBackend | null;
}

export interface FcoseFixedConstraint {
  node: number;
  x: number;
  y: number;
}

export interface FcoseRelativeConstraint {
  u: number;
  v: number;
  gap: number;
}

export interface FcoseConstraintsOptions {
  fixed?: readonly (readonly [number, number, number] | FcoseFixedConstraint)[] | null;
  horizontalAlignments?: readonly (Uint32Array | readonly number[])[] | null;
  verticalAlignments?: readonly (Uint32Array | readonly number[])[] | null;
  relativeHorizontal?: readonly (readonly [number, number, number] | FcoseRelativeConstraint)[] | null;
  relativeVertical?: readonly (readonly [number, number, number] | FcoseRelativeConstraint)[] | null;
}

export interface FcoseOptions {
  parents?: Int32Array | Uint32Array | readonly (number | null | undefined)[] | null;
  compoundFlags?: readonly boolean[] | Uint8Array | null;
  widths?: Float32Array | Float64Array | readonly number[] | null;
  heights?: Float32Array | Float64Array | readonly number[] | null;
  padding?: number | null;
  defaultNodeWidth?: number | null;
  defaultNodeHeight?: number | null;
  constraints?: FcoseConstraintsOptions | null;
  quality?: FcoseQuality | null;
  seed?: number | bigint | null;
  maxIterations?: number | null;
  samplingSize?: number | null;
  useSpectralInit?: boolean | null;
  idealEdgeLength?: number | null;
  nestingFactor?: number | null;
  edgeElasticity?: number | null;
  repulsionStrength?: number | null;
  repulsionRange?: number | null;
  gravityStrength?: number | null;
  compoundGravityStrength?: number | null;
  initialTemperature?: number | null;
  phase3TemperatureFactor?: number | null;
  coolingFactor?: number | null;
  convergenceThreshold?: number | null;
  maxDisplacement?: number | null;
  repulsionBackend?: CoseRepulsionBackend | null;
}

export interface YifanHuOptions {
  target?: TargetKind | null;
  backend?: ForceBackend | null;
  maxIterationsPerLevel?: number | null;
  stepSize?: number | null;
  stepRatio?: number | null;
  relativeStrength?: number | null;
  optimalDistance?: number | null;
  theta?: number | null;
  minCoarsenSize?: number | null;
  minCoarsenRatio?: number | null;
  convergenceTolerance?: number | null;
  maxCoarsenLevels?: number | null;
  prolongationJitterFactor?: number | null;
  seed?: number | bigint | null;
}

export interface PrismOptions {
  maxIterations?: number | null;
  maxScaleFactor?: number | null;
  cgMaxIters?: number | null;
  cgTolerance?: number | null;
  padding?: number | null;
  minEdgeDist?: number | null;
  minWeightDist?: number | null;
  innerMajorizationIters?: number | null;
  overlapWeightBoost?: number | null;
  ssorOmega?: number | null;
  overlapMicroDistRatio?: number | null;
  stallNoImproveStreak?: number | null;
  seed?: number | bigint | null;
}

export interface TwinDeclutterOptions {
  epsRel?: number | null;
  rFrac?: number | null;
  rCapRel?: number | null;
  minPairRel?: number | null;
  iterations?: number | null;
  degenerateDiagEps?: number | null;
}

export interface ConstraintProjectorOptions {
  violationTol?: number | null;
  splitLmTol?: number | null;
}

export interface SeparationConstraintLike {
  left: number;
  right: number;
  gap: number;
}

export interface FdebOptions {
  cycles?: number | null;
  s0?: number | null;
  stepsPerCycle?: number | null;
  sStep?: number | null;
  iStep?: number | null;
  springK?: number | null;
  minimumEdgeCompatibility?: number | null;
  minEdgeLen?: number | null;
  minSegDist?: number | null;
  maxSpringAlphaKp?: number | null;
  electrostaticPolicy?: FdebElectrostaticPolicy | null;
}

export interface ProgressiveSolverLike<TLayout = AnyLayout | EdgePolylines> {
  readonly isFinished: boolean;
  readonly iteration: number;
  readonly totalIterations: number | undefined;
  readonly status: SolverStatus;
  step(layout: TLayout): SolverStatus;
  runSteps?(layout: TLayout, steps: number): SolverStatus;
}

export interface ProgressiveFrameContext<TLayout = AnyLayout | EdgePolylines> {
  iteration: number;
  totalIterations: number | undefined;
  status: SolverStatus;
  layout: TLayout;
}

export interface RunProgressiveOptions {
  frameBudgetMs?: number;
  maxStepsPerFrame?: number;
  stepsPerYield?: number;
  signal?: AbortSignal;
}

/**
 * Runs a cooperative iterative solver progressively within a per-frame time budget,
 * yielding back to the browser event loop via \`requestAnimationFrame\` (or \`setTimeout\`
 * in Node.js) between batches.
 */
export function runProgressive<TLayout = AnyLayout | EdgePolylines>(
  solver: ProgressiveSolverLike<TLayout>,
  layout: TLayout,
  onFrame?: ((ctx: ProgressiveFrameContext<TLayout>) => void) | null,
  options?: RunProgressiveOptions | null,
): Promise<ProgressiveFrameContext<TLayout>>;

`;

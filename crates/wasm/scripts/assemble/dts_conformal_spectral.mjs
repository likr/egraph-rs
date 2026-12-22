export const conformalAndSpectralTypeDecls = `export type PivotDistanceArrayLike =
  | Float64Array
  | Float32Array
  | Uint32Array
  | Uint16Array
  | Uint8Array
  | number[];

export type HopDistanceArrayLike =
  | Uint32Array
  | Uint16Array
  | Uint8Array
  | Int32Array
  | number[];

export interface PivotMdsFromDistancesOptions {
  target?: TargetKind | null;
  dims?: number | null;
  targetStd?: number | null;
  seed?: number | bigint | null;
}

export interface AmgDavidsonEigenOptions {
  nModes?: number | null;
  shift?: number | null;
  tol?: number | null;
  maxIterations?: number | null;
  subspaceDim?: number | null;
  blockSize?: number | null;
  relScaleFloor?: number | null;
  seed?: number | bigint | null;
  amgRelTol?: number | null;
  amgAbsTol?: number | null;
  amgMaxIterations?: number | null;
  theta?: number | null;
  maxLevels?: number | null;
  maxCoarseSize?: number | null;
  preSweeps?: number | null;
  postSweeps?: number | null;
  maxAggSize?: number | null;
  diagEps?: number | null;
  eigEps?: number | null;
  symTol?: number | null;
  amgResidualRecomputeInterval?: number | null;
  amgStalledCoarsestSgsSweeps?: number | null;
  amgSmootherDiagEps?: number | null;
  amgJacobiCoarsestMaxSweeps?: number | null;
  amgJacobiCoarsestTol?: number | null;
  cyclePolicy?: AmgCyclePolicy | null;
  randomizeTies?: boolean | null;
}

export interface OrtmannFromPivotsOptions {
  target?: TargetKind | null;
  iterations?: number | null;
  etaMax?: number | null;
  etaMin?: number | null;
  eps?: number | null;
  seed?: number | bigint | null;
}

export type IbUmapHubDampingLike =
  | { kind: "none" }
  | { kind: "inverseDegree" }
  | { kind: "medianRowSum" }
  | { kind: "inverseDegreePower"; exponent: number }
  | { kind: "explicit"; hubEta: Float64Array | number[] };

export type FieldRepulsionKernelLike =
  | { kind: "cauchy" }
  | { kind: "generalizedCauchy"; gamma: number }
  | {
      kind: "screenedCauchy";
      screenFrac: number;
      minScreen?: number | null;
    };

export type MetricAnchorWeightingLike =
  | { kind: "balancedInvD2" }
  | { kind: "inversePower"; power: number }
  | { kind: "longRangeGated"; dGate: number; power: number }
  | {
      kind: "relativeLongRangeGated";
      medianFrac: number;
      power: number;
    };

export interface MetricAnchorOptions {
  numAnchorPivots?: number | null;
  weighting?: MetricAnchorWeighting | MetricAnchorWeightingLike | null;
  softEps?: number | null;
}

export interface MetricAnchorEmbeddingOptions {
  numAnchorPivots?: number | null;
  minDist?: number | null;
  power?: number | null;
  softEps?: number | null;
}

export interface TetherWeightsOptions {
  degreeExponent?: number | null;
}

export type FieldAccelPolicyLike =
  | { kind: "legacyJacobs" }
  | {
      kind: "csafeBchebArn" | "csafeBcheb5Arn";
      kCheb?: number | null;
      lambda0?: number | null;
      virialInit?: boolean | null;
    }
  | {
      kind: "csafePcgArn";
      kCg?: number | null;
      virialInit?: boolean | null;
    };

export interface ScaleNormalizedPolishOptions {
  attrB?: number | null;
  gammaEnd?: number | null;
  polishFrac?: number | null;
}

export interface Evr2GatedBsmScheduleOptions {
  lowEvr2?: number | null;
  spanEvr2?: number | null;
  maxLambdas?: readonly [number, number, number] | Float64Array | number[] | null;
  medianFrac?: number | null;
  power?: number | null;
}

export interface BridgeCompensationOptions {
  bTarget?: number | null;
  maxMult?: number | null;
  rEffMin?: number | null;
}

export interface StressSparsificationOptions {
  epsilon?: number | null;
  seed?: number | bigint | null;
}

export interface EscapeTetherWeightsOptions {
  bThresh?: number | null;
  maxW?: number | null;
}

export type SpectralFilterLike =
  | { kind: "koren" }
  | { kind: "resistance" }
  | { kind: "biharmonicFractional"; alpha: number; cTau: number }
  | { kind: "diffusionMap"; time: number };

export interface SpectralCoordsConfigOptions {
  numModes?: number | null;
  filter?: SpectralFilter | SpectralFilterLike | null;
  zeroTol?: number | null;
  eps?: number | null;
  applyDegInvSqrt?: boolean | null;
  includeTrivialMode?: boolean | null;
  scaleOneHopMedian?: boolean | null;
}

export interface SpectralCoordsFromEigenpairsOptions {
  graph?: Graph | null;
  config?: SpectralCoordsConfig | SpectralCoordsConfigOptions | null;
}

`;

export const conformalAndSpectralDtsReplacements = [
  [
    /export function smallestSymLaplacianEigenpairsAmg\([^;]+\): EigenResult;/,
    "export function smallestSymLaplacianEigenpairsAmg(graph: Graph, options?: AmgDavidsonEigenOptions | null): EigenResult;",
  ],
  [
    /export function extract1hopTetherWeights\([^;]+\): Float32Array;/,
    "export function extract1hopTetherWeights(graph: Graph, probs: SparseProbabilities, options?: TetherWeightsOptions | null): Float32Array;",
  ],
  [
    /export function applyEscapeGatedBridgeCompensation\([^;]+\): BridgeCompReport;/,
    "export function applyEscapeGatedBridgeCompensation(probs: SparseProbabilities, graph: Graph, options?: BridgeCompensationOptions | null): BridgeCompReport;",
  ],
  [
    /export function applyEscapeGatedBridgeCompensationWithConfig\([^;]+\): BridgeCompReport;/,
    "export function applyEscapeGatedBridgeCompensationWithConfig(probs: SparseProbabilities, graph: Graph, config?: BridgeCompConfig | BridgeCompensationOptions | null): BridgeCompReport;",
  ],
  [
    /export function buildEscapeTetherWeights\([^;]+\): Float32Array;/,
    "export function buildEscapeTetherWeights(probs: SparseProbabilities, graph: Graph, options?: EscapeTetherWeightsOptions | null): Float32Array;",
  ],
  [
    /export function evr2GatedBsmSchedule\([^;]+\): Evr2GatedBsmSchedule;/,
    "export function evr2GatedBsmSchedule(evr2GhostFree: number, options?: Evr2GatedBsmScheduleOptions | null): Evr2GatedBsmSchedule;",
  ],
  [
    /(export class FieldAccelPolicy \{[\s\S]*?)static csafeBcheb5Arn\([^;]+\): FieldAccelPolicy;/,
    "$1static csafeBcheb5Arn(options?: { kCheb?: number | null; lambda0?: number | null; virialInit?: boolean | null } | null): FieldAccelPolicy;",
  ],
  [
    /(export class FieldAccelPolicy \{[\s\S]*?)static csafePcgArn\([^;]+\): FieldAccelPolicy;/,
    "$1static csafePcgArn(options?: { kCg?: number | null; virialInit?: boolean | null } | null): FieldAccelPolicy;",
  ],
  [
    /(export class ScaleNormalizedPolishConfig \{[\s\S]*?)constructor\([^;]+\);/,
    "$1constructor(options?: ScaleNormalizedPolishOptions | null);",
  ],
  [
    /(export class BridgeCompConfig \{[\s\S]*?)constructor\([^;]+\);/,
    "$1constructor(options?: BridgeCompensationOptions | null);",
  ],
  [
    /(export class StressSparsificationPolicy \{[\s\S]*?)static pureResistance\([^;]+\): StressSparsificationPolicy;/,
    "$1static pureResistance(options?: StressSparsificationOptions | null): StressSparsificationPolicy;",
  ],
  [
    /(export class StressSparsificationPolicy \{[\s\S]*?)static dualLeverage\([^;]+\): StressSparsificationPolicy;/,
    "$1static dualLeverage(options?: StressSparsificationOptions | null): StressSparsificationPolicy;",
  ],
  [
    /(export class PivotMdsReportResult \{[\s\S]*?)layout\(\): any;/,
    "$1layout(): Layout2d | Layout3d | LayoutNd;",
  ],
  [
    /(export class SgdSolver \{[\s\S]*?)static ortmannSparseStressFromPivots\([^;]+\): SgdSolver;/,
    "$1static ortmannSparseStressFromPivots(graph: Graph, pivots: Uint32Array | number[], pivotDistancesKn: PivotDistanceArrayLike, options?: OrtmannFromPivotsOptions | null): SgdSolver;",
  ],
  [
    /(export class IbUmapHubDamping \{[\s\S]*?)static explicit\([^;]+\): IbUmapHubDamping;/,
    "$1static explicit(hubEta: Float64Array | number[]): IbUmapHubDamping;",
  ],
  [
    /(export class UnifiedMetricAnchor \{[\s\S]*?)static fromHopPivots\([^;]+\): UnifiedMetricAnchor;/,
    "$1static fromHopPivots(numNodes: number, pivots: Uint32Array | number[], pivotDistances: HopDistanceArrayLike, options?: MetricAnchorOptions | null): UnifiedMetricAnchor;",
  ],
  [
    /(export class UnifiedMetricAnchor \{[\s\S]*?)static fromF64Pivots\([^;]+\): UnifiedMetricAnchor;/,
    "$1static fromF64Pivots(numNodes: number, pivots: Uint32Array | number[], pivotDistances: Float64Array | Float32Array | number[], options?: MetricAnchorOptions | null): UnifiedMetricAnchor;",
  ],
  [
    /(export class UnifiedMetricAnchor \{[\s\S]*?)static fromEmbeddingPivots\([^;]+\): UnifiedMetricAnchor;/,
    "$1static fromEmbeddingPivots(embeddingRowMajor: Float64Array | number[], numNodes: number, dim: number, pivots: Uint32Array | number[], options?: MetricAnchorEmbeddingOptions | null): UnifiedMetricAnchor;",
  ],
  [
    /(export class TsNetSolver \{[\s\S]*?)static _fromProbabilitiesWithConformalNoAnchor\([^;]+\): TsNetSolver;\n\s*static _fromProbabilitiesWithConformalWithAnchor\([^;]+\): TsNetSolver;/,
    "$1static fromProbabilitiesWithConformal(probs: SparseProbabilities, stages: readonly (TsNetStage | TsNetStageOptions)[], edgeTether?: Float32Array | Float64Array | number[] | null, metricAnchor?: UnifiedMetricAnchor | null, options?: TsNetOptions | null): TsNetSolver;",
  ],
  [
    /(export class TsNetSolver \{[\s\S]*?)static _fromGraphRowNormalizedNoAnchor\([^;]+\): TsNetSolver;\n\s*static _fromGraphRowNormalizedWithAnchor\([^;]+\): TsNetSolver;/,
    "$1static fromGraphRowNormalized(graph: Graph, options?: TsNetRowNormalizedOptions | null): TsNetSolver;\n    static fromGraphRowNormalizedWithOptions(graph: Graph, options?: TsNetRowNormalizedOptions | null): TsNetSolver;\n    static fromGraphRowNormalizedWithConformal(graph: Graph, metricAnchor?: UnifiedMetricAnchor | null, options?: TsNetRowNormalizedOptions | null): TsNetSolver;",
  ],
  [
    /(export class SpectralCoordsConfig \{[\s\S]*?)constructor\([^;]+\);/,
    "$1constructor(options?: SpectralCoordsConfigOptions | null);",
  ],
  [
    /(export class SpectralCoords \{[\s\S]*?)static _fromEigenpairsNoGraph\([^;]+\): SpectralCoords;\n\s*static _fromEigenpairsWithGraph\([^;]+\): SpectralCoords;/,
    "$1static fromEigenpairs(eigen: EigenResult, options?: SpectralCoordsFromEigenpairsOptions | null): SpectralCoords;",
  ],
];

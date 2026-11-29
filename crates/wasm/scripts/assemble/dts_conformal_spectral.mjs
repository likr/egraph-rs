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
  | { kind: "inverseDegree" | "inverse_degree" }
  | { kind: "medianRowSum" | "median_row_sum" }
  | { kind: "inverseDegreePower" | "inverse_degree_power"; exponent: number }
  | { kind: "explicit"; hubEta: Float64Array | number[] };

export type FieldRepulsionKernelLike =
  | { kind: "cauchy" }
  | { kind: "generalizedCauchy" | "generalized_cauchy"; gamma: number }
  | {
      kind: "screenedCauchy" | "screened_cauchy";
      screenFrac: number;
      minScreen?: number | null;
    };

export type MetricAnchorWeightingLike =
  | { kind: "balancedInvD2" | "balanced_inv_d2" }
  | { kind: "inversePower" | "inverse_power"; power: number }
  | { kind: "longRangeGated" | "long_range_gated"; dGate: number; power: number }
  | {
      kind: "relativeLongRangeGated" | "relative_long_range_gated";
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

`;

export const conformalAndSpectralDtsReplacements = [
  [
    /export function smallestSymLaplacianEigenpairsAmg\([^;]+\): EigenResult;/,
    "export function smallestSymLaplacianEigenpairsAmg(graph: CsrGraph, options?: AmgDavidsonEigenOptions | null): EigenResult;",
  ],
  [
    /export function extract1hopTetherWeights\([^;]+\): Float32Array;/,
    "export function extract1hopTetherWeights(graph: CsrGraph, probs: SparseProbabilities, options?: TetherWeightsOptions | null): Float32Array;",
  ],
  [
    /(export class PivotMdsReportResult \{[\s\S]*?)layout\(\): any;/,
    "$1layout(): Layout2d | Layout3d | LayoutNd;",
  ],
  [
    /(export class SgdSolver \{[\s\S]*?)static ortmannSparseStressFromPivots\([^;]+\): SgdSolver;/,
    "$1static ortmannSparseStressFromPivots(graph: CsrGraph, pivots: Uint32Array | number[], pivotDistancesKn: PivotDistanceArrayLike, options?: OrtmannFromPivotsOptions | null): SgdSolver;",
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
    "$1static fromF64Pivots(numNodes: number, pivots: Uint32Array | number[], pivotDistances: PivotDistanceArrayLike, options?: MetricAnchorOptions | null): UnifiedMetricAnchor;",
  ],
  [
    /(export class UnifiedMetricAnchor \{[\s\S]*?)static fromEmbeddingPivots\([^;]+\): UnifiedMetricAnchor;/,
    "$1static fromEmbeddingPivots(embeddingRowMajor: Float64Array | number[], numNodes: number, dim: number, pivots: Uint32Array | number[], options?: MetricAnchorEmbeddingOptions | null): UnifiedMetricAnchor;",
  ],
  [
    /(export class TsNetSolver \{[\s\S]*?)static _fromProbabilitiesWithConformalNoAnchor\([^;]+\): TsNetSolver;\n\s*static _fromProbabilitiesWithConformalWithAnchor\([^;]+\): TsNetSolver;/,
    "$1static fromProbabilitiesWithConformal(probs: SparseProbabilities, stages: readonly (TsNetStage | TsNetStageOptions)[], edgeTether?: Float32Array | Float64Array | number[] | null, metricAnchor?: UnifiedMetricAnchor | null, options?: TsNetOptions | null): TsNetSolver;",
  ],
];

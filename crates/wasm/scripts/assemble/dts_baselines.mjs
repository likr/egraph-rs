export const clusterBaselinesDtsReplacements = [
  [
    /(export class LeidenResult \{[\s\S]*?)toRecord\(\): object;/,
    "$1toRecord(): LeidenRecord;",
  ],
  [
    /export function leidenCommunities\([^;]+\): LeidenResult;/,
    "export function leidenCommunities(graph: Graph, options?: LeidenOptions | null): LeidenResult;",
  ],
  [
    /(export class LinLogSolver \{[\s\S]*?)_step2d\(layout: Layout2d\): SolverStatus;/,
    "$1step(layout: Layout2d | Layout3d | LayoutNd): SolverStatus;\n    runSteps(layout: Layout2d | Layout3d | LayoutNd, steps: number): SolverStatus;\n    run(layout: Layout2d | Layout3d | LayoutNd): SolverStatus;\n    energy(layout: Layout2d | Layout3d | LayoutNd): number;\n    _step2d(layout: Layout2d): SolverStatus;",
  ],
  [
    /(export class LinLogSolver \{[\s\S]*?)constructor\(graph: Graph, options: any\);/,
    "$1constructor(graph: Graph, options?: LinLogOptions | null);",
  ],
  [
    /(export class FruchtermanReingoldSolver \{[\s\S]*?)_step2d\(layout: Layout2d\): SolverStatus;/,
    "$1step(layout: AnyLayout): SolverStatus;\n    runSteps(layout: AnyLayout, steps: number): SolverStatus;\n    run(layout: AnyLayout): SolverStatus;\n    _step2d(layout: Layout2d): SolverStatus;",
  ],
  [
    /(export class FruchtermanReingoldSolver \{[\s\S]*?)constructor\(graph: Graph, options: any\);/,
    "$1constructor(graph: Graph, options?: FruchtermanReingoldOptions | null);",
  ],
  [
    /(export class BackboneResult \{[\s\S]*?)toRecord\(\): object;/,
    "$1toRecord(): BackboneRecord;",
  ],
  [
    /export function extractQuadrilateralBackbone\([^;]+\): BackboneResult;/,
    "export function extractQuadrilateralBackbone(graph: Graph, options?: BackboneOptions | null): BackboneResult;",
  ],
  [
    /(export class BackboneSolver \{[\s\S]*?)constructor\(graph: Graph, options: any\);/,
    "$1constructor(graph: Graph, options?: BackboneOptions | null);",
  ],
  [
    /(export class ClusterRefineSolver \{[\s\S]*?)static fromGraph\([^;]+\): ClusterRefineSolver;/,
    "$1static fromGraph(graph: Graph, labels: Uint32Array | number[], options?: ClusterRefineOptions | null): ClusterRefineSolver;",
  ],
  [
    /(export class ClusterRefineSolver \{[\s\S]*?)constructor\([^;]+\);/,
    "$1constructor(labels: Uint32Array | number[], options?: ClusterRefineOptions | null);",
  ],
  [
    /export function refineClusterLayout\([^;]+\): number;/,
    "export function refineClusterLayout(layout: Layout2d, labels: Uint32Array | number[], options?: ClusterRefineOptions | null): number;",
  ],
  [
    /export function squarifiedTreemap\([^;]+\): Float64Array;/,
    "export function squarifiedTreemap(weights: Float64Array | Float32Array | number[], options?: TreemapOptions | null): Float64Array;",
  ],
  [
    /(export class GroupInABoxSolver \{[\s\S]*?)boxes\(\): Array<any>;/,
    "$1boxes(): GibBoxRecord[];",
  ],
  [
    /(export class GroupInABoxSolver \{[\s\S]*?)constructor\([^;]+\);/,
    "$1constructor(graph: Graph, labels: Uint32Array | number[], options?: GroupInABoxOptions | null);",
  ],
  [
    /(export class GTreeOverlapRemoval \{[\s\S]*?)static fromRadii\([^;]+\): GTreeOverlapRemoval;/,
    "$1static fromRadii(radii: Float32Array | number[], options?: GTreeOptions | null): GTreeOverlapRemoval;",
  ],
  [
    /(export class GTreeOverlapRemoval \{[\s\S]*?)constructor\([^;]+\);/,
    "$1constructor(halfWidths: Float32Array | number[], halfHeights: Float32Array | number[], options?: GTreeOptions | null);",
  ],
  [
    /(export class ForbidOverlapRemoval \{[\s\S]*?)static fromRadii\([^;]+\): ForbidOverlapRemoval;/,
    "$1static fromRadii(radii: Float32Array | number[], options?: ForbidOptions | null): ForbidOverlapRemoval;",
  ],
  [
    /(export class ForbidOverlapRemoval \{[\s\S]*?)constructor\([^;]+\);/,
    "$1constructor(halfWidths: Float32Array | number[], halfHeights: Float32Array | number[], options?: ForbidOptions | null);",
  ],
  [
    /(export class PartitionAgreementResult \{[\s\S]*?)toRecord\(\): object;/,
    "$1toRecord(): PartitionAgreementRecord;",
  ],
  [
    /(export class ClassDensityResult \{[\s\S]*?)toRecord\(\): object;/,
    "$1toRecord(): ClassDensityRecord;",
  ],
  [
    /(export class NorMetricsResult \{[\s\S]*?)toRecord\(\): object;/,
    "$1toRecord(): NorMetricsRecord;",
  ],
  [
    /export function partitionAgreement\([^;]+\): PartitionAgreementResult;/,
    "export function partitionAgreement(labelsTrue: Uint32Array | number[], labelsPred: Uint32Array | number[]): PartitionAgreementResult;",
  ],
  [
    /export function classDensityMeasure\([^;]+\): ClassDensityResult;/,
    "export function classDensityMeasure(layout: Layout2d, labels: Uint32Array | number[], options?: ClassDensityOptions | null): ClassDensityResult;",
  ],
  [
    /export function sprawlterNn\([^;]+\): number;/,
    "export function sprawlterNn(layout: Layout2d, halfWidths: Float32Array | number[], halfHeights: Float32Array | number[]): number;",
  ],
  [
    /export function norMetrics\([^;]+\): NorMetricsResult;/,
    "export function norMetrics(graph: Graph, origLayout: Layout2d, adjustedLayout: Layout2d, halfWidths: Float32Array | number[], halfHeights: Float32Array | number[]): NorMetricsResult;",
  ],
  [
    /export function norMetricsWithoutGraph\([^;]+\): NorMetricsResult;/,
    "export function norMetricsWithoutGraph(origLayout: Layout2d, adjustedLayout: Layout2d, halfWidths: Float32Array | number[], halfHeights: Float32Array | number[]): NorMetricsResult;",
  ],
];

export const multilevelStressBaselinesDtsReplacements = [
  [
    /(export class Hde \{[\s\S]*?)generate\(graph: Graph\): any;/,
    "$1generate(graph: Graph): Layout2d | Layout3d | LayoutNd;",
  ],
  [
    /(export class Hde \{[\s\S]*?)constructor\(options: any\);/,
    "$1constructor(options?: HdeOptions | null);",
  ],
  [
    /export function hde\([^;]+\): Layout2d;/,
    "export function hde(graph: Graph, options?: HdeOptions | null): Layout2d;",
  ],
  [
    /export function hdeNd\([^;]+\): LayoutNd;/,
    "export function hdeNd(graph: Graph, options?: HdeNdOptions | null): LayoutNd;",
  ],
  [
    /static ortmannSparseStress\(graph: Graph, options: any\): SgdSolver;/,
    "static ortmannSparseStress(graph: Graph, options?: OrtmannSparseStressOptions | null): SgdSolver;",
  ],
  [
    /(export class LargeVisSolver \{[\s\S]*?)_step2d\(layout: Layout2d\): SolverStatus;/,
    "$1step(layout: AnyLayout): SolverStatus;\n    runSteps(layout: AnyLayout, steps: number): SolverStatus;\n    run(layout: AnyLayout): SolverStatus;\n    _step2d(layout: Layout2d): SolverStatus;",
  ],
  [
    /(export class LargeVisSolver \{[\s\S]*?)constructor\(graph: Graph, options: any\);/,
    "$1constructor(graph: Graph, options?: LargeVisOptions | null);",
  ],
  [
    /(export class DrGraphSolver \{[\s\S]*?)_step2d\(layout: Layout2d\): SolverStatus;/,
    "$1step(layout: AnyLayout): SolverStatus;\n    runSteps(layout: AnyLayout, steps: number): SolverStatus;\n    run(layout: AnyLayout): SolverStatus;\n    _step2d(layout: Layout2d): SolverStatus;",
  ],
  [
    /(export class DrGraphSolver \{[\s\S]*?)constructor\(graph: Graph, options: any\);/,
    "$1constructor(graph: Graph, options?: DrGraphOptions | null);",
  ],
  [
    /(export class GraphCneSolver \{[\s\S]*?)_step2d\(layout: Layout2d\): SolverStatus;/,
    "$1step(layout: AnyLayout): SolverStatus;\n    runSteps(layout: AnyLayout, steps: number): SolverStatus;\n    run(layout: AnyLayout): SolverStatus;\n    _step2d(layout: Layout2d): SolverStatus;",
  ],
  [
    /(export class GraphCneSolver \{[\s\S]*?)constructor\(graph: Graph, options: any\);/,
    "$1constructor(graph: Graph, options?: GraphCneOptions | null);",
  ],
  [
    /(export class MaxentStressSolver \{[\s\S]*?)_step2d\(layout: Layout2d\): SolverStatus;/,
    "$1step(layout: Layout2d | Layout3d | LayoutNd): SolverStatus;\n    runSteps(layout: Layout2d | Layout3d | LayoutNd, steps: number): SolverStatus;\n    run(layout: Layout2d | Layout3d | LayoutNd): SolverStatus;\n    _step2d(layout: Layout2d): SolverStatus;",
  ],
  [
    /(export class MaxentStressSolver \{[\s\S]*?)constructor\(graph: Graph, options: any\);/,
    "$1constructor(graph: Graph, options?: MaxentStressOptions | null);",
  ],
  [
    /(export class GripSolver \{[\s\S]*?)constructor\(graph: Graph, options: any\);/,
    "$1constructor(graph: Graph, options?: GripOptions | null);",
  ],
  [
    /(export class GemSolver \{[\s\S]*?)constructor\(graph: Graph, options: any\);/,
    "$1constructor(graph: Graph, options?: GemOptions | null);",
  ],
  [
    /(export class SelLayoutSolver \{[\s\S]*?)constructor\(graph: Graph, options: any\);/,
    "$1constructor(graph: Graph, options?: SelOptions | null);",
  ],
  [
    /(export class PfsPrimeOverlapRemoval \{[\s\S]*?)static fromRadii\([^;]+\): PfsPrimeOverlapRemoval;/,
    "$1static fromRadii(radii: Float32Array | number[], options?: PfsPrimeOptions | null): PfsPrimeOverlapRemoval;",
  ],
  [
    /(export class PfsPrimeOverlapRemoval \{[\s\S]*?)constructor\([^;]+\);/,
    "$1constructor(halfWidths: Float32Array | number[], halfHeights: Float32Array | number[], options?: PfsPrimeOptions | null);",
  ],
  [
    /(export class SfcLayout \{[\s\S]*?)constructor\(graph: Graph, options: any\);/,
    "$1constructor(graph: Graph, options?: SfcOptions | null);",
  ],
  [
    /export function augmentGraphWithClusterParents\([^;]+\): any;/,
    "export function augmentGraphWithClusterParents(graph: Graph, clusterIds: Uint32Array | number[]): AugmentedClusterGraphResult;",
  ],
  [
    /(export class CoseSolver \{[\s\S]*?)compoundBounds\(\): Array<any>;/,
    "$1compoundBounds(): CompoundRectRecord[];",
  ],
  [
    /(export class CoseSolver \{[\s\S]*?)constructor\(graph: Graph, options: any\);/,
    "$1constructor(graph: Graph, options?: CoseOptions | null);",
  ],
  [
    /(export class FcoseDraftGenerator \{[\s\S]*?)compoundBounds\(\): Array<any>;/,
    "$1compoundBounds(): CompoundRectRecord[];",
  ],
  [
    /(export class FcoseDraftGenerator \{[\s\S]*?)constructor\(graph: Graph, options: any\);/,
    "$1constructor(graph: Graph, options?: FcoseOptions | null);",
  ],
  [
    /(export class FcoseSolver \{[\s\S]*?)compoundBounds\(\): Array<any>;/,
    "$1compoundBounds(): CompoundRectRecord[];",
  ],
  [
    /(export class FcoseSolver \{[\s\S]*?)constructor\(graph: Graph, options: any\);/,
    "$1constructor(graph: Graph, options?: FcoseOptions | null);",
  ],
];

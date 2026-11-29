import { SgdSolver, TargetKind } from "egraph";
import { CITATIONS } from "../citations";
import { Layout3dPage } from "../components/Layout3dPage";

const createSolver = ({ graph, numNodes, seed }) =>
  SgdSolver.ortmannSparseStress(graph, {
    target: TargetKind.Layout3d,
    numPivots: Math.min(80, numNodes),
    iterations: 100,
    seed,
  });

export function ExampleSgdOrtmann3d() {
  return (
    <Layout3dPage
      title="Ortmann Sparse-Stress SGD (3D)"
      citation={CITATIONS.sgdOrtmann.full}
      createSolver={createSolver}
    />
  );
}

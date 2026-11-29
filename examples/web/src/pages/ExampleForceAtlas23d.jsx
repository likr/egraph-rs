import { ForceAtlas2Solver, ForceBackend, TargetKind } from "egraph";
import { CITATIONS } from "../citations";
import { Layout3dPage } from "../components/Layout3dPage";

const createSolver = ({ graph, seed }) =>
  new ForceAtlas2Solver(graph, {
    target: TargetKind.Layout3d,
    backend: ForceBackend.BarnesHut,
    iterations: 180,
    seed,
  });

export function ExampleForceAtlas23d() {
  return (
    <Layout3dPage
      title="ForceAtlas2 (3D Barnes–Hut)"
      citation={CITATIONS.forceAtlas2.full}
      createSolver={createSolver}
    />
  );
}

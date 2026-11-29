import { FieldRepulsionBackend, TFdpSolver, TargetKind } from "egraph";
import { CITATIONS } from "../citations";
import { Layout3dPage } from "../components/Layout3dPage";

const createSolver = ({ graph, seed }) =>
  new TFdpSolver(graph, {
    target: TargetKind.Layout3d,
    backend: FieldRepulsionBackend.BarnesHut,
    alpha: 0.1,
    iterations: 180,
    seed,
  });

export function ExampleTFdp3d() {
  return (
    <Layout3dPage
      title="t-FDP (3D Barnes–Hut)"
      citation={CITATIONS.tFdp.full}
      createSolver={createSolver}
    />
  );
}

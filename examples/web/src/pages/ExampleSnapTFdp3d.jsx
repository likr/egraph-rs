import { SnapTFdpSolver, TargetKind } from "egraph";
import { CITATIONS } from "../citations";
import { Layout3dPage } from "../components/Layout3dPage";

const createSolver = ({ graph, seed }) =>
  new SnapTFdpSolver(graph, {
    target: TargetKind.Layout3d,
    iterations: 180,
    seed,
  });

export function ExampleSnapTFdp3d() {
  return (
    <Layout3dPage
      title="SNAP-tFDP (3D)"
      citation={CITATIONS.snapTFdp.full}
      createSolver={createSolver}
    />
  );
}

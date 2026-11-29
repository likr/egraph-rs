import { PivotMds, TargetKind } from "egraph";
import { CITATIONS } from "../citations";
import { Layout3dPage } from "../components/Layout3dPage";

const createLayout = ({ graph, numNodes, seed }) => {
  const gen = new PivotMds({
    target: TargetKind.Layout3d,
    numPivots: Math.min(32, numNodes),
    seed,
    targetStd: 1.0,
  });
  const layout = gen.generate(graph);
  gen.free();
  return layout;
};

export function ExamplePivotMds3d() {
  return (
    <Layout3dPage
      title="PivotMDS (3D Generator)"
      citation={CITATIONS.pivotMds.full}
      iterative={false}
      createLayout={createLayout}
    />
  );
}

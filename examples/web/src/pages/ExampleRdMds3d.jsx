import { RdMds, TargetKind } from "egraph";
import { CITATIONS } from "../citations";
import { Layout3dPage } from "../components/Layout3dPage";

const createLayout = ({ graph, seed }) => {
  const gen = new RdMds({ target: TargetKind.Layout3d, seed });
  const layout = gen.generate(graph);
  gen.free();
  return layout;
};

export function ExampleRdMds3d() {
  return (
    <Layout3dPage
      title="Resistance-Distance MDS (3D Generator)"
      citation={CITATIONS.rdMds.full}
      iterative={false}
      createLayout={createLayout}
    />
  );
}

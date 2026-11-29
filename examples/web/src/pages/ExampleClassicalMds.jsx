import { ClassicalMds, TargetKind } from "egraph";
import { CITATIONS } from "../citations";
import { MdsGeneratorPage } from "../components/MdsGeneratorPage";

const createGenerator = () => new ClassicalMds({ target: TargetKind.Layout2d });

export function ExampleClassicalMds() {
  return (
    <MdsGeneratorPage
      title="Classical MDS"
      citation={CITATIONS.classicalMds.full}
      createGenerator={createGenerator}
      maxNodes={500}
    />
  );
}

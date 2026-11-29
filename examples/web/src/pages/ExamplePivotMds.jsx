import { PivotMds, TargetKind } from "egraph";
import { CITATIONS } from "../citations";
import { MdsGeneratorPage } from "../components/MdsGeneratorPage";

const createGenerator = ({ numPivots, seed }) =>
  new PivotMds({ target: TargetKind.Layout2d, numPivots, seed });

export function ExamplePivotMds() {
  return (
    <MdsGeneratorPage
      title="PivotMDS"
      citation={CITATIONS.pivotMds.full}
      createGenerator={createGenerator}
      supportsPivots
      pivotLabel="Pivots"
      defaultPivots={32}
    />
  );
}

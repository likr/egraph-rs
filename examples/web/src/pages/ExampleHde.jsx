import { Hde, TargetKind } from "egraph";
import { CITATIONS } from "../citations";
import { MdsGeneratorPage } from "../components/MdsGeneratorPage";

const createGenerator = ({ numPivots, seed }) =>
  new Hde({ target: TargetKind.Layout2d, dimensions: numPivots, seed });

export function ExampleHde() {
  return (
    <MdsGeneratorPage
      title="High-Dimensional Embedding (HDE)"
      citation={CITATIONS.hde.full}
      createGenerator={createGenerator}
      supportsPivots
      pivotLabel="Pivot Dimensions"
      defaultPivots={32}
    />
  );
}

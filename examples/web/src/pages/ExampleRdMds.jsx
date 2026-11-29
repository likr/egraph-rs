import { RdMds, TargetKind } from "egraph";
import { CITATIONS } from "../citations";
import { MdsGeneratorPage } from "../components/MdsGeneratorPage";

const createGenerator = ({ seed }) => new RdMds({ target: TargetKind.Layout2d, seed });

export function ExampleRdMds() {
  return (
    <MdsGeneratorPage
      title="Resistance-Distance MDS (RDMDS)"
      citation={CITATIONS.rdMds.full}
      createGenerator={createGenerator}
    />
  );
}

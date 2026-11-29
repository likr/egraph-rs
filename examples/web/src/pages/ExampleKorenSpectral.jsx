import { KorenSpectral, TargetKind } from "egraph";
import { CITATIONS } from "../citations";
import { MdsGeneratorPage } from "../components/MdsGeneratorPage";

const createGenerator = ({ seed }) => new KorenSpectral({ target: TargetKind.Layout2d, seed });

export function ExampleKorenSpectral() {
  return (
    <MdsGeneratorPage
      title="Koren Spectral Layout"
      citation={CITATIONS.korenSpectral.full}
      createGenerator={createGenerator}
    />
  );
}

import { PrismOverlapRemoval } from "egraph";
import { CITATIONS } from "../citations";
import { OverlapRemovalPage } from "../components/OverlapRemovalPage";

const createSolver = ({ radii, padding, seed }) =>
  PrismOverlapRemoval.fromRadii(radii, {
    maxIterations: 80,
    padding,
    seed,
  });

export function ExamplePrismOverlapRemoval() {
  return (
    <OverlapRemovalPage
      title="PRISM Overlap Removal"
      shortName="PRISM"
      citation={CITATIONS.prism.full}
      createSolver={createSolver}
    />
  );
}

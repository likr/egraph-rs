import { GTreeOverlapRemoval } from "egraph";
import { CITATIONS } from "../citations";
import { OverlapRemovalPage } from "../components/OverlapRemovalPage";

const createSolver = ({ radii, padding, seed }) =>
  GTreeOverlapRemoval.fromRadii(radii, {
    maxIterations: 100,
    padding,
    seed,
  });

export function ExampleGTreeOverlapRemoval() {
  return (
    <OverlapRemovalPage
      title="GTree Overlap Removal"
      shortName="GTree"
      citation={CITATIONS.gtree.full}
      createSolver={createSolver}
    />
  );
}
